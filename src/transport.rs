use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use snow::StatelessTransportState;
use tokio::net::UdpSocket;

use crate::protocol::{ControlMsg, InnerPacket};

type BoxErr = Box<dyn std::error::Error + Send + Sync>;

const NOISE_PATTERN: &str = "Noise_XX_25519_ChaChaPoly_BLAKE2s";
const PKT_HANDSHAKE: u8 = 0x01;
const PKT_DATA: u8 = 0x02;
const DATA_HEADER_LEN: usize = 3; // [0x02][nonce_lo16: u16 BE]
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);
const HANDSHAKE_RETRY: Duration = Duration::from_millis(250);
const MAX_UDP_PACKET: usize = 1500;

/// Sliding 64-packet anti-replay window for Noise stateless UDP transport.
struct ReplayWindow {
    initialized: bool,
    max_nonce: u32,
    bitmap: u64,
}

impl ReplayWindow {
    fn new() -> Self {
        Self {
            initialized: false,
            max_nonce: 0,
            bitmap: 0,
        }
    }

    /// Reconstructs the full 32-bit nonce closest to `max_nonce` from its low 16 bits.
    fn reconstruct(&self, low: u16) -> u32 {
        if !self.initialized {
            return low as u32;
        }
        let max = self.max_nonce as i64;
        let base = (self.max_nonce & !0xFFFF) | (low as u32);
        let base_i = base as i64;
        let mut best = base_i;
        let mut best_dist = (best - max).abs();
        for cand in [base_i + 0x1_0000, base_i - 0x1_0000] {
            if cand >= 0 && cand <= u32::MAX as i64 {
                let dist = (cand - max).abs();
                if dist < best_dist {
                    best = cand;
                    best_dist = dist;
                }
            }
        }
        best as u32
    }

    fn is_fresh(&self, nonce: u32) -> bool {
        if !self.initialized {
            return true;
        }
        if nonce > self.max_nonce {
            return true;
        }
        let diff = self.max_nonce - nonce;
        if diff >= 64 {
            return false;
        }
        self.bitmap & (1u64 << diff) == 0
    }

    fn check_and_mark(&mut self, nonce: u32) -> bool {
        if !self.initialized {
            self.initialized = true;
            self.max_nonce = nonce;
            self.bitmap = 1;
            return true;
        }
        if nonce > self.max_nonce {
            let shift = nonce - self.max_nonce;
            if shift >= 64 {
                self.bitmap = 1;
            } else {
                self.bitmap = (self.bitmap << shift) | 1;
            }
            self.max_nonce = nonce;
            true
        } else {
            let diff = self.max_nonce - nonce;
            if diff >= 64 {
                return false;
            }
            let mask = 1u64 << diff;
            if self.bitmap & mask != 0 {
                return false;
            }
            self.bitmap |= mask;
            true
        }
    }
}

/// Rate-limits outgoing PLI (`RequestKeyframe`) requests so noisy lines don't cause keyframe storms.
pub struct PliRateLimiter {
    cooldown: Duration,
    last_sent: Option<Instant>,
}

impl PliRateLimiter {
    pub fn new(cooldown: Duration) -> Self {
        Self {
            cooldown,
            last_sent: None,
        }
    }

    pub fn allow_send(&mut self) -> bool {
        let now = Instant::now();
        match self.last_sent {
            Some(prev) if now.duration_since(prev) < self.cooldown => false,
            _ => {
                self.last_sent = Some(now);
                true
            }
        }
    }
}

/// Listening UDP endpoint waiting for one Noise_XX handshake from a direct peer.
pub struct PeerListener {
    socket: UdpSocket,
}

impl PeerListener {
    pub async fn bind(bind_addr: SocketAddr) -> Result<(Self, SocketAddr), BoxErr> {
        let socket = UdpSocket::bind(bind_addr).await?;
        let local_addr = socket.local_addr()?;
        Ok((Self { socket }, local_addr))
    }

    pub async fn accept(self) -> Result<PeerConnection, BoxErr> {
        let params: snow::params::NoiseParams = NOISE_PATTERN.parse()?;
        let builder = snow::Builder::new(params);
        let keypair = builder.generate_keypair()?;
        let mut hs = builder
            .local_private_key(&keypair.private)?
            .build_responder()?;

        let mut rx_buf = [0u8; MAX_UDP_PACKET];
        let mut hs_out = [0u8; 256];
        let mut scratch = [0u8; 256];

        // 1. Wait for client's Noise step 1 (`-> e`).
        let (peer_addr, msg1_len) = loop {
            let (n, from) = self.socket.recv_from(&mut rx_buf).await?;
            if n > 2 && rx_buf[0] == PKT_HANDSHAKE && rx_buf[1] == 1 {
                break (from, n);
            }
        };
        hs.read_message(&rx_buf[2..msg1_len], &mut scratch)?;

        // 2. Send server's Noise step 2 (`<- e, ee, s, es`) and retransmit until step 3 arrives.
        let n2 = hs.write_message(&[], &mut hs_out)?;
        let mut pkt2 = Vec::with_capacity(2 + n2);
        pkt2.push(PKT_HANDSHAKE);
        pkt2.push(2);
        pkt2.extend_from_slice(&hs_out[..n2]);
        self.socket.send_to(&pkt2, peer_addr).await?;

        let deadline = tokio::time::Instant::now() + HANDSHAKE_TIMEOUT;
        let mut retry = tokio::time::interval(HANDSHAKE_RETRY);
        retry.tick().await;

        let msg3_len = loop {
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => {
                    return Err("Noise handshake timed out waiting for step 3".into());
                }
                _ = retry.tick() => {
                    let _ = self.socket.send_to(&pkt2, peer_addr).await;
                }
                res = self.socket.recv_from(&mut rx_buf) => {
                    let (n, from) = res?;
                    if from != peer_addr || n <= 2 || rx_buf[0] != PKT_HANDSHAKE {
                        continue;
                    }
                    if rx_buf[1] == 1 {
                        let _ = self.socket.send_to(&pkt2, peer_addr).await;
                    } else if rx_buf[1] == 3 {
                        break n;
                    }
                }
            }
        };

        hs.read_message(&rx_buf[2..msg3_len], &mut scratch)?;
        let transport = hs.into_stateless_transport_mode()?;

        let peer = PeerConnection {
            socket: Arc::new(self.socket),
            remote_addr: peer_addr,
            noise: Arc::new(transport),
            tx_nonce: AtomicU32::new(0),
            replay: Mutex::new(ReplayWindow::new()),
        };

        let _ = peer.send_packet(&InnerPacket::Control(ControlMsg::Hello)).await;
        Ok(peer)
    }
}

/// Encrypted peer-to-peer UDP session powered by Noise_XX_25519_ChaChaPoly_BLAKE2s (`snow`).
/// Wire overhead per datagram: 20 B IP + 8 B UDP + 3 B header + 16 B Poly1305 tag = 47 B.
pub struct PeerConnection {
    socket: Arc<UdpSocket>,
    remote_addr: SocketAddr,
    noise: Arc<StatelessTransportState>,
    tx_nonce: AtomicU32,
    replay: Mutex<ReplayWindow>,
}

impl PeerConnection {
    pub async fn connect(remote_addr: SocketAddr) -> Result<Self, BoxErr> {
        let bind_addr: SocketAddr = if remote_addr.is_ipv4() {
            "0.0.0.0:0".parse()?
        } else {
            "[::]:0".parse()?
        };
        let socket = UdpSocket::bind(bind_addr).await?;
        let params: snow::params::NoiseParams = NOISE_PATTERN.parse()?;
        let builder = snow::Builder::new(params);
        let keypair = builder.generate_keypair()?;
        let mut hs = builder
            .local_private_key(&keypair.private)?
            .build_initiator()?;

        let mut hs_out = [0u8; 256];
        let mut rx_buf = [0u8; MAX_UDP_PACKET];
        let mut scratch = [0u8; 256];

        // 1. Send client's Noise step 1 (`-> e`) and retransmit until step 2 arrives.
        let n1 = hs.write_message(&[], &mut hs_out)?;
        let mut pkt1 = Vec::with_capacity(2 + n1);
        pkt1.push(PKT_HANDSHAKE);
        pkt1.push(1);
        pkt1.extend_from_slice(&hs_out[..n1]);
        socket.send_to(&pkt1, remote_addr).await?;

        let deadline = tokio::time::Instant::now() + HANDSHAKE_TIMEOUT;
        let mut retry = tokio::time::interval(HANDSHAKE_RETRY);
        retry.tick().await;

        let msg2_len = loop {
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => {
                    return Err("Noise handshake timed out waiting for server".into());
                }
                _ = retry.tick() => {
                    let _ = socket.send_to(&pkt1, remote_addr).await;
                }
                res = socket.recv_from(&mut rx_buf) => {
                    let (n, from) = res?;
                    if from == remote_addr && n > 2 && rx_buf[0] == PKT_HANDSHAKE && rx_buf[1] == 2 {
                        break n;
                    }
                }
            }
        };

        hs.read_message(&rx_buf[2..msg2_len], &mut scratch)?;

        // 2. Send client's Noise step 3 (`-> s, se`).
        let n3 = hs.write_message(&[], &mut hs_out)?;
        let mut pkt3 = Vec::with_capacity(2 + n3);
        pkt3.push(PKT_HANDSHAKE);
        pkt3.push(3);
        pkt3.extend_from_slice(&hs_out[..n3]);
        socket.send_to(&pkt3, remote_addr).await?;
        let transport = hs.into_stateless_transport_mode()?;

        let peer = Self {
            socket: Arc::new(socket),
            remote_addr,
            noise: Arc::new(transport),
            tx_nonce: AtomicU32::new(0),
            replay: Mutex::new(ReplayWindow::new()),
        };

        // Wait for server's encrypted Hello (re-sending step 3 if needed).
        let confirm_deadline = tokio::time::Instant::now() + HANDSHAKE_TIMEOUT;
        let mut confirm_retry = tokio::time::interval(HANDSHAKE_RETRY);
        confirm_retry.tick().await;
        loop {
            tokio::select! {
                _ = tokio::time::sleep_until(confirm_deadline) => {
                    return Err("Noise handshake timed out waiting for Hello".into());
                }
                _ = confirm_retry.tick() => {
                    let _ = peer.socket.send_to(&pkt3, remote_addr).await;
                }
                res = peer.socket.recv_from(&mut rx_buf) => {
                    let (n, from) = res?;
                    if from != remote_addr {
                        continue;
                    }
                    if n > 2 && rx_buf[0] == PKT_HANDSHAKE && rx_buf[1] == 2 {
                        let _ = peer.socket.send_to(&pkt3, remote_addr).await;
                    } else if n > DATA_HEADER_LEN && rx_buf[0] == PKT_DATA {
                        break;
                    }
                }
            }
        }

        Ok(peer)
    }

    pub fn remote_addr(&self) -> SocketAddr {
        self.remote_addr
    }

    /// Encrypts and sends one `InnerPacket`. Returns UDP payload length (header + ciphertext + tag).
    pub async fn send_packet(&self, pkt: &InnerPacket) -> Result<usize, BoxErr> {
        let plaintext = pkt.encode();
        let nonce = self.tx_nonce.fetch_add(1, Ordering::Relaxed);
        let mut out = vec![0u8; DATA_HEADER_LEN + plaintext.len() + 16];
        out[0] = PKT_DATA;
        out[1..3].copy_from_slice(&(nonce as u16).to_be_bytes());
        let written = self
            .noise
            .write_message(nonce as u64, &plaintext, &mut out[DATA_HEADER_LEN..])?;
        out.truncate(DATA_HEADER_LEN + written);
        let sent = self.socket.send_to(&out, self.remote_addr).await?;
        Ok(sent)
    }

    /// Receives, anti-replay checks, and decrypts the next `InnerPacket`.
    pub async fn recv_packet(&self) -> Result<InnerPacket, BoxErr> {
        let mut rx_buf = [0u8; MAX_UDP_PACKET];
        let mut plain = [0u8; MAX_UDP_PACKET];
        loop {
            let (n, from) = self.socket.recv_from(&mut rx_buf).await?;
            if from != self.remote_addr || n <= DATA_HEADER_LEN || rx_buf[0] != PKT_DATA {
                continue;
            }
            let nonce_lo = u16::from_be_bytes([rx_buf[1], rx_buf[2]]);
            let nonce = {
                let win = self.replay.lock().unwrap_or_else(|e| e.into_inner());
                let full = win.reconstruct(nonce_lo);
                if !win.is_fresh(full) {
                    continue;
                }
                full
            };
            let Ok(len) = self
                .noise
                .read_message(nonce as u64, &rx_buf[DATA_HEADER_LEN..n], &mut plain)
            else {
                continue;
            };
            {
                let mut win = self.replay.lock().unwrap_or_else(|e| e.into_inner());
                if !win.check_and_mark(nonce) {
                    continue;
                }
            }
            if let Ok(pkt) = InnerPacket::decode(&plain[..len]) {
                return Ok(pkt);
            }
        }
    }

    pub async fn send_bye(&self) {
        let _ = self.send_packet(&InnerPacket::Control(ControlMsg::Bye)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_window_accepts_reorder_and_rejects_dups() {
        let mut rw = ReplayWindow::new();
        assert!(rw.check_and_mark(0));
        assert!(!rw.check_and_mark(0));
        assert!(rw.check_and_mark(2));
        assert!(rw.check_and_mark(1));
        assert!(!rw.check_and_mark(1));
        assert!(rw.check_and_mark(100));
        assert!(!rw.check_and_mark(30));
        assert!(rw.check_and_mark(99));
    }

    #[test]
    fn replay_window_reconstructs_across_u16_wrap() {
        let mut rw = ReplayWindow::new();
        assert_eq!(rw.reconstruct(42), 42);
        assert!(rw.check_and_mark(0xFFFE));
        assert_eq!(rw.reconstruct(0x0001), 0x1_0001);
        assert!(rw.check_and_mark(0x1_0001));
        // Reordered packet just below the 16-bit wrap boundary.
        let reordered = rw.reconstruct(0xFFFF);
        assert_eq!(reordered, 0xFFFF);
        assert!(rw.is_fresh(reordered));
        assert!(rw.check_and_mark(reordered));
        assert!(!rw.is_fresh(reordered));
    }
}
