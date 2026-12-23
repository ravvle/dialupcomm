use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use eframe::egui;
use tokio::sync::mpsc;

use crate::audio::{MicDevice, list_microphones};
use crate::chat::{
    ChatChannels, ChatDeliveryStatus, ChatEvent, ChatMessageEntry, ChatSender, format_local_hhmm,
    truncate_utf8_bytes,
};
use crate::protocol::MAX_CHAT_TEXT_BYTES;
use crate::tier::{BandwidthTier, format_bps};
use crate::transport::{PeerConnection, PeerListener};
use crate::ui::VideoWindowHandle;
use crate::video::{
    CameraDevice, DEFAULT_HEIGHT, DEFAULT_WIDTH, VideoCaptureConfig, Yuv420Frame,
    generate_talking_head_frame, list_cameras, spawn_synthetic_video_sized,
    spawn_v4l_capture_handle, spawn_v4l_capture_handle_with_config, upscale_rgba_bicubic,
    yuv420_to_rgba, yuv420_to_rgba_downscaled,
};

const REMOTE_UPSCALE: usize = 3;
use crate::{CallOptions, LiveCallSnapshot, run_video_call};

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallMode {
    Join,
    Host,
}

enum Screen {
    Lobby,
    InCall(ActiveCall),
}

struct SharedCallState {
    status: Mutex<String>,
    error: Mutex<Option<String>>,
    latest_frame: Mutex<Option<Yuv420Frame>>,
    latest_local_frame: Arc<Mutex<Option<Yuv420Frame>>>,
    live_stats: Arc<Mutex<LiveCallSnapshot>>,
    requested_tier: BandwidthTier,
    negotiated_tier: Mutex<Option<BandwidthTier>>,
    chat_events: Mutex<VecDeque<ChatEvent>>,
    finished: AtomicBool,
}

struct ActiveCall {
    mode: CallMode,
    addr_label: String,
    cancel: Arc<AtomicBool>,
    audio_muted: Arc<AtomicBool>,
    video_enabled: Arc<AtomicBool>,
    chat_tx: mpsc::Sender<(u32, String)>,
    shared: Arc<SharedCallState>,
    connected: Arc<AtomicBool>,
    remote_size: (usize, usize),
    texture: Option<egui::TextureHandle>,
    rgba_buf: Vec<u8>,
    upscaled_rgba_buf: Vec<u8>,
    local_texture: Option<egui::TextureHandle>,
    local_rgba_buf: Vec<u8>,
}

#[derive(Clone, Debug)]
enum PublicIpState {
    Idle,
    Loading,
    Ready(IpAddr),
    Error(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct InterfaceIp {
    iface: String,
    ip: IpAddr,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CategorizedIps {
    public: Vec<InterfaceIp>,
    local: Vec<InterfaceIp>,
    vpn: Vec<InterfaceIp>,
    other: Vec<InterfaceIp>,
}

fn is_vpn_iface(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const VPN_PREFIXES: &[&str] = &[
        "wg",
        "tun",
        "tap",
        "zt",
        "utun",
        "cscotun",
        "gpd",
        "ipsec",
        "xfrm",
        "nebula",
        "ygg",
    ];
    const VPN_SUBSTRINGS: &[&str] = &[
        "wireguard",
        "openvpn",
        "vpn",
        "tailscale",
        "zerotier",
        "nordlynx",
        "mullvad",
        "proton",
        "netbird",
        "headscale",
        "twingate",
        "softether",
        "strongswan",
        "libreswan",
        "tinc",
        "hamachi",
        "warp",
    ];
    VPN_PREFIXES.iter().any(|p| lower.starts_with(p))
        || VPN_SUBSTRINGS.iter().any(|s| lower.contains(s))
}

fn is_container_or_virtual_iface(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const VIRT_PREFIXES: &[&str] = &[
        "docker",
        "br-",
        "veth",
        "virbr",
        "podman",
        "cni",
        "flannel",
        "lxc",
        "incus",
        "vmnet",
        "vboxnet",
        "kube",
    ];
    VIRT_PREFIXES.iter().any(|p| lower.starts_with(p))
}

fn is_ipv4_cgnat(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 100 && (64..=127).contains(&o[1])
}

fn is_ipv4_doc(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
}

fn is_ipv6_link_local(ip: Ipv6Addr) -> bool {
    (ip.segments()[0] & 0xffc0) == 0xfe80
}

fn is_ipv6_ula(ip: Ipv6Addr) -> bool {
    (ip.segments()[0] & 0xfe00) == 0xfc00
}

fn is_ipv6_global_unicast(ip: Ipv6Addr) -> bool {
    (ip.segments()[0] & 0xe000) == 0x2000
}

fn parse_ip_addr_show(output: &str) -> Vec<InterfaceIp> {
    let mut entries = Vec::new();
    for line in output.lines() {
        let mut parts = line.split_whitespace();
        let _idx = parts.next();
        let Some(raw_iface) = parts.next() else {
            continue;
        };
        let Some(family) = parts.next() else {
            continue;
        };
        if family != "inet" && family != "inet6" {
            continue;
        }
        let Some(cidr) = parts.next() else {
            continue;
        };
        let addr_str = cidr.split('/').next().unwrap_or(cidr);
        let Ok(ip) = addr_str.parse::<IpAddr>() else {
            continue;
        };
        let iface = raw_iface.split('@').next().unwrap_or(raw_iface).to_owned();
        entries.push(InterfaceIp { iface, ip });
    }
    entries
}

fn categorize_interface_ips(entries: Vec<InterfaceIp>) -> CategorizedIps {
    let mut out = CategorizedIps::default();
    let mut seen: Vec<(String, IpAddr)> = Vec::new();

    for entry in entries {
        let ip = entry.ip;
        if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
            continue;
        }
        if let IpAddr::V6(v6) = ip
            && is_ipv6_link_local(v6)
        {
            continue;
        }
        if seen.iter().any(|(i, a)| i == &entry.iface && *a == ip) {
            continue;
        }
        seen.push((entry.iface.clone(), ip));

        if is_vpn_iface(&entry.iface) {
            out.vpn.push(entry);
        } else if is_container_or_virtual_iface(&entry.iface) {
            out.other.push(entry);
        } else {
            match ip {
                IpAddr::V4(v4) => {
                    if v4.is_link_local() || is_ipv4_cgnat(v4) {
                        out.other.push(entry);
                    } else if v4.is_private() {
                        out.local.push(entry);
                    } else if v4.is_broadcast() || is_ipv4_doc(v4) {
                        out.other.push(entry);
                    } else {
                        out.public.push(entry);
                    }
                }
                IpAddr::V6(v6) => {
                    if is_ipv6_ula(v6) {
                        out.local.push(entry);
                    } else if is_ipv6_global_unicast(v6) {
                        out.public.push(entry);
                    } else {
                        out.other.push(entry);
                    }
                }
            }
        }
    }

    let sort_key = |e: &InterfaceIp| (e.ip.is_ipv6(), e.iface.clone(), e.ip.to_string());
    out.public.sort_by_key(sort_key);
    out.local.sort_by_key(sort_key);
    out.vpn.sort_by_key(sort_key);
    out.other.sort_by_key(sort_key);
    out
}

fn enumerate_local_ips() -> CategorizedIps {
    if let Ok(output) = std::process::Command::new("ip")
        .args(["-o", "addr", "show"])
        .output()
        && output.status.success()
        && let Ok(text) = String::from_utf8(output.stdout)
    {
        let parsed = parse_ip_addr_show(&text);
        if !parsed.is_empty() {
            return categorize_interface_ips(parsed);
        }
    }

    let mut fallback = Vec::new();
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0")
        && sock.connect("8.8.8.8:80").is_ok()
        && let Ok(local) = sock.local_addr()
    {
        fallback.push(InterfaceIp {
            iface: "default".into(),
            ip: local.ip(),
        });
    }
    categorize_interface_ips(fallback)
}

const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
const STUN_BINDING_REQUEST: u16 = 0x0001;
const STUN_BINDING_RESPONSE: u16 = 0x0101;
const STUN_ATTR_MAPPED_ADDRESS: u16 = 0x0001;
const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;

fn parse_stun_binding_response(buf: &[u8], expected_tx_id: &[u8; 12]) -> Option<IpAddr> {
    if buf.len() < 20 {
        return None;
    }
    let msg_type = u16::from_be_bytes([buf[0], buf[1]]);
    let msg_len = u16::from_be_bytes([buf[2], buf[3]]) as usize;
    let cookie = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    if msg_type != STUN_BINDING_RESPONSE || cookie != STUN_MAGIC_COOKIE {
        return None;
    }
    if &buf[8..20] != expected_tx_id {
        return None;
    }
    let end = 20usize.checked_add(msg_len)?.min(buf.len());
    let mut off = 20usize;
    let mut mapped_fallback: Option<IpAddr> = None;

    while off + 4 <= end {
        let attr_type = u16::from_be_bytes([buf[off], buf[off + 1]]);
        let attr_len = u16::from_be_bytes([buf[off + 2], buf[off + 3]]) as usize;
        off += 4;
        if off + attr_len > end {
            break;
        }
        let val = &buf[off..off + attr_len];
        match attr_type {
            STUN_ATTR_XOR_MAPPED_ADDRESS if val.len() >= 8 => {
                let family = val[1];
                let cookie_bytes = STUN_MAGIC_COOKIE.to_be_bytes();
                if family == 0x01 && val.len() >= 8 {
                    let ip = Ipv4Addr::new(
                        val[4] ^ cookie_bytes[0],
                        val[5] ^ cookie_bytes[1],
                        val[6] ^ cookie_bytes[2],
                        val[7] ^ cookie_bytes[3],
                    );
                    return Some(IpAddr::V4(ip));
                } else if family == 0x02 && val.len() >= 20 {
                    let mut raw = [0u8; 16];
                    raw.copy_from_slice(&val[4..20]);
                    for i in 0..4 {
                        raw[i] ^= cookie_bytes[i];
                    }
                    for i in 0..12 {
                        raw[4 + i] ^= expected_tx_id[i];
                    }
                    return Some(IpAddr::V6(Ipv6Addr::from(raw)));
                }
            }
            STUN_ATTR_MAPPED_ADDRESS if val.len() >= 8 && mapped_fallback.is_none() => {
                let family = val[1];
                if family == 0x01 && val.len() >= 8 {
                    mapped_fallback = Some(IpAddr::V4(Ipv4Addr::new(
                        val[4], val[5], val[6], val[7],
                    )));
                } else if family == 0x02 && val.len() >= 20 {
                    let mut raw = [0u8; 16];
                    raw.copy_from_slice(&val[4..20]);
                    mapped_fallback = Some(IpAddr::V6(Ipv6Addr::from(raw)));
                }
            }
            _ => {}
        }
        let padded = (attr_len + 3) & !3;
        off = off.saturating_add(padded);
    }

    mapped_fallback
}

fn stun_discover_ip(server: &str) -> Result<IpAddr, String> {
    let addr = server
        .to_socket_addrs()
        .map_err(|e| format!("{server}: {e}"))?
        .find(|a| a.is_ipv4())
        .ok_or_else(|| format!("{server}: no IPv4 address"))?;
    let sock = UdpSocket::bind("0.0.0.0:0").map_err(|e| e.to_string())?;
    sock.set_read_timeout(Some(Duration::from_millis(1500)))
        .map_err(|e| e.to_string())?;

    let mut req = [0u8; 20];
    req[0..2].copy_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    req[2..4].copy_from_slice(&0u16.to_be_bytes());
    req[4..8].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    let mut tx_id = [0u8; 12];
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    tx_id[0..8].copy_from_slice(&(nanos as u64).to_be_bytes());
    tx_id[8..12].copy_from_slice(&std::process::id().to_be_bytes());
    req[8..20].copy_from_slice(&tx_id);

    sock.send_to(&req, addr).map_err(|e| e.to_string())?;
    let mut resp = [0u8; 512];
    let (n, _) = sock.recv_from(&mut resp).map_err(|e| e.to_string())?;
    parse_stun_binding_response(&resp[..n], &tx_id)
        .ok_or_else(|| format!("{server}: invalid STUN response"))
}

fn parse_http_ip_response(resp: &str) -> Option<IpAddr> {
    let status_line = resp.lines().next()?;
    let mut parts = status_line.split_whitespace();
    let _proto = parts.next()?;
    let code = parts.next()?;
    if code != "200" {
        return None;
    }
    let body = resp
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .or_else(|| resp.split_once("\n\n").map(|(_, b)| b))?;
    body.trim().parse::<IpAddr>().ok()
}

fn http_discover_ip() -> Result<IpAddr, String> {
    let addrs: Vec<SocketAddr> = "api.ipify.org:80"
        .to_socket_addrs()
        .map_err(|e| format!("api.ipify.org: {e}"))?
        .collect();
    let addr = addrs
        .iter()
        .copied()
        .find(|a| a.is_ipv4())
        .or_else(|| addrs.first().copied())
        .ok_or_else(|| "api.ipify.org: no addresses".to_owned())?;
    let timeout = Duration::from_millis(2500);
    let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(|e| e.to_string())?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    stream
        .write_all(
            b"GET / HTTP/1.1\r\nHost: api.ipify.org\r\nUser-Agent: dialupcomm\r\nConnection: close\r\n\r\n",
        )
        .map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(512);
    stream
        .take(4096)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    let text = std::str::from_utf8(&buf).map_err(|e| e.to_string())?;
    parse_http_ip_response(text).ok_or_else(|| "api.ipify.org: invalid response".to_owned())
}

fn discover_public_ip() -> Result<IpAddr, String> {
    let stun_servers = [
        "stun.cloudflare.com:3478",
        "stun.l.google.com:19302",
        "stun1.l.google.com:19302",
    ];
    let mut last_err = String::new();
    for server in stun_servers {
        match stun_discover_ip(server) {
            Ok(ip) => return Ok(ip),
            Err(e) => last_err = e,
        }
    }
    match http_discover_ip() {
        Ok(ip) => Ok(ip),
        Err(e) => Err(if last_err.is_empty() {
            e
        } else {
            format!("{last_err}; {e}")
        }),
    }
}

fn spawn_public_ip_lookup(slot: Arc<Mutex<PublicIpState>>, ctx: egui::Context) {
    *slot.lock().unwrap() = PublicIpState::Loading;
    let _ = std::thread::Builder::new()
        .name("public-ip-lookup".into())
        .spawn(move || {
            let next = match discover_public_ip() {
                Ok(ip) => PublicIpState::Ready(ip),
                Err(err) => PublicIpState::Error(err),
            };
            *slot.lock().unwrap() = next;
            ctx.request_repaint();
        });
}

struct IpPanelState {
    public_ip: Arc<Mutex<PublicIpState>>,
    local_ips: CategorizedIps,
    copied_ip: Option<(String, Instant)>,
}

impl IpPanelState {
    fn new() -> Self {
        Self {
            public_ip: Arc::new(Mutex::new(PublicIpState::Idle)),
            local_ips: CategorizedIps::default(),
            copied_ip: None,
        }
    }

    fn refresh(&mut self, ctx: &egui::Context) {
        self.local_ips = enumerate_local_ips();
        spawn_public_ip_lookup(Arc::clone(&self.public_ip), ctx.clone());
    }

    fn is_copied(&self, ip: &str) -> bool {
        self.copied_ip
            .as_ref()
            .is_some_and(|(s, t)| s == ip && t.elapsed() < Duration::from_secs(2))
    }

    fn show_ip_row(&mut self, ui: &mut egui::Ui, ip: IpAddr, iface: &str) {
        let ip_str = ip.to_string();
        let copied = self.is_copied(&ip_str);
        ui.horizontal(|ui| {
            ui.monospace(&ip_str);
            ui.colored_label(egui::Color32::from_gray(145), format!("({iface})"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button(if copied { "Copied!" } else { "Copy" })
                    .clicked()
                {
                    ui.ctx().copy_text(ip_str.clone());
                    self.copied_ip = Some((ip_str, Instant::now()));
                }
            });
        });
    }

    fn show_button(&mut self, ui: &mut egui::Ui, id_salt: &str, button_size: Option<[f32; 2]>) {
        let label = "What's my IP? ▾";
        let btn = match button_size {
            Some(sz) => ui.add_sized(sz, egui::Button::new(label)),
            None => ui.small_button(label),
        };
        if btn.clicked() {
            let is_idle = matches!(*self.public_ip.lock().unwrap(), PublicIpState::Idle);
            if is_idle {
                self.refresh(ui.ctx());
            } else if self.local_ips.public.is_empty()
                && self.local_ips.local.is_empty()
                && self.local_ips.vpn.is_empty()
                && self.local_ips.other.is_empty()
            {
                self.local_ips = enumerate_local_ips();
            }
        }

        let any_copied = self
            .copied_ip
            .as_ref()
            .is_some_and(|(_, t)| t.elapsed() < Duration::from_secs(2));
        if any_copied {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }

        egui::Popup::from_toggle_button_response(&btn)
            .id(egui::Id::unique(id_salt))
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .width(340.0)
            .show(|ui| {
                ui.horizontal(|ui| {
                    ui.strong("Your IP Addresses");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Refresh").clicked() {
                            self.refresh(ui.ctx());
                        }
                    });
                });
                ui.separator();

                let public_state = self.public_ip.lock().unwrap().clone();
                let discovered_ip = match &public_state {
                    PublicIpState::Ready(ip) => Some(*ip),
                    _ => None,
                };

                egui::Frame::group(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(40, 90, 150, 40))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            egui::RichText::new("Public (probably this one)")
                                .strong()
                                .color(egui::Color32::from_rgb(130, 195, 255)),
                        );
                        ui.add_space(2.0);
                        match public_state {
                            PublicIpState::Idle | PublicIpState::Loading => {
                                ui.colored_label(
                                    egui::Color32::from_gray(160),
                                    "Looking up...",
                                );
                            }
                            PublicIpState::Ready(ip) => {
                                let ip_str = ip.to_string();
                                let copied = self.is_copied(&ip_str);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(&ip_str)
                                            .monospace()
                                            .size(16.0)
                                            .strong(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .button(if copied { "Copied!" } else { "Copy" })
                                                .clicked()
                                            {
                                                ui.ctx().copy_text(ip_str.clone());
                                                self.copied_ip =
                                                    Some((ip_str, Instant::now()));
                                            }
                                        },
                                    );
                                });
                            }
                            PublicIpState::Error(err) => {
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(235, 160, 80),
                                        "Unavailable",
                                    )
                                    .on_hover_text(err);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("Retry").clicked() {
                                                self.refresh(ui.ctx());
                                            }
                                        },
                                    );
                                });
                            }
                        }

                        let extra_public: Vec<InterfaceIp> = self
                            .local_ips
                            .public
                            .iter()
                            .filter(|e| Some(e.ip) != discovered_ip)
                            .cloned()
                            .collect();
                        for entry in extra_public {
                            self.show_ip_row(ui, entry.ip, &entry.iface);
                        }
                    });

                let local_entries = self.local_ips.local.clone();
                if !local_entries.is_empty() {
                    ui.add_space(6.0);
                    ui.strong("Local network");
                    for entry in local_entries {
                        self.show_ip_row(ui, entry.ip, &entry.iface);
                    }
                }

                let vpn_entries = self.local_ips.vpn.clone();
                if !vpn_entries.is_empty() {
                    ui.add_space(6.0);
                    ui.strong("VPN network");
                    for entry in vpn_entries {
                        self.show_ip_row(ui, entry.ip, &entry.iface);
                    }
                }

                let other_entries = self.local_ips.other.clone();
                if !other_entries.is_empty() {
                    ui.add_space(6.0);
                    ui.strong("Other");
                    for entry in other_entries {
                        self.show_ip_row(ui, entry.ip, &entry.iface);
                    }
                }
            });
    }
}

struct LobbyPreviewWorker {
    stop: Arc<AtomicBool>,
    latest_frame: Arc<Mutex<Option<Yuv420Frame>>>,
    error: Arc<Mutex<Option<String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct LobbyCameraPreview {
    /// `None` = stopped, `Some(None)` = synthetic preview, `Some(Some(path))` = V4L2 device.
    active_camera: Option<Option<String>>,
    worker: Option<LobbyPreviewWorker>,
    texture: Option<egui::TextureHandle>,
    rgba_buf: Vec<u8>,
    synth_idx: usize,
    synth_last_tick: Instant,
}

impl LobbyCameraPreview {
    fn new() -> Self {
        Self {
            active_camera: None,
            worker: None,
            texture: None,
            rgba_buf: vec![0u8; DEFAULT_WIDTH * DEFAULT_HEIGHT * 4],
            synth_idx: 0,
            synth_last_tick: Instant::now() - Duration::from_secs(1),
        }
    }

    fn stop(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            worker.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
        self.active_camera = None;
        self.texture = None;
    }

    fn ensure_camera(&mut self, desired: Option<&str>, ctx: &egui::Context) {
        if self.active_camera.as_ref().map(|o| o.as_deref()) == Some(desired) {
            return;
        }
        self.stop();
        self.active_camera = Some(desired.map(str::to_owned));

        if let Some(path) = desired {
            let path = path.to_owned();
            let stop = Arc::new(AtomicBool::new(false));
            let latest_frame = Arc::new(Mutex::new(None));
            let error = Arc::new(Mutex::new(None));

            let stop_bg = Arc::clone(&stop);
            let latest_bg = Arc::clone(&latest_frame);
            let error_bg = Arc::clone(&error);
            let ctx_bg = ctx.clone();

            let handle = std::thread::Builder::new()
                .name("lobby-preview".into())
                .spawn(move || {
                    let mut opened = None;
                    let mut last_err = String::new();
                    for _ in 0..10 {
                        if stop_bg.load(Ordering::Relaxed) {
                            return;
                        }
                        match spawn_v4l_capture_handle(&path, 8) {
                            Ok(res) => {
                                opened = Some(res);
                                break;
                            }
                            Err(err) => {
                                last_err = err.to_string();
                                std::thread::sleep(Duration::from_millis(50));
                            }
                        }
                    }

                    let Some((mut rx, cap_handle)) = opened else {
                        if !stop_bg.load(Ordering::Relaxed) {
                            *error_bg.lock().unwrap() = Some(last_err);
                            ctx_bg.request_repaint();
                        }
                        return;
                    };

                    while !stop_bg.load(Ordering::Relaxed) {
                        let mut newest = None;
                        while let Ok(frame) = rx.try_recv() {
                            newest = Some(frame);
                        }
                        if let Some(frame) = newest {
                            *latest_bg.lock().unwrap() = Some(frame);
                            ctx_bg.request_repaint();
                        }
                        std::thread::sleep(Duration::from_millis(30));
                    }

                    drop(rx);
                    let _ = cap_handle.join();
                })
                .ok();

            self.worker = Some(LobbyPreviewWorker {
                stop,
                latest_frame,
                error,
                handle,
            });
        } else {
            self.synth_idx = 0;
            self.synth_last_tick = Instant::now() - Duration::from_secs(1);
        }
    }

    fn upload_frame(&mut self, frame: &Yuv420Frame, ctx: &egui::Context) {
        if frame.width * frame.height * 4 != self.rgba_buf.len() {
            self.rgba_buf.resize(frame.width * frame.height * 4, 255);
        }
        yuv420_to_rgba(frame, &mut self.rgba_buf);
        let img = egui::ColorImage::from_rgba_unmultiplied(
            [frame.width, frame.height],
            &self.rgba_buf,
        );
        if let Some(tex) = &mut self.texture {
            tex.set(img, egui::TextureOptions::LINEAR);
        } else {
            self.texture = Some(ctx.load_texture(
                "lobby_camera_preview",
                img,
                egui::TextureOptions::LINEAR,
            ));
        }
    }

    fn update(&mut self, ctx: &egui::Context) {
        match self.active_camera.as_ref() {
            Some(None) => {
                if self.synth_last_tick.elapsed() >= Duration::from_millis(160) {
                    let frame = generate_talking_head_frame(
                        DEFAULT_WIDTH,
                        DEFAULT_HEIGHT,
                        self.synth_idx,
                        6,
                    );
                    self.synth_idx = self.synth_idx.wrapping_add(1);
                    self.synth_last_tick = Instant::now();
                    self.upload_frame(&frame, ctx);
                }
                ctx.request_repaint_after(Duration::from_millis(160));
            }
            Some(Some(_)) => {
                let maybe_frame = self
                    .worker
                    .as_ref()
                    .and_then(|w| w.latest_frame.lock().unwrap().take());
                if let Some(frame) = maybe_frame {
                    self.upload_frame(&frame, ctx);
                }
            }
            None => {}
        }
    }

    fn show(&mut self, ui: &mut egui::Ui, desired: Option<&str>) {
        self.ensure_camera(desired, ui.ctx());
        self.update(ui.ctx());

        let size = egui::vec2(DEFAULT_WIDTH as f32, DEFAULT_HEIGHT as f32);
        let err = self
            .worker
            .as_ref()
            .and_then(|w| w.error.lock().unwrap().clone());

        if let Some(tex) = &self.texture {
            let resp = ui.image((tex.id(), size));
            ui.painter().rect_stroke(
                resp.rect,
                4.0,
                egui::Stroke::new(1.0, egui::Color32::from_gray(90)),
                egui::StrokeKind::Outside,
            );
        } else {
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            ui.painter()
                .rect_filled(rect, 4.0, egui::Color32::from_gray(28));
            ui.painter().rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(1.0, egui::Color32::from_gray(90)),
                egui::StrokeKind::Outside,
            );
            let msg = if let Some(ref e) = err {
                e.as_str()
            } else {
                "Opening camera..."
            };
            let galley = ui.painter().layout(
                msg.to_owned(),
                egui::FontId::proportional(11.0),
                if err.is_some() {
                    egui::Color32::from_rgb(235, 160, 80)
                } else {
                    egui::Color32::from_gray(175)
                },
                (size.x - 12.0).max(40.0),
            );
            let pos = rect.center() - galley.size() * 0.5;
            ui.painter().galley(pos, galley, egui::Color32::WHITE);
        }
    }
}

impl Drop for LobbyCameraPreview {
    fn drop(&mut self) {
        self.stop();
    }
}

struct DialupApp {
    screen: Screen,
    mode: CallMode,
    ip: String,
    port: String,
    ip_touched: bool,
    ip_panel: IpPanelState,
    lobby_preview: LobbyCameraPreview,
    last_window_theme: Option<egui::Theme>,
    selected_tier: BandwidthTier,
    fps: u32,
    cameras: Vec<CameraDevice>,
    selected_camera: usize,
    mics: Vec<MicDevice>,
    selected_mic: usize,
    last_message: Option<String>,
    chat_messages: Vec<ChatMessageEntry>,
    chat_open: bool,
    chat_unread: usize,
    chat_scroll_to_bottom: bool,
    chat_draft: String,
    next_chat_id: u32,
}

fn fetch_microphones_blocking() -> Vec<MicDevice> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map(|rt| rt.block_on(list_microphones()))
        .unwrap_or_else(|_| {
            vec![
                MicDevice {
                    source_name: None,
                    label: "System Default".into(),
                    synthetic: false,
                },
                MicDevice {
                    source_name: None,
                    label: "Synthetic (Test Audio)".into(),
                    synthetic: true,
                },
            ]
        })
}

impl DialupApp {
    fn new() -> Self {
        let cameras = list_cameras();
        let mics = fetch_microphones_blocking();
        Self {
            screen: Screen::Lobby,
            mode: CallMode::Join,
            ip: "127.0.0.1".into(),
            port: "5000".into(),
            ip_touched: false,
            ip_panel: IpPanelState::new(),
            lobby_preview: LobbyCameraPreview::new(),
            last_window_theme: None,
            selected_tier: BandwidthTier::V90Dialup,
            fps: BandwidthTier::V90Dialup.profile().default_fps,
            cameras,
            selected_camera: 0,
            mics,
            selected_mic: 0,
            last_message: None,
            chat_messages: Vec::new(),
            chat_open: false,
            chat_unread: 0,
            chat_scroll_to_bottom: false,
            chat_draft: String::new(),
            next_chat_id: 1,
        }
    }

    fn refresh_devices(&mut self) {
        self.lobby_preview.stop();
        self.cameras = list_cameras();
        self.mics = fetch_microphones_blocking();
        if self.selected_camera >= self.cameras.len() {
            self.selected_camera = 0;
        }
        if self.selected_mic >= self.mics.len() {
            self.selected_mic = 0;
        }
    }

    fn start_call(&mut self, ctx: &egui::Context) {
        let addr_str = format!("{}:{}", self.ip.trim(), self.port.trim());
        let addr: SocketAddr = match addr_str.parse() {
            Ok(a) => a,
            Err(err) => {
                self.last_message = Some(format!("Invalid address '{addr_str}': {err}"));
                return;
            }
        };

        // Ensure the lobby preview thread releases the V4L2 device before the call opens it.
        self.lobby_preview.stop();

        let camera_path = self
            .cameras
            .get(self.selected_camera)
            .and_then(|c| c.path.clone());
        let (mic_source, synthetic_audio) = self
            .mics
            .get(self.selected_mic)
            .map(|m| (m.source_name.clone(), m.synthetic))
            .unwrap_or((None, false));

        let mode = self.mode;
        let selected_tier = self.selected_tier;
        let selected_profile = selected_tier.profile();
        let fps = self.fps.clamp(1, selected_profile.max_fps);
        let cancel = Arc::new(AtomicBool::new(false));
        let audio_muted = Arc::new(AtomicBool::new(false));
        let video_enabled = Arc::new(AtomicBool::new(true));
        let connected = Arc::new(AtomicBool::new(false));
        let (chat_tx, chat_outbound_rx) = mpsc::channel::<(u32, String)>(64);
        let (chat_event_tx, mut chat_event_rx) = mpsc::channel::<ChatEvent>(64);
        let live_stats = Arc::new(Mutex::new(LiveCallSnapshot {
            wire_budget_bps: selected_profile.wire_budget_bps,
            requested_tier: selected_tier,
            negotiated_tier: selected_tier,
            ..Default::default()
        }));
        let initial_status = match mode {
            CallMode::Host => format!("Listening on {addr}..."),
            CallMode::Join => format!("Connecting to {addr}..."),
        };
        let shared = Arc::new(SharedCallState {
            status: Mutex::new(initial_status),
            error: Mutex::new(None),
            latest_frame: Mutex::new(None),
            latest_local_frame: Arc::new(Mutex::new(None)),
            live_stats: Arc::clone(&live_stats),
            requested_tier: selected_tier,
            negotiated_tier: Mutex::new(None),
            chat_events: Mutex::new(VecDeque::new()),
            finished: AtomicBool::new(false),
        });

        let cancel_bg = Arc::clone(&cancel);
        let audio_muted_bg = Arc::clone(&audio_muted);
        let video_enabled_bg = Arc::clone(&video_enabled);
        let connected_bg = Arc::clone(&connected);
        let shared_bg = Arc::clone(&shared);
        let ctx_bg = ctx.clone();

        std::thread::Builder::new()
            .name("dialupcomm-call".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        *shared_bg.error.lock().unwrap() = Some(format!("runtime error: {e}"));
                        shared_bg.finished.store(true, Ordering::Relaxed);
                        ctx_bg.request_repaint();
                        return;
                    }
                };

                rt.block_on(async move {
                    let mut preview_video_rx: Option<mpsc::Receiver<Yuv420Frame>> = None;
                    let mut preview_cap_handle: Option<std::thread::JoinHandle<()>> = None;
                    let peer_result = match mode {
                        CallMode::Host => match PeerListener::bind(addr).await {
                            Ok((listener, local)) => {
                                *shared_bg.status.lock().unwrap() =
                                    format!("Listening on {local} — waiting for peer...");
                                ctx_bg.request_repaint();
                                let preview_cfg =
                                    VideoCaptureConfig::from_tier(&selected_profile, fps);
                                let mut rx = match camera_path.as_deref() {
                                    Some(path) => match spawn_v4l_capture_handle_with_config(
                                        path,
                                        preview_cfg,
                                    ) {
                                        Ok((r, h)) => {
                                            preview_cap_handle = Some(h);
                                            r
                                        }
                                        Err(_) => spawn_synthetic_video_sized(
                                            preview_cfg.dst_w,
                                            preview_cfg.dst_h,
                                            preview_cfg.fps,
                                        ),
                                    },
                                    None => spawn_synthetic_video_sized(
                                        preview_cfg.dst_w,
                                        preview_cfg.dst_h,
                                        preview_cfg.fps,
                                    ),
                                };
                                let mut rx_open = true;
                                let mut accept_fut =
                                    Box::pin(listener.accept_with_tier(selected_tier));
                                let res = loop {
                                    tokio::select! {
                                        res = &mut accept_fut => break res,
                                        maybe_frame = rx.recv(), if rx_open => {
                                            match maybe_frame {
                                                Some(mut frame) => {
                                                    while let Ok(newer) = rx.try_recv() {
                                                        frame = newer;
                                                    }
                                                    if video_enabled_bg.load(Ordering::Relaxed) {
                                                        *shared_bg.latest_local_frame.lock().unwrap() = Some(frame);
                                                        ctx_bg.request_repaint();
                                                    }
                                                }
                                                None => {
                                                    rx_open = false;
                                                }
                                            }
                                        }
                                        _ = tokio::time::sleep(Duration::from_millis(100)) => {
                                            if cancel_bg.load(Ordering::Relaxed) {
                                                break Err("Cancelled".into());
                                            }
                                        }
                                    }
                                };
                                preview_video_rx = Some(rx);
                                res
                            }
                            Err(e) => Err(e),
                        },
                        CallMode::Join => {
                            let mut conn_fut =
                                Box::pin(PeerConnection::connect_with_tier(addr, selected_tier));
                            loop {
                                tokio::select! {
                                    res = &mut conn_fut => break res,
                                    _ = tokio::time::sleep(Duration::from_millis(100)) => {
                                        if cancel_bg.load(Ordering::Relaxed) {
                                            break Err("Cancelled".into());
                                        }
                                    }
                                }
                            }
                        }
                    };

                    let peer = match peer_result {
                        Ok(p) => p,
                        Err(e) => {
                            drop(preview_video_rx);
                            if let Some(h) = preview_cap_handle {
                                let _ = h.join();
                            }
                            if !cancel_bg.load(Ordering::Relaxed) {
                                *shared_bg.error.lock().unwrap() = Some(format!("{e}"));
                            }
                            shared_bg.finished.store(true, Ordering::Relaxed);
                            ctx_bg.request_repaint();
                            return;
                        }
                    };

                    let negotiated_tier = peer.negotiated_tier();
                    let negotiated_profile = negotiated_tier.profile();
                    if negotiated_tier != selected_tier {
                        // Drop preview stream and join its thread so V4L2 device is released
                        // before `run_video_call` reopens it at the negotiated resolution.
                        drop(preview_video_rx.take());
                        if let Some(h) = preview_cap_handle.take() {
                            let _ = h.join();
                        }
                    }

                    *shared_bg.negotiated_tier.lock().unwrap() = Some(negotiated_tier);
                    if let Ok(mut s) = shared_bg.live_stats.lock() {
                        s.negotiated_tier = negotiated_tier;
                        s.requested_tier = selected_tier;
                        s.wire_budget_bps = negotiated_profile.wire_budget_bps;
                    }
                    connected_bg.store(true, Ordering::Relaxed);
                    *shared_bg.status.lock().unwrap() =
                        format!("Connected to {}", peer.remote_addr());
                    ctx_bg.request_repaint();

                    let (frame_tx, mut frame_rx) = mpsc::channel::<Yuv420Frame>(4);
                    let displayed_frames = Arc::new(AtomicUsize::new(0));
                    let displayed_task = Arc::clone(&displayed_frames);
                    let shared_frames = Arc::clone(&shared_bg);
                    let ctx_frames = ctx_bg.clone();
                    tokio::spawn(async move {
                        while let Some(frame) = frame_rx.recv().await {
                            *shared_frames.latest_frame.lock().unwrap() = Some(frame);
                            displayed_task.fetch_add(1, Ordering::Relaxed);
                            ctx_frames.request_repaint();
                        }
                    });

                    let shared_chat = Arc::clone(&shared_bg);
                    let ctx_chat = ctx_bg.clone();
                    tokio::spawn(async move {
                        while let Some(ev) = chat_event_rx.recv().await {
                            shared_chat.chat_events.lock().unwrap().push_back(ev);
                            ctx_chat.request_repaint();
                        }
                    });

                    let ui_handle = VideoWindowHandle {
                        frame_tx,
                        closed: Arc::clone(&cancel_bg),
                        displayed_frames,
                    };

                    let opts = CallOptions {
                        camera_path,
                        video_rx: preview_video_rx,
                        mic_source,
                        synthetic_audio,
                        fps,
                        requested_tier: selected_tier,
                        duration: None,
                        cancel: Arc::clone(&cancel_bg),
                        audio_muted: Arc::clone(&audio_muted_bg),
                        video_enabled: Arc::clone(&video_enabled_bg),
                        live_stats: Some(Arc::clone(&shared_bg.live_stats)),
                        local_preview: Some(Arc::clone(&shared_bg.latest_local_frame)),
                        chat: Some(ChatChannels {
                            outbound_rx: chat_outbound_rx,
                            event_tx: chat_event_tx,
                        }),
                    };

                    if let Err(e) = run_video_call(peer, opts, ui_handle).await
                        && !cancel_bg.load(Ordering::Relaxed)
                    {
                        *shared_bg.error.lock().unwrap() = Some(format!("{e}"));
                    }

                    shared_bg.finished.store(true, Ordering::Relaxed);
                    ctx_bg.request_repaint();
                });
            })
            .expect("failed to spawn call thread");

        self.last_message = None;
        self.chat_messages.clear();
        self.chat_unread = 0;
        self.chat_draft.clear();
        self.next_chat_id = 1;
        self.screen = Screen::InCall(ActiveCall {
            mode,
            addr_label: addr_str,
            cancel,
            audio_muted,
            video_enabled,
            chat_tx,
            shared,
            connected,
            remote_size: (selected_profile.video_width, selected_profile.video_height),
            texture: None,
            rgba_buf: vec![0u8; selected_profile.video_width * selected_profile.video_height * 4],
            upscaled_rgba_buf: Vec::new(),
            local_texture: None,
            local_rgba_buf: vec![
                0u8;
                selected_profile.video_width * selected_profile.video_height * 4
            ],
        });
    }

    fn show_lobby(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("lobby_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(4.0);
                    ui.label("Pure-Rust AV2 + Opus video calls — tuned for V.90 dialup, scalable to 50 Mbps");
                    ui.add_space(12.0);
                });

                let combo_w = (ui.available_width() - 140.0).clamp(160.0, 340.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::Grid::new("lobby_grid")
                        .num_columns(2)
                        .spacing([16.0, 10.0])
                        .show(ui, |ui| {
                            ui.label("Mode:");
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .selectable_label(self.mode == CallMode::Join, "Join (Connect)")
                                    .clicked()
                                {
                                    self.mode = CallMode::Join;
                                    if !self.ip_touched {
                                        self.ip = "127.0.0.1".into();
                                    }
                                }
                                if ui
                                    .selectable_label(self.mode == CallMode::Host, "Host (Listen)")
                                    .clicked()
                                {
                                    self.mode = CallMode::Host;
                                    if !self.ip_touched {
                                        self.ip = "0.0.0.0".into();
                                    }
                                }
                            });
                            ui.end_row();

                            ui.label(if self.mode == CallMode::Host {
                                "Bind IP:"
                            } else {
                                "Peer IP:"
                            });
                            if ui
                                .add(
                                    egui::TextEdit::singleline(&mut self.ip)
                                        .desired_width(combo_w.min(220.0)),
                                )
                                .changed()
                            {
                                self.ip_touched = true;
                            }
                            ui.end_row();

                            ui.label("Port:");
                            ui.add(egui::TextEdit::singleline(&mut self.port).desired_width(100.0));
                            ui.end_row();

                            ui.label("Camera:");
                            let cam_label = self
                                .cameras
                                .get(self.selected_camera)
                                .map(|c| c.label.as_str())
                                .unwrap_or("None");
                            egui::ComboBox::from_id_salt("camera_select")
                                .width(combo_w)
                                .selected_text(cam_label)
                                .show_ui(ui, |ui| {
                                    for (i, cam) in self.cameras.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut self.selected_camera,
                                            i,
                                            &cam.label,
                                        );
                                    }
                                });
                            ui.end_row();

                            ui.label("Preview:");
                            let selected_cam_path = self
                                .cameras
                                .get(self.selected_camera)
                                .and_then(|c| c.path.clone());
                            self.lobby_preview
                                .show(ui, selected_cam_path.as_deref());
                            ui.end_row();

                            ui.label("Microphone:");
                            let mic_label = self
                                .mics
                                .get(self.selected_mic)
                                .map(|m| m.label.as_str())
                                .unwrap_or("System Default");
                            egui::ComboBox::from_id_salt("mic_select")
                                .width(combo_w)
                                .selected_text(mic_label)
                                .show_ui(ui, |ui| {
                                    for (i, mic) in self.mics.iter().enumerate() {
                                        ui.selectable_value(&mut self.selected_mic, i, &mic.label);
                                    }
                                });
                            ui.end_row();

                            ui.label("Bandwidth Tier:");
                            ui.vertical(|ui| {
                                let prev_tier = self.selected_tier;
                                egui::ComboBox::from_id_salt("tier_select")
                                    .width(combo_w)
                                    .selected_text(self.selected_tier.label())
                                    .show_ui(ui, |ui| {
                                        for tier in BandwidthTier::ALL {
                                            ui.selectable_value(
                                                &mut self.selected_tier,
                                                tier,
                                                format!("{}  —  {}", tier.label(), tier.short_summary()),
                                            );
                                        }
                                    });
                                if self.selected_tier != prev_tier {
                                    self.fps = self.selected_tier.profile().default_fps;
                                }
                                ui.colored_label(
                                    egui::Color32::from_gray(150),
                                    self.selected_tier.short_summary(),
                                );
                            });
                            ui.end_row();

                            ui.label("Target FPS:");
                            let max_fps = self.selected_tier.profile().max_fps;
                            self.fps = self.fps.clamp(1, max_fps);
                            ui.add(egui::Slider::new(&mut self.fps, 1..=max_fps).suffix(" fps"));
                            ui.end_row();
                        });
                });

                ui.add_space(16.0);
                ui.horizontal_wrapped(|ui| {
                    let btn_text = if self.mode == CallMode::Host {
                        "Host Call"
                    } else {
                        "Join Call"
                    };
                    if ui
                        .add_sized([150.0, 36.0], egui::Button::new(btn_text))
                        .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.start_call(&ctx);
                    }
                    if ui
                        .add_sized([140.0, 36.0], egui::Button::new("Refresh Devices"))
                        .clicked()
                    {
                        self.refresh_devices();
                    }
                    self.ip_panel
                        .show_button(ui, "lobby_whats_my_ip", Some([145.0, 36.0]));
                });

                if let Some(msg) = &self.last_message {
                    ui.add_space(12.0);
                    ui.colored_label(egui::Color32::from_rgb(235, 160, 80), msg);
                }

                if !self.chat_messages.is_empty() {
                    ui.add_space(14.0);
                    let mut clear_history = false;
                    let history_max_h = (ui.available_height() - 40.0).clamp(80.0, 160.0);
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.strong("Last Call Chat");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Clear").clicked() {
                                        clear_history = true;
                                    }
                                },
                            );
                        });
                        ui.separator();
                        ui.scope(|ui| {
                            ui.style_mut().spacing.scroll = egui::style::ScrollStyle::solid();
                            egui::ScrollArea::vertical()
                                .id_salt("lobby_chat_history")
                                .max_height(history_max_h)
                                .stick_to_bottom(true)
                                .auto_shrink([false, true])
                                .scroll_bar_visibility(
                                    egui::scroll_area::ScrollBarVisibility::AlwaysVisible,
                                )
                                .show(ui, |ui| {
                                    for entry in &self.chat_messages {
                                        render_chat_entry(ui, entry);
                                    }
                                });
                        });
                    });
                    if clear_history {
                        self.chat_messages.clear();
                        self.chat_unread = 0;
                    }
                }
            });
    }

    fn show_in_call(&mut self, ui: &mut egui::Ui) {
        let mut hang_up = false;
        let mut ended_msg: Option<String> = None;

        if let Screen::InCall(active) = &mut self.screen {
            // Drain incoming chat events and delivery ACKs before rendering.
            {
                let mut events = active.shared.chat_events.lock().unwrap();
                while let Some(ev) = events.pop_front() {
                    match ev {
                        ChatEvent::Incoming { msg_id, text } => {
                            self.chat_messages.push(ChatMessageEntry {
                                id: msg_id,
                                sender: ChatSender::Remote,
                                text,
                                timestamp: format_local_hhmm(),
                                status: ChatDeliveryStatus::Delivered,
                            });
                            if !self.chat_open {
                                self.chat_unread += 1;
                            }
                        }
                        ChatEvent::Delivered(msg_id) => {
                            if let Some(entry) = self
                                .chat_messages
                                .iter_mut()
                                .rev()
                                .find(|e| e.sender == ChatSender::Local && e.id == msg_id)
                            {
                                entry.status = ChatDeliveryStatus::Delivered;
                            }
                        }
                    }
                }
            }

            let status = active.shared.status.lock().unwrap().clone();
            let stats = active.shared.live_stats.lock().unwrap().clone();
            let is_connected = active.connected.load(Ordering::Relaxed);
            let audio_muted = active.audio_muted.load(Ordering::Relaxed);
            let video_enabled = active.video_enabled.load(Ordering::Relaxed);

            if self.chat_open {
                let mut close_chat = false;
                let mut send_now = false;
                let chat_max_w = (ui.available_width() - 280.0).max(190.0);
                egui::Panel::right("in_call_chat_panel")
                    .resizable(true)
                    .default_size(230.0_f32.min(chat_max_w))
                    .min_size(190.0)
                    .max_size(chat_max_w)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.strong("Chat");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if icon_button(
                                        ui,
                                        egui::vec2(24.0, 24.0),
                                        egui::Color32::from_gray(55),
                                        true,
                                        0,
                                        "Close Chat",
                                        paint_close_icon,
                                    )
                                    .clicked()
                                    {
                                        close_chat = true;
                                    }
                                },
                            );
                        });
                        ui.separator();

                        egui::Panel::bottom("in_call_chat_composer")
                            .frame(egui::Frame::NONE)
                            .show_separator_line(false)
                            .show(ui, |ui| {
                                ui.separator();
                                let input_resp = ui.horizontal(|ui| {
                                    let avail = (ui.available_width() - 36.0).max(80.0);
                                    let resp = ui.add_sized(
                                        [avail, 26.0],
                                        egui::TextEdit::singleline(&mut self.chat_draft)
                                            .hint_text("Message..."),
                                    );
                                    if self.chat_draft.len() > MAX_CHAT_TEXT_BYTES {
                                        let clamped = truncate_utf8_bytes(
                                            &self.chat_draft,
                                            MAX_CHAT_TEXT_BYTES,
                                        )
                                        .to_owned();
                                        self.chat_draft = clamped;
                                    }
                                    let can_send =
                                        is_connected && !self.chat_draft.trim().is_empty();
                                    if icon_button(
                                        ui,
                                        egui::vec2(28.0, 26.0),
                                        egui::Color32::from_rgb(10, 132, 255),
                                        can_send,
                                        0,
                                        "Send",
                                        paint_send_icon,
                                    )
                                    .clicked()
                                    {
                                        send_now = true;
                                    }
                                    if can_send
                                        && resp.lost_focus()
                                        && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                    {
                                        send_now = true;
                                        resp.request_focus();
                                    }
                                    resp
                                });
                                if !self.chat_draft.is_empty() {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{}/{MAX_CHAT_TEXT_BYTES} B",
                                            self.chat_draft.len()
                                        ))
                                        .small()
                                        .color(egui::Color32::from_gray(140)),
                                    );
                                }
                                if send_now {
                                    let text = self.chat_draft.trim().to_owned();
                                    if !text.is_empty() {
                                        let msg_id = self.next_chat_id;
                                        self.next_chat_id =
                                            self.next_chat_id.wrapping_add(1).max(1);
                                        self.chat_messages.push(ChatMessageEntry {
                                            id: msg_id,
                                            sender: ChatSender::Local,
                                            text: text.clone(),
                                            timestamp: format_local_hhmm(),
                                            status: ChatDeliveryStatus::Sending,
                                        });
                                        let _ = active.chat_tx.try_send((msg_id, text));
                                        self.chat_draft.clear();
                                        self.chat_scroll_to_bottom = true;
                                        input_resp.inner.request_focus();
                                    }
                                }
                            });

                        let scroll_h = ui.available_height().max(40.0);
                        ui.scope(|ui| {
                            ui.style_mut().spacing.scroll = egui::style::ScrollStyle::solid();
                            egui::ScrollArea::vertical()
                                .id_salt("in_call_chat_scroll")
                                .max_height(scroll_h)
                                .stick_to_bottom(true)
                                .auto_shrink([false, false])
                                .scroll_bar_visibility(
                                    egui::scroll_area::ScrollBarVisibility::AlwaysVisible,
                                )
                                .show(ui, |ui| {
                                    if self.chat_messages.is_empty() {
                                        ui.colored_label(
                                            egui::Color32::from_gray(140),
                                            "No messages yet.",
                                        );
                                    } else {
                                        for entry in &self.chat_messages {
                                            render_chat_entry(ui, entry);
                                        }
                                        if self.chat_scroll_to_bottom {
                                            ui.scroll_to_cursor(Some(egui::Align::BOTTOM));
                                            self.chat_scroll_to_bottom = false;
                                        }
                                    }
                                });
                        });
                    });
                if close_chat {
                    self.chat_open = false;
                }
            }

            ui.horizontal_wrapped(|ui| {
                let mode_tag = if active.mode == CallMode::Host {
                    "HOST"
                } else {
                    "JOIN"
                };
                ui.strong(format!("[{mode_tag}] {}", active.addr_label));
                ui.separator();
                let negotiated = *active.shared.negotiated_tier.lock().unwrap();
                match negotiated {
                    Some(neg) => {
                        ui.label(format!("Tier: {}", neg.label()));
                        if neg < active.shared.requested_tier {
                            ui.colored_label(
                                egui::Color32::from_rgb(235, 160, 80),
                                "(capped by peer)",
                            );
                        }
                    }
                    None => {
                        ui.label(format!("Tier: {}", active.shared.requested_tier.label()));
                    }
                }
                ui.separator();
                ui.label(&status);
                if active.mode == CallMode::Host && !is_connected {
                    ui.separator();
                    self.ip_panel.show_button(ui, "incall_whats_my_ip", None);
                }
            });
            ui.separator();

            // Upload latest decoded remote frame into the persistent egui texture.
            if let Some(frame) = active.shared.latest_frame.lock().unwrap().take() {
                active.remote_size = (frame.width, frame.height);
                let rgba_len = frame.width * frame.height * 4;
                if active.rgba_buf.len() != rgba_len {
                    active.rgba_buf.resize(rgba_len, 255);
                }
                yuv420_to_rgba(&frame, &mut active.rgba_buf);
                let img = if frame.width <= DEFAULT_WIDTH {
                    let up_w = frame.width * REMOTE_UPSCALE;
                    let up_h = frame.height * REMOTE_UPSCALE;
                    if active.upscaled_rgba_buf.len() != up_w * up_h * 4 {
                        active.upscaled_rgba_buf.resize(up_w * up_h * 4, 255);
                    }
                    upscale_rgba_bicubic(
                        &active.rgba_buf,
                        frame.width,
                        frame.height,
                        &mut active.upscaled_rgba_buf,
                        up_w,
                        up_h,
                    );
                    egui::ColorImage::from_rgba_unmultiplied(
                        [up_w, up_h],
                        &active.upscaled_rgba_buf,
                    )
                } else {
                    egui::ColorImage::from_rgba_unmultiplied(
                        [frame.width, frame.height],
                        &active.rgba_buf,
                    )
                };
                if let Some(tex) = &mut active.texture {
                    tex.set(img, egui::TextureOptions::LINEAR);
                } else {
                    active.texture = Some(ui.ctx().load_texture(
                        "remote_video",
                        img,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }

            // Upload latest local webcam frame into the PiP self-view texture (downscaled for speed).
            if video_enabled {
                if let Some(frame) = active.shared.latest_local_frame.lock().unwrap().take() {
                    let (pip_w, pip_h) =
                        yuv420_to_rgba_downscaled(&frame, 320, &mut active.local_rgba_buf);
                    let img = egui::ColorImage::from_rgba_unmultiplied(
                        [pip_w, pip_h],
                        &active.local_rgba_buf,
                    );
                    if let Some(tex) = &mut active.local_texture {
                        tex.set(img, egui::TextureOptions::LINEAR);
                    } else {
                        active.local_texture = Some(ui.ctx().load_texture(
                            "local_video",
                            img,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                }
            } else {
                let _ = active.shared.latest_local_frame.lock().unwrap().take();
                active.local_texture = None;
            }

            // Reserve bottom controls & telemetry first so the video always fits cleanly above them.
            egui::Panel::bottom("in_call_controls")
                .frame(egui::Frame::NONE)
                .show_separator_line(false)
                .show(ui, |ui| {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        let mic_fill = if audio_muted {
                            egui::Color32::from_rgb(185, 110, 35)
                        } else {
                            egui::Color32::from_gray(58)
                        };
                        let mic_tip = if audio_muted { "Unmute Mic" } else { "Mute Mic" };
                        if icon_button(
                            ui,
                            egui::vec2(44.0, 34.0),
                            mic_fill,
                            true,
                            0,
                            mic_tip,
                            |p, c, col| paint_mic_icon(p, c, col, audio_muted),
                        )
                        .clicked()
                        {
                            active.audio_muted.store(!audio_muted, Ordering::Relaxed);
                        }

                        let cam_fill = if !video_enabled {
                            egui::Color32::from_rgb(185, 110, 35)
                        } else {
                            egui::Color32::from_gray(58)
                        };
                        let cam_tip = if video_enabled {
                            "Camera Off"
                        } else {
                            "Camera On"
                        };
                        if icon_button(
                            ui,
                            egui::vec2(44.0, 34.0),
                            cam_fill,
                            true,
                            0,
                            cam_tip,
                            |p, c, col| paint_camera_icon(p, c, col, !video_enabled),
                        )
                        .clicked()
                        {
                            let next = !video_enabled;
                            active.video_enabled.store(next, Ordering::Relaxed);
                            if !next {
                                active.local_texture = None;
                                *active.shared.latest_local_frame.lock().unwrap() = None;
                            }
                        }

                        let chat_fill = if self.chat_open {
                            egui::Color32::from_rgb(55, 95, 145)
                        } else {
                            egui::Color32::from_gray(58)
                        };
                        let chat_badge = if !self.chat_open { self.chat_unread } else { 0 };
                        let chat_tip = if self.chat_open {
                            "Close Chat"
                        } else {
                            "Open Chat"
                        };
                        if icon_button(
                            ui,
                            egui::vec2(44.0, 34.0),
                            chat_fill,
                            true,
                            chat_badge,
                            chat_tip,
                            paint_chat_icon,
                        )
                        .clicked()
                        {
                            self.chat_open = !self.chat_open;
                            if self.chat_open {
                                self.chat_unread = 0;
                                self.chat_scroll_to_bottom = true;
                            }
                        }

                        let leave_tip = if is_connected { "Hang Up" } else { "Cancel" };
                        if icon_button(
                            ui,
                            egui::vec2(48.0, 34.0),
                            egui::Color32::from_rgb(195, 48, 48),
                            true,
                            0,
                            leave_tip,
                            paint_hangup_icon,
                        )
                        .clicked()
                        {
                            active.cancel.store(true, Ordering::Relaxed);
                            hang_up = true;
                        }
                    });
                    ui.add_space(4.0);
                    let budget_bps = if stats.wire_budget_bps > 0 {
                        stats.wire_budget_bps
                    } else {
                        active.shared.requested_tier.profile().wire_budget_bps
                    };
                    ui.add(
                        egui::Label::new(format!(
                            "Wire: {} / {}  |  Audio: {}/{}  |  Video: {} tx {} (I:{} P:{})",
                            format_bps(stats.wire_kbps * 1_000.0),
                            format_bps(budget_bps as f64),
                            stats.audio_tx,
                            stats.audio_rx,
                            format_bps(stats.video_target_kbps * 1_000.0),
                            stats.video_tx,
                            stats.video_rx_i,
                            stats.video_rx_p,
                        ))
                        .wrap(),
                    );
                });

            let avail_h = ui.available_height().max(40.0);
            let avail_w = ui.available_width().max(40.0);
            if active.texture.is_none()
                && let Some(neg) = *active.shared.negotiated_tier.lock().unwrap()
            {
                let p = neg.profile();
                active.remote_size = (p.video_width, p.video_height);
            }
            let (rw, rh) = active.remote_size;
            let rw_f = rw.max(1) as f32;
            let rh_f = rh.max(1) as f32;
            let scale = (avail_w / rw_f).min(avail_h / rh_f).clamp(0.1, 4.0);
            let disp_size = egui::vec2(rw_f * scale, rh_f * scale);

            let video_rect = ui
                .vertical_centered(|ui| {
                    if is_connected && stats.remote_camera_off {
                        let (rect, _) = ui.allocate_exact_size(disp_size, egui::Sense::hover());
                        ui.painter().rect_filled(rect, 6.0, egui::Color32::from_gray(28));
                        let radius = (rect.height() * 0.14).clamp(16.0, 24.0);
                        let icon_center = rect.center() + egui::vec2(0.0, -(radius * 0.55));
                        ui.painter().circle_filled(
                            icon_center,
                            radius,
                            egui::Color32::from_gray(48),
                        );
                        paint_camera_icon(
                            ui.painter(),
                            icon_center,
                            egui::Color32::from_rgb(235, 130, 55),
                            true,
                        );
                        ui.painter().text(
                            rect.center() + egui::vec2(0.0, radius + 4.0),
                            egui::Align2::CENTER_CENTER,
                            "Peer's camera is off",
                            egui::FontId::proportional((rect.height() * 0.08).clamp(11.0, 15.0)),
                            egui::Color32::from_gray(200),
                        );
                        rect
                    } else if let Some(tex) = &active.texture {
                        ui.image((tex.id(), disp_size)).rect
                    } else {
                        let (rect, _) = ui.allocate_exact_size(disp_size, egui::Sense::hover());
                        ui.painter().rect_filled(rect, 6.0, egui::Color32::from_gray(28));
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            if is_connected {
                                "Waiting for remote video..."
                            } else {
                                &status
                            },
                            egui::FontId::proportional((rect.height() * 0.08).clamp(12.0, 16.0)),
                            egui::Color32::from_gray(190),
                        );
                        rect
                    }
                })
                .inner;

            // Top-left indicator when the remote peer has muted their microphone.
            if is_connected && stats.remote_audio_muted {
                let painter = ui.painter();
                let font = egui::FontId::proportional(12.5);
                let label = "Peer muted";
                let text_col = egui::Color32::from_rgb(245, 245, 247);
                let galley = painter.layout_no_wrap(label.into(), font, text_col);
                let pill_w = (28.0 + galley.size().x + 12.0).min((video_rect.width() - 16.0).max(28.0));
                let pill_h = 26.0;
                let pill_rect = egui::Rect::from_min_size(
                    video_rect.min + egui::vec2(8.0, 8.0),
                    egui::vec2(pill_w, pill_h),
                );
                painter.rect_filled(
                    pill_rect,
                    egui::CornerRadius::same(13),
                    egui::Color32::from_rgba_unmultiplied(20, 20, 24, 215),
                );
                paint_mic_icon(
                    painter,
                    egui::pos2(pill_rect.min.x + 14.0, pill_rect.center().y),
                    egui::Color32::from_rgb(235, 130, 55),
                    true,
                );
                if pill_w > 48.0 {
                    painter.galley(
                        egui::pos2(
                            pill_rect.min.x + 28.0,
                            pill_rect.center().y - galley.size().y * 0.5,
                        ),
                        galley,
                        text_col,
                    );
                }
            }

            // Picture-in-Picture local self-view in the bottom-right corner.
            if let Some(local_tex) = &active.local_texture {
                let max_pip = disp_size * 0.25;
                let tex_sz = local_tex.resolution_vec2();
                let s = (max_pip.x / tex_sz.x.max(1.0)).min(max_pip.y / tex_sz.y.max(1.0));
                let pip_size = tex_sz * s;
                let inset = 10.0;
                let pip_min = egui::pos2(
                    video_rect.max.x - pip_size.x - inset,
                    video_rect.max.y - pip_size.y - inset,
                );
                let pip_rect = egui::Rect::from_min_size(pip_min, pip_size);
                let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                ui.painter().rect_filled(
                    pip_rect.expand(1.5),
                    3.0,
                    egui::Color32::from_rgba_unmultiplied(0, 0, 0, 180),
                );
                ui.painter()
                    .image(local_tex.id(), pip_rect, uv, egui::Color32::WHITE);
                ui.painter().rect_stroke(
                    pip_rect,
                    2.0,
                    egui::Stroke::new(1.5, egui::Color32::from_gray(220)),
                    egui::StrokeKind::Outside,
                );
            }

            if active.shared.finished.load(Ordering::Relaxed) {
                ended_msg = active
                    .shared
                    .error
                    .lock()
                    .unwrap()
                    .take()
                    .or_else(|| Some("Call ended.".into()));
            }

            // Refresh telemetry even when no video frames arrive.
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }

        if hang_up || ended_msg.is_some() {
            self.last_message = ended_msg.or_else(|| Some("Left call.".into()));
            self.screen = Screen::Lobby;
        }
    }
}

fn icon_button(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    base_fill: egui::Color32,
    enabled: bool,
    badge: usize,
    tooltip: &str,
    paint_icon: impl FnOnce(&egui::Painter, egui::Pos2, egui::Color32),
) -> egui::Response {
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(size, sense);
    let fill = if !enabled {
        base_fill.gamma_multiply(0.45)
    } else if response.is_pointer_button_down_on() {
        lighten_color(base_fill, -18)
    } else if response.hovered() {
        lighten_color(base_fill, 20)
    } else {
        base_fill
    };
    let icon_color = if enabled {
        egui::Color32::WHITE
    } else {
        egui::Color32::from_gray(165)
    };
    let radius = (size.y * 0.32).min(12.0) as u8;
    let painter = ui.painter();
    painter.rect_filled(rect, egui::CornerRadius::same(radius), fill);
    paint_icon(painter, rect.center(), icon_color);

    if badge > 0 {
        let label = if badge > 99 {
            "99+".into()
        } else {
            badge.to_string()
        };
        let font = egui::FontId::proportional(10.0);
        let galley = painter.layout_no_wrap(label, font, egui::Color32::WHITE);
        let bw = (galley.size().x + 8.0).max(16.0);
        let bh = 16.0;
        let badge_rect = egui::Rect::from_center_size(
            egui::pos2(rect.max.x - 4.0, rect.min.y + 4.0),
            egui::vec2(bw, bh),
        );
        painter.rect_filled(
            badge_rect,
            egui::CornerRadius::same(8),
            egui::Color32::from_rgb(220, 50, 50),
        );
        painter.galley(
            badge_rect.center() - galley.size() * 0.5,
            galley,
            egui::Color32::WHITE,
        );
    }

    if enabled {
        response.on_hover_text(tooltip)
    } else {
        response
    }
}

fn lighten_color(c: egui::Color32, delta: i16) -> egui::Color32 {
    let shift = |v: u8| (v as i16 + delta).clamp(0, 255) as u8;
    egui::Color32::from_rgb(shift(c.r()), shift(c.g()), shift(c.b()))
}

fn paint_mic_icon(painter: &egui::Painter, c: egui::Pos2, color: egui::Color32, muted: bool) {
    let stroke = egui::Stroke::new(1.8, color);
    // Capsule
    let cap = egui::Rect::from_center_size(c + egui::vec2(0.0, -2.5), egui::vec2(6.0, 9.5));
    painter.rect_filled(cap, egui::CornerRadius::same(3), color);
    // U-shaped cradle arc
    let arc_pts: Vec<egui::Pos2> = (0..=12)
        .map(|i| {
            let t = i as f32 / 12.0;
            let ang = std::f32::consts::PI * t;
            egui::pos2(c.x + ang.cos() * 5.8, c.y - 1.5 + ang.sin() * 5.6)
        })
        .collect();
    painter.add(egui::Shape::line(arc_pts, stroke));
    // Stand stem & base
    painter.line_segment([c + egui::vec2(0.0, 4.1), c + egui::vec2(0.0, 7.6)], stroke);
    painter.line_segment([c + egui::vec2(-3.8, 7.6), c + egui::vec2(3.8, 7.6)], stroke);
    if muted {
        painter.line_segment(
            [c + egui::vec2(-7.5, 6.5), c + egui::vec2(7.5, -7.5)],
            egui::Stroke::new(2.1, color),
        );
    }
}

fn paint_camera_icon(painter: &egui::Painter, c: egui::Pos2, color: egui::Color32, off: bool) {
    let body = egui::Rect::from_center_size(c + egui::vec2(-2.0, 0.0), egui::vec2(12.0, 9.0));
    painter.rect_filled(body, egui::CornerRadius::same(2), color);
    let lens = vec![
        c + egui::vec2(4.2, -1.6),
        c + egui::vec2(8.2, -4.0),
        c + egui::vec2(8.2, 4.0),
        c + egui::vec2(4.2, 1.6),
    ];
    painter.add(egui::Shape::convex_polygon(lens, color, egui::Stroke::NONE));
    if off {
        painter.line_segment(
            [c + egui::vec2(-8.0, 6.5), c + egui::vec2(8.5, -7.0)],
            egui::Stroke::new(2.1, color),
        );
    }
}

fn paint_chat_icon(painter: &egui::Painter, c: egui::Pos2, color: egui::Color32) {
    let bubble = egui::Rect::from_center_size(c + egui::vec2(0.0, -1.0), egui::vec2(15.0, 11.0));
    painter.rect_filled(bubble, egui::CornerRadius::same(3), color);
    let tail = vec![
        c + egui::vec2(-4.5, 4.2),
        c + egui::vec2(-5.5, 7.6),
        c + egui::vec2(-1.2, 4.2),
    ];
    painter.add(egui::Shape::convex_polygon(tail, color, egui::Stroke::NONE));
    let line_col = egui::Color32::from_rgba_unmultiplied(0, 0, 0, 120);
    let s = egui::Stroke::new(1.4, line_col);
    painter.line_segment([c + egui::vec2(-4.5, -2.5), c + egui::vec2(4.5, -2.5)], s);
    painter.line_segment([c + egui::vec2(-4.5, 0.5), c + egui::vec2(2.0, 0.5)], s);
}

fn paint_hangup_icon(painter: &egui::Painter, c: egui::Pos2, color: egui::Color32) {
    let arc_pts: Vec<egui::Pos2> = (0..=14)
        .map(|i| {
            let t = i as f32 / 14.0;
            let x = -8.5 + 17.0 * t;
            let arch = -4.5 * (1.0 - (2.0 * t - 1.0).powi(2));
            egui::pos2(c.x + x, c.y + 1.5 + arch)
        })
        .collect();
    painter.add(egui::Shape::line(arc_pts, egui::Stroke::new(3.6, color)));
    let left_cap = egui::Rect::from_center_size(c + egui::vec2(-8.2, 3.0), egui::vec2(5.2, 4.0));
    let right_cap = egui::Rect::from_center_size(c + egui::vec2(8.2, 3.0), egui::vec2(5.2, 4.0));
    painter.rect_filled(left_cap, egui::CornerRadius::same(1), color);
    painter.rect_filled(right_cap, egui::CornerRadius::same(1), color);
}

fn paint_send_icon(painter: &egui::Painter, c: egui::Pos2, color: egui::Color32) {
    let pts = vec![
        c + egui::vec2(-6.0, -5.5),
        c + egui::vec2(7.0, 0.0),
        c + egui::vec2(-6.0, 5.5),
        c + egui::vec2(-3.2, 0.0),
    ];
    painter.add(egui::Shape::convex_polygon(pts, color, egui::Stroke::NONE));
}

fn paint_close_icon(painter: &egui::Painter, c: egui::Pos2, color: egui::Color32) {
    let s = egui::Stroke::new(1.8, color);
    let r = 4.5;
    painter.line_segment([c + egui::vec2(-r, -r), c + egui::vec2(r, r)], s);
    painter.line_segment([c + egui::vec2(-r, r), c + egui::vec2(r, -r)], s);
}

fn render_chat_entry(ui: &mut egui::Ui, entry: &ChatMessageEntry) {
    let is_local = entry.sender == ChatSender::Local;
    let (fill, text_color, corner_radius) = if is_local {
        (
            egui::Color32::from_rgb(10, 132, 255),
            egui::Color32::WHITE,
            egui::CornerRadius {
                nw: 14,
                ne: 14,
                sw: 14,
                se: 4,
            },
        )
    } else {
        (
            egui::Color32::from_rgb(58, 58, 62),
            egui::Color32::from_rgb(242, 242, 247),
            egui::CornerRadius {
                nw: 14,
                ne: 14,
                sw: 4,
                se: 14,
            },
        )
    };

    let pad_x = 10.0;
    let pad_y = 7.0;
    let avail_w = ui.available_width().max(120.0);
    let max_bubble_w = (avail_w * 0.78).max(80.0);
    let max_text_w = (max_bubble_w - pad_x * 2.0).max(40.0);

    let font_id = egui::TextStyle::Body.resolve(ui.style());
    let galley = ui
        .painter()
        .layout(entry.text.clone(), font_id, text_color, max_text_w);
    let bubble_w = (galley.size().x + pad_x * 2.0).min(max_bubble_w);
    let bubble_h = galley.size().y + pad_y * 2.0;

    let (row_rect, _) = ui.allocate_exact_size(egui::vec2(avail_w, bubble_h), egui::Sense::hover());
    let bubble_x = if is_local {
        row_rect.max.x - bubble_w
    } else {
        row_rect.min.x
    };
    let bubble_rect = egui::Rect::from_min_size(
        egui::pos2(bubble_x, row_rect.min.y),
        egui::vec2(bubble_w, bubble_h),
    );

    let painter = ui.painter();
    painter.rect_filled(bubble_rect, corner_radius, fill);
    painter.galley(
        egui::pos2(bubble_rect.min.x + pad_x, bubble_rect.min.y + pad_y),
        galley,
        text_color,
    );

    let meta_color = egui::Color32::from_gray(145);
    if is_local {
        ui.allocate_ui_with_layout(
            egui::vec2(avail_w, 0.0),
            egui::Layout::right_to_left(egui::Align::TOP),
            |ui| {
                let (status_text, status_color) = match entry.status {
                    ChatDeliveryStatus::Sending => ("Sending...", meta_color),
                    ChatDeliveryStatus::Delivered => ("✓", egui::Color32::from_rgb(130, 210, 140)),
                };
                ui.label(egui::RichText::new(status_text).small().color(status_color));
                ui.label(
                    egui::RichText::new(format!("{} ·", entry.timestamp))
                        .small()
                        .color(meta_color),
                );
            },
        );
    } else {
        ui.label(egui::RichText::new(&entry.timestamp).small().color(meta_color));
    }
    ui.add_space(6.0);
}

impl eframe::App for DialupApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let theme = ui.ctx().theme();
        if self.last_window_theme != Some(theme) {
            self.last_window_theme = Some(theme);
            let sys_theme = match theme {
                egui::Theme::Dark => egui::SystemTheme::Dark,
                egui::Theme::Light => egui::SystemTheme::Light,
            };
            ui.ctx()
                .send_viewport_cmd(egui::ViewportCommand::SetTheme(sys_theme));
            ui.ctx().request_repaint();
        }
        egui::CentralPanel::default().show(ui, |ui| match self.screen {
            Screen::Lobby => self.show_lobby(ui),
            Screen::InCall(_) => self.show_in_call(ui),
        });
    }
}

pub fn run_gui() -> Result<(), Box<dyn std::error::Error>> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("dialupcomm")
            .with_inner_size([680.0, 560.0])
            .with_min_inner_size([540.0, 440.0]),
        ..Default::default()
    };
    eframe::run_native(
        "dialupcomm",
        options,
        Box::new(|_cc| Ok(Box::new(DialupApp::new()))),
    )
    .map_err(|e| e.to_string().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_stun_response(tx_id: &[u8; 12], attr_type: u16, addr_bytes: &[u8]) -> Vec<u8> {
        let mut msg = vec![0u8; 20 + 4 + addr_bytes.len()];
        msg[0..2].copy_from_slice(&STUN_BINDING_RESPONSE.to_be_bytes());
        msg[2..4].copy_from_slice(&((4 + addr_bytes.len()) as u16).to_be_bytes());
        msg[4..8].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        msg[8..20].copy_from_slice(tx_id);
        msg[20..22].copy_from_slice(&attr_type.to_be_bytes());
        msg[22..24].copy_from_slice(&(addr_bytes.len() as u16).to_be_bytes());
        msg[24..].copy_from_slice(addr_bytes);
        msg
    }

    #[test]
    fn parse_stun_xor_mapped_ipv4_and_ipv6() {
        let tx_id = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let cookie = STUN_MAGIC_COOKIE.to_be_bytes();

        // IPv4: 203.0.113.42
        let ip4 = [203u8, 0, 113, 42];
        let mut attr4 = vec![0u8, 0x01, 0x12, 0x34, 0, 0, 0, 0];
        for i in 0..4 {
            attr4[4 + i] = ip4[i] ^ cookie[i];
        }
        let resp4 = build_stun_response(&tx_id, STUN_ATTR_XOR_MAPPED_ADDRESS, &attr4);
        assert_eq!(
            parse_stun_binding_response(&resp4, &tx_id),
            Some(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 42)))
        );

        // IPv6: 2001:db8::1
        let ip6 = Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1);
        let mut attr6 = vec![0u8; 20];
        attr6[1] = 0x02;
        let raw = ip6.octets();
        for i in 0..4 {
            attr6[4 + i] = raw[i] ^ cookie[i];
        }
        for i in 0..12 {
            attr6[8 + i] = raw[4 + i] ^ tx_id[i];
        }
        let resp6 = build_stun_response(&tx_id, STUN_ATTR_XOR_MAPPED_ADDRESS, &attr6);
        assert_eq!(
            parse_stun_binding_response(&resp6, &tx_id),
            Some(IpAddr::V6(ip6))
        );

        // Mismatched tx_id and truncated buffer rejected
        let bad_tx = [0u8; 12];
        assert_eq!(parse_stun_binding_response(&resp4, &bad_tx), None);
        assert_eq!(parse_stun_binding_response(&resp4[..10], &tx_id), None);
    }

    #[test]
    fn parse_stun_mapped_address_fallback() {
        let tx_id = [9u8; 12];
        let attr4 = [0u8, 0x01, 0x00, 0x50, 198, 51, 100, 7];
        let resp = build_stun_response(&tx_id, STUN_ATTR_MAPPED_ADDRESS, &attr4);
        assert_eq!(
            parse_stun_binding_response(&resp, &tx_id),
            Some(IpAddr::V4(Ipv4Addr::new(198, 51, 100, 7)))
        );
    }

    #[test]
    fn parse_http_ip_responses() {
        let ok4 = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n203.0.113.5\n";
        assert_eq!(
            parse_http_ip_response(ok4),
            Some(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 5)))
        );
        let ok6 = "HTTP/1.1 200 OK\r\n\r\n2001:db8::42";
        assert_eq!(
            parse_http_ip_response(ok6),
            Some(IpAddr::V6(Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 0x42)))
        );
        let not_ok = "HTTP/1.1 503 Service Unavailable\r\n\r\n203.0.113.5";
        assert_eq!(parse_http_ip_response(not_ok), None);
        let html = "HTTP/1.1 200 OK\r\n\r\n<html>error</html>";
        assert_eq!(parse_http_ip_response(html), None);
    }

    #[test]
    fn parse_and_categorize_interface_ips() {
        let sample = "\
1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever
1: lo    inet6 ::1/128 scope host noprefixroute \\       valid_lft forever preferred_lft forever
2: enp0s13f0u1u2    inet 192.168.1.115/24 brd 192.168.1.255 scope global dynamic enp0s13f0u1u2
2: enp0s13f0u1u2    inet6 fd8f:c557:d12d::64c/128 scope global dynamic
2: enp0s13f0u1u2    inet6 fe80::a9b0:5e5c:2328:9964/64 scope link
3: wg0    inet 10.66.66.2/32 scope global wg0
4: tailscale0    inet 100.64.0.5/32 scope global tailscale0
11: wireguard-home    inet 10.8.0.2/24 scope global wireguard-home
12: office-vpn    inet 172.20.0.2/24 scope global office-vpn
5: docker0    inet 172.17.0.1/16 scope global docker0
6: virbr0    inet 192.168.122.1/24 scope global virbr0
7: eth1@if12    inet 10.0.0.5/24 scope global eth1
8: eth2    inet 203.0.113.9/24 scope global eth2
9: eth3    inet 1.2.3.4/24 scope global eth3
10: eth3    inet6 2606:4700:4700::1111/64 scope global
";
        let parsed = parse_ip_addr_show(sample);
        let cat = categorize_interface_ips(parsed);

        assert_eq!(
            cat.public,
            vec![
                InterfaceIp {
                    iface: "eth3".into(),
                    ip: "1.2.3.4".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "eth3".into(),
                    ip: "2606:4700:4700::1111".parse().unwrap(),
                },
            ]
        );
        assert_eq!(
            cat.local,
            vec![
                InterfaceIp {
                    iface: "enp0s13f0u1u2".into(),
                    ip: "192.168.1.115".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "eth1".into(),
                    ip: "10.0.0.5".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "enp0s13f0u1u2".into(),
                    ip: "fd8f:c557:d12d::64c".parse().unwrap(),
                },
            ]
        );
        assert_eq!(
            cat.vpn,
            vec![
                InterfaceIp {
                    iface: "office-vpn".into(),
                    ip: "172.20.0.2".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "tailscale0".into(),
                    ip: "100.64.0.5".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "wg0".into(),
                    ip: "10.66.66.2".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "wireguard-home".into(),
                    ip: "10.8.0.2".parse().unwrap(),
                },
            ]
        );
        assert_eq!(
            cat.other,
            vec![
                InterfaceIp {
                    iface: "docker0".into(),
                    ip: "172.17.0.1".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "eth2".into(),
                    ip: "203.0.113.9".parse().unwrap(),
                },
                InterfaceIp {
                    iface: "virbr0".into(),
                    ip: "192.168.122.1".parse().unwrap(),
                },
            ]
        );
    }
}
