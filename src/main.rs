mod audio;
mod chat;
mod gui;
mod pacer;
mod protocol;
mod testclip;
mod tier;
mod transport;
mod ui;
mod video;

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};

use audio::{
    AudioDecoder, AudioEncoder, EchoCanceller, FRAME_SAMPLES, JitterBuffer, MAX_PACKET_BYTES,
    SAMPLE_RATE, TARGET_OPUS_BITRATE, spawn_pulse_audio, spawn_pulse_audio_with_config,
    spawn_synthetic_audio, spawn_synthetic_audio_with_config,
};
use pacer::{VideoBitrateController, WirePacer};
use protocol::{
    ControlMsg, InnerPacket, KeyframeReassembler, MediaDatagram, ReassembleEvent, VideoChunk,
    VideoReassembler, WIRE_BUDGET_BPS, try_chunk_frame,
};
use tier::BandwidthTier;
use transport::{PeerConnection, PeerListener, PliRateLimiter};
use ui::{VideoWindowHandle, spawn_headless_sink, spawn_video_window};
use video::{
    Av2Decoder, Av2Encoder, DEFAULT_BITRATE_BPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, RC_BUFFER_MS,
    TemporalDenoiser, VideoCaptureConfig, VideoDecodeJob, VideoDecodeOutcome, VideoEncodeCmd,
    Yuv420Frame, generate_talking_head_frame, open_video_source_with_config,
    spawn_video_decoder_worker, spawn_video_encoder_worker,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "dialupcomm", about = "Barebones pure-Rust V.90 dialup video/audio call app")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the basic GUI (default when no subcommand is given)
    Gui,
    /// Run Phase 1 codec & AEC3 benchmark (or realistic Y4M clip benchmark)
    Bench {
        /// Path(s) to YUV4MPEG2 (.y4m) clip(s); omit for synthetic talking-head bench
        #[arg(long)]
        y4m: Vec<PathBuf>,
        /// Target encode FPS for Y4M benchmark
        #[arg(long, default_value_t = 6)]
        fps: u32,
        /// Duration in seconds for Y4M benchmark
        #[arg(long, default_value_t = 20)]
        seconds: u32,
        /// Target video bitrate (bps) for Y4M benchmark
        #[arg(long, default_value_t = DEFAULT_BITRATE_BPS)]
        bitrate: u64,
        /// Extra encoder parameter overrides (repeatable key=value)
        #[arg(long = "param")]
        params: Vec<String>,
        /// Rate-control virtual buffer duration in ms for Y4M benchmark
        #[arg(long, default_value_t = RC_BUFFER_MS)]
        rc_buffer_ms: u32,
        /// Synthetic Gaussian noise sigma added before encoding (0 = clean)
        #[arg(long, default_value_t = 0.0)]
        noise: f64,
        /// Apply the motion-adaptive temporal denoiser before encoding
        #[arg(long)]
        denoise: bool,
        /// Run only the audio benchmark
        #[arg(long)]
        audio_only: bool,
        /// Run only the video benchmark
        #[arg(long)]
        video_only: bool,
    },
    /// Run a full-duplex Opus + AEC3 voice call over Noise/UDP
    AudioCall {
        /// Listen on local UDP address (e.g. 0.0.0.0:5000)
        #[arg(long, conflicts_with = "connect", required_unless_present = "connect")]
        listen: Option<SocketAddr>,
        /// Connect directly to remote peer IP:port
        #[arg(long, conflicts_with = "listen", required_unless_present = "listen")]
        connect: Option<SocketAddr>,
        /// Use synthetic tone/silence audio instead of PulseAudio hardware
        #[arg(long)]
        synthetic: bool,
        /// Optional auto-exit duration in seconds
        #[arg(long)]
        duration: Option<u64>,
    },
    /// Run a full-duplex AV2 video + Opus/AEC3 call over Noise/UDP (27 kbps wire cap)
    Call {
        /// Listen on local UDP address (e.g. 0.0.0.0:5000)
        #[arg(long, conflicts_with = "connect", required_unless_present = "connect")]
        listen: Option<SocketAddr>,
        /// Connect directly to remote peer IP:port
        #[arg(long, conflicts_with = "listen", required_unless_present = "listen")]
        connect: Option<SocketAddr>,
        /// Linux V4L2 camera device path
        #[arg(long, default_value = "/dev/video0")]
        video_device: String,
        /// Target video capture/encode frame rate (clamped to tier max)
        #[arg(long, default_value_t = 6)]
        fps: u32,
        /// Bandwidth tier (14k, v90, 128k, 512k, 2m, 8m, 50m)
        #[arg(long, default_value = "v90")]
        tier: String,
        /// Use synthetic audio + talking-head video instead of hardware devices
        #[arg(long)]
        synthetic: bool,
        /// Disable minifb video window (useful for headless tests)
        #[arg(long)]
        headless: bool,
        /// Optional auto-exit duration in seconds
        #[arg(long)]
        duration: Option<u64>,
    },
}

struct InFlightKeyframe {
    frame_id: u16,
    chunks: Vec<VideoChunk>,
    acked: [u64; 4],
    last_tx: Vec<Option<Instant>>,
    created_at: Instant,
}

impl InFlightKeyframe {
    fn try_new(frame_id: u16, payload: &[u8], chunk_bytes: usize) -> Option<Self> {
        let chunks = try_chunk_frame(frame_id, payload, chunk_bytes)?;
        let len = chunks.len();
        Some(Self {
            frame_id,
            chunks,
            acked: [0; 4],
            last_tx: vec![None; len],
            created_at: Instant::now(),
        })
    }

    #[cfg(test)]
    fn new(frame_id: u16, payload: &[u8], chunk_bytes: usize) -> Self {
        Self::try_new(frame_id, payload, chunk_bytes).expect("keyframe exceeds 255 chunks")
    }

    fn is_stale(&self, max_age: Duration) -> bool {
        self.created_at.elapsed() >= max_age
    }

    #[inline]
    fn is_acked(&self, idx: usize) -> bool {
        let word = idx / 64;
        let bit = idx % 64;
        (self.acked[word] & (1u64 << bit)) != 0
    }

    #[inline]
    fn set_acked(&mut self, idx: usize) {
        let word = idx / 64;
        let bit = idx % 64;
        self.acked[word] |= 1u64 << bit;
    }

    fn is_complete(&self) -> bool {
        (0..self.chunks.len()).all(|i| self.is_acked(i))
    }

    fn apply_ack(&mut self, frame_id: u16, received_mask: u32) {
        if frame_id != self.frame_id {
            return;
        }
        self.acked[0] |= received_mask as u64;
    }

    fn apply_ack_window(&mut self, frame_id: u16, base_chunk: u8, received_mask: u32) {
        if frame_id != self.frame_id {
            return;
        }
        if base_chunk == 255 && received_mask == u32::MAX {
            for i in 0..self.chunks.len() {
                self.set_acked(i);
            }
            return;
        }
        for b in 0..32usize {
            if (received_mask & (1u32 << b)) != 0 {
                let idx = base_chunk as usize + b;
                if idx < self.chunks.len() {
                    self.set_acked(idx);
                }
            }
        }
    }

    fn next_chunk_to_send(&self, retry_after: Duration) -> Option<usize> {
        let now = Instant::now();
        for (i, last) in self.last_tx.iter().enumerate() {
            if self.is_acked(i) {
                continue;
            }
            match last {
                None => return Some(i),
                Some(t) if now.duration_since(*t) >= retry_after => return Some(i),
                _ => {}
            }
        }
        None
    }
}

/// Pending ACK state for an incomplete incoming keyframe (coalesced onto outgoing packets).
#[derive(Clone, Copy)]
struct PendingKfAck {
    frame_id: u16,
    base_chunk: u8,
    mask: u32,
    is_wide: bool,
    queued_at: Instant,
}

impl PendingKfAck {
    fn to_packet(self) -> InnerPacket {
        if self.is_wide {
            InnerPacket::KeyframeAckWindow {
                frame_id: self.frame_id,
                base_chunk: self.base_chunk,
                received_mask: self.mask,
            }
        } else {
            InnerPacket::KeyframeAck {
                frame_id: self.frame_id,
                received_mask: self.mask,
            }
        }
    }
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
}

fn bench_av2(width: usize, height: usize, fps: u32, seconds: u32, target_bps: u64) {
    let total_frames = (fps * seconds) as usize;
    let forced_kf_idx = total_frames / 2;

    let mut enc = Av2Encoder::new(width, height, fps, target_bps, 42)
        .expect("failed to initialize AV2 encoder");
    let mut dec = Av2Decoder::new();

    let mut i_sizes = Vec::new();
    let mut p_sizes = Vec::new();
    let mut enc_ms = Vec::with_capacity(total_frames);
    let mut dec_ms = Vec::with_capacity(total_frames);
    let mut psnrs = Vec::with_capacity(total_frames);
    let mut total_bytes = 0usize;
    let mut dropped_by_rc = 0usize;
    let mut forced_kf_was_intra = false;

    for idx in 0..total_frames {
        if idx == forced_kf_idx {
            enc.request_keyframe();
        }
        let src = generate_talking_head_frame(width, height, idx, fps);

        let t0 = Instant::now();
        let pkt = enc.encode(&src).expect("AV2 encode failed");
        enc_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        if pkt.data.is_empty() {
            dropped_by_rc += 1;
            continue;
        }
        if idx == forced_kf_idx {
            forced_kf_was_intra = pkt.is_keyframe;
        }

        total_bytes += pkt.data.len();
        if pkt.is_keyframe {
            i_sizes.push(pkt.data.len());
        } else {
            p_sizes.push(pkt.data.len());
        }

        let t1 = Instant::now();
        let recon = dec.decode(&pkt.data).expect("AV2 decode failed");
        dec_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        psnrs.push(src.psnr_y(&recon));
    }

    let achieved_kbps = (total_bytes as f64 * 8.0) / seconds as f64 / 1000.0;
    let avg = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let max = |v: &[f64]| v.iter().copied().fold(0.0_f64, f64::max);
    let avg_usize = |v: &[usize]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<usize>() as f64 / v.len() as f64
        }
    };
    let max_usize = |v: &[usize]| v.iter().copied().max().unwrap_or(0);

    let frame_budget_ms = 1000.0 / fps as f64;
    println!(
        "\n[AV2] {}x{} @ {} fps ({}s, target {:.1} kbps, {} frames, RC-skipped {})",
        width,
        height,
        fps,
        seconds,
        target_bps as f64 / 1000.0,
        total_frames,
        dropped_by_rc
    );
    println!(
        "  Achieved: {:.2} kbps | I-frames: {} (avg {:.0} B, max {} B) | P-frames: {} (avg {:.0} B, max {} B)",
        achieved_kbps,
        i_sizes.len(),
        avg_usize(&i_sizes),
        max_usize(&i_sizes),
        p_sizes.len(),
        avg_usize(&p_sizes),
        max_usize(&p_sizes),
    );
    println!(
        "  Forced KF at frame {}: {} | Avg PSNR(Y): {:.2} dB",
        forced_kf_idx,
        if forced_kf_was_intra { "OK (Intra)" } else { "NO (Inter)" },
        avg(&psnrs)
    );
    println!(
        "  Encode: avg {:.2} ms, max {:.2} ms | Decode: avg {:.2} ms, max {:.2} ms (budget {:.0} ms/frame)",
        avg(&enc_ms),
        max(&enc_ms),
        avg(&dec_ms),
        max(&dec_ms),
        frame_budget_ms
    );
}

fn bench_audio() {
    let mut aec = EchoCanceller::new(20).expect("failed to initialize AEC3");
    let mut enc = AudioEncoder::new(TARGET_OPUS_BITRATE, true).expect("failed to init Opus encoder");
    let mut dec = AudioDecoder::new().expect("failed to init Opus decoder");

    // ~5 seconds @ 120 ms/packet (2 × 60 ms Opus): 25 active (~3.00s), 17 silence (2.04s).
    let active_frames = 25usize;
    let silence_frames = 17usize;
    let total_frames = active_frames + silence_frames;

    let delay_samples = (SAMPLE_RATE as usize * 20) / 1000;
    let mut echo_ring = vec![0.0f32; delay_samples];
    let mut echo_pos = 0usize;

    let mut active_bytes = 0usize;
    let mut silence_bytes = 0usize;
    let mut dtx_frames = 0usize;
    let mut proc_ms = Vec::with_capacity(total_frames);
    let mut packet = [0u8; MAX_PACKET_BYTES];
    let mut clean = vec![0.0f32; FRAME_SAMPLES];
    let mut decoded = vec![0.0f32; FRAME_SAMPLES];

    let mut echo_in_rms = 0.0f32;
    let mut echo_out_rms = 0.0f32;
    let mut echo_measure_frames = 0usize;
    let mut active_bw = String::new();

    let mut sample_idx = 0usize;
    for frame in 0..total_frames {
        let mut render = vec![0.0f32; FRAME_SAMPLES];
        let mut capture = vec![0.0f32; FRAME_SAMPLES];

        for i in 0..FRAME_SAMPLES {
            let t = sample_idx as f32 / SAMPLE_RATE as f32;
            let far = if frame < active_frames {
                0.28 * (TAU * 310.0 * t).sin() * (0.6 + 0.4 * (TAU * 4.0 * t).sin())
            } else {
                0.22 * (TAU * 440.0 * t).sin()
            };
            render[i] = far;

            let echo = echo_ring[echo_pos] * 0.45;
            echo_ring[echo_pos] = far;
            echo_pos = (echo_pos + 1) % delay_samples;

            let near = if frame < active_frames {
                0.25 * (TAU * (180.0 + 60.0 * (TAU * 1.5 * t).sin()) * t).sin()
                    + 0.08 * (TAU * 620.0 * t).sin()
            } else {
                0.0
            };

            capture[i] = near + echo;
            sample_idx += 1;
        }

        let t0 = Instant::now();
        aec.process_frame(&render, &capture, &mut clean)
            .expect("AEC3 process failed");
        let (n, all_dtx) = enc
            .encode_float(&clean, &mut packet)
            .expect("Opus encode failed");

        let dec_in = if frame == 15 { None } else { Some(&packet[..n]) };
        let dec_samples = dec
            .decode_float(dec_in, &mut decoded)
            .expect("Opus decode failed");
        assert_eq!(dec_samples, FRAME_SAMPLES);
        proc_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        if frame < active_frames {
            active_bytes += n;
            if frame == active_frames - 1 {
                active_bw = format!("{:?}", enc.bandwidth().expect("get_bandwidth"));
            }
        } else {
            silence_bytes += n;
            if all_dtx {
                dtx_frames += 1;
            }
            if frame >= active_frames + 4 {
                echo_in_rms += rms(&capture);
                echo_out_rms += rms(&clean);
                echo_measure_frames += 1;
            }
        }
    }

    let active_secs = active_frames as f64 * 0.120;
    let silence_secs = silence_frames as f64 * 0.120;
    let active_kbps = (active_bytes as f64 * 8.0) / active_secs / 1000.0;
    let silence_kbps = (silence_bytes as f64 * 8.0) / silence_secs / 1000.0;
    let avg_proc = proc_ms.iter().sum::<f64>() / proc_ms.len() as f64;
    let max_proc = proc_ms.iter().copied().fold(0.0_f64, f64::max);
    let erle_db = if echo_measure_frames > 0 && echo_out_rms > 1e-6 {
        20.0 * ((echo_in_rms / echo_measure_frames as f32) / (echo_out_rms / echo_measure_frames as f32)).log10()
    } else {
        f32::INFINITY
    };

    println!(
        "\n[Audio] Opus 16 kHz mono, 120 ms packets (2×60 ms), target {:.1} kbps, bw={}, DTX on + AEC3",
        TARGET_OPUS_BITRATE as f64 / 1000.0,
        active_bw
    );
    println!(
        "  Active ({:.2}s): {:.2} kbps (avg {:.1} B/packet)",
        active_secs,
        active_kbps,
        active_bytes as f64 / active_frames as f64
    );
    println!(
        "  Silence+Echo ({:.2}s): {:.2} kbps (avg {:.1} B/packet, DTX-suppressed: {}/{})",
        silence_secs,
        silence_kbps,
        silence_bytes as f64 / silence_frames as f64,
        dtx_frames,
        silence_frames
    );
    println!(
        "  AEC3 echo attenuation (ERLE): {:.1} dB | PLC packet #15: OK",
        erle_db
    );
    println!(
        "  AEC3 + Encode + Decode: avg {:.2} ms, max {:.2} ms (budget 120 ms/packet)",
        avg_proc, max_proc
    );
}

#[derive(Default)]
struct AudioCallStats {
    tx_frames: usize,
    rx_frames: usize,
    plc_frames: usize,
    playback_frames: usize,
    measured_kbps: f64,
}

async fn run_audio_call(
    peer: PeerConnection,
    synthetic: bool,
    duration: Option<u64>,
) -> Result<AudioCallStats, Box<dyn std::error::Error + Send + Sync>> {
    let mut handles = if synthetic {
        spawn_synthetic_audio()
    } else {
        spawn_pulse_audio(None).await?
    };

    let remote = peer.remote_addr();
    let mut jitter = JitterBuffer::dialup_default();
    let mut render_ref = vec![0.0f32; FRAME_SAMPLES];
    let mut aec = EchoCanceller::new(20).map_err(|e| e.to_string())?;
    let mut enc = AudioEncoder::new(TARGET_OPUS_BITRATE, true).map_err(|e| e.to_string())?;
    let mut dec = AudioDecoder::new().map_err(|e| e.to_string())?;
    let mut pacer = WirePacer::dialup_default();

    let mut seq = 0u16;
    let mut tx_frames = 0usize;
    let mut rx_frames = 0usize;
    let mut plc_frames = 0usize;
    let mut opus_buf = [0u8; MAX_PACKET_BYTES];
    let mut clean_pcm = vec![0.0f32; FRAME_SAMPLES];
    let mut decoded_pcm = vec![0.0f32; FRAME_SAMPLES];
    let mut last_audio_tx = Instant::now() - Duration::from_secs(2);

    let mut playout_tick = tokio::time::interval(Duration::from_millis(120));
    let mut stats_tick = tokio::time::interval(Duration::from_secs(2));
    stats_tick.tick().await;
    let deadline = duration.map(|s| tokio::time::Instant::now() + Duration::from_secs(s));
    eprintln!("audio-call connected to {remote} (synthetic={synthetic}, Noise/UDP 120ms)");

    loop {
        if let Some(end) = deadline
            && tokio::time::Instant::now() >= end
        {
            break;
        }
        tokio::select! {
            _ = tokio::time::sleep_until(deadline.unwrap_or_else(|| tokio::time::Instant::now() + Duration::from_secs(3600))), if deadline.is_some() => {
                break;
            }
            _ = stats_tick.tick() => {
                eprintln!(
                    "[audio-call] tx={tx_frames} rx={rx_frames} ({:.2} kbps wire) | plc={plc_frames} | jb={}",
                    pacer.measured_kbps(),
                    jitter.len()
                );
            }
            pkt = peer.recv_packet() => {
                let Ok(inner) = pkt else { break; };
                match inner {
                    InnerPacket::Media(dg) => {
                        if let Some(opus_pkt) = dg.audio {
                            jitter.push(dg.seq, opus_pkt);
                            rx_frames += 1;
                            if jitter.ready_to_prime()
                                && let Some(first) = jitter.pop()
                                && dec.decode_float(Some(&first), &mut decoded_pcm).is_ok()
                            {
                                render_ref.copy_from_slice(&decoded_pcm);
                                let _ = handles.playback_tx.try_send(decoded_pcm.clone());
                                playout_tick.reset();
                            }
                        }
                    }
                    InnerPacket::Control(ControlMsg::Bye) => break,
                    _ => {}
                }
            }
            _ = playout_tick.tick() => {
                if !jitter.is_primed() && !jitter.ready_to_prime() {
                    render_ref.fill(0.0);
                    continue;
                }
                let pkt = jitter.pop();
                if pkt.is_none() {
                    plc_frames += 1;
                }
                if dec.decode_float(pkt.as_deref(), &mut decoded_pcm).is_ok() {
                    render_ref.copy_from_slice(&decoded_pcm);
                    let _ = handles.playback_tx.try_send(decoded_pcm.clone());
                }
            }
            maybe_cap = handles.capture_rx.recv() => {
                let Some(capture) = maybe_cap else { break; };
                if aec.process_frame(&render_ref, &capture, &mut clean_pcm).is_err() {
                    continue;
                }
                let Ok((n, all_dtx)) = enc.encode_float(&clean_pcm, &mut opus_buf) else {
                    continue;
                };
                // Suppress silent DTX-only packets (send at most 1 keepalive/s).
                if all_dtx && last_audio_tx.elapsed() < Duration::from_secs(1) {
                    continue;
                }
                let pkt = InnerPacket::Media(MediaDatagram {
                    seq,
                    audio: Some(opus_buf[..n].to_vec()),
                    video_chunk: None,
                    video_is_keyframe: false,
                    keyframe_ack: None,
                });
                seq = seq.wrapping_add(1);
                if let Ok(sent) = peer.send_packet(&pkt).await {
                    pacer.consume_audio(WirePacer::estimate_udp_wire_bytes(sent));
                    last_audio_tx = Instant::now();
                    tx_frames += 1;
                }
            }
        }
    }

    peer.send_bye().await;
    Ok(AudioCallStats {
        tx_frames,
        rx_frames,
        plc_frames,
        playback_frames: handles.playback_count.load(Ordering::Relaxed),
        measured_kbps: pacer.measured_kbps(),
    })
}

#[derive(Clone, Debug, Default)]
pub struct LiveCallSnapshot {
    pub wire_kbps: f64,
    pub video_target_kbps: f64,
    pub wire_budget_bps: u64,
    pub requested_tier: BandwidthTier,
    pub negotiated_tier: BandwidthTier,
    pub audio_tx: usize,
    pub audio_rx: usize,
    pub video_tx: usize,
    pub video_rx_i: usize,
    pub video_rx_p: usize,
    pub remote_audio_muted: bool,
    pub remote_camera_off: bool,
}

pub struct CallOptions {
    pub camera_path: Option<String>,
    pub video_rx: Option<tokio::sync::mpsc::Receiver<Yuv420Frame>>,
    pub mic_source: Option<String>,
    pub synthetic_audio: bool,
    pub fps: u32,
    pub requested_tier: BandwidthTier,
    pub duration: Option<u64>,
    pub cancel: Arc<AtomicBool>,
    pub audio_muted: Arc<AtomicBool>,
    pub video_enabled: Arc<AtomicBool>,
    pub live_stats: Option<Arc<Mutex<LiveCallSnapshot>>>,
    pub local_preview: Option<Arc<Mutex<Option<Yuv420Frame>>>>,
    pub chat: Option<chat::ChatChannels>,
}

#[derive(Default)]
pub struct VideoCallStats {
    audio_tx_frames: usize,
    audio_rx_frames: usize,
    playback_frames: usize,
    video_tx_frames: usize,
    video_rx_keyframes: usize,
    video_rx_pframes: usize,
    displayed_frames: usize,
    pli_sent: usize,
    pli_received: usize,
    measured_kbps: f64,
    negotiated_tier: BandwidthTier,
}

pub async fn run_video_call(
    peer: PeerConnection,
    opts: CallOptions,
    ui: VideoWindowHandle,
) -> Result<VideoCallStats, Box<dyn std::error::Error + Send + Sync>> {
    let negotiated_tier = peer.negotiated_tier();
    let profile = negotiated_tier.profile();
    let audio_cfg = profile.audio;
    let packet_ms = audio_cfg.packet_ms();
    let frame_samples = audio_cfg.packet_samples();
    let speech_audio_budget_bytes = audio_cfg.speech_audio_budget_bytes();
    let max_datagram_payload = profile.max_datagram_payload;
    let kf_chunk_bytes = profile.keyframe_chunk_bytes;
    let kf_retry = Duration::from_millis(profile.keyframe_retry_ms);
    let max_drain_per_tick = if profile.wire_budget_bps > WIRE_BUDGET_BPS {
        24usize
    } else {
        1usize
    };
    let fps = opts.fps.clamp(1, profile.max_fps);
    let mut audio = if opts.synthetic_audio {
        spawn_synthetic_audio_with_config(audio_cfg)
    } else {
        spawn_pulse_audio_with_config(opts.mic_source.as_deref(), audio_cfg).await?
    };
    let mut video_rx = opts.video_rx.unwrap_or_else(|| {
        open_video_source_with_config(
            opts.camera_path.as_deref(),
            VideoCaptureConfig::from_tier(&profile, fps),
        )
    });

    let remote = peer.remote_addr();
    let mut aec = EchoCanceller::new_with_rate(audio_cfg.sample_rate, 20)
        .map_err(|e| e.to_string())?;
    let mut audio_enc = AudioEncoder::new_with_config(audio_cfg, true).map_err(|e| e.to_string())?;
    let mut audio_dec = AudioDecoder::new_with_config(audio_cfg).map_err(|e| e.to_string())?;
    let mut jitter = JitterBuffer::for_packet_ms(packet_ms);
    let mut render_ref = vec![0.0f32; frame_samples];

    let mut enc_worker = spawn_video_encoder_worker(profile, fps)?;
    let mut dec_worker = spawn_video_decoder_worker(ui.frame_tx.clone())?;
    let mut encoder_busy = false;
    let mut p_reasm = VideoReassembler::new();
    let mut kf_reasm = KeyframeReassembler::new();
    let mut pli_limiter = PliRateLimiter::new(Duration::from_millis(2500));
    let mut pacer = WirePacer::with_burst(
        profile.wire_budget_bps,
        profile.pacer_burst_bytes,
        max_datagram_payload,
    );
    let mut bitrate_ctrl = VideoBitrateController::new(
        profile.initial_video_bitrate_bps,
        profile.min_video_bitrate_bps,
        profile.max_video_bitrate_bps,
        profile.wire_budget_bps,
    );

    let mut p_chunk_queue: VecDeque<VideoChunk> = VecDeque::new();
    let mut inflight_kf: Option<InFlightKeyframe> = None;
    let mut pending_kf_ack: Option<PendingKfAck> = None;
    let (mut chat_outbound_rx, chat_event_tx) = match opts.chat {
        Some(ch) => (Some(ch.outbound_rx), Some(ch.event_tx)),
        None => (None, None),
    };
    let mut chat_sender = chat::ChatArqSender::new();
    let mut chat_dedup = chat::ChatDeduplicator::new();
    const CHAT_RETRY_AFTER: Duration = Duration::from_millis(500);
    let mut audio_in_dtx = false;
    let mut prev_audio_muted = false;
    let mut last_mic_muted_tx: Option<Instant> = None;
    let mut unmute_retries_left: u8 = 0;
    let mut last_mic_unmuted_tx: Option<Instant> = None;
    let mut remote_audio_muted = false;
    let mut prev_video_enabled = opts.video_enabled.load(Ordering::Relaxed);
    let mut last_camera_off_tx: Option<Instant> = None;
    let mut remote_camera_off = false;
    let mut seq = 0u16;
    let mut frame_id = 0u16;
    let mut opus_buf = [0u8; MAX_PACKET_BYTES];
    let mut clean_pcm = vec![0.0f32; frame_samples];
    let mut decoded_pcm = vec![0.0f32; frame_samples];
    let mut last_tx = Instant::now() - Duration::from_secs(2);
    let mut last_speech_audio_tx = Instant::now() - Duration::from_secs(2);
    let mut last_video_rx = Instant::now();
    let call_start = Instant::now();

    let mut stats = VideoCallStats {
        negotiated_tier,
        ..Default::default()
    };
    let mut playout_tick = tokio::time::interval(Duration::from_millis(packet_ms as u64));
    let mut arq_tick = tokio::time::interval(Duration::from_millis(20));
    let mut cancel_tick = tokio::time::interval(Duration::from_millis(100));
    let mut stats_tick = tokio::time::interval(Duration::from_millis(500));
    let mut last_log = Instant::now();
    let deadline = opts
        .duration
        .map(|s| tokio::time::Instant::now() + Duration::from_secs(s));

    eprintln!(
        "call connected to {remote} (Noise/UDP, tier={}, {}x{} @ {} fps, {}k Opus/{packet_ms}ms, cam={:?}, mic={:?})",
        negotiated_tier.cli_name(),
        profile.video_width,
        profile.video_height,
        fps,
        audio_cfg.bitrate_bps / 1000,
        opts.camera_path,
        if opts.synthetic_audio {
            Some("synthetic")
        } else {
            opts.mic_source.as_deref()
        }
    );

    loop {
        if ui.closed.load(Ordering::Relaxed) || opts.cancel.load(Ordering::Relaxed) {
            break;
        }
        if let Some(end) = deadline
            && tokio::time::Instant::now() >= end
        {
            break;
        }

        tokio::select! {
            _ = cancel_tick.tick() => {
                if ui.closed.load(Ordering::Relaxed) || opts.cancel.load(Ordering::Relaxed) {
                    break;
                }
            }
            _ = tokio::time::sleep_until(deadline.unwrap_or_else(|| tokio::time::Instant::now() + Duration::from_secs(3600))), if deadline.is_some() => {
                break;
            }
            _ = stats_tick.tick() => {
                if !remote_camera_off
                    && (p_reasm.is_awaiting_keyframe()
                        || last_video_rx.elapsed() >= Duration::from_secs(3))
                    && pli_limiter.allow_send()
                    && let Ok(sent) = peer
                        .send_packet(&InnerPacket::Control(ControlMsg::RequestKeyframe))
                        .await
                {
                    let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                    pacer.consume_audio(wire_bytes);
                    bitrate_ctrl.record_tx(wire_bytes, 0);
                    stats.pli_sent += 1;
                }
                if let Some(new_bps) = bitrate_ctrl.maybe_update(&mut pacer, inflight_kf.is_some()) {
                    let _ = enc_worker.cmd_tx.send(VideoEncodeCmd::SetBitrate(new_bps));
                }
                let kbps = pacer.measured_kbps();
                let v_target_kbps = bitrate_ctrl.current_bps() as f64 / 1000.0;
                if let Some(ref snap) = opts.live_stats
                    && let Ok(mut s) = snap.lock()
                {
                    *s = LiveCallSnapshot {
                        wire_kbps: kbps,
                        video_target_kbps: v_target_kbps,
                        wire_budget_bps: profile.wire_budget_bps,
                        requested_tier: opts.requested_tier,
                        negotiated_tier,
                        audio_tx: stats.audio_tx_frames,
                        audio_rx: stats.audio_rx_frames,
                        video_tx: stats.video_tx_frames,
                        video_rx_i: stats.video_rx_keyframes,
                        video_rx_p: stats.video_rx_pframes,
                        remote_audio_muted,
                        remote_camera_off,
                    };
                }
                if last_log.elapsed() >= Duration::from_secs(2) {
                    last_log = Instant::now();
                    eprintln!(
                        "[call] wire={kbps:.2} kbps | v_target={v_target_kbps:.1}k | audio tx={} rx={} | video tx={} I={} P={} | pli tx={} rx={}",
                        stats.audio_tx_frames,
                        stats.audio_rx_frames,
                        stats.video_tx_frames,
                        stats.video_rx_keyframes,
                        stats.video_rx_pframes,
                        stats.pli_sent,
                        stats.pli_received
                    );
                }
            }
            // Flush coalesced keyframe ACKs, prioritize reliable chat ARQ over video,
            // pace standalone keyframe chunks during silence (or if audio hasn't fired recently),
            // and drain P-frame chunks immediately during DTX.
            _ = arq_tick.tick() => {
                let audio_muted = opts.audio_muted.load(Ordering::Relaxed);
                if audio_muted {
                    unmute_retries_left = 0;
                    last_mic_unmuted_tx = None;
                    if (!prev_audio_muted
                        || last_mic_muted_tx
                            .is_none_or(|t| t.elapsed() >= Duration::from_millis(1500)))
                        && let Ok(sent) = peer
                            .send_packet(&InnerPacket::Control(ControlMsg::MicMuted))
                            .await
                    {
                        let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                        pacer.consume_audio(wire_bytes);
                        bitrate_ctrl.record_tx(wire_bytes, 0);
                        last_mic_muted_tx = Some(Instant::now());
                    }
                } else {
                    last_mic_muted_tx = None;
                    if prev_audio_muted {
                        unmute_retries_left = 3;
                    }
                    if unmute_retries_left > 0
                        && last_mic_unmuted_tx
                            .is_none_or(|t| t.elapsed() >= Duration::from_millis(300))
                        && let Ok(sent) = peer
                            .send_packet(&InnerPacket::Control(ControlMsg::MicUnmuted))
                            .await
                    {
                        let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                        pacer.consume_audio(wire_bytes);
                        bitrate_ctrl.record_tx(wire_bytes, 0);
                        last_mic_unmuted_tx = Some(Instant::now());
                        unmute_retries_left -= 1;
                    }
                }
                prev_audio_muted = audio_muted;
                if !opts.video_enabled.load(Ordering::Relaxed) {
                    p_chunk_queue.clear();
                    inflight_kf = None;
                    if last_camera_off_tx
                        .is_none_or(|t| t.elapsed() >= Duration::from_millis(1500))
                        && let Ok(sent) = peer
                            .send_packet(&InnerPacket::Control(ControlMsg::CameraOff))
                            .await
                    {
                        let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                        pacer.consume_audio(wire_bytes);
                        bitrate_ctrl.record_tx(wire_bytes, 0);
                        last_camera_off_tx = Some(Instant::now());
                    }
                } else {
                    last_camera_off_tx = None;
                }
                if let Some(ack) = pending_kf_ack
                    && ack.queued_at.elapsed() >= Duration::from_millis(100)
                {
                    pending_kf_ack = None;
                    if let Ok(sent) = peer.send_packet(&ack.to_packet()).await {
                        let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                        pacer.consume_audio(wire_bytes);
                        bitrate_ctrl.record_tx(wire_bytes, 0);
                    }
                }
                if inflight_kf
                    .as_ref()
                    .is_some_and(|kf| kf.is_stale(Duration::from_secs(6)))
                {
                    inflight_kf = None;
                    let _ = enc_worker.cmd_tx.send(VideoEncodeCmd::RequestKeyframe);
                }
                if let Some((msg_id, text)) = chat_sender.next_due(CHAT_RETRY_AFTER) {
                    let est_wire = WirePacer::estimate_datagram_wire_bytes(5 + text.len());
                    if pacer.try_consume_video(est_wire) {
                        let pkt = InnerPacket::ChatMessage {
                            msg_id,
                            text: text.to_owned(),
                        };
                        if let Ok(sent) = peer.send_packet(&pkt).await {
                            bitrate_ctrl.record_tx(WirePacer::estimate_udp_wire_bytes(sent), 0);
                            chat_sender.mark_sent(msg_id);
                            last_tx = Instant::now();
                        }
                    }
                }
                let chat_due = chat_sender.has_due(CHAT_RETRY_AFTER);
                if chat_due {
                    // Let pending chat messages acquire tokens before standalone video.
                } else if let Some(ref mut kf) = inflight_kf {
                    if kf.is_complete() {
                        inflight_kf = None;
                    } else if audio_in_dtx
                        || max_drain_per_tick > 1
                        || last_speech_audio_tx.elapsed() < Duration::from_millis(60)
                        || last_speech_audio_tx.elapsed() >= Duration::from_millis(130)
                    {
                        for _ in 0..max_drain_per_tick {
                            let Some(idx) = kf.next_chunk_to_send(kf_retry) else {
                                break;
                            };
                            let est_wire = WirePacer::estimate_datagram_wire_bytes(
                                5 + kf.chunks[idx].data.len(),
                            );
                            if !pacer.try_consume_video(est_wire) {
                                break;
                            }
                            let pkt = InnerPacket::KeyframeChunk(kf.chunks[idx].clone());
                            if let Ok(sent) = peer.send_packet(&pkt).await {
                                bitrate_ctrl.record_tx(
                                    WirePacer::estimate_udp_wire_bytes(sent),
                                    kf.chunks[idx].data.len(),
                                );
                                kf.last_tx[idx] = Some(Instant::now());
                            }
                        }
                    }
                } else {
                    let speech_chunk_cap = MediaDatagram::remaining_video_capacity_for(
                        max_datagram_payload,
                        Some(speech_audio_budget_bytes),
                        true,
                    );
                    for _ in 0..max_drain_per_tick {
                        let Some(front) = p_chunk_queue.front() else {
                            break;
                        };
                        let send_standalone = audio_in_dtx
                            || max_drain_per_tick > 1
                            || front.data.len() > speech_chunk_cap
                            || p_chunk_queue.len() > 1
                            || last_speech_audio_tx.elapsed() < Duration::from_millis(60);
                        if !send_standalone {
                            break;
                        }
                        let piggy_ack = pending_kf_ack
                            .filter(|a| !a.is_wide)
                            .map(|a| (a.frame_id, a.mask));
                        let ack_bytes = if piggy_ack.is_some() { 6 } else { 0 };
                        let est_payload =
                            1 + ack_bytes + MediaDatagram::VIDEO_SUBHEADER_BYTES + front.data.len();
                        let est_wire = WirePacer::estimate_datagram_wire_bytes(est_payload);
                        if !pacer.can_send_video(est_wire) {
                            break;
                        }
                        if let Some(chunk) = p_chunk_queue.pop_front() {
                            let kf_ack = if piggy_ack.is_some() {
                                pending_kf_ack.take().map(|a| (a.frame_id, a.mask))
                            } else {
                                None
                            };
                            let video_payload_len = chunk.data.len();
                            let pkt = InnerPacket::Media(MediaDatagram {
                                seq: 0,
                                audio: None,
                                video_chunk: Some(chunk),
                                video_is_keyframe: false,
                                keyframe_ack: kf_ack,
                            });
                            if let Ok(sent) = peer.send_packet(&pkt).await {
                                let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                                let _ = pacer.try_consume_video(wire_bytes);
                                bitrate_ctrl.record_tx(wire_bytes, video_payload_len);
                                last_tx = Instant::now();
                            }
                        }
                    }
                }
            }
            Some((msg_id, text)) = async {
                match chat_outbound_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                chat_sender.push(msg_id, text);
                if let Some((due_id, due_text)) = chat_sender.next_due(CHAT_RETRY_AFTER) {
                    let est_wire = WirePacer::estimate_datagram_wire_bytes(5 + due_text.len());
                    if pacer.can_send_video(est_wire) {
                        let pkt = InnerPacket::ChatMessage {
                            msg_id: due_id,
                            text: due_text.to_owned(),
                        };
                        if let Ok(sent) = peer.send_packet(&pkt).await {
                            let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                            let _ = pacer.try_consume_video(wire_bytes);
                            bitrate_ctrl.record_tx(wire_bytes, 0);
                            chat_sender.mark_sent(due_id);
                            last_tx = Instant::now();
                        }
                    }
                }
            }
            pkt = peer.recv_packet() => {
                let Ok(inner) = pkt else { break; };
                match inner {
                    InnerPacket::Control(ControlMsg::Bye) => break,
                    InnerPacket::Control(ControlMsg::Hello) => {}
                    InnerPacket::ChatMessage { msg_id, text } => {
                        if let Ok(sent) = peer
                            .send_packet(&InnerPacket::ChatAck { msg_id })
                            .await
                        {
                            let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                            pacer.consume_audio(wire_bytes);
                            bitrate_ctrl.record_tx(wire_bytes, 0);
                        }
                        if chat_dedup.mark_if_new(msg_id)
                            && let Some(ref tx) = chat_event_tx
                        {
                            let _ = tx.try_send(chat::ChatEvent::Incoming { msg_id, text });
                        }
                    }
                    InnerPacket::ChatAck { msg_id } => {
                        if chat_sender.ack(msg_id)
                            && let Some(ref tx) = chat_event_tx
                        {
                            let _ = tx.try_send(chat::ChatEvent::Delivered(msg_id));
                        }
                    }
                    InnerPacket::Control(ControlMsg::MicMuted) => {
                        remote_audio_muted = true;
                        if let Some(ref snap) = opts.live_stats
                            && let Ok(mut s) = snap.lock()
                        {
                            s.remote_audio_muted = true;
                        }
                    }
                    InnerPacket::Control(ControlMsg::MicUnmuted) => {
                        remote_audio_muted = false;
                        if let Some(ref snap) = opts.live_stats
                            && let Ok(mut s) = snap.lock()
                        {
                            s.remote_audio_muted = false;
                        }
                    }
                    InnerPacket::Control(ControlMsg::CameraOff) => {
                        p_reasm = VideoReassembler::new();
                        kf_reasm = KeyframeReassembler::new();
                        last_video_rx = Instant::now();
                        if !remote_camera_off {
                            remote_camera_off = true;
                            if let Some(ref snap) = opts.live_stats
                                && let Ok(mut s) = snap.lock()
                            {
                                s.remote_camera_off = true;
                            }
                            let black = Yuv420Frame::new(profile.video_width, profile.video_height);
                            let _ = ui.frame_tx.try_send(black);
                        }
                    }
                    InnerPacket::Control(ControlMsg::RequestKeyframe) => {
                        stats.pli_received += 1;
                        p_chunk_queue.clear();
                        inflight_kf = None;
                        let _ = enc_worker.cmd_tx.send(VideoEncodeCmd::RequestKeyframe);
                    }
                    InnerPacket::KeyframeAck { frame_id: ack_id, received_mask } => {
                        if let Some(ref mut kf) = inflight_kf {
                            kf.apply_ack(ack_id, received_mask);
                            if kf.is_complete() {
                                inflight_kf = None;
                            }
                        }
                    }
                    InnerPacket::KeyframeAckWindow {
                        frame_id: ack_id,
                        base_chunk,
                        received_mask,
                    } => {
                        if let Some(ref mut kf) = inflight_kf {
                            kf.apply_ack_window(ack_id, base_chunk, received_mask);
                            if kf.is_complete() {
                                inflight_kf = None;
                            }
                        }
                    }
                    InnerPacket::KeyframeChunk(chunk) => {
                        let kf_id = chunk.frame_id;
                        let (base_chunk, mask, is_wide, maybe_frame) = kf_reasm.push_wide(chunk);
                        if maybe_frame.is_some() {
                            pending_kf_ack = None;
                            if mask != 0 {
                                let ack = PendingKfAck {
                                    frame_id: kf_id,
                                    base_chunk,
                                    mask,
                                    is_wide,
                                    queued_at: Instant::now(),
                                };
                                if let Ok(sent) = peer.send_packet(&ack.to_packet()).await {
                                    let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                                    pacer.consume_audio(wire_bytes);
                                    bitrate_ctrl.record_tx(wire_bytes, 0);
                                }
                            }
                        } else if mask != 0 {
                            let same_window = pending_kf_ack
                                .is_some_and(|a| a.frame_id == kf_id && a.base_chunk == base_chunk);
                            let queued_at = if same_window {
                                pending_kf_ack.unwrap().queued_at
                            } else {
                                if let Some(prev) = pending_kf_ack.take()
                                    && let Ok(sent) = peer.send_packet(&prev.to_packet()).await
                                {
                                    let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                                    pacer.consume_audio(wire_bytes);
                                    bitrate_ctrl.record_tx(wire_bytes, 0);
                                }
                                Instant::now()
                            };
                            pending_kf_ack = Some(PendingKfAck {
                                frame_id: kf_id,
                                base_chunk,
                                mask,
                                is_wide,
                                queued_at,
                            });
                        }
                        if let Some(bytes) = maybe_frame {
                            p_reasm.on_keyframe_received(kf_id);
                            if dec_worker
                                .job_tx
                                .try_send(VideoDecodeJob {
                                    data: bytes,
                                    is_keyframe: true,
                                })
                                .is_err()
                            {
                                p_reasm.mark_need_keyframe();
                            }
                        }
                    }
                    InnerPacket::Media(dgram) => {
                        if let Some((ack_id, received_mask)) = dgram.keyframe_ack
                            && let Some(ref mut kf) = inflight_kf
                        {
                            kf.apply_ack(ack_id, received_mask);
                            if kf.is_complete() {
                                inflight_kf = None;
                            }
                        }
                        if let Some(opus_pkt) = dgram.audio {
                            jitter.push(dgram.seq, opus_pkt);
                            stats.audio_rx_frames += 1;
                            if jitter.ready_to_prime()
                                && let Some(first) = jitter.pop()
                                && audio_dec.decode_float(Some(&first), &mut decoded_pcm).is_ok()
                            {
                                render_ref.copy_from_slice(&decoded_pcm);
                                let _ = audio.playback_tx.try_send(decoded_pcm.clone());
                                playout_tick.reset();
                            }
                        }
                        if let Some(chunk) = dgram.video_chunk {
                            if dgram.video_is_keyframe {
                                let kf_id = chunk.frame_id;
                                let (base_chunk, mask, is_wide, maybe_frame) =
                                    kf_reasm.push_wide(chunk);
                                if maybe_frame.is_some() {
                                    pending_kf_ack = None;
                                    if mask != 0 {
                                        let ack = PendingKfAck {
                                            frame_id: kf_id,
                                            base_chunk,
                                            mask,
                                            is_wide,
                                            queued_at: Instant::now(),
                                        };
                                        if let Ok(sent) = peer.send_packet(&ack.to_packet()).await {
                                            let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                                            pacer.consume_audio(wire_bytes);
                                            bitrate_ctrl.record_tx(wire_bytes, 0);
                                        }
                                    }
                                } else if mask != 0 {
                                    let same_window = pending_kf_ack.is_some_and(|a| {
                                        a.frame_id == kf_id && a.base_chunk == base_chunk
                                    });
                                    let queued_at = if same_window {
                                        pending_kf_ack.unwrap().queued_at
                                    } else {
                                        if let Some(prev) = pending_kf_ack.take()
                                            && let Ok(sent) =
                                                peer.send_packet(&prev.to_packet()).await
                                        {
                                            let wire_bytes =
                                                WirePacer::estimate_udp_wire_bytes(sent);
                                            pacer.consume_audio(wire_bytes);
                                            bitrate_ctrl.record_tx(wire_bytes, 0);
                                        }
                                        Instant::now()
                                    };
                                    pending_kf_ack = Some(PendingKfAck {
                                        frame_id: kf_id,
                                        base_chunk,
                                        mask,
                                        is_wide,
                                        queued_at,
                                    });
                                }
                                if let Some(bytes) = maybe_frame {
                                    p_reasm.on_keyframe_received(kf_id);
                                    if dec_worker
                                        .job_tx
                                        .try_send(VideoDecodeJob {
                                            data: bytes,
                                            is_keyframe: true,
                                        })
                                        .is_err()
                                    {
                                        p_reasm.mark_need_keyframe();
                                    }
                                }
                            } else {
                                match p_reasm.push(chunk) {
                                    ReassembleEvent::Incomplete => {}
                                    ReassembleEvent::FrameComplete { data, .. } => {
                                        if dec_worker
                                            .job_tx
                                            .try_send(VideoDecodeJob {
                                                data,
                                                is_keyframe: false,
                                            })
                                            .is_err()
                                        {
                                            p_reasm.mark_need_keyframe();
                                        }
                                    }
                                    ReassembleEvent::FrameDroppedNeedKeyframe => {
                                        if pli_limiter.allow_send()
                                            && let Ok(sent) = peer
                                                .send_packet(&InnerPacket::Control(
                                                    ControlMsg::RequestKeyframe,
                                                ))
                                                .await
                                        {
                                            let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                                            pacer.consume_audio(wire_bytes);
                                            bitrate_ctrl.record_tx(wire_bytes, 0);
                                            stats.pli_sent += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ = playout_tick.tick() => {
                if !jitter.is_primed() && !jitter.ready_to_prime() {
                    render_ref.fill(0.0);
                    continue;
                }
                let pkt = jitter.pop();
                if audio_dec.decode_float(pkt.as_deref(), &mut decoded_pcm).is_ok() {
                    render_ref.copy_from_slice(&decoded_pcm);
                    let _ = audio.playback_tx.try_send(decoded_pcm.clone());
                }
            }
            maybe_cap = audio.capture_rx.recv() => {
                let Some(capture) = maybe_cap else { break; };
                let muted = opts.audio_muted.load(Ordering::Relaxed);
                let aec_res = aec.process_frame(&render_ref, &capture, &mut clean_pcm);
                if muted {
                    clean_pcm.fill(0.0);
                } else if aec_res.is_err() {
                    continue;
                }
                let Ok((n, all_dtx)) = audio_enc.encode_float(&clean_pcm, &mut opus_buf) else {
                    continue;
                };
                audio_in_dtx = all_dtx;

                let can_piggyback = all_dtx || n <= u8::MAX as usize;
                let can_piggy_ack = pending_kf_ack.is_some_and(|a| !a.is_wide);
                let ack_bytes = if can_piggy_ack { 6 } else { 0 };
                let (video_chunk, video_is_keyframe, kf_chunk_idx) = if !can_piggyback {
                    (None, false, None)
                } else if let Some(ref mut kf) = inflight_kf {
                    if kf.is_complete() {
                        inflight_kf = None;
                        (None, false, None)
                    } else if let Some(idx) = kf.next_chunk_to_send(kf_retry) {
                        let audio_part = if all_dtx { 0 } else { 2 + 1 + n };
                        let est_payload = 1
                            + audio_part
                            + ack_bytes
                            + MediaDatagram::VIDEO_SUBHEADER_BYTES
                            + kf.chunks[idx].data.len();
                        let est_wire = WirePacer::estimate_datagram_wire_bytes(est_payload);
                        if est_payload <= max_datagram_payload
                            && pacer.can_send_video(est_wire)
                        {
                            (Some(kf.chunks[idx].clone()), true, Some(idx))
                        } else {
                            (None, false, None)
                        }
                    } else {
                        (None, false, None)
                    }
                } else if let Some(front) = p_chunk_queue.front() {
                    let audio_part = if all_dtx { 0 } else { 2 + 1 + n };
                    let est_payload = 1
                        + audio_part
                        + ack_bytes
                        + MediaDatagram::VIDEO_SUBHEADER_BYTES
                        + front.data.len();
                    let est_wire = WirePacer::estimate_datagram_wire_bytes(est_payload);
                    if est_payload <= max_datagram_payload {
                        if pacer.can_send_video(est_wire) {
                            (p_chunk_queue.pop_front(), false, None)
                        } else {
                            bitrate_ctrl.record_video_stall();
                            (None, false, None)
                        }
                    } else {
                        (None, false, None)
                    }
                } else {
                    (None, false, None)
                };

                let kf_ack = if can_piggyback && can_piggy_ack {
                    pending_kf_ack.take().map(|a| (a.frame_id, a.mask))
                } else {
                    None
                };

                // DTX silence suppression: skip empty audio-only packets during silence.
                if all_dtx
                    && video_chunk.is_none()
                    && kf_ack.is_none()
                    && last_tx.elapsed() < Duration::from_secs(1)
                {
                    continue;
                }

                let audio_opt = if all_dtx && video_chunk.is_some() {
                    None // Let video chunk take the packet without paying for a 2-byte DTX stub.
                } else {
                    Some(opus_buf[..n].to_vec())
                };
                let video_payload_len = video_chunk.as_ref().map_or(0, |c| c.data.len());

                let has_audio = audio_opt.is_some();
                let pkt = InnerPacket::Media(MediaDatagram {
                    seq,
                    audio: audio_opt,
                    video_chunk,
                    video_is_keyframe,
                    keyframe_ack: kf_ack,
                });
                if has_audio {
                    seq = seq.wrapping_add(1);
                }
                if let Ok(sent) = peer.send_packet(&pkt).await {
                    let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                    pacer.consume_audio(wire_bytes);
                    bitrate_ctrl.record_tx(wire_bytes, video_payload_len);
                    if let (Some(idx), Some(kf)) = (kf_chunk_idx, inflight_kf.as_mut()) {
                        kf.last_tx[idx] = Some(Instant::now());
                    }
                    last_tx = Instant::now();
                    if !all_dtx {
                        last_speech_audio_tx = last_tx;
                    }
                    if has_audio {
                        stats.audio_tx_frames += 1;
                    }
                }
            }
            Some(outcome) = dec_worker.outcome_rx.recv() => {
                match outcome {
                    VideoDecodeOutcome::Decoded { is_keyframe } => {
                        last_video_rx = Instant::now();
                        if is_keyframe {
                            if remote_camera_off {
                                remote_camera_off = false;
                                if let Some(ref snap) = opts.live_stats
                                    && let Ok(mut s) = snap.lock()
                                {
                                    s.remote_camera_off = false;
                                }
                            }
                            stats.video_rx_keyframes += 1;
                        } else {
                            stats.video_rx_pframes += 1;
                        }
                    }
                    VideoDecodeOutcome::DecodeError => {
                        p_reasm.mark_need_keyframe();
                        if pli_limiter.allow_send()
                            && let Ok(sent) = peer
                                .send_packet(&InnerPacket::Control(ControlMsg::RequestKeyframe))
                                .await
                        {
                            let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                            pacer.consume_audio(wire_bytes);
                            bitrate_ctrl.record_tx(wire_bytes, 0);
                            stats.pli_sent += 1;
                        }
                    }
                }
            }
            Some(pkt) = enc_worker.pkt_rx.recv() => {
                encoder_busy = false;
                if pkt.data.is_empty() || !opts.video_enabled.load(Ordering::Relaxed) {
                    continue;
                }
                if pkt.is_keyframe {
                    let Some(kf) = InFlightKeyframe::try_new(frame_id, &pkt.data, kf_chunk_bytes)
                    else {
                        bitrate_ctrl.record_video_stall();
                        let _ = enc_worker.cmd_tx.send(VideoEncodeCmd::RequestKeyframe);
                        continue;
                    };
                    inflight_kf = Some(kf);
                    stats.video_tx_frames += 1;
                    frame_id = frame_id.wrapping_add(1);
                } else {
                    let max_chunk = if audio_in_dtx || max_drain_per_tick > 1 {
                        MediaDatagram::remaining_video_capacity_for(
                            max_datagram_payload,
                            None,
                            false,
                        )
                    } else {
                        MediaDatagram::remaining_video_capacity_for(
                            max_datagram_payload,
                            Some(speech_audio_budget_bytes),
                            true,
                        )
                    };
                    let Some(chunks) = try_chunk_frame(frame_id, &pkt.data, max_chunk) else {
                        bitrate_ctrl.record_video_stall();
                        let _ = enc_worker.cmd_tx.send(VideoEncodeCmd::RequestKeyframe);
                        continue;
                    };
                    for chunk in chunks {
                        p_chunk_queue.push_back(chunk);
                    }
                    stats.video_tx_frames += 1;
                    frame_id = frame_id.wrapping_add(1);
                    if (audio_in_dtx || max_drain_per_tick > 1) && inflight_kf.is_none() {
                        for _ in 0..max_drain_per_tick {
                            let Some(front) = p_chunk_queue.front() else {
                                break;
                            };
                            let est_payload =
                                1 + MediaDatagram::VIDEO_SUBHEADER_BYTES + front.data.len();
                            let est_wire = WirePacer::estimate_datagram_wire_bytes(est_payload);
                            if !pacer.can_send_video(est_wire) {
                                break;
                            }
                            if let Some(chunk) = p_chunk_queue.pop_front() {
                                let video_payload_len = chunk.data.len();
                                let pkt = InnerPacket::Media(MediaDatagram {
                                    seq: 0,
                                    audio: None,
                                    video_chunk: Some(chunk),
                                    video_is_keyframe: false,
                                    keyframe_ack: None,
                                });
                                if let Ok(sent) = peer.send_packet(&pkt).await {
                                    let wire_bytes = WirePacer::estimate_udp_wire_bytes(sent);
                                    let _ = pacer.try_consume_video(wire_bytes);
                                    bitrate_ctrl.record_tx(wire_bytes, video_payload_len);
                                    last_tx = Instant::now();
                                }
                            }
                        }
                    }
                }
            }
            maybe_vid = video_rx.recv() => {
                let Some(mut frame) = maybe_vid else { continue; };
                while let Ok(newer) = video_rx.try_recv() {
                    frame = newer;
                }
                let video_enabled = opts.video_enabled.load(Ordering::Relaxed);
                if !video_enabled {
                    p_chunk_queue.clear();
                    inflight_kf = None;
                    if let Some(ref preview) = opts.local_preview
                        && let Ok(mut slot) = preview.lock()
                    {
                        *slot = None;
                    }
                    prev_video_enabled = false;
                    continue;
                }
                if !prev_video_enabled {
                    let _ = enc_worker.cmd_tx.send(VideoEncodeCmd::RequestKeyframe);
                    prev_video_enabled = true;
                }
                if let Some(ref preview) = opts.local_preview
                    && let Ok(mut slot) = preview.lock()
                {
                    *slot = Some(frame.clone());
                }
                if inflight_kf.is_some() || encoder_busy {
                    continue;
                }
                if !p_chunk_queue.is_empty() {
                    bitrate_ctrl.record_video_stall();
                    continue;
                }
                let ts_us = call_start.elapsed().as_micros() as i64;
                if enc_worker
                    .cmd_tx
                    .send(VideoEncodeCmd::Frame {
                        frame,
                        timestamp_us: ts_us,
                    })
                    .is_ok()
                {
                    encoder_busy = true;
                }
            }
        }
    }

    enc_worker.shutdown();
    dec_worker.shutdown();
    peer.send_bye().await;
    stats.measured_kbps = pacer.measured_kbps();
    stats.playback_frames = audio.playback_count.load(Ordering::Relaxed);
    stats.displayed_frames = ui.displayed_frames.load(Ordering::Relaxed);
    Ok(stats)
}

fn parse_param_overrides(raw: &[String]) -> Vec<(String, f32)> {
    raw.iter()
        .map(|s| {
            let (k, v) = s
                .split_once('=')
                .unwrap_or_else(|| panic!("invalid --param '{s}', expected key=value"));
            let val: f32 = v
                .parse()
                .unwrap_or_else(|_| panic!("invalid float value in --param '{s}'"));
            (k.to_owned(), val)
        })
        .collect()
}

fn bench_y4m_clips(
    paths: &[PathBuf],
    fps: u32,
    seconds: u32,
    target_bps: u64,
    extra: &[(String, f32)],
    buffer_ms: u32,
    noise_sigma: f64,
    denoise: bool,
) {
    let fps = fps.max(1);
    let total_frames = (fps * seconds) as usize;
    let mut psnr_means = Vec::new();
    let mut ssim_means = Vec::new();
    let mut enc_ms_means = Vec::new();
    let mut kbps_means = Vec::new();

    println!(
        "\n[AV2 Y4M] {}x{} @ {} fps ({}s, target {:.1} kbps, buf {} ms, noise {:.1}, denoise={denoise})",
        DEFAULT_WIDTH,
        DEFAULT_HEIGHT,
        fps,
        seconds,
        target_bps as f64 / 1000.0,
        buffer_ms,
        noise_sigma
    );
    if !extra.is_empty() {
        let joined: Vec<String> = extra.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("  Params: {}", joined.join(", "));
    }

    for path in paths {
        let (src_frames, fps_num, fps_den) =
            testclip::load_y4m(path).unwrap_or_else(|e| panic!("failed to load {path:?}: {e}"));
        let src_fps = fps_num as f64 / fps_den as f64;
        let cropped: Vec<Yuv420Frame> = src_frames
            .iter()
            .map(|f| testclip::center_crop(f, DEFAULT_WIDTH, DEFAULT_HEIGHT))
            .collect();
        let n_src = cropped.len();
        let period = if n_src > 1 { 2 * (n_src - 1) } else { 1 };

        let mut enc = Av2Encoder::new_with_params(
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            fps,
            target_bps,
            42,
            extra,
            buffer_ms,
        )
        .unwrap_or_else(|e| panic!("AV2 encoder init failed: {e}"));
        let mut dec = Av2Decoder::new();

        let mut i_count = 0usize;
        let mut p_sizes = Vec::new();
        let mut enc_ms = Vec::with_capacity(total_frames);
        let mut psnrs = Vec::with_capacity(total_frames);
        let mut ssims = Vec::with_capacity(total_frames);
        let mut total_bytes = 0usize;
        let mut skipped = 0usize;
        let mut denoiser = TemporalDenoiser::new();

        for i in 0..total_frames {
            let raw_idx = (i as f64 * src_fps / fps as f64).floor() as usize;
            let phase = raw_idx % period;
            let clip_idx = if phase < n_src {
                phase
            } else {
                period - phase
            };
            let clean = &cropped[clip_idx];
            let mut input = if noise_sigma > 0.0 {
                testclip::add_noise(clean, noise_sigma, 0x1234_5678 + i as u64)
            } else {
                clean.clone()
            };
            if denoise {
                denoiser.process(&mut input);
            }

            let ts_us = ((i as u64) * 1_000_000 / fps as u64) as i64;
            let t0 = Instant::now();
            let pkt = enc.encode_at(&input, ts_us).expect("AV2 encode_at failed");
            enc_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            if pkt.data.is_empty() {
                skipped += 1;
                continue;
            }
            total_bytes += pkt.data.len();
            if pkt.is_keyframe {
                i_count += 1;
            } else {
                p_sizes.push(pkt.data.len());
            }

            let recon = dec.decode(&pkt.data).expect("AV2 decode failed");
            psnrs.push(clean.psnr_y(&recon));
            ssims.push(testclip::ssim_y(clean, &recon));
        }

        let achieved_kbps = (total_bytes as f64 * 8.0) / seconds as f64 / 1000.0;
        let avg_f64 = |v: &[f64]| {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f64>() / v.len() as f64
            }
        };
        let avg_p = if p_sizes.is_empty() {
            0.0
        } else {
            p_sizes.iter().sum::<usize>() as f64 / p_sizes.len() as f64
        };
        let max_p = p_sizes.iter().copied().max().unwrap_or(0);
        let avg_enc = avg_f64(&enc_ms);
        let max_enc = enc_ms.iter().copied().fold(0.0_f64, f64::max);
        let avg_psnr = avg_f64(&psnrs);
        let avg_ssim = avg_f64(&ssims);

        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("clip.y4m");
        println!(
            "  {name:28} | {achieved_kbps:5.2} kbps | I={i_count} P={} (avg {avg_p:5.0} B, max {max_p:4} B, skip {skipped}) | PSNR {avg_psnr:5.2} dB | SSIM {avg_ssim:.4} | enc {avg_enc:5.2}/{max_enc:5.2} ms",
            p_sizes.len()
        );
        psnr_means.push(avg_psnr);
        ssim_means.push(avg_ssim);
        enc_ms_means.push(avg_enc);
        kbps_means.push(achieved_kbps);
    }

    if paths.len() > 1 {
        let n = paths.len() as f64;
        println!(
            "  {:28} | {:5.2} kbps | {:36} | PSNR {:5.2} dB | SSIM {:.4} | enc {:5.2} ms avg",
            "MEAN",
            kbps_means.iter().sum::<f64>() / n,
            "",
            psnr_means.iter().sum::<f64>() / n,
            ssim_means.iter().sum::<f64>() / n,
            enc_ms_means.iter().sum::<f64>() / n,
        );
    }
}

fn run_bench() {
    println!("=== dialupcomm Phase 1 Codec & AEC3 Benchmark ===");
    bench_av2(DEFAULT_WIDTH, DEFAULT_HEIGHT, 5, 10, DEFAULT_BITRATE_BPS);
    bench_av2(DEFAULT_WIDTH, DEFAULT_HEIGHT, 8, 10, DEFAULT_BITRATE_BPS);
    bench_audio();
}

fn main() {
    let cli = Cli::parse();
    match cli.command.unwrap_or(Commands::Gui) {
        Commands::Gui => {
            gui::run_gui().expect("GUI failed");
        }
        Commands::Bench {
            y4m,
            fps,
            seconds,
            bitrate,
            params,
            rc_buffer_ms,
            noise,
            denoise,
            audio_only,
            video_only,
        } => {
            if y4m.is_empty() && !audio_only && !video_only {
                run_bench();
            } else {
                if !audio_only {
                    if y4m.is_empty() {
                        bench_av2(DEFAULT_WIDTH, DEFAULT_HEIGHT, 5, 10, DEFAULT_BITRATE_BPS);
                        bench_av2(DEFAULT_WIDTH, DEFAULT_HEIGHT, 8, 10, DEFAULT_BITRATE_BPS);
                    } else {
                        let extra = parse_param_overrides(&params);
                        bench_y4m_clips(
                            &y4m,
                            fps,
                            seconds,
                            bitrate,
                            &extra,
                            rc_buffer_ms,
                            noise,
                            denoise,
                        );
                    }
                }
                if !video_only {
                    bench_audio();
                }
            }
        }
        Commands::AudioCall {
            listen,
            connect,
            synthetic,
            duration,
        } => {
            let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
            rt.block_on(async move {
                let peer = if let Some(addr) = listen {
                    let (listener, local) = PeerListener::bind(addr).await.expect("bind failed");
                    eprintln!("Listening on {local}...");
                    listener.accept().await.expect("accept failed")
                } else {
                    let addr = connect.expect("connect addr required");
                    eprintln!("Connecting to {addr}...");
                    PeerConnection::connect(addr).await.expect("connect failed")
                };
                let stats = run_audio_call(peer, synthetic, duration)
                    .await
                    .expect("audio-call failed");
                eprintln!(
                    "Call ended: tx={} rx={} plc={} playback={} wire={:.2} kbps",
                    stats.tx_frames,
                    stats.rx_frames,
                    stats.plc_frames,
                    stats.playback_frames,
                    stats.measured_kbps
                );
            });
        }
        Commands::Call {
            listen,
            connect,
            video_device,
            fps,
            tier,
            synthetic,
            headless,
            duration,
        } => {
            let requested_tier = BandwidthTier::from_cli_name(&tier).unwrap_or_else(|| {
                panic!(
                    "invalid --tier '{tier}' (expected one of: 14k, v90, 128k, 512k, 2m, 8m, 50m)"
                )
            });
            let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
            rt.block_on(async move {
                let peer = if let Some(addr) = listen {
                    let (listener, local) = PeerListener::bind(addr).await.expect("bind failed");
                    eprintln!("Listening on {local} (requested tier: {})...", requested_tier.label());
                    listener
                        .accept_with_tier(requested_tier)
                        .await
                        .expect("accept failed")
                } else {
                    let addr = connect.expect("connect addr required");
                    eprintln!("Connecting to {addr} (requested tier: {})...", requested_tier.label());
                    PeerConnection::connect_with_tier(addr, requested_tier)
                        .await
                        .expect("connect failed")
                };
                let neg_profile = peer.negotiated_tier().profile();
                let ui = if headless {
                    spawn_headless_sink()
                } else {
                    let scale = if neg_profile.video_width <= 160 {
                        4
                    } else if neg_profile.video_width <= 320 {
                        2
                    } else {
                        1
                    };
                    let title = format!("dialupcomm ({})", peer.negotiated_tier().label());
                    spawn_video_window(
                        &title,
                        neg_profile.video_width,
                        neg_profile.video_height,
                        scale,
                    )
                    .expect("failed to open video window")
                };
                let opts = CallOptions {
                    camera_path: if synthetic { None } else { Some(video_device) },
                    video_rx: None,
                    mic_source: None,
                    synthetic_audio: synthetic,
                    fps,
                    requested_tier,
                    duration,
                    cancel: Arc::new(AtomicBool::new(false)),
                    audio_muted: Arc::new(AtomicBool::new(false)),
                    video_enabled: Arc::new(AtomicBool::new(true)),
                    live_stats: None,
                    local_preview: None,
                    chat: None,
                };
                let stats = run_video_call(peer, opts, ui).await.expect("call failed");
                eprintln!(
                    "Call ended: tier={} | wire={:.2} kbps | audio tx={} rx={} play={} | video tx={} I={} P={} disp={} | pli tx={} rx={}",
                    stats.negotiated_tier.cli_name(),
                    stats.measured_kbps,
                    stats.audio_tx_frames,
                    stats.audio_rx_frames,
                    stats.playback_frames,
                    stats.video_tx_frames,
                    stats.video_rx_keyframes,
                    stats.video_rx_pframes,
                    stats.displayed_frames,
                    stats.pli_sent,
                    stats.pli_received
                );
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::chunk_p_frame;

    #[test]
    fn av2_roundtrip_and_forced_keyframe() {
        let mut enc = Av2Encoder::new(DEFAULT_WIDTH, DEFAULT_HEIGHT, 5, DEFAULT_BITRATE_BPS, 42)
            .expect("encoder init");
        let mut dec = Av2Decoder::new();

        for i in 0..8 {
            if i == 5 {
                enc.request_keyframe();
            }
            let src = generate_talking_head_frame(DEFAULT_WIDTH, DEFAULT_HEIGHT, i, 5);
            let pkt = enc.encode(&src).expect("encode");
            assert!(!pkt.data.is_empty(), "frame {i} unexpectedly skipped");
            if i == 0 || i == 5 {
                assert!(pkt.is_keyframe, "frame {i} should be a keyframe");
            }
            let recon = dec.decode(&pkt.data).expect("decode");
            assert_eq!(recon.width, DEFAULT_WIDTH);
            assert_eq!(recon.height, DEFAULT_HEIGHT);
            assert!(src.psnr_y(&recon) > 20.0, "unexpectedly low PSNR on frame {i}");
        }
    }

    #[test]
    fn opus_aec3_roundtrip_and_plc() {
        let mut aec = EchoCanceller::new(20).expect("aec3 init");
        let mut enc = AudioEncoder::new(TARGET_OPUS_BITRATE, true).expect("opus enc init");
        let mut dec = AudioDecoder::new().expect("opus dec init");

        let render = vec![0.0f32; FRAME_SAMPLES];
        let capture: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| 0.2 * (TAU * 300.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let mut clean = vec![0.0f32; FRAME_SAMPLES];
        let mut pkt = [0u8; MAX_PACKET_BYTES];
        let mut pcm_out = vec![0.0f32; FRAME_SAMPLES];

        aec.process_frame(&render, &capture, &mut clean).expect("aec3");
        let (n, _) = enc.encode_float(&clean, &mut pkt).expect("encode");
        assert!(n > 0);
        let decoded = dec.decode_float(Some(&pkt[..n]), &mut pcm_out).expect("decode");
        assert_eq!(decoded, FRAME_SAMPLES);

        let plc = dec.decode_float(None, &mut pcm_out).expect("plc decode");
        assert_eq!(plc, FRAME_SAMPLES);
    }

    #[tokio::test]
    async fn noise_loopback_pacer_and_pli_recovery() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let server_fut = async move {
            let peer = listener.accept().await.expect("server accept");
            let mut video_dec = Av2Decoder::new();
            let mut audio_dec = AudioDecoder::new().expect("audio dec");
            let mut p_reasm = VideoReassembler::new();
            let mut kf_reasm = KeyframeReassembler::new();
            let mut pli_limiter = PliRateLimiter::new(Duration::from_millis(2500));

            let mut keyframes_received = 0usize;
            let mut audio_frames_received = 0usize;
            let mut simulated_drop_done = false;
            let mut recovered_after_drop = false;
            let mut pcm_out = vec![0.0f32; FRAME_SAMPLES];

            let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
            while tokio::time::Instant::now() < deadline {
                if keyframes_received >= 2 && recovered_after_drop && audio_frames_received >= 10 {
                    break;
                }
                let Ok(inner) = tokio::time::timeout(Duration::from_millis(500), peer.recv_packet()).await else {
                    continue;
                };
                let Ok(inner) = inner else { break; };
                match inner {
                    InnerPacket::Control(ControlMsg::Bye) => break,
                    InnerPacket::KeyframeChunk(chunk) => {
                        let kf_id = chunk.frame_id;
                        let (mask, maybe_frame) = kf_reasm.push(chunk);
                        if mask != 0 {
                            let _ = peer
                                .send_packet(&InnerPacket::KeyframeAck {
                                    frame_id: kf_id,
                                    received_mask: mask,
                                })
                                .await;
                        }
                        if let Some(bytes) = maybe_frame {
                            let pic = video_dec.decode(&bytes).expect("decode kf");
                            assert_eq!(pic.width, DEFAULT_WIDTH);
                            p_reasm.on_keyframe_received(kf_id);
                            keyframes_received += 1;
                            if simulated_drop_done {
                                recovered_after_drop = true;
                            }
                        }
                    }
                    InnerPacket::Media(dg) => {
                        if let Some(opus_bytes) = dg.audio {
                            let n = audio_dec
                                .decode_float(Some(&opus_bytes), &mut pcm_out)
                                .expect("decode audio");
                            assert_eq!(n, FRAME_SAMPLES);
                            audio_frames_received += 1;
                        }
                        if let Some(chunk) = dg.video_chunk {
                            if !simulated_drop_done && keyframes_received == 1 && chunk.frame_id >= 2
                            {
                                simulated_drop_done = true;
                                continue;
                            }
                            match p_reasm.push(chunk) {
                                ReassembleEvent::Incomplete => {}
                                ReassembleEvent::FrameComplete { data, .. } => {
                                    let _ = video_dec.decode(&data).expect("decode p-frame");
                                }
                                ReassembleEvent::FrameDroppedNeedKeyframe => {
                                    if pli_limiter.allow_send() {
                                        peer.send_packet(&InnerPacket::Control(
                                            ControlMsg::RequestKeyframe,
                                        ))
                                        .await
                                        .expect("send PLI");
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            (keyframes_received, audio_frames_received, recovered_after_drop)
        };

        let client_fut = async move {
            let peer = PeerConnection::connect(addr).await.expect("client connect");
            let mut video_enc = Av2Encoder::new(DEFAULT_WIDTH, DEFAULT_HEIGHT, 5, DEFAULT_BITRATE_BPS, 42)
                .expect("video enc");
            let mut audio_enc = AudioEncoder::new(TARGET_OPUS_BITRATE, true).expect("audio enc");
            let mut pacer = WirePacer::dialup_default();

            let mut seq = 0u16;
            let mut frame_id = 0u16;
            let mut p_chunk_queue: VecDeque<VideoChunk> = VecDeque::new();
            let mut inflight_kf: Option<InFlightKeyframe> = None;
            let mut opus_buf = [0u8; MAX_PACKET_BYTES];
            let mut audio_tick = tokio::time::interval(Duration::from_millis(120));
            let mut video_tick = tokio::time::interval(Duration::from_millis(200));
            let mut arq_tick = tokio::time::interval(Duration::from_millis(40));
            let mut pli_received = false;

            let end = tokio::time::Instant::now() + Duration::from_millis(3500);
            let pcm_tone: Vec<f32> = (0..FRAME_SAMPLES)
                .map(|i| 0.15 * (TAU * 320.0 * i as f32 / SAMPLE_RATE as f32).sin())
                .collect();

            while tokio::time::Instant::now() < end {
                tokio::select! {
                    pkt = peer.recv_packet() => {
                        if let Ok(inner) = pkt {
                            match inner {
                                InnerPacket::Control(ControlMsg::RequestKeyframe) => {
                                    pli_received = true;
                                    p_chunk_queue.clear();
                                    inflight_kf = None;
                                    video_enc.request_keyframe();
                                }
                                InnerPacket::KeyframeAck { frame_id: ack_id, received_mask } => {
                                    if let Some(ref mut kf) = inflight_kf {
                                        kf.apply_ack(ack_id, received_mask);
                                        if kf.is_complete() {
                                            inflight_kf = None;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ = arq_tick.tick() => {
                        if let Some(ref mut kf) = inflight_kf
                            && let Some(idx) = kf.next_chunk_to_send(Duration::from_millis(400))
                        {
                            let est_wire = WirePacer::estimate_datagram_wire_bytes(
                                5 + kf.chunks[idx].data.len(),
                            );
                            if pacer.try_consume_video(est_wire) {
                                let _ = peer
                                    .send_packet(&InnerPacket::KeyframeChunk(kf.chunks[idx].clone()))
                                    .await;
                                kf.last_tx[idx] = Some(Instant::now());
                            }
                        }
                    }
                    _ = video_tick.tick() => {
                        if inflight_kf.is_some() || !p_chunk_queue.is_empty() {
                            continue;
                        }
                        let src = generate_talking_head_frame(DEFAULT_WIDTH, DEFAULT_HEIGHT, frame_id as usize, 5);
                        let pkt = video_enc.encode(&src).expect("video encode");
                        if pkt.data.is_empty() {
                            continue;
                        }
                        if pkt.is_keyframe {
                            inflight_kf = Some(InFlightKeyframe::new(frame_id, &pkt.data, 300));
                            frame_id = frame_id.wrapping_add(1);
                        } else {
                            let max_chunk = MediaDatagram::remaining_video_capacity(Some(62), false).min(300);
                            for chunk in chunk_p_frame(frame_id, &pkt.data, max_chunk) {
                                p_chunk_queue.push_back(chunk);
                            }
                            frame_id = frame_id.wrapping_add(1);
                        }
                    }
                    _ = audio_tick.tick() => {
                        let (n, _) = audio_enc.encode_float(&pcm_tone, &mut opus_buf).expect("audio encode");
                        let audio_bytes = opus_buf[..n].to_vec();
                        let video_chunk = if inflight_kf.is_none()
                            && audio_bytes.len() <= u8::MAX as usize
                            && let Some(front) = p_chunk_queue.front()
                        {
                            let est_payload = 1 + 2 + 1 + audio_bytes.len() + MediaDatagram::VIDEO_SUBHEADER_BYTES + front.data.len();
                            let est_wire = WirePacer::estimate_datagram_wire_bytes(est_payload);
                            if est_payload <= protocol::MAX_DATAGRAM_PAYLOAD
                                && pacer.can_send_video(est_wire)
                            {
                                p_chunk_queue.pop_front()
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let pkt = InnerPacket::Media(MediaDatagram {
                            seq,
                            audio: Some(audio_bytes),
                            video_chunk,
                            video_is_keyframe: false,
                            keyframe_ack: None,
                        });
                        seq = seq.wrapping_add(1);
                        let sent = peer.send_packet(&pkt).await.expect("send packet");
                        pacer.consume_audio(WirePacer::estimate_udp_wire_bytes(sent));
                    }
                }
            }

            peer.send_bye().await;
            (pli_received, pacer.measured_kbps())
        };

        let ((keyframes, audio_frames, recovered), (pli_received, measured_kbps)) =
            tokio::join!(server_fut, client_fut);

        assert!(pli_received, "sender should have received PLI after simulated drop");
        assert!(keyframes >= 2, "expected initial + recovery keyframes, got {keyframes}");
        assert!(recovered, "receiver did not decode recovery keyframe after drop");
        assert!(audio_frames >= 10, "expected audio frames, got {audio_frames}");
        assert!(
            measured_kbps <= 28.0,
            "measured wire rate {measured_kbps:.2} kbps exceeded 28.0 kbps cap"
        );
    }

    #[tokio::test]
    async fn full_duplex_audio_call_loopback() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let server = async move {
            let peer = listener.accept().await.expect("server accept");
            run_audio_call(peer, true, Some(3))
                .await
                .expect("server audio call")
        };
        let client = async move {
            let peer = PeerConnection::connect(addr).await.expect("client connect");
            run_audio_call(peer, true, Some(3))
                .await
                .expect("client audio call")
        };

        let (s, c) = tokio::join!(server, client);

        assert!(s.tx_frames >= 14 && c.tx_frames >= 14, "expected >=14 tx frames, got s={} c={}", s.tx_frames, c.tx_frames);
        assert!(s.rx_frames >= 12 && c.rx_frames >= 12, "expected >=12 rx frames, got s={} c={}", s.rx_frames, c.rx_frames);
        assert!(s.playback_frames >= 17 && c.playback_frames >= 17, "expected >=17 playback frames, got s={} c={}", s.playback_frames, c.playback_frames);
        assert!(s.measured_kbps <= 13.5, "server voice-only rate {:.2} kbps exceeded 13.5 kbps", s.measured_kbps);
        assert!(c.measured_kbps <= 13.5, "client voice-only rate {:.2} kbps exceeded 13.5 kbps", c.measured_kbps);
    }

    #[test]
    fn inflight_keyframe_try_new_rejects_oversized_payload() {
        let oversized = vec![0xabu8; 256 * 300];
        assert!(InFlightKeyframe::try_new(7, &oversized, 300).is_none());
        let ok = vec![0xabu8; 3 * 300];
        let kf = InFlightKeyframe::try_new(7, &ok, 300).expect("fits in 3 chunks");
        assert_eq!(kf.chunks.len(), 3);
        assert!(!kf.is_stale(Duration::from_secs(6)));
    }

    #[tokio::test]
    async fn full_duplex_video_call_loopback() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let server = async move {
            let peer = listener.accept().await.expect("server accept");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 5,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(4),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("server video call")
        };
        let client = async move {
            let peer = PeerConnection::connect(addr).await.expect("client connect");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 5,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(4),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("client video call")
        };

        let (s, c) = tokio::join!(server, client);

        assert!(s.video_rx_keyframes >= 1 && c.video_rx_keyframes >= 1, "expected >=1 keyframe each, got s={} c={}", s.video_rx_keyframes, c.video_rx_keyframes);
        assert!(s.displayed_frames >= 5 && c.displayed_frames >= 5, "expected >=5 displayed frames each, got s={} c={}", s.displayed_frames, c.displayed_frames);
        assert!(s.playback_frames >= 20 && c.playback_frames >= 20, "expected >=20 playback frames each, got s={} c={}", s.playback_frames, c.playback_frames);
        assert!(s.measured_kbps <= 28.0, "server wire rate {:.2} kbps exceeded 28.0 kbps", s.measured_kbps);
        assert!(c.measured_kbps <= 28.0, "client wire rate {:.2} kbps exceeded 28.0 kbps", c.measured_kbps);
    }

    #[tokio::test]
    async fn mute_and_camera_off_suppress_media() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let last_server_frame = Arc::new(Mutex::new(None::<Yuv420Frame>));
        let last_server_frame_rx = Arc::clone(&last_server_frame);
        let server_stats = Arc::new(Mutex::new(LiveCallSnapshot::default()));
        let server_stats_bg = Arc::clone(&server_stats);

        let server = async move {
            let peer = listener.accept().await.expect("server accept");
            let (frame_tx, mut frame_rx) = tokio::sync::mpsc::channel::<Yuv420Frame>(8);
            let displayed_frames = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let displayed_task = Arc::clone(&displayed_frames);
            tokio::spawn(async move {
                while let Some(frame) = frame_rx.recv().await {
                    *last_server_frame_rx.lock().unwrap() = Some(frame);
                    displayed_task.fetch_add(1, Ordering::Relaxed);
                }
            });
            let sink = VideoWindowHandle {
                frame_tx,
                closed: Arc::new(AtomicBool::new(false)),
                displayed_frames,
            };
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 5,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: Some(server_stats_bg),
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, sink)
                .await
                .expect("server video call")
        };
        let client = async move {
            let peer = PeerConnection::connect(addr).await.expect("client connect");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 5,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(true)),
                video_enabled: Arc::new(AtomicBool::new(false)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("client video call")
        };

        let (_s, c) = tokio::join!(server, client);

        let frame = last_server_frame
            .lock()
            .unwrap()
            .clone()
            .expect("server should receive black frame when remote camera is off");
        assert_eq!(frame.width, DEFAULT_WIDTH);
        assert_eq!(frame.height, DEFAULT_HEIGHT);
        let y_len = DEFAULT_WIDTH * DEFAULT_HEIGHT;
        assert!(
            frame.y_plane().iter().all(|&v| v == 0),
            "expected black luma plane (all 0)"
        );
        assert!(
            frame.data[y_len..].iter().all(|&v| v == 128),
            "expected neutral chroma planes (all 128)"
        );
        assert_eq!(
            c.video_tx_frames, 0,
            "camera-off peer should not transmit video frames, got {}",
            c.video_tx_frames
        );
        let snap = server_stats.lock().unwrap().clone();
        assert!(
            snap.remote_audio_muted,
            "server should know remote peer muted microphone"
        );
        assert!(
            snap.remote_camera_off,
            "server should know remote peer turned off camera"
        );
        assert!(
            c.measured_kbps <= 4.0,
            "muted+camera-off wire rate {:.2} kbps exceeded 4.0 kbps",
            c.measured_kbps
        );
    }

    #[tokio::test]
    async fn full_duplex_chat_delivery_over_video_call() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let (s_out_tx, s_out_rx) = tokio::sync::mpsc::channel::<(u32, String)>(8);
        let (s_evt_tx, mut s_evt_rx) = tokio::sync::mpsc::channel::<chat::ChatEvent>(8);
        let (c_out_tx, c_out_rx) = tokio::sync::mpsc::channel::<(u32, String)>(8);
        let (c_evt_tx, mut c_evt_rx) = tokio::sync::mpsc::channel::<chat::ChatEvent>(8);

        s_out_tx.send((1, "hello from host".into())).await.unwrap();
        c_out_tx.send((1, "hello from guest".into())).await.unwrap();

        let server = async move {
            let peer = listener.accept().await.expect("server accept");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 5,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: Some(chat::ChatChannels {
                    outbound_rx: s_out_rx,
                    event_tx: s_evt_tx,
                }),
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("server video call")
        };
        let client = async move {
            let peer = PeerConnection::connect(addr).await.expect("client connect");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 5,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: Some(chat::ChatChannels {
                    outbound_rx: c_out_rx,
                    event_tx: c_evt_tx,
                }),
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("client video call")
        };

        let (s, c) = tokio::join!(server, client);

        let mut s_events = Vec::new();
        while let Ok(ev) = s_evt_rx.try_recv() {
            s_events.push(ev);
        }
        let mut c_events = Vec::new();
        while let Ok(ev) = c_evt_rx.try_recv() {
            c_events.push(ev);
        }

        assert!(s_events.contains(&chat::ChatEvent::Incoming {
            msg_id: 1,
            text: "hello from guest".into(),
        }));
        assert!(s_events.contains(&chat::ChatEvent::Delivered(1)));
        assert!(c_events.contains(&chat::ChatEvent::Incoming {
            msg_id: 1,
            text: "hello from host".into(),
        }));
        assert!(c_events.contains(&chat::ChatEvent::Delivered(1)));
        assert!(
            s.measured_kbps <= 28.0 && c.measured_kbps <= 28.0,
            "wire rate exceeded 28.0 kbps: s={:.2} c={:.2}",
            s.measured_kbps,
            c.measured_kbps
        );
    }

    #[tokio::test]
    async fn tier_negotiation_uses_lowest_tier_in_video_call() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let server = async move {
            let peer = listener
                .accept_with_tier(BandwidthTier::Broadband2m)
                .await
                .expect("server accept");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 24,
                requested_tier: BandwidthTier::Broadband2m,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("server video call")
        };
        let client = async move {
            let peer = PeerConnection::connect_with_tier(addr, BandwidthTier::V90Dialup)
                .await
                .expect("client connect");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 6,
                requested_tier: BandwidthTier::V90Dialup,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("client video call")
        };

        let (s, c) = tokio::join!(server, client);
        assert_eq!(s.negotiated_tier, BandwidthTier::V90Dialup);
        assert_eq!(c.negotiated_tier, BandwidthTier::V90Dialup);
        assert!(s.video_rx_keyframes >= 1 && c.video_rx_keyframes >= 1);
        assert!(
            s.measured_kbps <= 28.0 && c.measured_kbps <= 28.0,
            "negotiated V.90 wire rate exceeded 28.0 kbps: s={:.2} c={:.2}",
            s.measured_kbps,
            c.measured_kbps
        );
    }

    #[tokio::test]
    async fn higher_tier_video_call_loopback() {
        let (listener, addr) = PeerListener::bind("127.0.0.1:0".parse().unwrap())
            .await
            .unwrap();

        let server = async move {
            let peer = listener
                .accept_with_tier(BandwidthTier::Isdn128k)
                .await
                .expect("server accept");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 10,
                requested_tier: BandwidthTier::Isdn128k,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("server video call")
        };
        let client = async move {
            let peer = PeerConnection::connect_with_tier(addr, BandwidthTier::Isdn128k)
                .await
                .expect("client connect");
            let opts = CallOptions {
                camera_path: None,
                video_rx: None,
                mic_source: None,
                synthetic_audio: true,
                fps: 10,
                requested_tier: BandwidthTier::Isdn128k,
                duration: Some(3),
                cancel: Arc::new(AtomicBool::new(false)),
                audio_muted: Arc::new(AtomicBool::new(false)),
                video_enabled: Arc::new(AtomicBool::new(true)),
                live_stats: None,
                local_preview: None,
                chat: None,
            };
            run_video_call(peer, opts, spawn_headless_sink())
                .await
                .expect("client video call")
        };

        let (s, c) = tokio::join!(server, client);
        assert_eq!(s.negotiated_tier, BandwidthTier::Isdn128k);
        assert_eq!(c.negotiated_tier, BandwidthTier::Isdn128k);
        assert!(
            s.video_rx_keyframes >= 1 && c.video_rx_keyframes >= 1,
            "expected >=1 keyframe each on 128k, got s={} c={}",
            s.video_rx_keyframes,
            c.video_rx_keyframes
        );
        assert!(
            s.displayed_frames >= 5 && c.displayed_frames >= 5,
            "expected >=5 displayed frames each on 128k, got s={} c={}",
            s.displayed_frames,
            c.displayed_frames
        );
        assert!(
            s.measured_kbps <= 135.0 && c.measured_kbps <= 135.0,
            "128k wire rate exceeded 135.0 kbps: s={:.2} c={:.2}",
            s.measured_kbps,
            c.measured_kbps
        );
    }
}
