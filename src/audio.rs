use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::TAU;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use opus2::{
    Application, Bandwidth, Bitrate, Channels, Decoder as OpusDecoder, Encoder as OpusEncoder,
    FrameSize,
};
use pulseaudio::{AsPlaybackSource, Client as PulseClient, PlaybackStream, RecordStream, protocol as pa};
use tokio::sync::mpsc;

use crate::tier::AudioTierConfig;

pub const SAMPLE_RATE: u32 = 16_000;
/// 60 ms Opus sub-frame at 16 kHz mono = 960 samples.
pub const OPUS_FRAME_SAMPLES: usize = (SAMPLE_RATE as usize * 60) / 1000;
/// 120 ms packet frame (2 × 60 ms Opus frames = 12 × 10 ms AEC3 sub-frames) = 1920 samples.
pub const FRAME_SAMPLES: usize = OPUS_FRAME_SAMPLES * 2;
pub const TARGET_OPUS_BITRATE: i32 = 9_000;
pub const MAX_PACKET_BYTES: usize = 512;

/// Pure-Rust WebRTC AEC3 + HPF + NS + AGC2 pipeline operating on 10 ms sub-frames
/// bundled inside call packets (16 kHz–48 kHz mono).
pub struct EchoCanceller {
    pipeline: LinearPipeline,
    aec_subframe_samples: usize,
    scratch: Vec<f32>,
}

impl EchoCanceller {
    pub fn new(initial_delay_ms: i32) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_rate(SAMPLE_RATE, initial_delay_ms)
    }

    pub fn new_with_rate(
        sample_rate: u32,
        initial_delay_ms: i32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let format = AudioFormat::ten_ms(sample_rate, 1);
        let aec_subframe_samples = (sample_rate / 100) as usize;
        let pipeline = linear::builder(format, format)
            .initial_delay_ms(initial_delay_ms)
            .enable_high_pass_filter(true)
            .enable_noise_suppression(true)
            .enable_gain_controller2(true)
            .build()?;
        Ok(Self {
            pipeline,
            aec_subframe_samples,
            scratch: vec![0.0; aec_subframe_samples],
        })
    }

    /// Processes a packet frame (`render` = far-end speaker audio, `capture` = mic audio)
    /// in 10 ms AEC3 sub-frames, writing echo-cancelled output to `out`.
    pub fn process_frame(
        &mut self,
        render: &[f32],
        capture: &[f32],
        out: &mut [f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(render.len(), capture.len());
        assert_eq!(render.len(), out.len());
        assert_eq!(render.len() % self.aec_subframe_samples, 0);

        let sub = self.aec_subframe_samples;
        for chunk in 0..(render.len() / sub) {
            let start = chunk * sub;
            let end = start + sub;
            self.pipeline.handle_render_frame(&render[start..end])?;
            let produced = self
                .pipeline
                .process_capture_frame(&capture[start..end], &mut self.scratch)?;
            if produced {
                out[start..end].copy_from_slice(&self.scratch);
            } else {
                out[start..end].fill(0.0);
            }
        }
        Ok(())
    }
}

const SILENCE_GATE_RMS: f32 = 0.003;

fn rms_f32(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
}

fn opus_frame_size(subframe_ms: u32) -> FrameSize {
    match subframe_ms {
        20 => FrameSize::Ms20,
        40 => FrameSize::Ms40,
        _ => FrameSize::Ms60,
    }
}

/// Pure-Rust Opus encoder (`opus2` with `backend-mousiki`), supporting both the tuned V.90
/// dialup layout (16 kHz mono, 2 × 60 ms @ 9 kbps wideband) and higher-tier single-frame packets.
pub struct AudioEncoder {
    encoder: OpusEncoder,
    subframe_samples: usize,
    subframes_per_packet: usize,
    sub_a: [u8; 255],
    sub_b: [u8; 255],
    zeros: Vec<f32>,
}

impl AudioEncoder {
    pub fn new(bitrate_bps: i32, dtx: bool) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_config(
            AudioTierConfig {
                sample_rate: SAMPLE_RATE,
                bitrate_bps,
                bandwidth: Bandwidth::Wideband,
                subframe_ms: 60,
                subframes_per_packet: 2,
            },
            dtx,
        )
    }

    pub fn new_with_config(
        cfg: AudioTierConfig,
        dtx: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut encoder = OpusEncoder::new(cfg.sample_rate, Channels::Mono, Application::Voip)?;
        encoder.set_bitrate(Bitrate::Bits(cfg.bitrate_bps))?;
        encoder.set_vbr(true)?;
        encoder.set_vbr_constraint(true)?;
        encoder.set_dtx(dtx)?;
        encoder.set_expert_frame_duration(opus_frame_size(cfg.subframe_ms))?;
        encoder.set_max_bandwidth(cfg.bandwidth)?;
        encoder.set_complexity(10)?;
        let subframe_samples = cfg.subframe_samples();
        Ok(Self {
            encoder,
            subframe_samples,
            subframes_per_packet: cfg.subframes_per_packet,
            sub_a: [0u8; 255],
            sub_b: [0u8; 255],
            zeros: vec![0.0; subframe_samples],
        })
    }

    pub fn bandwidth(&mut self) -> Result<Bandwidth, Box<dyn std::error::Error>> {
        Ok(self.encoder.get_bandwidth()?)
    }

    /// Encodes one packet frame.
    /// - `subframes_per_packet == 2`: packs as `[len0: u8][opus0][opus1]`.
    /// - `subframes_per_packet == 1`: writes raw single Opus frame with no length prefix.
    /// Returns `(total_bytes, all_dtx)` so callers can suppress silent UDP packets.
    pub fn encode_float(
        &mut self,
        pcm: &[f32],
        out: &mut [u8],
    ) -> Result<(usize, bool), Box<dyn std::error::Error>> {
        let sub = self.subframe_samples;
        assert_eq!(pcm.len(), sub * self.subframes_per_packet);

        if self.subframes_per_packet == 1 {
            let input = if rms_f32(&pcm[..sub]) < SILENCE_GATE_RMS {
                &self.zeros[..]
            } else {
                &pcm[..sub]
            };
            let n = self.encoder.encode_float(input, out)?;
            let dtx = self.encoder.get_in_dtx().unwrap_or(false) || n <= 2;
            return Ok((n, dtx));
        }

        let in0 = if rms_f32(&pcm[..sub]) < SILENCE_GATE_RMS {
            &self.zeros[..]
        } else {
            &pcm[..sub]
        };
        let n0 = self.encoder.encode_float(in0, &mut self.sub_a)?;
        let dtx0 = self.encoder.get_in_dtx().unwrap_or(false) || n0 <= 2;

        let in1 = if rms_f32(&pcm[sub..]) < SILENCE_GATE_RMS {
            &self.zeros[..]
        } else {
            &pcm[sub..]
        };
        let n1 = self.encoder.encode_float(in1, &mut self.sub_b)?;
        let dtx1 = self.encoder.get_in_dtx().unwrap_or(false) || n1 <= 2;

        let total = 1 + n0 + n1;
        if n0 > u8::MAX as usize || total > out.len() {
            return Err("opus packed frame too large".into());
        }
        out[0] = n0 as u8;
        out[1..1 + n0].copy_from_slice(&self.sub_a[..n0]);
        out[1 + n0..total].copy_from_slice(&self.sub_b[..n1]);
        Ok((total, dtx0 && dtx1))
    }
}

/// Pure-Rust Opus decoder with packet-loss concealment (PLC) matching `AudioEncoder`.
pub struct AudioDecoder {
    decoder: OpusDecoder,
    subframe_samples: usize,
    subframes_per_packet: usize,
}

impl AudioDecoder {
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_config(AudioTierConfig {
            sample_rate: SAMPLE_RATE,
            bitrate_bps: TARGET_OPUS_BITRATE,
            bandwidth: Bandwidth::Wideband,
            subframe_ms: 60,
            subframes_per_packet: 2,
        })
    }

    pub fn new_with_config(cfg: AudioTierConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let decoder = OpusDecoder::new(cfg.sample_rate, Channels::Mono)?;
        Ok(Self {
            decoder,
            subframe_samples: cfg.subframe_samples(),
            subframes_per_packet: cfg.subframes_per_packet,
        })
    }

    /// Pass `Some(bytes)` for normal decode, or `None` for Opus PLC.
    pub fn decode_float(
        &mut self,
        packet: Option<&[u8]>,
        out: &mut [f32],
    ) -> Result<usize, Box<dyn std::error::Error>> {
        let sub = self.subframe_samples;
        assert_eq!(out.len(), sub * self.subframes_per_packet);

        if self.subframes_per_packet == 1 {
            let input = packet.unwrap_or(&[]);
            return Ok(self.decoder.decode_float(input, out, false)?);
        }

        match packet {
            Some(bytes) if !bytes.is_empty() => {
                let len0 = bytes[0] as usize;
                if 1 + len0 <= bytes.len() {
                    let s0 = &bytes[1..1 + len0];
                    let s1 = &bytes[1 + len0..];
                    let n0 = self
                        .decoder
                        .decode_float(s0, &mut out[..sub], false)?;
                    let n1 = self
                        .decoder
                        .decode_float(s1, &mut out[sub..], false)?;
                    return Ok(n0 + n1);
                }
            }
            _ => {}
        }
        let n0 = self.decoder.decode_float(&[], &mut out[..sub], false)?;
        let n1 = self.decoder.decode_float(&[], &mut out[sub..], false)?;
        Ok(n0 + n1)
    }
}

/// Ordered sequence-number jitter buffer for 120 ms (2 × 60 ms) Opus packets.
/// Adaptive default: starts at 1 packet (120 ms) on clean links and grows up to 2 (240 ms)
/// on loss/reordering.
pub struct JitterBuffer {
    min_target_frames: usize,
    target_frames: usize,
    max_target_frames: usize,
    max_frames: usize,
    shrink_after_clean_pops: usize,
    packets: BTreeMap<i32, Vec<u8>>,
    next_seq: Option<u16>,
    last_pushed_seq: Option<u16>,
    primed: bool,
    consecutive_misses: usize,
    clean_pops: usize,
}

impl JitterBuffer {
    pub const DEFAULT_MAX_FRAMES: usize = 6;
    const REBUFFER_AFTER_MISSES: usize = 4;
    const SHRINK_AFTER_CLEAN_POPS: usize = 33; // ~4 s of clean packets @ 120 ms

    #[cfg(test)]
    pub fn new(target_frames: usize, max_frames: usize) -> Self {
        assert!(target_frames >= 1);
        assert!(max_frames >= target_frames);
        Self {
            min_target_frames: target_frames,
            target_frames,
            max_target_frames: target_frames,
            max_frames,
            shrink_after_clean_pops: Self::SHRINK_AFTER_CLEAN_POPS,
            packets: BTreeMap::new(),
            next_seq: None,
            last_pushed_seq: None,
            primed: false,
            consecutive_misses: 0,
            clean_pops: 0,
        }
    }

    pub fn dialup_default() -> Self {
        Self::for_packet_ms(120)
    }

    pub fn for_packet_ms(packet_ms: u32) -> Self {
        let (min_target, max_target, max_frames, shrink_after) = match packet_ms {
            0..=25 => (2, 5, 16, 200),
            26..=45 => (1, 3, 10, 100),
            46..=80 => (1, 3, 8, 66),
            _ => (1, 2, Self::DEFAULT_MAX_FRAMES, Self::SHRINK_AFTER_CLEAN_POPS),
        };
        Self {
            min_target_frames: min_target,
            target_frames: min_target,
            max_target_frames: max_target,
            max_frames,
            shrink_after_clean_pops: shrink_after,
            packets: BTreeMap::new(),
            next_seq: None,
            last_pushed_seq: None,
            primed: false,
            consecutive_misses: 0,
            clean_pops: 0,
        }
    }

    pub fn ready_to_prime(&self) -> bool {
        !self.primed && self.packets.len() >= self.target_frames
    }

    #[cfg(test)]
    pub fn target_frames(&self) -> usize {
        self.target_frames
    }

    /// Maps `seq` to a signed offset relative to `base` (handling `u16` wraparound).
    fn seq_offset(base: u16, seq: u16) -> i32 {
        seq.wrapping_sub(base) as i16 as i32
    }

    /// Re-bases all stored keys around a new `next_seq`.
    fn rebase(&mut self, new_base: u16) {
        let old_base = match self.next_seq {
            Some(b) => b,
            None => {
                self.next_seq = Some(new_base);
                return;
            }
        };
        let shift = Self::seq_offset(new_base, old_base);
        let old = std::mem::take(&mut self.packets);
        for (k, v) in old {
            let nk = k + shift;
            if nk >= 0 {
                self.packets.insert(nk, v);
            }
        }
        self.next_seq = Some(new_base);
    }

    pub fn push(&mut self, seq: u16, packet: Vec<u8>) {
        if let Some(prev) = self.last_pushed_seq
            && Self::seq_offset(prev, seq) < 0
        {
            self.clean_pops = 0;
            self.target_frames = (self.target_frames + 1).min(self.max_target_frames);
        }
        self.last_pushed_seq = Some(seq);

        let base = match self.next_seq {
            Some(b) => b,
            None => {
                self.next_seq = Some(seq);
                seq
            }
        };

        let offset = Self::seq_offset(base, seq);
        if offset < 0 {
            // Already played or too old.
            if !self.primed {
                // Before priming starts, allow earlier in-flight packet to become the new head.
                self.rebase(seq);
                self.packets.insert(0, packet);
            }
            return;
        }

        self.packets.insert(offset, packet);

        // Trim oldest packets if buffer exceeds max_frames to keep latency bounded.
        while self.packets.len() > self.max_frames {
            if let Some(&first_key) = self.packets.keys().next() {
                if first_key == 0 {
                    self.packets.remove(&0);
                    self.rebase(self.next_seq.unwrap().wrapping_add(1));
                } else {
                    self.rebase(self.next_seq.unwrap().wrapping_add(first_key as u16));
                }
            }
        }
    }

    /// Pops the next 120 ms Opus frame, or returns `None` when waiting to prime or on loss (use PLC).
    pub fn pop(&mut self) -> Option<Vec<u8>> {
        if !self.primed {
            if self.packets.len() < self.target_frames {
                return None;
            }
            self.primed = true;
            self.consecutive_misses = 0;
            // Align head to the earliest buffered packet so we don't emit initial PLC silence.
            if let Some(&first_key) = self.packets.keys().next()
                && first_key > 0
            {
                self.rebase(self.next_seq.unwrap().wrapping_add(first_key as u16));
            }
        }

        let head = self.packets.remove(&0);
        let next = self.next_seq.unwrap().wrapping_add(1);
        self.rebase(next);

        match head {
            Some(pkt) => {
                self.consecutive_misses = 0;
                self.clean_pops += 1;
                if self.clean_pops >= self.shrink_after_clean_pops
                    && self.target_frames > self.min_target_frames
                {
                    self.target_frames -= 1;
                    self.clean_pops = 0;
                }
                Some(pkt)
            }
            None => {
                self.consecutive_misses += 1;
                self.clean_pops = 0;
                if self.target_frames < self.max_target_frames {
                    self.target_frames += 1;
                }
                if self.packets.is_empty() && self.consecutive_misses >= Self::REBUFFER_AFTER_MISSES {
                    self.primed = false;
                    self.consecutive_misses = 0;
                }
                None
            }
        }
    }

    pub fn len(&self) -> usize {
        self.packets.len()
    }

    pub fn is_primed(&self) -> bool {
        self.primed
    }
}

/// Active audio I/O handles exchanging 120 ms (`FRAME_SAMPLES`) 16 kHz mono `f32` frames.
pub struct AudioHandles {
    pub capture_rx: mpsc::Receiver<Vec<f32>>,
    pub playback_tx: mpsc::Sender<Vec<f32>>,
    pub playback_count: Arc<AtomicUsize>,
    _keepalive: Option<(PlaybackStream, RecordStream)>,
}

/// Spawns synthetic 16 kHz mono audio (alternating 2 s speech-band tone / 2 s silence for DTX testing).
pub fn spawn_synthetic_audio() -> AudioHandles {
    spawn_synthetic_audio_with_config(AudioTierConfig {
        sample_rate: SAMPLE_RATE,
        bitrate_bps: TARGET_OPUS_BITRATE,
        bandwidth: Bandwidth::Wideband,
        subframe_ms: 60,
        subframes_per_packet: 2,
    })
}

/// Spawns synthetic mono audio matching the tier's sample rate and packet duration.
pub fn spawn_synthetic_audio_with_config(cfg: AudioTierConfig) -> AudioHandles {
    let (capture_tx, capture_rx) = mpsc::channel::<Vec<f32>>(8);
    let (playback_tx, mut playback_rx) = mpsc::channel::<Vec<f32>>(8);
    let playback_count = Arc::new(AtomicUsize::new(0));
    let playback_count_sink = Arc::clone(&playback_count);
    let frame_samples = cfg.packet_samples();
    let packet_ms = cfg.packet_ms();
    let sample_rate = cfg.sample_rate;
    let active_toggle_frames = (2_000 / packet_ms).max(1) as usize;

    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(packet_ms as u64));
        let mut sample_idx = 0usize;
        let mut frame_idx = 0usize;
        loop {
            tick.tick().await;
            let active = (frame_idx / active_toggle_frames).is_multiple_of(2);
            let mut frame = vec![0.0f32; frame_samples];
            for sample in &mut frame {
                if active {
                    let t = sample_idx as f32 / sample_rate as f32;
                    *sample = 0.22 * (TAU * 280.0 * t).sin() * (0.6 + 0.4 * (TAU * 3.5 * t).sin());
                }
                sample_idx += 1;
            }
            frame_idx += 1;
            if capture_tx.send(frame).await.is_err() {
                break;
            }
        }
    });

    tokio::spawn(async move {
        while playback_rx.recv().await.is_some() {
            playback_count_sink.fetch_add(1, Ordering::Relaxed);
        }
    });

    AudioHandles {
        capture_rx,
        playback_tx,
        playback_count,
        _keepalive: None,
    }
}

/// Selectable microphone option for the GUI lobby dropdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicDevice {
    /// PulseAudio source name, or `None` for the system default source.
    pub source_name: Option<String>,
    pub label: String,
    pub synthetic: bool,
}

/// Lists available non-monitor PulseAudio / PipeWire-Pulse microphone sources.
pub async fn list_microphones() -> Vec<MicDevice> {
    let mut mics = vec![MicDevice {
        source_name: None,
        label: "System Default".into(),
        synthetic: false,
    }];
    if let Ok(client) = PulseClient::from_env(c"dialupcomm")
        && let Ok(sources) = client.list_sources().await
    {
        for src in sources {
            if src.monitor_of_sink_index.is_some() {
                continue;
            }
            let name = src.name.to_string_lossy().into_owned();
            if name.ends_with(".monitor") {
                continue;
            }
            let desc = src
                .description
                .as_ref()
                .map(|d| d.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| name.clone());
            mics.push(MicDevice {
                source_name: Some(name),
                label: desc,
                synthetic: false,
            });
        }
    }
    mics.push(MicDevice {
        source_name: None,
        label: "Synthetic (Test Audio)".into(),
        synthetic: true,
    });
    mics
}

/// Connects to PulseAudio / PipeWire-Pulse using pure-Rust `pulseaudio` crate (no C/ALSA headers).
pub async fn spawn_pulse_audio(
    source_name: Option<&str>,
) -> Result<AudioHandles, Box<dyn std::error::Error + Send + Sync>> {
    spawn_pulse_audio_with_config(
        source_name,
        AudioTierConfig {
            sample_rate: SAMPLE_RATE,
            bitrate_bps: TARGET_OPUS_BITRATE,
            bandwidth: Bandwidth::Wideband,
            subframe_ms: 60,
            subframes_per_packet: 2,
        },
    )
    .await
}

/// Connects to PulseAudio / PipeWire-Pulse configured for the negotiated tier's sample rate and packet duration.
pub async fn spawn_pulse_audio_with_config(
    source_name: Option<&str>,
    cfg: AudioTierConfig,
) -> Result<AudioHandles, Box<dyn std::error::Error + Send + Sync>> {
    let client = PulseClient::from_env(c"dialupcomm")?;
    let spec = pa::SampleSpec {
        format: pa::SampleFormat::Float32Le,
        channels: 1,
        sample_rate: cfg.sample_rate,
    };

    let bytes_per_ms: u32 = (cfg.sample_rate * 4) / 1000;
    let frame_samples = cfg.packet_samples();

    // Capture stream -> accumulate raw f32 LE bytes into `frame_samples`-sample frames.
    let (capture_tx, capture_rx) = mpsc::channel::<Vec<f32>>(8);
    let mut cap_accum: Vec<f32> = Vec::with_capacity(frame_samples * 2);
    let mut leftover_bytes: Vec<u8> = Vec::with_capacity(4);
    let record_cb = move |bytes: &[u8]| {
        leftover_bytes.extend_from_slice(bytes);
        let full_floats = leftover_bytes.len() / 4;
        for chunk in leftover_bytes[..full_floats * 4].chunks_exact(4) {
            cap_accum.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        leftover_bytes.drain(..full_floats * 4);
        while cap_accum.len() >= frame_samples {
            let frame: Vec<f32> = cap_accum.drain(..frame_samples).collect();
            let _ = capture_tx.try_send(frame);
        }
    };

    let selected_source = source_name
        .and_then(|s| std::ffi::CString::new(s).ok())
        .unwrap_or_else(|| pa::DEFAULT_SOURCE.to_owned());
    let rec_params = pa::RecordStreamParams {
        source_name: Some(selected_source),
        sample_spec: spec.clone(),
        channel_map: pa::ChannelMap::mono(),
        buffer_attr: pa::stream::BufferAttr {
            max_length: 80 * bytes_per_ms,
            fragment_size: 20 * bytes_per_ms,
            ..Default::default()
        },
        flags: pa::stream::StreamFlags {
            adjust_latency: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let record_stream = client.create_record_stream(rec_params, record_cb).await?;

    // Playback stream <- drain `frame_samples`-sample frames into raw f32 LE bytes.
    let (playback_tx, mut playback_rx) = mpsc::channel::<Vec<f32>>(8);
    let playback_count = Arc::new(AtomicUsize::new(0));
    let playback_count_cb = Arc::clone(&playback_count);
    let play_queue = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(frame_samples * 4)));
    let play_queue_drain = Arc::clone(&play_queue);

    tokio::spawn(async move {
        while let Some(frame) = playback_rx.recv().await {
            playback_count_cb.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut q) = play_queue_drain.lock() {
                q.extend(frame);
                while q.len() > frame_samples * 4 {
                    q.pop_front();
                }
            }
        }
    });

    let mut last_sample = 0.0f32;
    let playback_cb = move |out: &mut [u8]| -> usize {
        let samples_needed = out.len() / 4;
        let mut q = play_queue.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..samples_needed {
            let s = match q.pop_front() {
                Some(v) => v,
                None => {
                    // Gently fade out on brief underruns to avoid audible clicks.
                    last_sample *= 0.90;
                    if last_sample.abs() < 1e-5 {
                        0.0
                    } else {
                        last_sample
                    }
                }
            };
            last_sample = s;
            out[i * 4..(i + 1) * 4].copy_from_slice(&s.to_le_bytes());
        }
        samples_needed * 4
    };

    let play_params = pa::PlaybackStreamParams {
        sink_name: Some(pa::DEFAULT_SINK.to_owned()),
        sample_spec: spec,
        channel_map: pa::ChannelMap::mono(),
        buffer_attr: pa::stream::BufferAttr {
            max_length: 160 * bytes_per_ms,
            target_length: 60 * bytes_per_ms,
            pre_buffering: 40 * bytes_per_ms,
            minimum_request_length: 20 * bytes_per_ms,
            ..Default::default()
        },
        flags: pa::stream::StreamFlags {
            adjust_latency: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let playback_stream = client
        .create_playback_stream(play_params, playback_cb.as_playback_source())
        .await?;

    Ok(AudioHandles {
        capture_rx,
        playback_tx,
        playback_count,
        _keepalive: Some((playback_stream, record_stream)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_buffer_primes_reorders_and_handles_loss() {
        let mut jb = JitterBuffer::new(3, 8);
        assert!(!jb.is_primed());
        assert_eq!(jb.pop(), None);

        // Push out-of-order: 10, 12, 11
        jb.push(10, vec![10]);
        assert_eq!(jb.pop(), None);
        jb.push(12, vec![12]);
        assert_eq!(jb.pop(), None);
        jb.push(11, vec![11]);
        assert_eq!(jb.len(), 3);

        // Now primed: emits in strict order 10, 11, 12.
        assert_eq!(jb.pop(), Some(vec![10]));
        assert!(jb.is_primed());
        assert_eq!(jb.pop(), Some(vec![11]));
        assert_eq!(jb.pop(), Some(vec![12]));

        // Simulate missing seq 13, arriving seq 14 -> returns None (PLC) then 14.
        jb.push(14, vec![14]);
        assert_eq!(jb.pop(), None);
        assert_eq!(jb.pop(), Some(vec![14]));
    }

    #[test]
    fn jitter_buffer_wraparound_and_overflow() {
        let mut jb = JitterBuffer::new(3, 4);
        jb.push(u16::MAX - 1, vec![1]);
        jb.push(u16::MAX, vec![2]);
        jb.push(0, vec![3]);
        assert_eq!(jb.pop(), Some(vec![1]));
        assert_eq!(jb.pop(), Some(vec![2]));
        assert_eq!(jb.pop(), Some(vec![3]));

        // Overflow trims oldest packets to stay within max_frames = 4.
        for s in 10u16..20u16 {
            jb.push(s, vec![s as u8]);
        }
        assert!(jb.len() <= 4);
    }

    #[test]
    fn jitter_buffer_adaptive_grows_on_loss_and_shrinks_when_clean() {
        let mut jb = JitterBuffer::dialup_default();
        assert_eq!(jb.target_frames(), 1);
        jb.push(0, vec![0]);
        assert!(jb.ready_to_prime());
        assert_eq!(jb.pop(), Some(vec![0]));
        assert!(jb.is_primed());

        // Missing seq 1 -> PLC miss grows target_frames to 2
        jb.push(2, vec![2]);
        assert_eq!(jb.pop(), None);
        assert_eq!(jb.target_frames(), 2);

        // Reordered packet keeps target_frames capped at 2 (240 ms)
        jb.push(1, vec![1]);
        assert_eq!(jb.target_frames(), 2);

        // 33 clean sequential pops shrink target_frames back down by 1
        assert_eq!(jb.pop(), Some(vec![2]));
        for seq in 3u16..36u16 {
            jb.push(seq, vec![seq as u8]);
            assert_eq!(jb.pop(), Some(vec![seq as u8]));
        }
        assert_eq!(jb.target_frames(), 1);
    }
}
