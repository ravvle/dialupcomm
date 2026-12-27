# AGENTS.md

## rules
 - always use the latest version of dependancies unless absolutely necessary
 - always update the documentation when it becomes stale

## Scope & Constraints

- Direct peer-to-peer (`IP:port`, no server) Linux-first video call app tuned for a V.90 33.6 kbps upload channel.
- Hard outbound wire-rate ceiling: **27 kbps** (`WIRE_BUDGET_BPS = 27_000`) enforced by `WirePacer`.
- Keep the build **pure Rust** for codecs, crypto, audio I/O, and capture (no C/C++ codec toolchains, `alsa-sys`, or `bindgen`/`libclang`).
- Respect the user's global `~/.cargo/config.toml` nightly flags: build and test with `cargo +nightly` (do not override `RUSTFLAGS`). Keep builds warning-free.

## Commands

```bash
cargo +nightly build --release
cargo +nightly test --release
cargo +nightly run --release -- bench
```

Always benchmark codec/AEC3 performance in `--release`.

## Module Map

- `src/main.rs` — `clap` CLI (`gui` default, `bench` with optional `--y4m`, `--fps`, `--seconds`, `--bitrate`, `--param`, `--rc-buffer-ms`, `--noise`, `--denoise`, `--audio-only`, `--video-only`, `audio-call`, `call` with `--tier`), `run_audio_call`, `run_video_call`, `InFlightKeyframe`, and integration tests.
- `src/tier.rs` — `BandwidthTier` (`UltraLow14k` 14k, `V90Dialup` 27k default, `Isdn128k` 128k, `Dsl512k` 512k, `Broadband2m` 2 Mbps, `FastBroadband8m` 8 Mbps, `Lan50m` 50 Mbps), `TierProfile`, `AudioTierConfig`, `VideoEncoderPreset`, and `format_bps`.
- `src/chat.rs` — `ChatSender`, `ChatDeliveryStatus`, `ChatMessageEntry`, `ChatEvent`, `ChatChannels`, `ChatArqSender`, `ChatDeduplicator`, UTF-8 byte-boundary truncation, and local `HH:MM` timestamp formatting.
- `src/testclip.rs` — YUV4MPEG2 (`.y4m`) clip loader, even-offset `center_crop`, `ssim_y` (8×8 window, stride 4), and deterministic Gaussian `add_noise` helper for realistic benchmarks.
- `src/gui.rs` — `eframe 0.38.1` UI (`Lobby` with Host/Join, IP, Port, `"What's my IP?"` dropdown (Public, Local network, VPN network, Other + Copy buttons), Camera/Mic dropdowns, live 160×120 lobby camera preview, Bandwidth Tier selector, FPS slider clamped to tier max, and persistent post-hangup chat transcript; `InCall` with negotiated tier indicator (`(capped by peer)` when lower than requested), dynamic-resolution remote video (3× bicubic upscale when ≤160 px wide), bottom-right local PiP (including while the host is waiting for a peer), collapsible right-hand chat panel with unread badge, live wire + video target kbps/Mbps telemetry, Mic Mute, Camera On/Off, Hang Up/Cancel).
- `src/ui.rs` — `VideoWindowHandle`, `minifb` window (`spawn_video_window`), and `spawn_headless_sink`.
- `src/video.rs` — `Av2Encoder`/`Av2Decoder` (`nanocodec`, `DialupExhaustive` `veryslow` + exhaustive overrides + still-camera noise-skip for dialup tiers, `Standard` presets for higher tiers, live `set_target_bitrate` clamped to tier bounds, `new_for_tier`, `new_with_params`, `encode_at`, `RC_BUFFER_MS = 500` with `peak_bps = 1.5× target`), `Yuv420Frame`, float `TemporalDenoiser` (`0.12` luma / `0.08` chroma static floor), motion-gated 3-frame `FrameAverager`, 2-buffer V4L2 capture (`VideoCaptureConfig`) negotiating in priority order (`YUYV`, `NV12`, `YU12`, `YV12`, `UYVY`, `MJPG`, `RGB3`, `BGR3`) (`kodecs-v4l` + `zune-jpeg`), synthetic talking-head generator, `list_cameras()` (filtered to supported color formats), box-filter downscalers, `upscale_rgba_bicubic`, and bilinear-chroma YUV/RGB conversions.
- `src/audio.rs` — `EchoCanceller` (`aec3`, 16–48 kHz), `AudioEncoder`/`AudioDecoder` (`opus2` `backend-mousiki`, V.90 default 120 ms = 2 × 60 ms @ 9 kbps Wideband + higher-tier single-frame 60/40/20 ms up to 48 kHz Fullband, complexity 10 + `SILENCE_GATE_RMS = 0.003` + DTX + PLC), `JitterBuffer` (adaptive per packet duration; 1–2 packets / 120–240 ms on dialup), low-latency `pulseaudio` I/O (`BufferAttr` + `adjust_latency`: 20 ms capture / 60 ms playback), synthetic audio, and `list_microphones()`.
- `src/protocol.rs` — `InnerPacket` (`Media`, `KeyframeChunk`, `KeyframeAck`, `KeyframeAckWindow`, `Control`, `ChatMessage`, `ChatAck`) with compact 1-byte `kind | flags` header, `MediaDatagram` (optional audio, piggybacked keyframe chunks & ACKs, compact 3 B video sub-header), `chunk_p_frame`, `KeyframeReassembler` (256-bit mask, up to 255 chunks), `VideoReassembler`, `MAX_DATAGRAM_PAYLOAD = 480` (V.90 default; higher tiers scale up to 1200 B), `MAX_CHAT_TEXT_BYTES = 400`, and overhead constants (`IP_UDP_OVERHEAD_BYTES = 28`, `ESTIMATED_OVERHEAD_BYTES = 47`).
- `src/pacer.rs` — `WirePacer` token bucket (27 kbps / 800 B burst V.90 default; `with_burst` for higher tiers, `estimate_udp_wire_bytes` `+28 B` vs `estimate_datagram_wire_bytes` `+47 B`) and `VideoBitrateController` (closed-loop adaptive video target scaled to the negotiated tier).
- `src/transport.rs` — `PeerListener` / `PeerConnection` (`snow` `Noise_XX_25519_ChaChaPoly_BLAKE2s` over `tokio::net::UdpSocket`) with encrypted lowest-tier negotiation in handshake steps 2–3, 3 B data header (`[0x02][nonce_lo16 BE]`), 16-bit nonce reconstruction + decrypt-first 256-packet anti-replay window, and `PliRateLimiter`.
- `.github/workflows/release.yml` — GitHub Actions workflow that runs `cargo test --release --locked`, cross-compiles Linux release binaries (`x86_64`, `aarch64`, glibc 2.31+) via `cargo-zigbuild`, generates `SHA256SUMS.txt`, and publishes to a GitHub Release on `v*` tags or manual `workflow_dispatch`.

## Key Invariants

- `Av2Decoder` (`nanocodec`) and `EchoCanceller` (`aec3`) are `!Send`; keep call loops on a single-threaded Tokio runtime (`Builder::new_current_thread`) or `tokio::join!`. In `run_video_call`, `Av2Encoder` and `Av2Decoder` run on dedicated OS worker threads (`spawn_video_encoder_worker` / `spawn_video_decoder_worker`) so encoding and decoding never block the UDP/ARQ/audio loop.
- Audio has strict priority in `WirePacer`, followed by reliable chat ARQ (`ChatMessage`, ≤400 UTF-8 B, 500 ms retransmit, immediate `ChatAck` + deduplication), then video. Video P-frames and ARQ `KeyframeChunk`s (300 B max, 32-bit ACK masks, 400 ms retransmit) piggyback on imminent 120 ms audio datagrams during active speech, and drain standalone on encode / 20 ms `arq_tick` during DTX silence or during speech when multi-chunk, oversized for piggybacking, or >60 ms from the next audio packet. Incomplete `KeyframeAck`s coalesce onto the next outgoing `MediaDatagram` (100 ms flush cap) and flush immediately on completion. All outbound packets including ACKs and PLI control messages are charged to `WirePacer`.
- Drain `video_rx` to the latest captured frame before updating `local_preview` and encoding to avoid stale-frame lag; encode with monotonic capture timestamps (`Av2Encoder::encode_at`).
- `PeerConnection::send_packet` returns UDP payload length (already including the 3 B Noise header + 16 B Poly1305 tag): use `WirePacer::estimate_udp_wire_bytes(sent)` (`+28 B`) on sent lengths and `WirePacer::estimate_datagram_wire_bytes(plaintext_len)` (`+47 B`) on plaintext estimates.
- Opus (`backend-mousiki`) runs at complexity 10 with an explicit `SILENCE_GATE_RMS = 0.003` pre-gate per 60 ms sub-frame (no `Signal::Voice`) so DTX still suppresses residual echo in `bench`.
- During DTX silence (`all_dtx == true`) with no pending video chunk, suppress audio-only UDP packets (send at most 1 keepalive per second).
- Keep `CallOptions::local_preview` updated on every captured frame so the GUI PiP stays smooth during keyframe pacing.
- `eframe 0.38.1` uses `App::ui(&mut self, ui: &mut egui::Ui, frame: &mut Frame)` and `CentralPanel::show`.
