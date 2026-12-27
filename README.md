# dialupcomm

Barebones, pure-Rust, Linux-first peer-to-peer video call app tuned for V.90 33.6k/56k dialup lines by default and scalable across selectable bandwidth tiers from sub-dialup (`14.4 kbps`) up to LAN/Fiber (`50 Mbps`). Connects directly by `IP:port` with no server, and automatically negotiates the lowest tier selected by either peer.

## Bandwidth Tiers

If two peers select different tiers, the lower of the two is negotiated encrypted during the `Noise_XX` handshake and used by both sides.

| Tier | CLI `--tier` | Wire Cap | Video (default / max FPS) | Audio (Opus + AEC3) | Encoder Preset |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Sub-dialup | `14k` | 14.0 kbps | `128×96`, 4 / 6 fps | 16 kHz, 6k Narrowband, 2×60 ms | `veryslow` (exhaustive) |
| **V.90 Dialup (default)** | `v90` | **27.0 kbps** | **`160×120`, 6 / 10 fps** | **16 kHz, 9k Wideband, 2×60 ms** | **`veryslow` (exhaustive)** |
| ISDN / 2G | `128k` | 128.0 kbps | `320×240`, 12 / 15 fps | 16 kHz, 16k Wideband, 1×60 ms | `medium` |
| DSL / 3G | `512k` | 512.0 kbps | `480×360`, 15 / 24 fps | 48 kHz, 24k Superwideband, 1×40 ms | `fast` |
| Broadband | `2m` | 2.00 Mbps | `640×480`, 24 / 30 fps | 48 kHz, 48k Fullband, 1×20 ms | `faster` |
| Fast Broadband | `8m` | 8.00 Mbps | `1280×720`, 30 / 30 fps | 48 kHz, 64k Fullband, 1×20 ms | `veryfast` |
| LAN / Fiber | `50m` | 50.00 Mbps | `1280×720`, 30 / 60 fps | 48 kHz, 80k Fullband, 1×20 ms | `veryfast` |

## Stack & Budget

- **Video:** AV2 (`nanocodec` `av2` feature) — 8-bit YUV 4:2:0, low-delay I-P-P-P with closed-loop adaptive bitrate (`VideoBitrateController` scales up to fill the wire cap during silence and backs off during speech). Encoding and decoding run on dedicated OS worker threads so video processing never blocks UDP/ARQ/audio. The V.90 default runs at `160×120`, `6–24 kbps`, `1–10 fps` (default `6 fps`) using `veryslow` with exhaustive quality overrides (8×8 blocks, TCQ, CfL, CCSO, per-row CDEF, full RD split, still-camera noise-skip), motion-gated 3-frame `FrameAverager`, float `TemporalDenoiser`, aspect-preserving center-crop + area-averaging webcam downscaling, and 3× Catmull-Rom bicubic display upscaling in the GUI when width ≤ 160 px. Higher tiers switch to standard `nanocodec` presets (`medium`/`fast`/`faster`/`veryfast`) with lighter broadband `faster`/`veryfast` overrides (`av2.tcq=0`, `av2.flex_mv=0`, `decision.subpel_walk=0`, `layers.count=1`) and ceilings up to `1280×720` — capture never upscales above the webcam's native resolution (`clamp_capture_target`), and the encoder dynamically resizes to match.
- **Audio:** Opus (`opus2` + `backend-mousiki`) — V.90 default is 16 kHz mono, 120 ms packets (2 × 60 ms @ `9 kbps` Wideband, complexity `10`), `SILENCE_GATE_RMS = 0.003` pre-gate, DTX silence suppression (1 s keepalive), PLC, and an adaptive jitter buffer (`1–2` packets / `120–240 ms`). Higher tiers scale to single-frame 60/40/20 ms packets up to 48 kHz Fullband (`80 kbps`). Built-in WebRTC echo cancellation / NS / AGC2 (`aec3`, 16–48 kHz).
- **Transport:** `Noise_XX_25519_ChaChaPoly_BLAKE2s` (`snow`) over raw UDP (`47 B` wire overhead/packet), encrypted lowest-tier negotiation in handshake steps 2–3, compact 1-byte `kind | flags` `MediaDatagram` framing, `480 B` max datagram payload on V.90 (scaling up to `1200 B` on higher tiers), 256-packet sliding anti-replay window, piggybacked keyframe chunks & coalesced ACKs (32-bit `KeyframeAck` for ≤32 chunks, sliding `KeyframeAckWindow` for up to 255 chunks), and automatic video recovery (rate-limited periodic PLI watchdog, decode-error recovery with decoder reset on bad keyframes, stale in-flight keyframe timeout, and non-panicking frame chunking).
- **I/O & UI:** 2-buffer V4L2 camera capture (`kodecs-v4l` + `zune-jpeg` direct `ColorSpace::YCbCr` MJPEG decode) negotiating color formats in priority order (`YUYV`, `NV12`, `YU12`, `YV12`, `UYVY`, `MJPG`, `RGB3`, `BGR3`), with 1:1 capture fast paths, aspect-preserving center-crop, and queue-full skip before decode/scale, drained to the latest frame; PipeWire-Pulse/PulseAudio (`pulseaudio` with `adjust_latency`: `20 ms` capture / `60 ms` playback target); `eframe` GUI (Host/Join lobby with `"What's my IP?"` dropdown, live camera preview, Bandwidth Tier selector, tier-clamped FPS slider; in-call negotiated tier indicator with `(capped by peer)` notice, dynamic-resolution remote video with fast integer `yuv420_to_rgba` above 160 px + aspect-locked local PiP self-view downscaled to ≤320 px wide, collapsible encrypted chat panel with ARQ delivery status, timestamps, unread badge, and post-hangup history, mic mute & camera on/off controls, and live kbps/Mbps wire & video-target telemetry); and `minifb` window for CLI `call` mode.

## Usage

Requires the nightly toolchain configured in `~/.cargo/config.toml` and no C/C++ codec, ALSA, or `libclang` dev libraries.

```bash
# Launch the GUI (default)
cargo +nightly run --release

# CLI video + audio call
cargo +nightly run --release -- call --listen 0.0.0.0:5000
cargo +nightly run --release -- call --connect <IP>:5000
# Optional flags: --tier <14k|v90|128k|512k|2m|8m|50m> --video-device /dev/video0 --fps 6 --synthetic --headless --duration <SECS>

# CLI voice-only call
cargo +nightly run --release -- audio-call --listen 0.0.0.0:5000
cargo +nightly run --release -- audio-call --connect <IP>:5000

# Codec & AEC3 benchmark
cargo +nightly run --release -- bench

# Tests
cargo +nightly test --release
```

If a selected V4L2 camera cannot be opened (e.g. `EBUSY`), video capture falls back to the synthetic talking-head generator.

## Releases

Pushing a version tag (`v*`) or manually triggering the `Release` GitHub Actions workflow (`workflow_dispatch`, optionally passing a `tag` input to publish or leaving it empty for a dry-run build) runs the release test suite, cross-compiles standalone Linux binaries via `cargo-zigbuild` targeting glibc 2.31+ for:

- `x86_64-unknown-linux-gnu`
- `aarch64-unknown-linux-gnu`

and publishes standalone binaries alongside `SHA256SUMS.txt` to a GitHub Release. (`armv7` and `riscv64gc` are currently omitted because `nanocodec-dsp` fails to compile on architectures other than `x86_64`, `aarch64`, and `wasm32`.)
