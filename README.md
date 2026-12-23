# dialupcomm

Barebones, pure-Rust, Linux-first peer-to-peer video call app built for V.90 33.6k/56k dialup lines. Connects directly by `IP:port` with no server.

## Stack & Budget (27 kbps wire cap)

- **Video:** AV2 (`nanocodec` `av2` feature) — `160×120` 8-bit YUV 4:2:0, low-delay I-P-P-P, adaptive `6–24 kbps` target (`VideoBitrateController` scales up to fill the `27 kbps` wire cap during silence and backs off during speech), `1–10 fps` (default `6 fps`). Uses `slower` preset with exhaustive quality overrides (8×8 blocks, TCQ, CfL, CCSO, per-row CDEF, full RD split), area-averaging webcam downscaling, and 3× Catmull-Rom bicubic display upscaling in the GUI.
- **Audio:** Opus (`opus2` + `backend-mousiki`) — 16 kHz mono, 80 ms packets (2 × 40 ms @ `6 kbps`, complexity `6`), DTX silence suppression (1 s keepalive), PLC, adaptive jitter buffer (`1–3` packets / `80–240 ms`, starting at `80 ms` on clean links) with phase-locked playout, and built-in WebRTC echo cancellation / NS / AGC2 (`aec3`).
- **Transport:** `Noise_XX_25519_ChaChaPoly_BLAKE2s` (`snow`) over raw UDP (`49 B` wire overhead/packet, `480 B` max datagram payload), compact 1-byte `kind | flags` `MediaDatagram` framing, 64-packet sliding anti-replay window, dynamic P-frame chunk sizing (`390–476 B`), piggybacked keyframe chunks & coalesced 32-bit-mask ARQ ACKs on active audio datagrams (immediate standalone sends during DTX silence / on completion), and rate-limited PLI recovery.
- **I/O & UI:** Low-latency V4L2 camera capture (`kodecs-v4l` + `zune-jpeg` MJPEG fallback, 2 buffers, drained to latest frame), PipeWire-Pulse/PulseAudio (`pulseaudio` with `adjust_latency`: `20 ms` capture / `40 ms` playback target), `eframe` GUI (Host/Join lobby + bicubic remote video + local PiP self-view + collapsible encrypted in-call chat panel with ARQ delivery status, timestamps, unread badge, and post-hangup history + mic mute & camera on/off controls + live wire/video-target telemetry), and `minifb` window for CLI `call` mode.

## Usage

Requires the nightly toolchain configured in `~/.cargo/config.toml` and no C/C++ codec, ALSA, or `libclang` dev libraries.

```bash
# Launch the GUI (default)
cargo +nightly run --release

# CLI video + audio call
cargo +nightly run --release -- call --listen 0.0.0.0:5000
cargo +nightly run --release -- call --connect <IP>:5000
# Optional flags: --video-device /dev/video0 --fps 6 --synthetic --headless --duration <SECS>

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

and publishes `.tar.gz` archives alongside `SHA256SUMS.txt` to a GitHub Release. (`armv7` and `riscv64gc` are currently omitted because `nanocodec-dsp` 0.14.0 fails to compile on architectures other than `x86_64`, `aarch64`, and `wasm32`.)

