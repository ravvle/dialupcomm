use std::time::{Duration, Instant};

use kodecs_v4l::buffer::Type as V4lBufType;
use kodecs_v4l::capability::Flags as V4lCapFlags;
use kodecs_v4l::context::enum_devices as enum_v4l_devices;
use kodecs_v4l::io::mmap::Stream as V4lStream;
use kodecs_v4l::video::Capture as _;
use kodecs_v4l::{Device as V4lDevice, Format as V4lFormat, FourCC};
use nanocodec::av2::{Av2Backend, Decoder};
use nanocodec::{
    Codec, Encoder, EncoderConfig, FrameRate, FrameType, Picture, PlaneIndex, RateControlConfig,
    RawFrame, StreamSignal, preset_params,
};
use tokio::sync::mpsc;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;

use crate::tier::{TierProfile, VideoEncoderPreset};

pub const DEFAULT_WIDTH: usize = 160;
pub const DEFAULT_HEIGHT: usize = 120;
pub const DEFAULT_BITRATE_BPS: u64 = 15_500;
pub const MIN_VIDEO_BITRATE_BPS: u64 = 6_000;
pub const MAX_VIDEO_BITRATE_BPS: u64 = 24_000;
pub const RC_BUFFER_MS: u32 = 500;

fn rc_config(target_bps: u64, buffer_ms: u32) -> RateControlConfig {
    let mut rc = RateControlConfig::new(target_bps);
    rc.buffer_ms = buffer_ms;
    rc.peak_bps = Some(target_bps.saturating_mul(3) / 2);
    rc
}

/// Owned 8-bit 4:2:0 planar image (`Y` full-res, `U`/`V` half-res).
#[derive(Clone, Debug)]
pub struct Yuv420Frame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Yuv420Frame {
    pub fn new(width: usize, height: usize) -> Self {
        assert_eq!(width % 2, 0);
        assert_eq!(height % 2, 0);
        let y_len = width * height;
        let uv_len = (width / 2) * (height / 2);
        let mut data = vec![0u8; y_len + 2 * uv_len];
        data[y_len..].fill(128);
        Self {
            width,
            height,
            data,
        }
    }

    pub fn from_picture(pic: &Picture) -> Self {
        let y_view = pic.plane(PlaneIndex::Y).view();
        let width = y_view.width();
        let height = y_view.height();
        let uv_w = width / 2;
        let uv_h = height / 2;
        let mut data = Vec::with_capacity(width * height + 2 * uv_w * uv_h);

        for r in 0..height {
            data.extend_from_slice(&y_view.row(r)[..width]);
        }
        let u_view = pic.plane(PlaneIndex::U).view();
        for r in 0..uv_h {
            data.extend_from_slice(&u_view.row(r)[..uv_w]);
        }
        let v_view = pic.plane(PlaneIndex::V).view();
        for r in 0..uv_h {
            data.extend_from_slice(&v_view.row(r)[..uv_w]);
        }

        Self {
            width,
            height,
            data,
        }
    }

    pub fn y_plane(&self) -> &[u8] {
        &self.data[..self.width * self.height]
    }

    /// Peak signal-to-noise ratio (dB) on the luma (Y) plane.
    pub fn psnr_y(&self, other: &Self) -> f64 {
        assert_eq!(self.width, other.width);
        assert_eq!(self.height, other.height);
        let a = self.y_plane();
        let b = other.y_plane();
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x as f64 - y as f64;
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }
}

pub struct EncodedPacket {
    pub data: Vec<u8>,
    pub is_keyframe: bool,
}

/// Low-delay AV2 I-P-P-P encoder backed by `nanocodec`.
pub struct Av2Encoder {
    encoder: Encoder<Av2Backend>,
    width: usize,
    height: usize,
    buffer_ms: u32,
    min_bitrate_bps: u64,
    max_bitrate_bps: u64,
}

impl Av2Encoder {
    pub fn new(
        width: usize,
        height: usize,
        fps: u32,
        target_bitrate_bps: u64,
        quantizer: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_params(width, height, fps, target_bitrate_bps, quantizer, &[], RC_BUFFER_MS)
    }

    pub fn new_for_tier(
        tier: &TierProfile,
        fps: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (params, block_log2) = match tier.video_preset {
            VideoEncoderPreset::DialupExhaustive => (Self::dialup_exhaustive_params()?, 3),
            VideoEncoderPreset::Standard(name) => (preset_params(Codec::Av2, 1, name)?, 4),
        };
        let config = EncoderConfig {
            codec: Codec::Av2,
            width: tier.video_width,
            height: tier.video_height,
            frame_rate: FrameRate {
                num: fps.max(1),
                den: 1,
            },
            quantizer: 42,
            intra_period: 3000,
            block_log2,
            key_qp_offset: None,
            temporal_layers: 1,
            signal: StreamSignal::default(),
            params,
        };
        let mut encoder = Encoder::<Av2Backend>::new(config)?;
        encoder.set_rate_control(rc_config(tier.initial_video_bitrate_bps, RC_BUFFER_MS))?;
        Ok(Self {
            encoder,
            width: tier.video_width,
            height: tier.video_height,
            buffer_ms: RC_BUFFER_MS,
            min_bitrate_bps: tier.min_video_bitrate_bps,
            max_bitrate_bps: tier.max_video_bitrate_bps,
        })
    }

    fn dialup_exhaustive_params() -> Result<nanocodec::ParamOverrides, Box<dyn std::error::Error>> {
        let mut params = preset_params(Codec::Av2, 1, "slower")?;
        // Exhaustive partition & RD search
        params.set("planner.inter_min_log2", 3.0);
        params.set("planner.rd_split_deeper", 3.0);
        params.set("planner.rd_split_shallower", 3.0);
        params.set("planner.rd_split_skip_exit", 0.0);
        params.set("planner.key_rd_deeper", 3.0);
        params.set("planner.key_rd_shallower", 3.0);
        params.set("planner.key_rd_margin", 0.0);
        // All AV2 coding tools & in-loop restoration filters at maximum search
        params.set("av2.tcq", 1.0);
        params.set("av2.tcq_prune_bits", 0.0);
        params.set("av2.cfl", 2.0);
        params.set("av2.intra_edge_filter", 1.0);
        params.set("av2.flex_mv", 2.0);
        params.set("av2.flex_mv_min_mvd", 0.0);
        params.set("av2.intra_chroma_candidates", 13.0);
        params.set("av2.cdef_max_sets", 8.0);
        params.set("av2.cdef_search_row_period", 1.0);
        params.set("key.av2.cdef_search_row_period", 1.0);
        params.set("av2.ccso", 1.0);
        params.set("av2.ccso_edge_classifiers", 4.0);
        params.set("av2.ccso_max_candidates", 11.0);
        params.set("av2.ccso_early_exit", 0.0);
        params.set("av2.ccso_luma_after_chroma", 0.0);
        params.set("av2.ccso_row_period", 1.0);
        params.set("av2.skip_estimate", 0.0);
        params.set("av2.zero_test_texture_scale", 0.0);
        // Exhaustive mode decision, motion walk & second reference
        params.set("refs.second_full", 1.0);
        params.set("decision.winner_walk_square", 1.0);
        params.set("decision.winner_walk_keeps_skip", 0.0);
        params.set("decision.final_stage", 1.0);
        params.set("decision.final_margin_lambdas", 1.0);
        params.set("decision.cu_price_intra_lambdas", 2.0);
        // Still-camera noise skip so static sensor noise codes as zero-vector skip.
        params.set("decision.noise_skip", 4.0);
        params.set("decision.noise_skip_chroma_ratio", 2.0);
        params.set("planner.noise_split", 1.0);
        params.set("rate.skip_budget", 1.0);
        Ok(params)
    }

    pub fn new_with_params(
        width: usize,
        height: usize,
        fps: u32,
        target_bitrate_bps: u64,
        quantizer: u32,
        extra: &[(String, f32)],
        buffer_ms: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut params = Self::dialup_exhaustive_params()?;
        for (k, v) in extra {
            params.set(k, *v);
        }
        let config = EncoderConfig {
            codec: Codec::Av2,
            width,
            height,
            frame_rate: FrameRate { num: fps, den: 1 },
            quantizer,
            // Long GOP: keyframes only on start, scene cut, or explicit request_keyframe().
            intra_period: 3000,
            block_log2: 3, // 8x8 leaf blocks for finer facial/mouth detail at 160x120
            key_qp_offset: None,
            temporal_layers: 1,
            signal: StreamSignal::default(),
            params,
        };
        let mut encoder = Encoder::<Av2Backend>::new(config)?;
        encoder.set_rate_control(rc_config(target_bitrate_bps, buffer_ms))?;
        Ok(Self {
            encoder,
            width,
            height,
            buffer_ms,
            min_bitrate_bps: MIN_VIDEO_BITRATE_BPS,
            max_bitrate_bps: MAX_VIDEO_BITRATE_BPS,
        })
    }

    pub fn request_keyframe(&mut self) {
        self.encoder.request_keyframe();
    }

    pub fn set_target_bitrate(
        &mut self,
        target_bitrate_bps: u64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let clamped = target_bitrate_bps.clamp(self.min_bitrate_bps, self.max_bitrate_bps);
        self.encoder
            .set_rate_control(rc_config(clamped, self.buffer_ms))?;
        Ok(())
    }

    pub fn encode(&mut self, frame: &Yuv420Frame) -> Result<EncodedPacket, Box<dyn std::error::Error>> {
        let raw = RawFrame::packed_i420(&frame.data, self.width, self.height)?;
        let encoded = self.encoder.encode_raw(&raw)?;
        let is_keyframe = matches!(encoded.metadata.frame_type, FrameType::Key);
        Ok(EncodedPacket {
            data: encoded.data,
            is_keyframe,
        })
    }

    pub fn encode_at(
        &mut self,
        frame: &Yuv420Frame,
        timestamp_us: i64,
    ) -> Result<EncodedPacket, Box<dyn std::error::Error>> {
        let raw = RawFrame::packed_i420(&frame.data, self.width, self.height)?;
        let encoded = self.encoder.encode_raw_at(&raw, timestamp_us)?;
        let is_keyframe = matches!(encoded.metadata.frame_type, FrameType::Key);
        Ok(EncodedPacket {
            data: encoded.data,
            is_keyframe,
        })
    }
}

/// Matching AV2 decoder backed by `nanocodec`.
pub struct Av2Decoder {
    decoder: Decoder,
}

impl Av2Decoder {
    pub fn new() -> Self {
        Self {
            decoder: Decoder::default(),
        }
    }

    pub fn decode(&mut self, data: &[u8]) -> Result<Yuv420Frame, Box<dyn std::error::Error>> {
        let pic = self.decoder.decode(data)?;
        Ok(Yuv420Frame::from_picture(&pic))
    }
}

impl Default for Av2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Generates a synthetic talking-head YUV420 frame:
/// static textured background (tests skip blocks) + gently swaying head & moving mouth.
pub fn generate_talking_head_frame(
    width: usize,
    height: usize,
    frame_idx: usize,
    fps: u32,
) -> Yuv420Frame {
    let mut frame = Yuv420Frame::new(width, height);
    let t = frame_idx as f32 / fps as f32;

    let head_cx = width as f32 * 0.5 + (t * 1.1).sin() * (width as f32 * 0.04);
    let head_cy = height as f32 * 0.44 + (t * 0.7).cos() * (height as f32 * 0.02);
    let head_rx = width as f32 * 0.16;
    let head_ry = height as f32 * 0.25;

    let mouth_open = 0.02 + 0.03 * ((t * 6.0).sin().abs());
    let mouth_cy = head_cy + head_ry * 0.42;

    let eye_y = head_cy - head_ry * 0.18;
    let eye_dx = head_rx * 0.38;
    let blink = ((t * 0.8).sin() > 0.96) as i32;

    let y_len = width * height;
    let uv_w = width / 2;
    let uv_h = height / 2;

    for y in 0..height {
        for x in 0..width {
            let fx = x as f32;
            let fy = y as f32;

            // Static textured office wall background
            let bg_luma = 58.0 + 18.0 * (fy / height as f32) + ((x / 8 + y / 8) % 2) as f32 * 5.0;

            let dx = (fx - head_cx) / head_rx;
            let dy = (fy - head_cy) / head_ry;
            let in_head = dx * dx + dy * dy <= 1.0;

            // Shoulders ellipse (mostly static)
            let sx = (fx - head_cx * 0.95 - width as f32 * 0.025) / (head_rx * 2.1);
            let sy = (fy - height as f32 * 0.98) / (height as f32 * 0.34);
            let in_shoulders = sx * sx + sy * sy <= 1.0;

            let luma = if in_head {
                let mdx = (fx - head_cx) / (head_rx * 0.34);
                let mdy = (fy - mouth_cy) / (head_ry * mouth_open * 3.0);
                let in_mouth = mdx * mdx + mdy * mdy <= 1.0;

                let le_dx = (fx - (head_cx - eye_dx)) / (head_rx * 0.14);
                let re_dx = (fx - (head_cx + eye_dx)) / (head_rx * 0.14);
                let e_dy = (fy - eye_y) / (head_ry * if blink == 1 { 0.03 } else { 0.09 });
                let in_eye = le_dx * le_dx + e_dy * e_dy <= 1.0 || re_dx * re_dx + e_dy * e_dy <= 1.0;

                if in_mouth {
                    60.0
                } else if in_eye {
                    38.0
                } else {
                    188.0 - 22.0 * (dx * dx + dy * dy)
                }
            } else if in_shoulders {
                92.0 - 15.0 * (sx * sx)
            } else {
                bg_luma
            };

            frame.data[y * width + x] = luma.clamp(16.0, 235.0) as u8;
        }
    }

    for uy in 0..uv_h {
        for ux in 0..uv_w {
            let fx = (ux * 2) as f32;
            let fy = (uy * 2) as f32;
            let dx = (fx - head_cx) / head_rx;
            let dy = (fy - head_cy) / head_ry;
            let in_head = dx * dx + dy * dy <= 1.0;

            let (u, v) = if in_head { (110u8, 150u8) } else { (134u8, 122u8) };
            frame.data[y_len + uy * uv_w + ux] = u;
            frame.data[y_len + uv_w * uv_h + uy * uv_w + ux] = v;
        }
    }

    frame
}

/// Area-averaging (box filter) downscale from packed 4:2:2 (`YUYV` or `UYVY`, 2 B/px)
/// to planar 8-bit YUV 4:2:0.
fn packed_422_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
    uyvy: bool,
) -> Yuv420Frame {
    let mut out = Yuv420Frame::new(dst_w, dst_h);
    let y_len = dst_w * dst_h;
    let uv_w = dst_w / 2;
    let uv_h = dst_h / 2;
    let stride = row_stride.max(src_w * 2);
    let (y0_off, u_off, y1_off, v_off) = if uyvy { (1, 0, 3, 2) } else { (0, 1, 2, 3) };

    for dy in 0..dst_h {
        let sy0 = (dy * src_h) / dst_h;
        let sy1 = (((dy + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w) / dst_w;
            let sx1 = (((dx + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);
            let mut sum = 0u32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * stride;
                for sx in sx0..sx1 {
                    let pair = (sx / 2) * 4;
                    let off = row_off + pair + if sx % 2 == 0 { y0_off } else { y1_off };
                    sum += src.get(off).copied().unwrap_or(16) as u32;
                    count += 1;
                }
            }
            out.data[dy * dst_w + dx] = ((sum + count / 2) / count.max(1)) as u8;
        }
    }

    for uy in 0..uv_h {
        let sy0 = (uy * src_h) / uv_h;
        let sy1 = (((uy + 1) * src_h) / uv_h).max(sy0 + 1).min(src_h);
        for ux in 0..uv_w {
            let sx0 = (ux * src_w) / uv_w;
            let sx1 = (((ux + 1) * src_w) / uv_w).max(sx0 + 1).min(src_w);
            let mut u_sum = 0u32;
            let mut v_sum = 0u32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * stride;
                for sx in sx0..sx1 {
                    let pair = (sx / 2) * 4;
                    let base = row_off + pair;
                    u_sum += src.get(base + u_off).copied().unwrap_or(128) as u32;
                    v_sum += src.get(base + v_off).copied().unwrap_or(128) as u32;
                    count += 1;
                }
            }
            out.data[y_len + uy * uv_w + ux] = ((u_sum + count / 2) / count.max(1)) as u8;
            out.data[y_len + uv_w * uv_h + uy * uv_w + ux] =
                ((v_sum + count / 2) / count.max(1)) as u8;
        }
    }

    out
}

/// Area-averaging (box filter) downscale from packed `YUYV` (`Y0 U Y1 V`, 2 B/px)
/// to planar 8-bit YUV 4:2:0.
#[cfg_attr(not(test), allow(dead_code))]
pub fn yuyv_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    packed_422_to_yuv420_scaled(src, src_w, src_h, src_w * 2, dst_w, dst_h, false)
}

/// Area-averaging (box filter) downscale from packed `UYVY` (`U Y0 V Y1`, 2 B/px)
/// to planar 8-bit YUV 4:2:0.
#[cfg_attr(not(test), allow(dead_code))]
pub fn uyvy_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    packed_422_to_yuv420_scaled(src, src_w, src_h, src_w * 2, dst_w, dst_h, true)
}

/// Area-averaging (box filter) downscale from semi-planar `NV12` (`Y` plane followed by
/// interleaved `U V` plane) with explicit row stride to planar 8-bit YUV 4:2:0.
fn nv12_to_yuv420_scaled_stride(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    let mut out = Yuv420Frame::new(dst_w, dst_h);
    let y_len = dst_w * dst_h;
    let uv_w = dst_w / 2;
    let uv_h = dst_h / 2;
    let y_stride = row_stride.max(src_w);
    let src_uv_w = src_w / 2;
    let src_uv_h = src_h / 2;
    let uv_base = y_stride * src_h;

    for dy in 0..dst_h {
        let sy0 = (dy * src_h) / dst_h;
        let sy1 = (((dy + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w) / dst_w;
            let sx1 = (((dx + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);
            let mut sum = 0u32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * y_stride;
                for sx in sx0..sx1 {
                    sum += src.get(row_off + sx).copied().unwrap_or(16) as u32;
                    count += 1;
                }
            }
            out.data[dy * dst_w + dx] = ((sum + count / 2) / count.max(1)) as u8;
        }
    }

    if src_uv_w > 0 && src_uv_h > 0 {
        for uy in 0..uv_h {
            let sy0 = (uy * src_uv_h) / uv_h;
            let sy1 = (((uy + 1) * src_uv_h) / uv_h).max(sy0 + 1).min(src_uv_h);
            for ux in 0..uv_w {
                let sx0 = (ux * src_uv_w) / uv_w;
                let sx1 = (((ux + 1) * src_uv_w) / uv_w).max(sx0 + 1).min(src_uv_w);
                let mut u_sum = 0u32;
                let mut v_sum = 0u32;
                let mut count = 0u32;
                for sy in sy0..sy1 {
                    let row_off = uv_base + sy * y_stride;
                    for sx in sx0..sx1 {
                        let off = row_off + sx * 2;
                        u_sum += src.get(off).copied().unwrap_or(128) as u32;
                        v_sum += src.get(off + 1).copied().unwrap_or(128) as u32;
                        count += 1;
                    }
                }
                out.data[y_len + uy * uv_w + ux] = ((u_sum + count / 2) / count.max(1)) as u8;
                out.data[y_len + uv_w * uv_h + uy * uv_w + ux] =
                    ((v_sum + count / 2) / count.max(1)) as u8;
            }
        }
    }

    out
}

/// Area-averaging (box filter) downscale from semi-planar `NV12` to planar 8-bit YUV 4:2:0.
#[cfg_attr(not(test), allow(dead_code))]
pub fn nv12_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    nv12_to_yuv420_scaled_stride(src, src_w, src_h, src_w, dst_w, dst_h)
}

/// Area-averaging (box filter) downscale from planar 4:2:0 (`YU12`/`I420` or `YV12`)
/// with explicit luma row stride to planar 8-bit YUV 4:2:0.
fn yuv420p_to_yuv420_scaled_stride(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
    swap_uv: bool,
) -> Yuv420Frame {
    let mut out = Yuv420Frame::new(dst_w, dst_h);
    let y_len = dst_w * dst_h;
    let uv_w = dst_w / 2;
    let uv_h = dst_h / 2;
    let y_stride = row_stride.max(src_w);
    let src_uv_w = src_w / 2;
    let src_uv_h = src_h / 2;
    let uv_stride = (y_stride / 2).max(src_uv_w);
    let plane1_base = y_stride * src_h;
    let plane2_base = plane1_base + uv_stride * src_uv_h;
    let (u_base, v_base) = if swap_uv {
        (plane2_base, plane1_base)
    } else {
        (plane1_base, plane2_base)
    };

    for dy in 0..dst_h {
        let sy0 = (dy * src_h) / dst_h;
        let sy1 = (((dy + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w) / dst_w;
            let sx1 = (((dx + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);
            let mut sum = 0u32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * y_stride;
                for sx in sx0..sx1 {
                    sum += src.get(row_off + sx).copied().unwrap_or(16) as u32;
                    count += 1;
                }
            }
            out.data[dy * dst_w + dx] = ((sum + count / 2) / count.max(1)) as u8;
        }
    }

    if src_uv_w > 0 && src_uv_h > 0 {
        for uy in 0..uv_h {
            let sy0 = (uy * src_uv_h) / uv_h;
            let sy1 = (((uy + 1) * src_uv_h) / uv_h).max(sy0 + 1).min(src_uv_h);
            for ux in 0..uv_w {
                let sx0 = (ux * src_uv_w) / uv_w;
                let sx1 = (((ux + 1) * src_uv_w) / uv_w).max(sx0 + 1).min(src_uv_w);
                let mut u_sum = 0u32;
                let mut v_sum = 0u32;
                let mut count = 0u32;
                for sy in sy0..sy1 {
                    let row_off = sy * uv_stride;
                    for sx in sx0..sx1 {
                        u_sum += src.get(u_base + row_off + sx).copied().unwrap_or(128) as u32;
                        v_sum += src.get(v_base + row_off + sx).copied().unwrap_or(128) as u32;
                        count += 1;
                    }
                }
                out.data[y_len + uy * uv_w + ux] = ((u_sum + count / 2) / count.max(1)) as u8;
                out.data[y_len + uv_w * uv_h + uy * uv_w + ux] =
                    ((v_sum + count / 2) / count.max(1)) as u8;
            }
        }
    }

    out
}

/// Area-averaging (box filter) downscale from planar `YU12` (I420: Y, U, V) to YUV 4:2:0.
#[cfg_attr(not(test), allow(dead_code))]
pub fn yu12_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    yuv420p_to_yuv420_scaled_stride(src, src_w, src_h, src_w, dst_w, dst_h, false)
}

/// Area-averaging (box filter) downscale from planar `YV12` (Y, V, U) to YUV 4:2:0.
#[cfg_attr(not(test), allow(dead_code))]
pub fn yv12_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    yuv420p_to_yuv420_scaled_stride(src, src_w, src_h, src_w, dst_w, dst_h, true)
}

/// Area-averaging (box filter) downscale + BT.601 RGB24/BGR24 -> planar 8-bit YUV 4:2:0.
fn rgb_or_bgr24_to_yuv420_scaled(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    row_stride: usize,
    dst_w: usize,
    dst_h: usize,
    bgr: bool,
) -> Yuv420Frame {
    let mut out = Yuv420Frame::new(dst_w, dst_h);
    let y_len = dst_w * dst_h;
    let uv_w = dst_w / 2;
    let uv_h = dst_h / 2;
    let stride = row_stride.max(src_w * 3);
    let (r_off, b_off) = if bgr { (2, 0) } else { (0, 2) };

    for dy in 0..dst_h {
        let sy0 = (dy * src_h) / dst_h;
        let sy1 = (((dy + 1) * src_h) / dst_h).max(sy0 + 1).min(src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w) / dst_w;
            let sx1 = (((dx + 1) * src_w) / dst_w).max(sx0 + 1).min(src_w);
            let mut r_sum = 0.0f32;
            let mut g_sum = 0.0f32;
            let mut b_sum = 0.0f32;
            let mut count = 0.0f32;
            for sy in sy0..sy1 {
                let row_off = sy * stride;
                for sx in sx0..sx1 {
                    let idx = row_off + sx * 3;
                    r_sum += src.get(idx + r_off).copied().unwrap_or(0) as f32;
                    g_sum += src.get(idx + 1).copied().unwrap_or(0) as f32;
                    b_sum += src.get(idx + b_off).copied().unwrap_or(0) as f32;
                    count += 1.0;
                }
            }
            let r = r_sum / count.max(1.0);
            let g = g_sum / count.max(1.0);
            let b = b_sum / count.max(1.0);
            let y = 16.0 + 0.257 * r + 0.504 * g + 0.098 * b;
            out.data[dy * dst_w + dx] = y.clamp(0.0, 255.0) as u8;
        }
    }

    for uy in 0..uv_h {
        let sy0 = (uy * src_h) / uv_h;
        let sy1 = (((uy + 1) * src_h) / uv_h).max(sy0 + 1).min(src_h);
        for ux in 0..uv_w {
            let sx0 = (ux * src_w) / uv_w;
            let sx1 = (((ux + 1) * src_w) / uv_w).max(sx0 + 1).min(src_w);
            let mut r_sum = 0.0f32;
            let mut g_sum = 0.0f32;
            let mut b_sum = 0.0f32;
            let mut count = 0.0f32;
            for sy in sy0..sy1 {
                let row_off = sy * stride;
                for sx in sx0..sx1 {
                    let idx = row_off + sx * 3;
                    r_sum += src.get(idx + r_off).copied().unwrap_or(0) as f32;
                    g_sum += src.get(idx + 1).copied().unwrap_or(0) as f32;
                    b_sum += src.get(idx + b_off).copied().unwrap_or(0) as f32;
                    count += 1.0;
                }
            }
            let r = r_sum / count.max(1.0);
            let g = g_sum / count.max(1.0);
            let b = b_sum / count.max(1.0);
            let u = 128.0 - 0.148 * r - 0.291 * g + 0.439 * b;
            let v = 128.0 + 0.439 * r - 0.368 * g - 0.071 * b;
            out.data[y_len + uy * uv_w + ux] = u.clamp(0.0, 255.0) as u8;
            out.data[y_len + uv_w * uv_h + uy * uv_w + ux] = v.clamp(0.0, 255.0) as u8;
        }
    }

    out
}

/// Area-averaging (box filter) downscale + BT.601 RGB24 -> planar 8-bit YUV 4:2:0
/// (for MJPEG and `RGB3` webcam frames).
pub fn rgb24_to_yuv420_scaled(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    rgb_or_bgr24_to_yuv420_scaled(rgb, src_w, src_h, src_w * 3, dst_w, dst_h, false)
}

/// Area-averaging (box filter) downscale + BT.601 BGR24 -> planar 8-bit YUV 4:2:0
/// (for `BGR3` webcam frames).
#[cfg_attr(not(test), allow(dead_code))]
pub fn bgr24_to_yuv420_scaled(
    bgr: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Yuv420Frame {
    rgb_or_bgr24_to_yuv420_scaled(bgr, src_w, src_h, src_w * 3, dst_w, dst_h, true)
}

#[inline]
fn catmull_rom(t: f32) -> f32 {
    let x = t.abs();
    if x < 1.0 {
        1.5 * x * x * x - 2.5 * x * x + 1.0
    } else if x < 2.0 {
        -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
    } else {
        0.0
    }
}

/// Separable Catmull-Rom bicubic upscaler for packed RGBA8 buffers.
pub fn upscale_rgba_bicubic(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) {
    assert_eq!(src.len(), src_w * src_h * 4);
    assert_eq!(dst.len(), dst_w * dst_h * 4);
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }

    let mut tmp = vec![0.0f32; dst_w * src_h * 4];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    // Horizontal pass: src_w x src_h -> dst_w x src_h
    for dx in 0..dst_w {
        let gx = (dx as f32 + 0.5) * scale_x - 0.5;
        let ix = gx.floor() as isize;
        let fx = gx - ix as f32;
        let weights = [
            catmull_rom(fx + 1.0),
            catmull_rom(fx),
            catmull_rom(fx - 1.0),
            catmull_rom(fx - 2.0),
        ];
        let xs = [
            (ix - 1).clamp(0, src_w as isize - 1) as usize,
            ix.clamp(0, src_w as isize - 1) as usize,
            (ix + 1).clamp(0, src_w as isize - 1) as usize,
            (ix + 2).clamp(0, src_w as isize - 1) as usize,
        ];
        for y in 0..src_h {
            let row = y * src_w * 4;
            let out_off = (y * dst_w + dx) * 4;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for k in 0..4 {
                let s = row + xs[k] * 4;
                let w = weights[k];
                r += src[s] as f32 * w;
                g += src[s + 1] as f32 * w;
                b += src[s + 2] as f32 * w;
            }
            tmp[out_off] = r;
            tmp[out_off + 1] = g;
            tmp[out_off + 2] = b;
            tmp[out_off + 3] = 255.0;
        }
    }

    // Vertical pass: dst_w x src_h -> dst_w x dst_h
    for dy in 0..dst_h {
        let gy = (dy as f32 + 0.5) * scale_y - 0.5;
        let iy = gy.floor() as isize;
        let fy = gy - iy as f32;
        let weights = [
            catmull_rom(fy + 1.0),
            catmull_rom(fy),
            catmull_rom(fy - 1.0),
            catmull_rom(fy - 2.0),
        ];
        let ys = [
            (iy - 1).clamp(0, src_h as isize - 1) as usize,
            iy.clamp(0, src_h as isize - 1) as usize,
            (iy + 1).clamp(0, src_h as isize - 1) as usize,
            (iy + 2).clamp(0, src_h as isize - 1) as usize,
        ];
        for x in 0..dst_w {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for k in 0..4 {
                let t = (ys[k] * dst_w + x) * 4;
                let w = weights[k];
                r += tmp[t] * w;
                g += tmp[t + 1] * w;
                b += tmp[t + 2] * w;
            }
            let out_off = (dy * dst_w + x) * 4;
            dst[out_off] = r.round().clamp(0.0, 255.0) as u8;
            dst[out_off + 1] = g.round().clamp(0.0, 255.0) as u8;
            dst[out_off + 2] = b.round().clamp(0.0, 255.0) as u8;
            dst[out_off + 3] = 255;
        }
    }
}

#[inline]
fn sample_chroma_bilinear(plane: &[u8], uv_w: usize, uv_h: usize, x: usize, y: usize) -> f32 {
    let cx0 = x / 2;
    let cx1 = if x % 2 == 0 {
        cx0.saturating_sub(1)
    } else {
        (cx0 + 1).min(uv_w - 1)
    };
    let cy0 = y / 2;
    let cy1 = if y % 2 == 0 {
        cy0.saturating_sub(1)
    } else {
        (cy0 + 1).min(uv_h - 1)
    };

    let p00 = plane[cy0 * uv_w + cx0] as f32;
    let p10 = plane[cy0 * uv_w + cx1] as f32;
    let p01 = plane[cy1 * uv_w + cx0] as f32;
    let p11 = plane[cy1 * uv_w + cx1] as f32;

    let top = 0.75 * p00 + 0.25 * p10;
    let bot = 0.75 * p01 + 0.25 * p11;
    0.75 * top + 0.25 * bot
}

/// Converts planar 8-bit YUV 4:2:0 to packed `0x00RRGGBB` pixels for `minifb`.
pub fn yuv420_to_rgb32(frame: &Yuv420Frame, out: &mut [u32]) {
    let w = frame.width;
    let h = frame.height;
    assert_eq!(out.len(), w * h);
    let y_len = w * h;
    let uv_w = w / 2;
    let uv_h = h / 2;
    let u_plane = &frame.data[y_len..y_len + uv_w * uv_h];
    let v_plane = &frame.data[y_len + uv_w * uv_h..];

    for y in 0..h {
        for x in 0..w {
            let yv = frame.data[y * w + x] as f32;
            let uv = sample_chroma_bilinear(u_plane, uv_w, uv_h, x, y) - 128.0;
            let vv = sample_chroma_bilinear(v_plane, uv_w, uv_h, x, y) - 128.0;

            let c = (yv - 16.0).max(0.0);
            let r = (1.164 * c + 1.596 * vv).clamp(0.0, 255.0) as u32;
            let g = (1.164 * c - 0.392 * uv - 0.813 * vv).clamp(0.0, 255.0) as u32;
            let b = (1.164 * c + 2.017 * uv).clamp(0.0, 255.0) as u32;
            out[y * w + x] = (r << 16) | (g << 8) | b;
        }
    }
}

/// Converts planar 8-bit YUV 4:2:0 to packed RGBA8 bytes (`[r, g, b, 255]`) for `egui`.
pub fn yuv420_to_rgba(frame: &Yuv420Frame, out: &mut [u8]) {
    let w = frame.width;
    let h = frame.height;
    assert_eq!(out.len(), w * h * 4);
    let y_len = w * h;
    let uv_w = w / 2;
    let uv_h = h / 2;
    let u_plane = &frame.data[y_len..y_len + uv_w * uv_h];
    let v_plane = &frame.data[y_len + uv_w * uv_h..];

    for y in 0..h {
        for x in 0..w {
            let yv = frame.data[y * w + x] as f32;
            let uv = sample_chroma_bilinear(u_plane, uv_w, uv_h, x, y) - 128.0;
            let vv = sample_chroma_bilinear(v_plane, uv_w, uv_h, x, y) - 128.0;

            let c = (yv - 16.0).max(0.0);
            let off = (y * w + x) * 4;
            out[off] = (1.164 * c + 1.596 * vv).clamp(0.0, 255.0) as u8;
            out[off + 1] = (1.164 * c - 0.392 * uv - 0.813 * vv).clamp(0.0, 255.0) as u8;
            out[off + 2] = (1.164 * c + 2.017 * uv).clamp(0.0, 255.0) as u8;
            out[off + 3] = 255;
        }
    }
}

/// Selectable camera option for the GUI lobby dropdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraDevice {
    /// Device path (e.g. `"/dev/video0"`), or `None` for the synthetic test pattern.
    pub path: Option<String>,
    pub label: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V4lPixelFormat {
    Yuyv,
    Nv12,
    Yu12,
    Yv12,
    Uyvy,
    Mjpg,
    Rgb3,
    Bgr3,
}

const PREFERRED_V4L_FORMATS: [[u8; 4]; 8] = [
    *b"YUYV", *b"NV12", *b"YU12", *b"YV12", *b"UYVY", *b"MJPG", *b"RGB3", *b"BGR3",
];

fn parse_v4l_format(fourcc: FourCC) -> Option<V4lPixelFormat> {
    match &fourcc.repr {
        b"YUYV" => Some(V4lPixelFormat::Yuyv),
        b"NV12" => Some(V4lPixelFormat::Nv12),
        b"YU12" => Some(V4lPixelFormat::Yu12),
        b"YV12" => Some(V4lPixelFormat::Yv12),
        b"UYVY" => Some(V4lPixelFormat::Uyvy),
        b"MJPG" => Some(V4lPixelFormat::Mjpg),
        b"RGB3" => Some(V4lPixelFormat::Rgb3),
        b"BGR3" => Some(V4lPixelFormat::Bgr3),
        _ => None,
    }
}

fn is_supported_v4l_format(fourcc: FourCC) -> bool {
    parse_v4l_format(fourcc).is_some()
}

fn pick_preferred_v4l_format(available: &[FourCC]) -> Option<FourCC> {
    PREFERRED_V4L_FORMATS.iter().find_map(|pref| {
        available.iter().copied().find(|f| f.repr == *pref)
    })
}

/// Lists available Linux V4L2 video-capture cameras that support a color format
/// (`YUYV`, `NV12`, `YU12`, `YV12`, `UYVY`, `MJPG`, `RGB3`, or `BGR3`), excluding
/// IR/grayscale-only (`GREY`, `Y16 `) and metadata nodes, followed by the synthetic test source.
pub fn list_cameras() -> Vec<CameraDevice> {
    let mut cams = Vec::new();
    for node in enum_v4l_devices() {
        let path_str = node.path().to_string_lossy().into_owned();
        if let Ok(dev) = V4lDevice::with_path(node.path())
            && let Ok(caps) = dev.query_caps()
            && caps.capabilities.contains(V4lCapFlags::VIDEO_CAPTURE)
            && let Ok(formats) = dev.enum_formats()
            && formats.iter().any(|f| is_supported_v4l_format(f.fourcc))
        {
            let name = node
                .name()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| caps.card.clone());
            cams.push(CameraDevice {
                path: Some(path_str.clone()),
                label: format!("{path_str} — {name}"),
            });
        }
    }
    cams.push(CameraDevice {
        path: None,
        label: "Synthetic (Test Pattern)".into(),
    });
    cams
}

/// Capture geometry, frame rate, and pre-filtering options for a bandwidth tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoCaptureConfig {
    pub dst_w: usize,
    pub dst_h: usize,
    pub fps: u32,
    pub use_frame_averager: bool,
    pub use_temporal_denoiser: bool,
}

impl VideoCaptureConfig {
    pub const fn dialup_default(fps: u32) -> Self {
        Self {
            dst_w: DEFAULT_WIDTH,
            dst_h: DEFAULT_HEIGHT,
            fps,
            use_frame_averager: true,
            use_temporal_denoiser: true,
        }
    }

    pub const fn from_tier(tier: &TierProfile, fps: u32) -> Self {
        Self {
            dst_w: tier.video_width,
            dst_h: tier.video_height,
            fps,
            use_frame_averager: tier.use_frame_averager,
            use_temporal_denoiser: tier.use_temporal_denoiser,
        }
    }
}

/// Spawns a synthetic talking-head YUV420 source at the given resolution and frame rate.
pub fn spawn_synthetic_video_sized(
    width: usize,
    height: usize,
    target_fps: u32,
) -> mpsc::Receiver<Yuv420Frame> {
    let (tx, rx) = mpsc::channel::<Yuv420Frame>(2);
    let fps = target_fps.max(1);
    let interval_ms = (1000 / fps) as u64;

    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(interval_ms));
        let mut idx = 0usize;
        loop {
            tick.tick().await;
            let frame = generate_talking_head_frame(width, height, idx, fps);
            idx += 1;
            if tx.is_closed() {
                break;
            }
            let _ = tx.try_send(frame);
        }
    });

    rx
}

/// Motion-adaptive temporal denoiser with float accumulator applied to webcam frames after scaling.
/// Uses a low static floor (0.12 luma / 0.08 chroma) to suppress crawling sensor noise while ramping
/// smoothly to 1.0 on real motion.
pub struct TemporalDenoiser {
    state: Vec<f32>,
    width: usize,
    height: usize,
}

impl TemporalDenoiser {
    pub fn new() -> Self {
        Self {
            state: Vec::new(),
            width: 0,
            height: 0,
        }
    }

    pub fn process(&mut self, frame: &mut Yuv420Frame) {
        if self.state.len() != frame.data.len()
            || self.width != frame.width
            || self.height != frame.height
        {
            self.width = frame.width;
            self.height = frame.height;
            self.state = frame.data.iter().map(|&v| v as f32).collect();
            return;
        }
        let y_len = frame.width * frame.height;
        for (i, (cur, p)) in frame.data.iter_mut().zip(self.state.iter_mut()).enumerate() {
            let p_f = *p;
            let d = *cur as f32 - p_f;
            let w = if i < y_len {
                ((d.abs() - 3.0) / 10.0).clamp(0.12, 1.0)
            } else {
                ((d.abs() - 2.0) / 8.0).clamp(0.08, 1.0)
            };
            let next = p_f + w * d;
            *p = next;
            *cur = next.round().clamp(0.0, 255.0) as u8;
        }
    }
}

impl Default for TemporalDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

/// Motion-gated multi-frame averager that blends up to 3 consecutive camera frames before
/// each encode tick to cut raw sensor noise before denoising/encoding.
pub struct FrameAverager {
    sum: Vec<u32>,
    count: u32,
    width: usize,
    height: usize,
}

impl FrameAverager {
    pub const MAX_AVG_FRAMES: usize = 3;
    const MOTION_RESET_MAD: f32 = 4.5;

    pub fn new() -> Self {
        Self {
            sum: Vec::new(),
            count: 0,
            width: 0,
            height: 0,
        }
    }

    pub fn push(&mut self, frame: &Yuv420Frame) {
        if self.count == 0
            || self.width != frame.width
            || self.height != frame.height
            || self.sum.len() != frame.data.len()
        {
            self.reset_to(frame);
            return;
        }

        let y_len = frame.width * frame.height;
        let mut sad = 0u64;
        for i in 0..y_len {
            let avg = self.sum[i] / self.count;
            sad += (frame.data[i] as i32 - avg as i32).unsigned_abs() as u64;
        }
        let mad = sad as f32 / y_len.max(1) as f32;
        if mad > Self::MOTION_RESET_MAD {
            self.reset_to(frame);
            return;
        }

        if (self.count as usize) < Self::MAX_AVG_FRAMES {
            for (s, &v) in self.sum.iter_mut().zip(frame.data.iter()) {
                *s += v as u32;
            }
            self.count += 1;
        }
    }

    pub fn take(&mut self) -> Option<Yuv420Frame> {
        if self.count == 0 {
            return None;
        }
        let count = self.count;
        let half = count / 2;
        let data = self
            .sum
            .iter()
            .map(|&s| ((s + half) / count).min(255) as u8)
            .collect();
        self.count = 0;
        Some(Yuv420Frame {
            width: self.width,
            height: self.height,
            data,
        })
    }

    fn reset_to(&mut self, frame: &Yuv420Frame) {
        self.width = frame.width;
        self.height = frame.height;
        self.sum = frame.data.iter().map(|&v| v as u32).collect();
        self.count = 1;
    }
}

impl Default for FrameAverager {
    fn default() -> Self {
        Self::new()
    }
}

/// Opens a Linux V4L2 camera, negotiates the highest-priority supported color format
/// (`YUYV`, `NV12`, `YU12`, `YV12`, `UYVY`, `MJPG`, `RGB3`, or `BGR3`), scales to
/// `160x120` YUV420, and returns the frame receiver plus the capture thread handle so
/// callers can join it to guarantee the V4L2 device is closed.
pub fn spawn_v4l_capture_handle(
    device_path: &str,
    target_fps: u32,
) -> Result<(mpsc::Receiver<Yuv420Frame>, std::thread::JoinHandle<()>), Box<dyn std::error::Error + Send + Sync>> {
    spawn_v4l_capture_handle_with_config(device_path, VideoCaptureConfig::dialup_default(target_fps))
}

/// Opens a Linux V4L2 camera configured for `cfg`'s target resolution, FPS, and denoise pipeline.
pub fn spawn_v4l_capture_handle_with_config(
    device_path: &str,
    cfg: VideoCaptureConfig,
) -> Result<(mpsc::Receiver<Yuv420Frame>, std::thread::JoinHandle<()>), Box<dyn std::error::Error + Send + Sync>> {
    let dev = V4lDevice::with_path(device_path)?;
    let available: Vec<FourCC> = dev
        .enum_formats()
        .map(|descs| descs.into_iter().map(|d| d.fourcc).collect())
        .unwrap_or_default();
    let preferred = pick_preferred_v4l_format(&available).unwrap_or_else(|| FourCC::new(b"YUYV"));
    let req_w = cfg.dst_w.max(640) as u32;
    let req_h = cfg.dst_h.max(480) as u32;
    let requested = V4lFormat::new(req_w, req_h, preferred);
    let fmt = dev.set_format(&requested)?;
    let Some(pixel_fmt) = parse_v4l_format(fmt.fourcc) else {
        return Err(format!(
            "unsupported V4L2 pixel format {:?} on {device_path} (need one of YUYV, NV12, YU12, YV12, UYVY, MJPG, RGB3, BGR3)",
            std::str::from_utf8(&fmt.fourcc.repr).unwrap_or("????")
        )
        .into());
    };

    let width = fmt.width as usize;
    let height = fmt.height as usize;
    let stride = fmt.stride as usize;
    let dst_w = cfg.dst_w;
    let dst_h = cfg.dst_h;
    let use_avg = cfg.use_frame_averager;
    let use_denoise = cfg.use_temporal_denoiser;
    let mut stream = V4lStream::with_buffers(&dev, V4lBufType::VideoCapture, 2)?
        .start()
        .map_err(|(err, _)| err)?;

    let (tx, rx) = mpsc::channel::<Yuv420Frame>(2);
    let min_interval = Duration::from_millis((1000 / cfg.fps.max(1)) as u64);

    let handle = std::thread::Builder::new()
        .name("v4l2-capture".into())
        .spawn(move || {
            let mut last_sent = Instant::now() - min_interval;
            let mut averager = FrameAverager::new();
            let mut denoiser = TemporalDenoiser::new();
            let avg_window = min_interval.min(Duration::from_millis(85));
            loop {
                if tx.is_closed() {
                    break;
                }
                let Ok((buf, meta)) = stream.next_frame() else {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                };
                let elapsed = last_sent.elapsed();
                if use_avg {
                    if elapsed + avg_window < min_interval {
                        continue;
                    }
                } else if elapsed < min_interval {
                    continue;
                }
                let len = (meta.bytesused as usize).min(buf.len());
                let raw = &buf[..len];

                let maybe_frame = match pixel_fmt {
                    V4lPixelFormat::Yuyv => Some(packed_422_to_yuv420_scaled(
                        raw, width, height, stride, dst_w, dst_h, false,
                    )),
                    V4lPixelFormat::Uyvy => Some(packed_422_to_yuv420_scaled(
                        raw, width, height, stride, dst_w, dst_h, true,
                    )),
                    V4lPixelFormat::Nv12 => Some(nv12_to_yuv420_scaled_stride(
                        raw, width, height, stride, dst_w, dst_h,
                    )),
                    V4lPixelFormat::Yu12 => Some(yuv420p_to_yuv420_scaled_stride(
                        raw, width, height, stride, dst_w, dst_h, false,
                    )),
                    V4lPixelFormat::Yv12 => Some(yuv420p_to_yuv420_scaled_stride(
                        raw, width, height, stride, dst_w, dst_h, true,
                    )),
                    V4lPixelFormat::Rgb3 => Some(rgb_or_bgr24_to_yuv420_scaled(
                        raw, width, height, stride, dst_w, dst_h, false,
                    )),
                    V4lPixelFormat::Bgr3 => Some(rgb_or_bgr24_to_yuv420_scaled(
                        raw, width, height, stride, dst_w, dst_h, true,
                    )),
                    V4lPixelFormat::Mjpg => {
                        let mut dec = JpegDecoder::new(ZCursor::new(raw));
                        match dec.decode() {
                            Ok(rgb) => {
                                let (jw, jh) = dec.dimensions().unwrap_or((width, height));
                                Some(rgb24_to_yuv420_scaled(&rgb, jw, jh, dst_w, dst_h))
                            }
                            Err(_) => None,
                        }
                    }
                };

                if let Some(mut frame) = maybe_frame {
                    if use_avg {
                        averager.push(&frame);
                        if elapsed >= min_interval
                            && let Some(mut averaged) = averager.take()
                        {
                            if use_denoise {
                                denoiser.process(&mut averaged);
                            }
                            last_sent = Instant::now();
                            let _ = tx.try_send(averaged);
                        }
                    } else {
                        if use_denoise {
                            denoiser.process(&mut frame);
                        }
                        last_sent = Instant::now();
                        let _ = tx.try_send(frame);
                    }
                }
            }
        })?;

    Ok((rx, handle))
}

/// Opens the requested V4L2 camera using `cfg`, falling back to sized synthetic video on error or `None`.
pub fn open_video_source_with_config(
    camera_path: Option<&str>,
    cfg: VideoCaptureConfig,
) -> mpsc::Receiver<Yuv420Frame> {
    match camera_path {
        None => spawn_synthetic_video_sized(cfg.dst_w, cfg.dst_h, cfg.fps),
        Some(path) => match spawn_v4l_capture_handle_with_config(path, cfg) {
            Ok((rx, _)) => rx,
            Err(err) => {
                eprintln!(
                    "warning: could not open camera {path} ({err}); falling back to synthetic video"
                );
                spawn_synthetic_video_sized(cfg.dst_w, cfg.dst_h, cfg.fps)
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuyv_to_yuv420_scaling() {
        // 4x2 YUYV frame with uniform Y=120, U=100, V=150
        let mut yuyv = Vec::with_capacity(4 * 2 * 2);
        for _ in 0..(4 * 2 / 2) {
            yuyv.extend_from_slice(&[120, 100, 120, 150]);
        }
        let f = yuyv_to_yuv420_scaled(&yuyv, 4, 2, 2, 2);
        assert_eq!(f.width, 2);
        assert_eq!(f.height, 2);
        assert!(f.y_plane().iter().all(|&v| v == 120));
        assert_eq!(f.data[4], 100);
        assert_eq!(f.data[5], 150);
    }

    #[test]
    fn rgb24_yuv420_rgb32_roundtrip_sanity() {
        let mut rgb = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            rgb.extend_from_slice(&[200, 120, 80]);
        }
        let yuv = rgb24_to_yuv420_scaled(&rgb, 4, 4, 4, 4);
        let mut rgb32 = vec![0u32; 16];
        yuv420_to_rgb32(&yuv, &mut rgb32);
        let px = rgb32[0];
        let r = ((px >> 16) & 0xff) as i32;
        let g = ((px >> 8) & 0xff) as i32;
        let b = (px & 0xff) as i32;
        assert!((r - 200).abs() <= 15, "r={r}");
        assert!((g - 120).abs() <= 15, "g={g}");
        assert!((b - 80).abs() <= 15, "b={b}");
    }

    #[test]
    fn yuv420_to_rgba_conversion() {
        let mut rgb = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            rgb.extend_from_slice(&[200, 120, 80]);
        }
        let yuv = rgb24_to_yuv420_scaled(&rgb, 4, 4, 4, 4);
        let mut rgba = vec![0u8; 4 * 4 * 4];
        yuv420_to_rgba(&yuv, &mut rgba);
        assert!((rgba[0] as i32 - 200).abs() <= 15, "r={}", rgba[0]);
        assert!((rgba[1] as i32 - 120).abs() <= 15, "g={}", rgba[1]);
        assert!((rgba[2] as i32 - 80).abs() <= 15, "b={}", rgba[2]);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn yuyv_to_yuv420_box_averages() {
        // 4x2 YUYV with alternating Y=100, Y=200 on every pair -> average 150
        let yuyv = [
            100, 128, 200, 128, 100, 128, 200, 128, // row 0
            100, 128, 200, 128, 100, 128, 200, 128, // row 1
        ];
        let f = yuyv_to_yuv420_scaled(&yuyv, 4, 2, 2, 2);
        assert_eq!(f.y_plane(), &[150, 150, 150, 150]);
    }

    #[test]
    fn upscale_rgba_bicubic_uniform_and_gradient() {
        // Uniform color should be preserved exactly
        let src = [120u8, 80, 200, 255].repeat(4);
        let mut dst = vec![0u8; 6 * 6 * 4];
        upscale_rgba_bicubic(&src, 2, 2, &mut dst, 6, 6);
        for px in dst.chunks_exact(4) {
            assert_eq!(px, &[120, 80, 200, 255]);
        }

        // Horizontal gradient should stay monotonic-smooth in the interior
        let grad = [
            0u8, 0, 0, 255, 255, 255, 255, 255,
            0u8, 0, 0, 255, 255, 255, 255, 255,
        ];
        let mut out = vec![0u8; 6 * 4 * 4];
        upscale_rgba_bicubic(&grad, 2, 2, &mut out, 6, 4);
        let mid_r = out[(1 * 6 + 3) * 4];
        assert!(mid_r > 100 && mid_r < 220, "mid_r={mid_r}");
        assert_eq!(out[(1 * 6 + 3) * 4 + 3], 255);
    }

    #[test]
    fn live_bitrate_update_encodes_and_decodes() {
        let mut enc =
            Av2Encoder::new(DEFAULT_WIDTH, DEFAULT_HEIGHT, 5, 12_000, 42).expect("encoder init");
        let mut dec = Av2Decoder::new();

        for i in 0..8 {
            if i == 4 {
                enc.set_target_bitrate(22_000).expect("set_target_bitrate");
            }
            let src = generate_talking_head_frame(DEFAULT_WIDTH, DEFAULT_HEIGHT, i, 5);
            let pkt = enc.encode(&src).expect("encode");
            if pkt.data.is_empty() {
                continue;
            }
            let recon = dec.decode(&pkt.data).expect("decode");
            assert_eq!(recon.width, DEFAULT_WIDTH);
            assert_eq!(recon.height, DEFAULT_HEIGHT);
        }
    }

    #[test]
    fn temporal_denoiser_suppresses_static_noise_and_tracks_motion() {
        let mut denoiser = TemporalDenoiser::new();
        let w = 16;
        let h = 16;
        let y_len = w * h;

        let mut prev_y: Option<Vec<u8>> = None;
        let mut last_y = Vec::new();
        let mut last_mad = 0.0f32;
        for f in 0..20usize {
            let mut frame = Yuv420Frame::new(w, h);
            for i in 0..y_len {
                // Deterministic pseudo-noise in -4..=4 around 128
                let n = ((f * 37 + i * 13) % 9) as i32 - 4;
                frame.data[i] = (128 + n) as u8;
            }
            denoiser.process(&mut frame);
            let cur_y = frame.y_plane().to_vec();
            if let Some(ref py) = prev_y {
                let sad: u32 = cur_y
                    .iter()
                    .zip(py.iter())
                    .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs())
                    .sum();
                last_mad = sad as f32 / y_len as f32;
            }
            prev_y = Some(cur_y.clone());
            last_y = cur_y;
        }
        let max_err = last_y
            .iter()
            .map(|&v| (v as i32 - 128).unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(max_err < 2, "expected max_err < 2, got {max_err}");
        assert!(last_mad < 1.0, "expected last_mad < 1.0, got {last_mad}");

        // Large step change (motion) should track immediately with zero ghosting.
        let mut moved = Yuv420Frame::new(w, h);
        moved.data[..y_len].fill(180);
        denoiser.process(&mut moved);
        assert!(moved.y_plane().iter().all(|&v| v == 180));
    }

    #[test]
    fn frame_averager_averages_static_and_resets_on_motion() {
        let mut avg = FrameAverager::new();
        for y in [126u8, 128u8, 130u8] {
            let mut f = Yuv420Frame::new(8, 8);
            f.data[..64].fill(y);
            avg.push(&f);
        }
        let out = avg.take().expect("averaged frame");
        assert!(out.y_plane().iter().all(|&v| v == 128));
        assert!(avg.take().is_none());

        let mut still = Yuv420Frame::new(8, 8);
        still.data[..64].fill(128);
        avg.push(&still);

        let mut moved = Yuv420Frame::new(8, 8);
        moved.data[..64].fill(180);
        avg.push(&moved);

        let out2 = avg.take().expect("reset frame");
        assert!(out2.y_plane().iter().all(|&v| v == 180));
    }

    #[test]
    fn supported_v4l_format_filters_ir_and_other_formats() {
        for tag in PREFERRED_V4L_FORMATS {
            assert!(is_supported_v4l_format(FourCC::new(&tag)));
        }
        assert!(!is_supported_v4l_format(FourCC::new(b"GREY")));
        assert!(!is_supported_v4l_format(FourCC::new(b"Y16 ")));
        assert!(!is_supported_v4l_format(FourCC::new(b"H264")));
        assert!(!is_supported_v4l_format(FourCC::new(b"RGGB")));

        assert_eq!(
            pick_preferred_v4l_format(&[
                FourCC::new(b"GREY"),
                FourCC::new(b"MJPG"),
                FourCC::new(b"NV12"),
            ]),
            Some(FourCC::new(b"NV12"))
        );
        assert_eq!(
            pick_preferred_v4l_format(&[FourCC::new(b"BGR3"), FourCC::new(b"RGB3")]),
            Some(FourCC::new(b"RGB3"))
        );
        assert_eq!(
            pick_preferred_v4l_format(&[FourCC::new(b"GREY"), FourCC::new(b"Y16 ")]),
            None
        );
    }

    #[test]
    fn uyvy_to_yuv420_scaling() {
        // 4x2 UYVY frame with uniform Y=120, U=100, V=150
        let mut uyvy = Vec::with_capacity(4 * 2 * 2);
        for _ in 0..(4 * 2 / 2) {
            uyvy.extend_from_slice(&[100, 120, 150, 120]);
        }
        let f = uyvy_to_yuv420_scaled(&uyvy, 4, 2, 2, 2);
        assert_eq!(f.width, 2);
        assert_eq!(f.height, 2);
        assert!(f.y_plane().iter().all(|&v| v == 120));
        assert_eq!(f.data[4], 100);
        assert_eq!(f.data[5], 150);
    }

    #[test]
    fn nv12_to_yuv420_scaling() {
        // 4x2 NV12: Y=110 (8 bytes), interleaved UV=[90, 160, 90, 160] (4 bytes)
        let mut nv12 = vec![110u8; 8];
        nv12.extend_from_slice(&[90, 160, 90, 160]);
        let f = nv12_to_yuv420_scaled(&nv12, 4, 2, 2, 2);
        assert!(f.y_plane().iter().all(|&v| v == 110));
        assert_eq!(f.data[4], 90);
        assert_eq!(f.data[5], 160);
    }

    #[test]
    fn yu12_and_yv12_to_yuv420_scaling() {
        // 4x2 planar: Y=130 (8 B), plane1=100 (2 B), plane2=170 (2 B)
        let mut src = vec![130u8; 8];
        src.extend_from_slice(&[100, 100, 170, 170]);
        let yu12 = yu12_to_yuv420_scaled(&src, 4, 2, 2, 2);
        assert!(yu12.y_plane().iter().all(|&v| v == 130));
        assert_eq!(yu12.data[4], 100);
        assert_eq!(yu12.data[5], 170);

        let yv12 = yv12_to_yuv420_scaled(&src, 4, 2, 2, 2);
        assert!(yv12.y_plane().iter().all(|&v| v == 130));
        assert_eq!(yv12.data[4], 170);
        assert_eq!(yv12.data[5], 100);
    }

    #[test]
    fn bgr24_matches_rgb24_conversion() {
        let mut rgb = Vec::with_capacity(4 * 4 * 3);
        let mut bgr = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            rgb.extend_from_slice(&[200, 120, 80]);
            bgr.extend_from_slice(&[80, 120, 200]);
        }
        let yuv_rgb = rgb24_to_yuv420_scaled(&rgb, 4, 4, 2, 2);
        let yuv_bgr = bgr24_to_yuv420_scaled(&bgr, 4, 4, 2, 2);
        assert_eq!(yuv_rgb.data, yuv_bgr.data);
    }
}
