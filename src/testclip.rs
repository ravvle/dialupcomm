use std::fs;
use std::path::Path;

use crate::video::Yuv420Frame;

/// Parses a YUV4MPEG2 (`.y4m`) file containing 8-bit 4:2:0 planar frames.
/// Returns `(frames, fps_num, fps_den)`.
pub fn load_y4m(path: &Path) -> Result<(Vec<Yuv420Frame>, u32, u32), Box<dyn std::error::Error>> {
    let data = fs::read(path)?;
    let header_end = data
        .iter()
        .position(|&b| b == b'\n')
        .ok_or("y4m missing header newline")?;
    let header = std::str::from_utf8(&data[..header_end])?;
    let mut parts = header.split_ascii_whitespace();
    if parts.next() != Some("YUV4MPEG2") {
        return Err("y4m missing YUV4MPEG2 signature".into());
    }

    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut fps_num: u32 = 30;
    let mut fps_den: u32 = 1;
    let mut chroma: Option<&str> = None;

    for token in parts {
        if let Some(rest) = token.strip_prefix('W') {
            width = Some(rest.parse()?);
        } else if let Some(rest) = token.strip_prefix('H') {
            height = Some(rest.parse()?);
        } else if let Some(rest) = token.strip_prefix('F') {
            if let Some((n, d)) = rest.split_once(':') {
                fps_num = n.parse()?;
                fps_den = d.parse()?;
            }
        } else if let Some(rest) = token.strip_prefix('C') {
            chroma = Some(rest);
        }
        // Ignore A, I, X, and any other unknown tags.
    }

    let width = width.ok_or("y4m missing width (W)")?;
    let height = height.ok_or("y4m missing height (H)")?;
    if width % 2 != 0 || height % 2 != 0 {
        return Err("y4m dimensions must be even for 4:2:0".into());
    }
    if fps_num == 0 || fps_den == 0 {
        return Err("y4m frame rate numerator/denominator must be non-zero".into());
    }
    match chroma {
        None | Some("420") | Some("420jpeg") | Some("420paldv") | Some("420mpeg2") => {}
        Some(other) => {
            return Err(format!("unsupported y4m colorspace C{other} (need 4:2:0)").into());
        }
    }

    let frame_bytes = width * height + 2 * (width / 2) * (height / 2);
    let mut pos = header_end + 1;
    let mut frames = Vec::new();

    while pos < data.len() {
        let Some(nl_rel) = data[pos..].iter().position(|&b| b == b'\n') else {
            break;
        };
        let line = std::str::from_utf8(&data[pos..pos + nl_rel])?;
        if !line.starts_with("FRAME") {
            return Err(format!("expected FRAME header in y4m at byte {pos}").into());
        }
        pos += nl_rel + 1;
        if pos + frame_bytes > data.len() {
            break;
        }
        let payload = data[pos..pos + frame_bytes].to_vec();
        pos += frame_bytes;
        frames.push(Yuv420Frame {
            width,
            height,
            data: payload,
        });
    }

    if frames.is_empty() {
        return Err("y4m contained no frames".into());
    }
    Ok((frames, fps_num, fps_den))
}

/// Center-crops a YUV420 frame to `(dst_w, dst_h)` using even offsets.
pub fn center_crop(frame: &Yuv420Frame, dst_w: usize, dst_h: usize) -> Yuv420Frame {
    assert!(dst_w <= frame.width && dst_h <= frame.height);
    assert_eq!(dst_w % 2, 0);
    assert_eq!(dst_h % 2, 0);
    let off_x = ((frame.width - dst_w) / 2) & !1;
    let off_y = ((frame.height - dst_h) / 2) & !1;

    let mut out = Yuv420Frame::new(dst_w, dst_h);
    // Copy Y
    for y in 0..dst_h {
        let src_start = (y + off_y) * frame.width + off_x;
        let dst_start = y * dst_w;
        out.data[dst_start..dst_start + dst_w]
            .copy_from_slice(&frame.data[src_start..src_start + dst_w]);
    }

    let src_uv_w = frame.width / 2;
    let src_uv_h = frame.height / 2;
    let src_y_len = frame.width * frame.height;
    let src_uv_len = src_uv_w * src_uv_h;

    let dst_uv_w = dst_w / 2;
    let dst_uv_h = dst_h / 2;
    let dst_y_len = dst_w * dst_h;
    let dst_uv_len = dst_uv_w * dst_uv_h;
    let uv_off_x = off_x / 2;
    let uv_off_y = off_y / 2;

    // Copy U and V
    for p in 0..2 {
        let src_plane = src_y_len + p * src_uv_len;
        let dst_plane = dst_y_len + p * dst_uv_len;
        for y in 0..dst_uv_h {
            let src_start = src_plane + (y + uv_off_y) * src_uv_w + uv_off_x;
            let dst_start = dst_plane + y * dst_uv_w;
            out.data[dst_start..dst_start + dst_uv_w]
                .copy_from_slice(&frame.data[src_start..src_start + dst_uv_w]);
        }
    }

    out
}

/// Standard SSIM on the luma (Y) plane using 8x8 windows with stride 4.
pub fn ssim_y(a: &Yuv420Frame, b: &Yuv420Frame) -> f64 {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    let w = a.width;
    let h = a.height;
    if w < 8 || h < 8 {
        return 1.0;
    }

    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    const WIN: usize = 8;
    const STEP: usize = 4;
    const N: f64 = (WIN * WIN) as f64;

    let ay = a.y_plane();
    let by = b.y_plane();

    let mut sum_ssim = 0.0f64;
    let mut windows = 0usize;

    let mut y0 = 0;
    while y0 + WIN <= h {
        let mut x0 = 0;
        while x0 + WIN <= w {
            let mut sum_a = 0.0f64;
            let mut sum_b = 0.0f64;
            let mut sum_a2 = 0.0f64;
            let mut sum_b2 = 0.0f64;
            let mut sum_ab = 0.0f64;

            for dy in 0..WIN {
                let row = (y0 + dy) * w + x0;
                for dx in 0..WIN {
                    let va = ay[row + dx] as f64;
                    let vb = by[row + dx] as f64;
                    sum_a += va;
                    sum_b += vb;
                    sum_a2 += va * va;
                    sum_b2 += vb * vb;
                    sum_ab += va * vb;
                }
            }

            let mu_a = sum_a / N;
            let mu_b = sum_b / N;
            let var_a = (sum_a2 / N - mu_a * mu_a).max(0.0);
            let var_b = (sum_b2 / N - mu_b * mu_b).max(0.0);
            let cov = sum_ab / N - mu_a * mu_b;

            let num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2);
            let den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
            sum_ssim += num / den;
            windows += 1;

            x0 += STEP;
        }
        y0 += STEP;
    }

    if windows == 0 {
        1.0
    } else {
        sum_ssim / windows as f64
    }
}

/// Deterministic Gaussian noise (xorshift64 + Box-Muller) added to all planes, clamped to 0..=255.
pub fn add_noise(frame: &Yuv420Frame, sigma: f64, seed: u64) -> Yuv420Frame {
    if sigma <= 0.0 {
        return frame.clone();
    }
    let mut state = if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed };
    let mut next_u01 = || -> f64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bits = (state >> 11) as f64;
        ((bits + 1.0) / ((1u64 << 53) as f64 + 1.0)).clamp(1e-12, 1.0 - 1e-12)
    };

    let mut out = frame.clone();
    let mut i = 0;
    while i < out.data.len() {
        let u1 = next_u01();
        let u2 = next_u01();
        let mag = (-2.0 * u1.ln()).sqrt() * sigma;
        let theta = std::f64::consts::TAU * u2;
        let z0 = mag * theta.cos();
        let z1 = mag * theta.sin();

        out.data[i] = (out.data[i] as f64 + z0).round().clamp(0.0, 255.0) as u8;
        if i + 1 < out.data.len() {
            out.data[i + 1] = (out.data[i + 1] as f64 + z1).round().clamp(0.0, 255.0) as u8;
        }
        i += 2;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssim_identical_and_noisy() {
        let mut a = Yuv420Frame::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                a.data[y * 32 + x] = ((x * 7 + y * 5) % 256) as u8;
            }
        }
        let s_same = ssim_y(&a, &a);
        assert!((s_same - 1.0).abs() < 1e-9, "expected 1.0, got {s_same}");

        let noisy = add_noise(&a, 10.0, 42);
        let s_noisy = ssim_y(&a, &noisy);
        assert!(s_noisy < 0.99 && s_noisy > 0.0, "unexpected noisy SSIM: {s_noisy}");
    }

    #[test]
    fn y4m_parser_reads_tiny_clip() {
        let w = 16usize;
        let h = 16usize;
        let y_len = w * h;
        let uv_len = (w / 2) * (h / 2);
        let mut bytes = b"YUV4MPEG2 W16 H16 F30000:1001 Ip A1:1 C420jpeg\n".to_vec();
        for val in [60u8, 180u8] {
            bytes.extend_from_slice(b"FRAME\n");
            bytes.extend(std::iter::repeat_n(val, y_len));
            bytes.extend(std::iter::repeat_n(128u8, uv_len * 2));
        }

        let tmp = std::env::temp_dir().join(format!("dialupcomm_test_{}.y4m", std::process::id()));
        fs::write(&tmp, &bytes).expect("write temp y4m");
        let (frames, fps_num, fps_den) = load_y4m(&tmp).expect("load y4m");
        let _ = fs::remove_file(&tmp);

        assert_eq!((fps_num, fps_den), (30000, 1001));
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].width, 16);
        assert_eq!(frames[0].height, 16);
        assert_eq!(frames[0].y_plane()[0], 60);
        assert_eq!(frames[1].y_plane()[0], 180);

        let cropped = center_crop(&frames[0], 8, 8);
        assert_eq!((cropped.width, cropped.height), (8, 8));
        assert_eq!(cropped.y_plane().len(), 64);
        assert!(cropped.y_plane().iter().all(|&p| p == 60));
    }
}
