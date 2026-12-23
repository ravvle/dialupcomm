use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use minifb::{Key, Window, WindowOptions};
use tokio::sync::mpsc;

use crate::video::{Yuv420Frame, yuv420_to_rgb32};

/// Handle to either a live `minifb` window or a headless frame counter sink.
pub struct VideoWindowHandle {
    pub frame_tx: mpsc::Sender<Yuv420Frame>,
    pub closed: Arc<AtomicBool>,
    pub displayed_frames: Arc<AtomicUsize>,
}

/// Spawns a barebones `minifb` desktop window showing the remote AV2 stream upscaled by `scale`.
pub fn spawn_video_window(
    title: &str,
    width: usize,
    height: usize,
    scale: usize,
) -> Result<VideoWindowHandle, Box<dyn std::error::Error + Send + Sync>> {
    let scale = scale.max(1);
    let win_w = width * scale;
    let win_h = height * scale;
    let title = title.to_owned();

    let (frame_tx, mut frame_rx) = mpsc::channel::<Yuv420Frame>(4);
    let closed = Arc::new(AtomicBool::new(false));
    let displayed_frames = Arc::new(AtomicUsize::new(0));
    let closed_thr = Arc::clone(&closed);
    let displayed_thr = Arc::clone(&displayed_frames);

    std::thread::Builder::new()
        .name("minifb-ui".into())
        .spawn(move || {
            let mut window = match Window::new(
                &title,
                win_w,
                win_h,
                WindowOptions {
                    resize: false,
                    ..WindowOptions::default()
                },
            ) {
                Ok(w) => w,
                Err(e) => {
                    eprintln!("failed to open minifb window: {e}");
                    closed_thr.store(true, Ordering::Relaxed);
                    return;
                }
            };
            window.set_target_fps(30);

            let mut rgb_src = vec![0u32; width * height];
            let mut rgb_scaled = vec![0u32; win_w * win_h];

            while window.is_open() && !window.is_key_down(Key::Escape) {
                // Drain to the latest available frame to avoid display lag.
                let mut latest = None;
                while let Ok(frame) = frame_rx.try_recv() {
                    latest = Some(frame);
                }
                if let Some(frame) = latest {
                    if frame.width == width && frame.height == height {
                        yuv420_to_rgb32(&frame, &mut rgb_src);
                        for y in 0..height {
                            for x in 0..width {
                                let px = rgb_src[y * width + x];
                                for sy in 0..scale {
                                    let row_off = (y * scale + sy) * win_w + x * scale;
                                    rgb_scaled[row_off..row_off + scale].fill(px);
                                }
                            }
                        }
                        displayed_thr.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if window.update_with_buffer(&rgb_scaled, win_w, win_h).is_err() {
                    break;
                }
            }
            closed_thr.store(true, Ordering::Relaxed);
        })?;

    Ok(VideoWindowHandle {
        frame_tx,
        closed,
        displayed_frames,
    })
}

/// Headless sink that counts decoded video frames without opening a GUI window.
pub fn spawn_headless_sink() -> VideoWindowHandle {
    let (frame_tx, mut frame_rx) = mpsc::channel::<Yuv420Frame>(8);
    let closed = Arc::new(AtomicBool::new(false));
    let displayed_frames = Arc::new(AtomicUsize::new(0));
    let displayed_task = Arc::clone(&displayed_frames);

    tokio::spawn(async move {
        while frame_rx.recv().await.is_some() {
            displayed_task.fetch_add(1, Ordering::Relaxed);
        }
    });

    VideoWindowHandle {
        frame_tx,
        closed,
        displayed_frames,
    }
}
