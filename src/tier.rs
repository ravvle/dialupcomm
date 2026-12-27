use opus2::Bandwidth;

use crate::protocol::{MAX_DATAGRAM_PAYLOAD, WIRE_BUDGET_BPS};
use crate::video::{
    DEFAULT_BITRATE_BPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, MAX_VIDEO_BITRATE_BPS,
    MIN_VIDEO_BITRATE_BPS,
};

/// Ordered connection bandwidth tiers from sub-dialup (14.4k) up to LAN/Fiber (50 Mbps).
/// When two peers request different tiers, the lower (`min`) tier is negotiated for both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
#[repr(u8)]
pub enum BandwidthTier {
    UltraLow14k = 0,
    #[default]
    V90Dialup = 1,
    Isdn128k = 2,
    Dsl512k = 3,
    Broadband2m = 4,
    FastBroadband8m = 5,
    Lan50m = 6,
}

impl BandwidthTier {
    pub const ALL: [Self; 7] = [
        Self::UltraLow14k,
        Self::V90Dialup,
        Self::Isdn128k,
        Self::Dsl512k,
        Self::Broadband2m,
        Self::FastBroadband8m,
        Self::Lan50m,
    ];

    pub const fn id(self) -> u8 {
        self as u8
    }

    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::UltraLow14k),
            1 => Some(Self::V90Dialup),
            2 => Some(Self::Isdn128k),
            3 => Some(Self::Dsl512k),
            4 => Some(Self::Broadband2m),
            5 => Some(Self::FastBroadband8m),
            6 => Some(Self::Lan50m),
            _ => None,
        }
    }

    pub fn from_cli_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "14k" | "ultra-low" | "ultralow" | "sub-dialup" => Some(Self::UltraLow14k),
            "v90" | "dialup" | "27k" | "33k" | "56k" => Some(Self::V90Dialup),
            "128k" | "isdn" | "2g" => Some(Self::Isdn128k),
            "512k" | "dsl" | "3g" => Some(Self::Dsl512k),
            "2m" | "2mbps" | "broadband" => Some(Self::Broadband2m),
            "8m" | "8mbps" | "fast" | "fast-broadband" => Some(Self::FastBroadband8m),
            "50m" | "50mbps" | "lan" | "fiber" => Some(Self::Lan50m),
            _ => None,
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::UltraLow14k => "14k",
            Self::V90Dialup => "v90",
            Self::Isdn128k => "128k",
            Self::Dsl512k => "512k",
            Self::Broadband2m => "2m",
            Self::FastBroadband8m => "8m",
            Self::Lan50m => "50m",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::UltraLow14k => "Sub-dialup (14.4k)",
            Self::V90Dialup => "V.90 Dialup (27k)",
            Self::Isdn128k => "ISDN / 2G (128k)",
            Self::Dsl512k => "DSL / 3G (512k)",
            Self::Broadband2m => "Broadband (2 Mbps)",
            Self::FastBroadband8m => "Fast Broadband (8 Mbps)",
            Self::Lan50m => "LAN / Fiber (50 Mbps)",
        }
    }

    pub const fn short_summary(self) -> &'static str {
        match self {
            Self::UltraLow14k => "128×96 · 6k Opus · 120ms",
            Self::V90Dialup => "160×120 · 9k Opus · 120ms",
            Self::Isdn128k => "320×240 · 16k Opus · 60ms",
            Self::Dsl512k => "480×360 · 24k Opus · 40ms",
            Self::Broadband2m => "640×480 · 48k Opus · 20ms",
            Self::FastBroadband8m => "1280×720 · 64k Opus · 20ms",
            Self::Lan50m => "1280×720 · 80k Opus · 20ms",
        }
    }

    pub const fn profile(self) -> TierProfile {
        match self {
            Self::UltraLow14k => TierProfile {
                tier: self,
                wire_budget_bps: 14_000,
                max_datagram_payload: 360,
                pacer_burst_bytes: 600.0,
                audio: AudioTierConfig {
                    sample_rate: 16_000,
                    bitrate_bps: 6_000,
                    bandwidth: Bandwidth::Narrowband,
                    subframe_ms: 60,
                    subframes_per_packet: 2,
                },
                video_width: 128,
                video_height: 96,
                default_fps: 4,
                max_fps: 6,
                initial_video_bitrate_bps: 5_000,
                min_video_bitrate_bps: 2_500,
                max_video_bitrate_bps: 11_000,
                video_preset: VideoEncoderPreset::DialupExhaustive,
                keyframe_chunk_bytes: 260,
                keyframe_retry_ms: 500,
                use_frame_averager: true,
                use_temporal_denoiser: true,
                bicubic_upscale: true,
            },
            Self::V90Dialup => TierProfile {
                tier: self,
                wire_budget_bps: WIRE_BUDGET_BPS,
                max_datagram_payload: MAX_DATAGRAM_PAYLOAD,
                pacer_burst_bytes: 800.0,
                audio: AudioTierConfig {
                    sample_rate: 16_000,
                    bitrate_bps: 9_000,
                    bandwidth: Bandwidth::Wideband,
                    subframe_ms: 60,
                    subframes_per_packet: 2,
                },
                video_width: DEFAULT_WIDTH,
                video_height: DEFAULT_HEIGHT,
                default_fps: 6,
                max_fps: 10,
                initial_video_bitrate_bps: DEFAULT_BITRATE_BPS,
                min_video_bitrate_bps: MIN_VIDEO_BITRATE_BPS,
                max_video_bitrate_bps: MAX_VIDEO_BITRATE_BPS,
                video_preset: VideoEncoderPreset::DialupExhaustive,
                keyframe_chunk_bytes: 300,
                keyframe_retry_ms: 400,
                use_frame_averager: true,
                use_temporal_denoiser: true,
                bicubic_upscale: true,
            },
            Self::Isdn128k => TierProfile {
                tier: self,
                wire_budget_bps: 128_000,
                max_datagram_payload: 900,
                pacer_burst_bytes: 2_400.0,
                audio: AudioTierConfig {
                    sample_rate: 16_000,
                    bitrate_bps: 16_000,
                    bandwidth: Bandwidth::Wideband,
                    subframe_ms: 60,
                    subframes_per_packet: 1,
                },
                video_width: 320,
                video_height: 240,
                default_fps: 12,
                max_fps: 15,
                initial_video_bitrate_bps: 95_000,
                min_video_bitrate_bps: 30_000,
                max_video_bitrate_bps: 115_000,
                video_preset: VideoEncoderPreset::Standard("medium"),
                keyframe_chunk_bytes: 750,
                keyframe_retry_ms: 300,
                use_frame_averager: false,
                use_temporal_denoiser: true,
                bicubic_upscale: false,
            },
            Self::Dsl512k => TierProfile {
                tier: self,
                wire_budget_bps: 512_000,
                max_datagram_payload: 1_200,
                pacer_burst_bytes: 6_000.0,
                audio: AudioTierConfig {
                    sample_rate: 48_000,
                    bitrate_bps: 24_000,
                    bandwidth: Bandwidth::Superwideband,
                    subframe_ms: 40,
                    subframes_per_packet: 1,
                },
                video_width: 480,
                video_height: 360,
                default_fps: 15,
                max_fps: 24,
                initial_video_bitrate_bps: 420_000,
                min_video_bitrate_bps: 120_000,
                max_video_bitrate_bps: 470_000,
                video_preset: VideoEncoderPreset::Standard("fast"),
                keyframe_chunk_bytes: 1_100,
                keyframe_retry_ms: 200,
                use_frame_averager: false,
                use_temporal_denoiser: false,
                bicubic_upscale: false,
            },
            Self::Broadband2m => TierProfile {
                tier: self,
                wire_budget_bps: 2_000_000,
                max_datagram_payload: 1_200,
                pacer_burst_bytes: 24_000.0,
                audio: AudioTierConfig {
                    sample_rate: 48_000,
                    bitrate_bps: 48_000,
                    bandwidth: Bandwidth::Fullband,
                    subframe_ms: 20,
                    subframes_per_packet: 1,
                },
                video_width: 640,
                video_height: 480,
                default_fps: 24,
                max_fps: 30,
                initial_video_bitrate_bps: 1_700_000,
                min_video_bitrate_bps: 400_000,
                max_video_bitrate_bps: 1_850_000,
                video_preset: VideoEncoderPreset::Standard("faster"),
                keyframe_chunk_bytes: 1_150,
                keyframe_retry_ms: 150,
                use_frame_averager: false,
                use_temporal_denoiser: false,
                bicubic_upscale: false,
            },
            Self::FastBroadband8m => TierProfile {
                tier: self,
                wire_budget_bps: 8_000_000,
                max_datagram_payload: 1_200,
                pacer_burst_bytes: 64_000.0,
                audio: AudioTierConfig {
                    sample_rate: 48_000,
                    bitrate_bps: 64_000,
                    bandwidth: Bandwidth::Fullband,
                    subframe_ms: 20,
                    subframes_per_packet: 1,
                },
                video_width: 1280,
                video_height: 720,
                default_fps: 30,
                max_fps: 30,
                initial_video_bitrate_bps: 6_500_000,
                min_video_bitrate_bps: 1_500_000,
                max_video_bitrate_bps: 7_500_000,
                video_preset: VideoEncoderPreset::Standard("veryfast"),
                keyframe_chunk_bytes: 1_150,
                keyframe_retry_ms: 100,
                use_frame_averager: false,
                use_temporal_denoiser: false,
                bicubic_upscale: false,
            },
            Self::Lan50m => TierProfile {
                tier: self,
                wire_budget_bps: 50_000_000,
                max_datagram_payload: 1_200,
                pacer_burst_bytes: 250_000.0,
                audio: AudioTierConfig {
                    sample_rate: 48_000,
                    bitrate_bps: 80_000,
                    bandwidth: Bandwidth::Fullband,
                    subframe_ms: 20,
                    subframes_per_packet: 1,
                },
                video_width: 1280,
                video_height: 720,
                default_fps: 30,
                max_fps: 60,
                initial_video_bitrate_bps: 25_000_000,
                min_video_bitrate_bps: 5_000_000,
                max_video_bitrate_bps: 48_000_000,
                video_preset: VideoEncoderPreset::Standard("veryfast"),
                keyframe_chunk_bytes: 1_150,
                keyframe_retry_ms: 80,
                use_frame_averager: false,
                use_temporal_denoiser: false,
                bicubic_upscale: false,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoEncoderPreset {
    /// Exact tuned V.90 dialup configuration (`veryslow` + exhaustive overrides + noise-skip).
    DialupExhaustive,
    /// Standard `nanocodec` speed preset name (`medium`, `fast`, `faster`, `veryfast`).
    Standard(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioTierConfig {
    pub sample_rate: u32,
    pub bitrate_bps: i32,
    pub bandwidth: Bandwidth,
    pub subframe_ms: u32,
    pub subframes_per_packet: usize,
}

impl AudioTierConfig {
    pub const fn packet_ms(self) -> u32 {
        self.subframe_ms * self.subframes_per_packet as u32
    }

    pub const fn subframe_samples(self) -> usize {
        (self.sample_rate as usize * self.subframe_ms as usize) / 1000
    }

    pub const fn packet_samples(self) -> usize {
        self.subframe_samples() * self.subframes_per_packet
    }

    pub const fn speech_audio_budget_bytes(self) -> usize {
        let base = (self.bitrate_bps as usize / 8) * self.packet_ms() as usize / 1000;
        base + 15
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TierProfile {
    pub tier: BandwidthTier,
    pub wire_budget_bps: u64,
    pub max_datagram_payload: usize,
    pub pacer_burst_bytes: f64,
    pub audio: AudioTierConfig,
    pub video_width: usize,
    pub video_height: usize,
    pub default_fps: u32,
    pub max_fps: u32,
    pub initial_video_bitrate_bps: u64,
    pub min_video_bitrate_bps: u64,
    pub max_video_bitrate_bps: u64,
    pub video_preset: VideoEncoderPreset,
    pub keyframe_chunk_bytes: usize,
    pub keyframe_retry_ms: u64,
    pub use_frame_averager: bool,
    pub use_temporal_denoiser: bool,
    pub bicubic_upscale: bool,
}

/// Formats a bitrate in bps as `"X.X kbps"` below 1 Mbps and `"X.XX Mbps"` at/above 1 Mbps.
pub fn format_bps(bps: f64) -> String {
    if bps >= 1_000_000.0 {
        format!("{:.2} Mbps", bps / 1_000_000.0)
    } else {
        format!("{:.1} kbps", bps / 1_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_ordering_and_negotiation() {
        for (i, &tier) in BandwidthTier::ALL.iter().enumerate() {
            assert_eq!(tier.id() as usize, i);
            assert_eq!(BandwidthTier::from_id(tier.id()), Some(tier));
            assert_eq!(BandwidthTier::from_cli_name(tier.cli_name()), Some(tier));
        }
        assert_eq!(BandwidthTier::from_id(99), None);
        assert_eq!(BandwidthTier::from_cli_name("unknown"), None);
        assert_eq!(
            BandwidthTier::Lan50m.min(BandwidthTier::V90Dialup),
            BandwidthTier::V90Dialup
        );
        assert_eq!(
            BandwidthTier::Dsl512k.min(BandwidthTier::Broadband2m),
            BandwidthTier::Dsl512k
        );
        assert_eq!(BandwidthTier::default(), BandwidthTier::V90Dialup);
    }

    #[test]
    fn v90_profile_matches_tuned_dialup_constants() {
        let p = BandwidthTier::V90Dialup.profile();
        assert_eq!(p.wire_budget_bps, WIRE_BUDGET_BPS);
        assert_eq!(p.max_datagram_payload, MAX_DATAGRAM_PAYLOAD);
        assert_eq!(p.pacer_burst_bytes, 800.0);
        assert_eq!(p.audio.sample_rate, 16_000);
        assert_eq!(p.audio.bitrate_bps, 9_000);
        assert_eq!(p.audio.bandwidth, Bandwidth::Wideband);
        assert_eq!(p.audio.subframe_ms, 60);
        assert_eq!(p.audio.subframes_per_packet, 2);
        assert_eq!(p.audio.packet_ms(), 120);
        assert_eq!(p.video_width, DEFAULT_WIDTH);
        assert_eq!(p.video_height, DEFAULT_HEIGHT);
        assert_eq!(p.initial_video_bitrate_bps, DEFAULT_BITRATE_BPS);
        assert_eq!(p.min_video_bitrate_bps, MIN_VIDEO_BITRATE_BPS);
        assert_eq!(p.max_video_bitrate_bps, MAX_VIDEO_BITRATE_BPS);
        assert_eq!(p.video_preset, VideoEncoderPreset::DialupExhaustive);
        assert_eq!(p.keyframe_chunk_bytes, 300);
        assert_eq!(p.keyframe_retry_ms, 400);
        assert!(p.use_frame_averager);
        assert!(p.use_temporal_denoiser);
        assert!(p.bicubic_upscale);
    }

    #[test]
    fn format_bps_units() {
        assert_eq!(format_bps(27_000.0), "27.0 kbps");
        assert_eq!(format_bps(512_500.0), "512.5 kbps");
        assert_eq!(format_bps(2_000_000.0), "2.00 Mbps");
        assert_eq!(format_bps(50_000_000.0), "50.00 Mbps");
    }
}
