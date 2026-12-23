use std::time::{Duration, Instant};

use crate::protocol::{
    ESTIMATED_OVERHEAD_BYTES, IP_UDP_OVERHEAD_BYTES, MAX_DATAGRAM_PAYLOAD, WIRE_BUDGET_BPS,
};

/// Hard outbound wire-rate token bucket tuned for a V.90 33.6 kbps upload channel.
/// Audio always has strict priority; video sends only when enough tokens remain.
pub struct WirePacer {
    bytes_per_sec: f64,
    max_burst_bytes: f64,
    min_audio_debt_bytes: f64,
    tokens: f64,
    last_refill: Instant,
    started_at: Instant,
    total_wire_bytes: u64,
}

impl WirePacer {
    pub fn new(target_wire_bps: u64) -> Self {
        // Tight ~2-datagram burst ceiling so we never flood a dialup modem queue.
        Self::with_burst(target_wire_bps, 800.0, MAX_DATAGRAM_PAYLOAD)
    }

    pub fn with_burst(
        target_wire_bps: u64,
        max_burst_bytes: f64,
        max_datagram_payload: usize,
    ) -> Self {
        let now = Instant::now();
        let bytes_per_sec = target_wire_bps as f64 / 8.0;
        let max_burst_bytes = max_burst_bytes.max(max_datagram_payload as f64 + ESTIMATED_OVERHEAD_BYTES as f64);
        Self {
            bytes_per_sec,
            max_burst_bytes,
            min_audio_debt_bytes: -(max_datagram_payload as f64 + ESTIMATED_OVERHEAD_BYTES as f64),
            tokens: max_burst_bytes,
            last_refill: now,
            started_at: now,
            total_wire_bytes: 0,
        }
    }

    pub fn dialup_default() -> Self {
        Self::new(WIRE_BUDGET_BPS)
    }

    /// Estimates wire bytes from a plaintext application payload (adds IP+UDP+Noise+tag).
    pub fn estimate_datagram_wire_bytes(payload_len: usize) -> usize {
        payload_len + ESTIMATED_OVERHEAD_BYTES
    }

    /// Estimates wire bytes from a UDP payload length returned by `send_packet`
    /// (which already includes the Noise header and Poly1305 tag).
    pub fn estimate_udp_wire_bytes(udp_payload_len: usize) -> usize {
        udp_payload_len + IP_UDP_OVERHEAD_BYTES
    }

    fn refill(&mut self, now: Instant) {
        let elapsed = now.saturating_duration_since(self.last_refill).as_secs_f64();
        if elapsed > 0.0 {
            self.tokens = (self.tokens + elapsed * self.bytes_per_sec).min(self.max_burst_bytes);
            self.last_refill = now;
        }
    }

    /// Charges audio unconditionally (clamping debt so video backs off immediately).
    pub fn consume_audio(&mut self, wire_bytes: usize) {
        self.refill(Instant::now());
        self.tokens = (self.tokens - wire_bytes as f64).max(self.min_audio_debt_bytes);
        self.total_wire_bytes += wire_bytes as u64;
    }

    pub fn can_send_video(&mut self, wire_bytes: usize) -> bool {
        self.refill(Instant::now());
        self.tokens >= wire_bytes as f64
    }

    /// Charges video only if enough tokens are currently available.
    pub fn try_consume_video(&mut self, wire_bytes: usize) -> bool {
        self.refill(Instant::now());
        if self.tokens >= wire_bytes as f64 {
            self.tokens -= wire_bytes as f64;
            self.total_wire_bytes += wire_bytes as u64;
            true
        } else {
            false
        }
    }

    /// Sleeps until enough tokens accumulate for `wire_bytes` of video, then consumes them.
    #[cfg(test)]
    pub async fn wait_for_video_tokens(&mut self, wire_bytes: usize) {
        loop {
            self.refill(Instant::now());
            if self.tokens >= wire_bytes as f64 {
                self.tokens -= wire_bytes as f64;
                self.total_wire_bytes += wire_bytes as u64;
                return;
            }
            let deficit = wire_bytes as f64 - self.tokens;
            let wait_secs = (deficit / self.bytes_per_sec).max(0.002);
            tokio::time::sleep(Duration::from_secs_f64(wait_secs)).await;
        }
    }

    #[cfg(test)]
    pub fn total_wire_bytes(&self) -> u64 {
        self.total_wire_bytes
    }

    pub fn measured_kbps(&self) -> f64 {
        let elapsed = self.started_at.elapsed().as_secs_f64();
        if elapsed <= 0.0 {
            0.0
        } else {
            (self.total_wire_bytes as f64 * 8.0) / elapsed / 1000.0
        }
    }

    pub fn target_wire_bps(&self) -> u64 {
        (self.bytes_per_sec * 8.0).round() as u64
    }

    pub fn fill_ratio(&mut self) -> f64 {
        self.refill(Instant::now());
        (self.tokens / self.max_burst_bytes).clamp(0.0, 1.0)
    }
}

/// Closed-loop controller that scales the video encoder's target bitrate to utilize
/// spare headroom inside the `WirePacer` ceiling (e.g. during Opus DTX silence).
pub struct VideoBitrateController {
    min_bps: u64,
    max_bps: u64,
    current_bps: u64,
    last_applied_bps: u64,
    safety_margin_bps: f64,
    min_change_bps: u64,
    ramp_headroom_margin_bps: f64,
    ema_non_video_bps: f64,
    window_start: Instant,
    window_non_video_bytes: u64,
    window_video_bytes: u64,
    window_stalls: u32,
}

impl VideoBitrateController {
    const UPDATE_INTERVAL: Duration = Duration::from_millis(500);

    pub fn new(initial_bps: u64, min_bps: u64, max_bps: u64, wire_budget_bps: u64) -> Self {
        let clamped = initial_bps.clamp(min_bps, max_bps);
        let (safety_margin_bps, min_change_bps, ramp_headroom_margin_bps) =
            if wire_budget_bps <= WIRE_BUDGET_BPS {
                (300.0, 500, 1_500.0)
            } else {
                (
                    (wire_budget_bps as f64 * 0.012).max(300.0),
                    (wire_budget_bps / 54).max(500),
                    (wire_budget_bps as f64 * 0.055).max(1_500.0),
                )
            };
        Self {
            min_bps,
            max_bps,
            current_bps: clamped,
            last_applied_bps: clamped,
            safety_margin_bps,
            min_change_bps,
            ramp_headroom_margin_bps,
            ema_non_video_bps: (wire_budget_bps as f64 - clamped as f64).max(0.0),
            window_start: Instant::now(),
            window_non_video_bytes: 0,
            window_video_bytes: 0,
            window_stalls: 0,
        }
    }

    pub fn current_bps(&self) -> u64 {
        self.current_bps
    }

    pub fn record_tx(&mut self, wire_bytes: usize, video_payload_bytes: usize) {
        self.window_non_video_bytes += wire_bytes.saturating_sub(video_payload_bytes) as u64;
        self.window_video_bytes += video_payload_bytes as u64;
    }

    pub fn record_video_stall(&mut self) {
        self.window_stalls = self.window_stalls.saturating_add(1);
    }

    pub fn maybe_update(&mut self, pacer: &mut WirePacer, inflight_kf: bool) -> Option<u64> {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(self.window_start);
        if elapsed < Duration::from_millis(400) || elapsed < Self::UPDATE_INTERVAL.saturating_sub(Duration::from_millis(100)) {
            return None;
        }
        let dt_secs = elapsed.as_secs_f64();
        let wire_cap_bps = pacer.target_wire_bps();
        let pacer_fill = pacer.fill_ratio();
        self.window_start = now;
        self.update_with_sample(dt_secs, wire_cap_bps, pacer_fill, inflight_kf)
    }

    fn update_with_sample(
        &mut self,
        dt_secs: f64,
        wire_cap_bps: u64,
        pacer_fill: f64,
        inflight_kf: bool,
    ) -> Option<u64> {
        let non_video_bytes = std::mem::take(&mut self.window_non_video_bytes);
        let video_bytes = std::mem::take(&mut self.window_video_bytes);
        let stalls = std::mem::take(&mut self.window_stalls);

        if dt_secs <= 0.0 {
            return None;
        }

        let non_video_bps = (non_video_bytes as f64 * 8.0) / dt_secs;
        let video_bps = (video_bytes as f64 * 8.0) / dt_secs;

        let alpha = if non_video_bps > self.ema_non_video_bps {
            0.65
        } else {
            0.45
        };
        self.ema_non_video_bps = alpha * non_video_bps + (1.0 - alpha) * self.ema_non_video_bps;

        if inflight_kf {
            return None;
        }

        let headroom = (wire_cap_bps as f64 - self.ema_non_video_bps - self.safety_margin_bps)
            .clamp(self.min_bps as f64, self.max_bps as f64);

        let desired = if stalls > 0 || pacer_fill < 0.15 {
            headroom.min(self.current_bps as f64 * 0.95)
        } else if pacer_fill > 0.65
            && (non_video_bps + video_bps) < (wire_cap_bps as f64 - self.ramp_headroom_margin_bps)
        {
            self.current_bps as f64 + (headroom - self.current_bps as f64) * 0.75
        } else {
            self.current_bps as f64 * 0.4 + headroom * 0.6
        };

        let desired_u64 = desired
            .round()
            .clamp(self.min_bps as f64, self.max_bps as f64) as u64;
        self.current_bps = desired_u64;

        if desired_u64.abs_diff(self.last_applied_bps) >= self.min_change_bps {
            self.last_applied_bps = desired_u64;
            Some(desired_u64)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn pacer_enforces_rate_cap_and_audio_priority() {
        let mut pacer = WirePacer::new(WIRE_BUDGET_BPS);
        assert!(pacer.try_consume_video(450));
        assert!(pacer.try_consume_video(350));
        assert!(!pacer.try_consume_video(200));

        let before = pacer.total_wire_bytes();
        pacer.consume_audio(115);
        assert_eq!(pacer.total_wire_bytes(), before + 115);
        assert!(!pacer.can_send_video(1));

        let t0 = Instant::now();
        pacer.wait_for_video_tokens(400).await;
        assert!(t0.elapsed() >= Duration::from_millis(120));
    }

    #[test]
    fn bitrate_controller_ramps_up_during_dtx_silence() {
        let mut ctrl = VideoBitrateController::new(15_500, 6_000, 24_000, WIRE_BUDGET_BPS);
        let mut last = ctrl.current_bps();
        for _ in 0..4 {
            // ~1.6 kbps non-video overhead + 12 kbps video in 0.5 s window
            ctrl.record_tx(850, 750);
            if let Some(updated) = ctrl.update_with_sample(0.5, WIRE_BUDGET_BPS, 0.85, false) {
                last = updated;
            }
        }
        assert!(
            last >= 19_000 && last <= 24_000,
            "expected video bitrate to ramp up during silence, got {last}"
        );
    }

    #[test]
    fn bitrate_controller_backs_off_on_active_audio_and_stalls() {
        let mut ctrl = VideoBitrateController::new(22_000, 6_000, 24_000, WIRE_BUDGET_BPS);
        // Active audio (~14 kbps non-video) in 0.5 s = 875 B non-video + stall
        ctrl.record_tx(1_875, 1_000);
        ctrl.record_video_stall();
        let updated = ctrl
            .update_with_sample(0.5, WIRE_BUDGET_BPS, 0.10, false)
            .expect("should back off");
        assert!(
            updated < 22_000 && updated >= 6_000,
            "expected backoff from 22000, got {updated}"
        );

        ctrl.record_tx(1_875, 1_000);
        ctrl.record_video_stall();
        let updated2 = ctrl
            .update_with_sample(0.5, WIRE_BUDGET_BPS, 0.10, false)
            .expect("should back off further");
        assert!(
            updated2 < updated,
            "expected further backoff: {updated2} < {updated}"
        );
    }

    #[test]
    fn bitrate_controller_holds_during_inflight_keyframe() {
        let mut ctrl = VideoBitrateController::new(15_500, 6_000, 24_000, WIRE_BUDGET_BPS);
        ctrl.record_tx(900, 700);
        assert!(ctrl.update_with_sample(0.5, WIRE_BUDGET_BPS, 0.05, true).is_none());
        assert_eq!(ctrl.current_bps(), 15_500);
    }

    #[test]
    fn bitrate_controller_clamps_within_bounds() {
        let mut ctrl = VideoBitrateController::new(15_500, 6_000, 24_000, WIRE_BUDGET_BPS);
        // Zero non-video overhead -> should clamp at max 24_000
        for _ in 0..8 {
            ctrl.record_tx(500, 500);
            let _ = ctrl.update_with_sample(0.5, WIRE_BUDGET_BPS, 0.95, false);
        }
        assert!(ctrl.current_bps() <= 24_000);
        assert!(ctrl.current_bps() >= 23_000);

        // Huge non-video overhead -> should clamp at min 6_000
        for _ in 0..8 {
            ctrl.record_tx(2_000, 0);
            ctrl.record_video_stall();
            let _ = ctrl.update_with_sample(0.5, WIRE_BUDGET_BPS, 0.0, false);
        }
        assert_eq!(ctrl.current_bps(), 6_000);
    }
}
