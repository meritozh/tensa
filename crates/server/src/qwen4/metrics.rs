//! Lock-free Prometheus metrics registry for `qwen4-rs-server`.

use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Instant,
};

use qwen4_rs_engine::StreamGenerationStats;

/// Atomic counters and gauges rendered on `GET /metrics` in Prometheus text format.
#[derive(Debug)]
pub struct ServerMetrics {
    created_at: Instant,
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    prompt_tokens_total: AtomicU64,
    cached_prefix_tokens_total: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    ttft_micros_total: AtomicU64,
    decode_micros_total: AtomicU64,
    mtp_drafts_total: AtomicU64,
    mtp_accepted_total: AtomicU64,
    state_forks_total: AtomicU64,
    active_states: AtomicUsize,
    in_flight_requests: AtomicUsize,
    last_active_gpu_bytes: AtomicU64,
    last_peak_gpu_bytes: AtomicU64,
    live_window_start_ms: AtomicU64,
    live_window_tokens: AtomicU64,
    live_last_token_ms: AtomicU64,
    live_decode_tps_milli: AtomicU64,
    last_decode_tps_milli: AtomicU64,
    last_prefill_tps_milli: AtomicU64,
    last_ttft_micros: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServerMetrics {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            created_at: Instant::now(),
            requests_total: AtomicU64::new(0),
            requests_failed: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            cached_prefix_tokens_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            ttft_micros_total: AtomicU64::new(0),
            decode_micros_total: AtomicU64::new(0),
            mtp_drafts_total: AtomicU64::new(0),
            mtp_accepted_total: AtomicU64::new(0),
            state_forks_total: AtomicU64::new(0),
            active_states: AtomicUsize::new(0),
            in_flight_requests: AtomicUsize::new(0),
            last_active_gpu_bytes: AtomicU64::new(0),
            last_peak_gpu_bytes: AtomicU64::new(0),
            live_window_start_ms: AtomicU64::new(0),
            live_window_tokens: AtomicU64::new(0),
            live_last_token_ms: AtomicU64::new(0),
            live_decode_tps_milli: AtomicU64::new(0),
            last_decode_tps_milli: AtomicU64::new(0),
            last_prefill_tps_milli: AtomicU64::new(0),
            last_ttft_micros: AtomicU64::new(0),
        }
    }

    /// Records one emitted decode token to maintain the live rolling throughput gauge.
    pub fn record_token(&self) {
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let prev_ms = self.live_last_token_ms.swap(now_ms, Ordering::Relaxed);
        if prev_ms == 0 || now_ms.saturating_sub(prev_ms) > 2_000 {
            self.live_window_start_ms.store(now_ms, Ordering::Relaxed);
            self.live_window_tokens.store(1, Ordering::Relaxed);
            return;
        }
        let tokens = self.live_window_tokens.fetch_add(1, Ordering::Relaxed) + 1;
        let start_ms = self.live_window_start_ms.load(Ordering::Relaxed);
        let elapsed_ms = now_ms.saturating_sub(start_ms);
        if tokens >= 2 && elapsed_ms >= 100 {
            let tps_milli = tokens.saturating_sub(1).saturating_mul(1_000_000) / elapsed_ms;
            self.live_decode_tps_milli
                .store(tps_milli, Ordering::Relaxed);
            if elapsed_ms >= 1_500 {
                self.live_window_start_ms.store(now_ms, Ordering::Relaxed);
                self.live_window_tokens.store(1, Ordering::Relaxed);
            }
        }
    }

    /// Records the start of an HTTP inference request.
    pub fn inc_in_flight(&self) {
        self.in_flight_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Records the completion of an HTTP inference request.
    pub fn dec_in_flight(&self) {
        self.in_flight_requests.fetch_sub(1, Ordering::Relaxed);
    }

    /// Records a failed inference request.
    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, stats: &StreamGenerationStats) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        if stats.finish_reason == qwen4_rs_core::FinishReason::Cancelled {
            self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_tokens_total
            .fetch_add(stats.prompt_tokens as u64, Ordering::Relaxed);
        self.cached_prefix_tokens_total
            .fetch_add(stats.cached_prefix_tokens as u64, Ordering::Relaxed);
        if stats.cached_prefix_tokens > 0 {
            self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
        }
        self.generated_tokens_total
            .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ttft_us = (stats.ttft_secs * 1e6).max(0.0) as u64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let decode_us = (stats.decode_secs * 1e6).max(0.0) as u64;
        self.ttft_micros_total.fetch_add(ttft_us, Ordering::Relaxed);
        self.decode_micros_total
            .fetch_add(decode_us, Ordering::Relaxed);
        if ttft_us > 0 {
            self.last_ttft_micros.store(ttft_us, Ordering::Relaxed);
        }
        if stats.decode_secs.is_finite() && stats.decode_secs > 0.0 && stats.generated_tokens > 0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let last_decode_milli =
                ((stats.generated_tokens as f64 / stats.decode_secs) * 1_000.0).max(0.0) as u64;
            self.last_decode_tps_milli
                .store(last_decode_milli, Ordering::Relaxed);
        }
        let uncached_prompt = stats
            .prompt_tokens
            .saturating_sub(stats.cached_prefix_tokens);
        if stats.ttft_secs.is_finite() && stats.ttft_secs > 0.0 && uncached_prompt > 0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let prefill_milli =
                ((uncached_prompt as f64 / stats.ttft_secs) * 1_000.0).max(0.0) as u64;
            self.last_prefill_tps_milli
                .store(prefill_milli, Ordering::Relaxed);
        }
        self.mtp_drafts_total
            .fetch_add(stats.mtp_total_drafts as u64, Ordering::Relaxed);
        self.mtp_accepted_total
            .fetch_add(stats.mtp_accepted_drafts as u64, Ordering::Relaxed);
    }

    /// Records a `/v1/state/fork` operation creating `count` forked handles.
    pub fn record_state_fork(&self, count: usize) {
        self.state_forks_total
            .fetch_add(count as u64, Ordering::Relaxed);
    }

    /// Updates the current resident state handle gauge.
    pub fn set_active_states(&self, count: usize) {
        self.active_states.store(count, Ordering::Relaxed);
    }

    /// Updates the latest GPU memory snapshot gauges.
    pub fn set_gpu_memory(&self, active_bytes: usize, peak_bytes: usize) {
        self.last_active_gpu_bytes
            .store(active_bytes as u64, Ordering::Relaxed);
        self.last_peak_gpu_bytes
            .store(peak_bytes as u64, Ordering::Relaxed);
    }

    /// Renders all metrics in standard Prometheus text exposition format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let failed = self.requests_failed.load(Ordering::Relaxed);
        let cancelled = self.requests_cancelled.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let cached_toks = self.cached_prefix_tokens_total.load(Ordering::Relaxed);
        let prefix_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let ttft_secs = self.ttft_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let decode_secs = self.decode_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let mtp_drafts = self.mtp_drafts_total.load(Ordering::Relaxed);
        let mtp_acc = self.mtp_accepted_total.load(Ordering::Relaxed);
        let mtp_ratio = if mtp_drafts > 0 {
            mtp_acc as f64 / mtp_drafts as f64
        } else {
            0.0
        };
        let avg_decode_tps = if decode_secs > 0.0 {
            gen_toks as f64 / decode_secs
        } else {
            0.0
        };
        let in_flight = self.in_flight_requests.load(Ordering::Relaxed);
        let now_ms = u64::try_from(self.created_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let last_tok_ms = self.live_last_token_ms.load(Ordering::Relaxed);
        let live_decode_tps =
            if in_flight > 0 && last_tok_ms > 0 && now_ms.saturating_sub(last_tok_ms) <= 2_500 {
                self.live_decode_tps_milli.load(Ordering::Relaxed) as f64 / 1_000.0
            } else {
                0.0
            };
        let last_decode_tps = self.last_decode_tps_milli.load(Ordering::Relaxed) as f64 / 1_000.0;
        let prefill_tps = self.last_prefill_tps_milli.load(Ordering::Relaxed) as f64 / 1_000.0;
        let last_ttft_secs = self.last_ttft_micros.load(Ordering::Relaxed) as f64 / 1e6;

        let mut out = String::with_capacity(1280);
        let _ = writeln!(out, "# TYPE qwen4_requests_total counter");
        let _ = writeln!(out, "qwen4_requests_total {reqs}");
        let _ = writeln!(out, "# TYPE qwen4_requests_failed_total counter");
        let _ = writeln!(out, "qwen4_requests_failed_total {failed}");
        let _ = writeln!(out, "# TYPE qwen4_requests_cancelled_total counter");
        let _ = writeln!(out, "qwen4_requests_cancelled_total {cancelled}");
        let _ = writeln!(out, "# TYPE qwen4_in_flight_requests gauge");
        let _ = writeln!(out, "qwen4_in_flight_requests {in_flight}");
        let _ = writeln!(out, "# TYPE qwen4_prompt_tokens_total counter");
        let _ = writeln!(out, "qwen4_prompt_tokens_total {prompt_toks}");
        let _ = writeln!(out, "# TYPE qwen4_cached_prefix_tokens_total counter");
        let _ = writeln!(out, "qwen4_cached_prefix_tokens_total {cached_toks}");
        let _ = writeln!(out, "# TYPE qwen4_prefix_cache_hits_total counter");
        let _ = writeln!(out, "qwen4_prefix_cache_hits_total {prefix_hits}");
        let _ = writeln!(out, "# TYPE qwen4_tokens_generated_total counter");
        let _ = writeln!(out, "qwen4_tokens_generated_total {gen_toks}");
        let _ = writeln!(out, "# TYPE qwen4_ttft_seconds_total counter");
        let _ = writeln!(out, "qwen4_ttft_seconds_total {ttft_secs:.6}");
        let _ = writeln!(out, "# TYPE qwen4_decode_seconds_total counter");
        let _ = writeln!(out, "qwen4_decode_seconds_total {decode_secs:.6}");
        let _ = writeln!(out, "# TYPE qwen4_decode_tok_per_sec gauge");
        let _ = writeln!(out, "qwen4_decode_tok_per_sec {avg_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE qwen4_live_decode_tok_per_sec gauge");
        let _ = writeln!(out, "qwen4_live_decode_tok_per_sec {live_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE qwen4_last_decode_tok_per_sec gauge");
        let _ = writeln!(out, "qwen4_last_decode_tok_per_sec {last_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE qwen4_prefill_tok_per_sec gauge");
        let _ = writeln!(out, "qwen4_prefill_tok_per_sec {prefill_tps:.2}");
        let _ = writeln!(out, "# TYPE qwen4_last_ttft_seconds gauge");
        let _ = writeln!(out, "qwen4_last_ttft_seconds {last_ttft_secs:.6}");
        let _ = writeln!(out, "# TYPE qwen4_mtp_acceptance_ratio gauge");
        let _ = writeln!(out, "qwen4_mtp_acceptance_ratio {mtp_ratio:.4}");
        let _ = writeln!(out, "# TYPE qwen4_state_forks_total counter");
        let _ = writeln!(
            out,
            "qwen4_state_forks_total {}",
            self.state_forks_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_active_states gauge");
        let _ = writeln!(
            out,
            "qwen4_active_states {}",
            self.active_states.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_active_gpu_bytes gauge");
        let _ = writeln!(
            out,
            "qwen4_active_gpu_bytes {}",
            self.last_active_gpu_bytes.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# TYPE qwen4_peak_gpu_bytes gauge");
        let _ = writeln!(
            out,
            "qwen4_peak_gpu_bytes {}",
            self.last_peak_gpu_bytes.load(Ordering::Relaxed)
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen4_rs_core::FinishReason;

    #[test]
    fn test_should_render_last_request_and_live_metrics() {
        let metrics = ServerMetrics::new();
        let mut stats = StreamGenerationStats::default();
        stats.prompt_tokens = 200;
        stats.cached_prefix_tokens = 50;
        stats.generated_tokens = 60;
        stats.ttft_secs = 0.5;
        stats.decode_secs = 1.5;
        stats.finish_reason = FinishReason::Stop;
        metrics.record_generation(&stats);

        let text = metrics.render_prometheus();
        assert!(text.contains("qwen4_last_decode_tok_per_sec 40.00\n"));
        assert!(text.contains("qwen4_prefill_tok_per_sec 300.00\n"));
        assert!(text.contains("qwen4_last_ttft_seconds 0.500000\n"));
        assert!(text.contains("qwen4_live_decode_tok_per_sec 0.00\n"));
    }
}
