//! Lock-free Prometheus metrics registry for `qwen4-rs-server`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use qwen4_rs_engine::StreamGenerationStats;

/// Atomic counters and gauges rendered on `GET /metrics` in Prometheus text format.
#[derive(Debug, Default)]
pub struct ServerMetrics {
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
    keepwarm_ticks_total: AtomicU64,
    wait_for_leader_dedups_total: AtomicU64,
    short_prompt_prioritized_total: AtomicU64,
    contexts_pinned_tokens: AtomicUsize,
    prefix_l3_spills_total: AtomicU64,
    prefix_l3_hits_total: AtomicU64,
    prefix_l3_bytes: AtomicU64,
}

impl ServerMetrics {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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

    /// Records a successful idle GPU residency keepwarm heartbeat tick.
    pub fn record_keepwarm_tick(&self) {
        self.keepwarm_ticks_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a `wait_for_leader` fan-out prefill deduplication deferral.
    pub fn record_wait_for_leader_dedup(&self) {
        self.wait_for_leader_dedups_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Records a short-prompt priority admission ahead of a waiting long prefill.
    pub fn record_short_prompt_prioritized(&self) {
        self.short_prompt_prioritized_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Updates the current total pinned tokens gauge across `/v1/contexts`.
    pub fn set_contexts_pinned_tokens(&self, tokens: usize) {
        self.contexts_pinned_tokens.store(tokens, Ordering::Relaxed);
    }

    /// Records an automatic L1 -> L3 NVMe prefix cache spill (`clade:DES-478` V5-P2).
    pub fn record_prefix_l3_spill(&self) {
        self.prefix_l3_spills_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a successful L3 NVMe prefix cache recall hit (`clade:DES-478` V5-P2).
    pub fn record_prefix_l3_hit(&self) {
        self.prefix_l3_hits_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Updates the current disk bytes occupied by automatic L3 NVMe prefix snapshots.
    pub fn set_prefix_l3_bytes(&self, bytes: u64) {
        self.prefix_l3_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Renders all metrics in standard Prometheus text exposition format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        crate::chat_metrics::single("qwen4", self.samples())
    }

    pub(crate) fn samples(&self) -> crate::chat_metrics::Samples {
        use crate::chat_metrics::Sample::*;
        let load = |v: &AtomicU64| v.load(Ordering::Relaxed);
        let gen_toks = load(&self.generated_tokens_total);
        let decode = load(&self.decode_micros_total);
        let decode_secs = decode as f64 / 1e6;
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

        vec![
            ("requests_total", Counter(load(&self.requests_total))),
            (
                "requests_failed_total",
                Counter(load(&self.requests_failed)),
            ),
            (
                "requests_cancelled_total",
                Counter(load(&self.requests_cancelled)),
            ),
            (
                "in_flight_requests",
                Gauge(self.in_flight_requests.load(Ordering::Relaxed) as u64),
            ),
            (
                "prompt_tokens_total",
                Counter(load(&self.prompt_tokens_total)),
            ),
            (
                "cached_prefix_tokens_total",
                Counter(load(&self.cached_prefix_tokens_total)),
            ),
            (
                "prefix_cache_hits_total",
                Counter(load(&self.prefix_cache_hits_total)),
            ),
            ("tokens_generated_total", Counter(gen_toks)),
            ("ttft_seconds_total", Micros(load(&self.ttft_micros_total))),
            ("decode_seconds_total", Micros(decode)),
            (
                "decode_tok_per_sec",
                Observation(format!("{avg_decode_tps:.2}")),
            ),
            (
                "mtp_acceptance_ratio",
                Observation(format!("{mtp_ratio:.4}")),
            ),
            ("state_forks_total", Counter(load(&self.state_forks_total))),
            (
                "active_states",
                Gauge(self.active_states.load(Ordering::Relaxed) as u64),
            ),
            (
                "active_gpu_bytes",
                Observation(load(&self.last_active_gpu_bytes).to_string()),
            ),
            (
                "peak_gpu_bytes",
                Observation(load(&self.last_peak_gpu_bytes).to_string()),
            ),
            (
                "keepwarm_ticks_total",
                Counter(load(&self.keepwarm_ticks_total)),
            ),
            (
                "wait_for_leader_dedups_total",
                Counter(load(&self.wait_for_leader_dedups_total)),
            ),
            (
                "short_prompt_prioritized_total",
                Counter(load(&self.short_prompt_prioritized_total)),
            ),
            (
                "contexts_pinned_tokens",
                Gauge(self.contexts_pinned_tokens.load(Ordering::Relaxed) as u64),
            ),
            (
                "nvme_async_inflight_hits_total",
                ProcessCounter(qwen4_rs_engine::nvme_async_inflight_hits()),
            ),
            (
                "prefix_l3_spills_total",
                Counter(load(&self.prefix_l3_spills_total)),
            ),
            (
                "prefix_l3_hits_total",
                Counter(load(&self.prefix_l3_hits_total)),
            ),
            ("prefix_l3_bytes", Gauge(load(&self.prefix_l3_bytes))),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ServerMetrics;

    #[test]
    fn test_should_render_all_governance_prometheus_metrics() {
        let m = ServerMetrics::new();
        m.record_keepwarm_tick();
        m.record_keepwarm_tick();
        m.record_wait_for_leader_dedup();
        m.record_short_prompt_prioritized();
        m.record_short_prompt_prioritized();
        m.record_short_prompt_prioritized();
        m.set_contexts_pinned_tokens(4_096);
        m.record_prefix_l3_spill();
        m.record_prefix_l3_hit();
        m.set_prefix_l3_bytes(1_048_576);

        let text = m.render_prometheus();
        assert!(text.contains("qwen4_keepwarm_ticks_total 2\n"));
        assert!(text.contains("qwen4_wait_for_leader_dedups_total 1\n"));
        assert!(text.contains("qwen4_short_prompt_prioritized_total 3\n"));
        assert!(text.contains("qwen4_contexts_pinned_tokens 4096\n"));
        assert!(text.contains("qwen4_nvme_async_inflight_hits_total "));
        assert!(text.contains("qwen4_prefix_l3_spills_total 1\n"));
        assert!(text.contains("qwen4_prefix_l3_hits_total 1\n"));
        assert!(text.contains("qwen4_prefix_l3_bytes 1048576\n"));
    }
}
