use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use spancall_pipeline::SchemaCache;

#[derive(Default)]
pub struct GatewayMetrics {
    pub requests_total: AtomicU64,
    pub spancall_hits_total: AtomicU64,
    pub spancall_abstains_total: AtomicU64,
    pub llm_fallbacks_total: AtomicU64,
    pub hybrid_fill_total: AtomicU64,
    pub shadow_comparisons_total: AtomicU64,
    pub shadow_matches_total: AtomicU64,
    pub shadow_false_hit_prose_total: AtomicU64,
    pub load_shed_total: AtomicU64,
    pub step2_skipped_total: AtomicU64,

    pub queue_depth: AtomicI64,
    pub batch_count_total: AtomicU64,
    pub batch_size_sum: AtomicU64,
    pub actual_tokens_sum: AtomicU64,
    pub padded_tokens_sum: AtomicU64,

    pub latency_us_sum: AtomicU64,
    pub latency_le_25ms: AtomicU64,
    pub latency_le_50ms: AtomicU64,
    pub latency_le_100ms: AtomicU64,
    pub latency_le_250ms: AtomicU64,
    pub latency_le_1000ms: AtomicU64,
    pub latency_gt_1000ms: AtomicU64,

    pub tokens_saved_est_total: AtomicU64,
}

impl GatewayMetrics {
    pub fn record_batch(&self, batch_size: usize, actual_tokens: usize, padded_tokens: usize) {
        self.batch_count_total.fetch_add(1, Ordering::Relaxed);
        self.batch_size_sum
            .fetch_add(batch_size as u64, Ordering::Relaxed);
        self.actual_tokens_sum
            .fetch_add(actual_tokens as u64, Ordering::Relaxed);
        self.padded_tokens_sum
            .fetch_add(padded_tokens as u64, Ordering::Relaxed);
    }

    pub fn record_latency_ms(&self, ms: f64) {
        let us = (ms * 1000.0).max(0.0) as u64;
        self.latency_us_sum.fetch_add(us, Ordering::Relaxed);
        if ms <= 25.0 {
            self.latency_le_25ms.fetch_add(1, Ordering::Relaxed);
        } else if ms <= 50.0 {
            self.latency_le_50ms.fetch_add(1, Ordering::Relaxed);
        } else if ms <= 100.0 {
            self.latency_le_100ms.fetch_add(1, Ordering::Relaxed);
        } else if ms <= 250.0 {
            self.latency_le_250ms.fetch_add(1, Ordering::Relaxed);
        } else if ms <= 1000.0 {
            self.latency_le_1000ms.fetch_add(1, Ordering::Relaxed);
        } else {
            self.latency_gt_1000ms.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn pad_waste_ratio(&self) -> f64 {
        let actual = self.actual_tokens_sum.load(Ordering::Relaxed);
        let padded = self.padded_tokens_sum.load(Ordering::Relaxed);
        if padded == 0 {
            0.0
        } else {
            padded.saturating_sub(actual) as f64 / (padded as f64)
        }
    }

    pub fn render_prometheus(&self, schema_cache: Option<&SchemaCache>) -> String {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let qd = self.queue_depth.load(Ordering::Relaxed);
        let (cache_hits, cache_misses) = schema_cache.map(|c| c.stats()).unwrap_or((0, 0));
        let le25 = g(&self.latency_le_25ms);
        let le50 = le25 + g(&self.latency_le_50ms);
        let le100 = le50 + g(&self.latency_le_100ms);
        let le250 = le100 + g(&self.latency_le_250ms);
        let le1000 = le250 + g(&self.latency_le_1000ms);
        let inf = le1000 + g(&self.latency_gt_1000ms);
        let lat_ms_sum = g(&self.latency_us_sum) as f64 / 1000.0;

        format!(
            "# HELP spancall_requests_total Total gateway and resolve requests.\n\
             # TYPE spancall_requests_total counter\n\
             spancall_requests_total {}\n\
             # HELP spancall_hits_total Total SpanCall hits.\n\
             # TYPE spancall_hits_total counter\n\
             spancall_hits_total {}\n\
             # HELP spancall_abstains_total Total SpanCall abstentions.\n\
             # TYPE spancall_abstains_total counter\n\
             spancall_abstains_total {}\n\
             # HELP spancall_llm_fallbacks_total Total upstream LLM fallback calls.\n\
             # TYPE spancall_llm_fallbacks_total counter\n\
             spancall_llm_fallbacks_total {}\n\
             # HELP spancall_hybrid_fill_total Total HybridFill calls.\n\
             # TYPE spancall_hybrid_fill_total counter\n\
             spancall_hybrid_fill_total {}\n\
             # HELP spancall_shadow_comparisons_total Total async shadow comparisons.\n\
             # TYPE spancall_shadow_comparisons_total counter\n\
             spancall_shadow_comparisons_total {}\n\
             # HELP spancall_shadow_matches_total Total shadow exact tool+args matches.\n\
             # TYPE spancall_shadow_matches_total counter\n\
             spancall_shadow_matches_total {}\n\
             # HELP spancall_shadow_false_hit_prose_total Total shadow false hits on LLM prose turns.\n\
             # TYPE spancall_shadow_false_hit_prose_total counter\n\
             spancall_shadow_false_hit_prose_total {}\n\
             # HELP spancall_load_shed_total Total requests shed due to queue depth.\n\
             # TYPE spancall_load_shed_total counter\n\
             spancall_load_shed_total {}\n\
             # HELP spancall_step2_skipped_total Total Step-2 skips (0-param or complex schema).\n\
             # TYPE spancall_step2_skipped_total counter\n\
             spancall_step2_skipped_total {}\n\
             # HELP spancall_queue_depth Current queued resolve jobs.\n\
             # TYPE spancall_queue_depth gauge\n\
             spancall_queue_depth {qd}\n\
             # HELP spancall_batch_count_total Total micro-batches executed.\n\
             # TYPE spancall_batch_count_total counter\n\
             spancall_batch_count_total {}\n\
             # HELP spancall_batch_size_sum Sum of micro-batch sizes.\n\
             # TYPE spancall_batch_size_sum counter\n\
             spancall_batch_size_sum {}\n\
             # HELP spancall_pad_waste_ratio Fraction of padded tokens wasted across batches.\n\
             # TYPE spancall_pad_waste_ratio gauge\n\
             spancall_pad_waste_ratio {:.6}\n\
             # HELP spancall_schema_cache_hits_total Tool schema LRU cache hits.\n\
             # TYPE spancall_schema_cache_hits_total counter\n\
             spancall_schema_cache_hits_total {cache_hits}\n\
             # HELP spancall_schema_cache_misses_total Tool schema LRU cache misses.\n\
             # TYPE spancall_schema_cache_misses_total counter\n\
             spancall_schema_cache_misses_total {cache_misses}\n\
             # HELP spancall_tokens_saved_est_total Estimated LLM tokens saved by SpanCall hits.\n\
             # TYPE spancall_tokens_saved_est_total counter\n\
             spancall_tokens_saved_est_total {}\n\
             # HELP spancall_request_latency_ms Request latency histogram in milliseconds.\n\
             # TYPE spancall_request_latency_ms histogram\n\
             spancall_request_latency_ms_bucket{{le=\"25\"}} {le25}\n\
             spancall_request_latency_ms_bucket{{le=\"50\"}} {le50}\n\
             spancall_request_latency_ms_bucket{{le=\"100\"}} {le100}\n\
             spancall_request_latency_ms_bucket{{le=\"250\"}} {le250}\n\
             spancall_request_latency_ms_bucket{{le=\"1000\"}} {le1000}\n\
             spancall_request_latency_ms_bucket{{le=\"+Inf\"}} {inf}\n\
             spancall_request_latency_ms_sum {lat_ms_sum:.3}\n\
             spancall_request_latency_ms_count {inf}\n",
            g(&self.requests_total),
            g(&self.spancall_hits_total),
            g(&self.spancall_abstains_total),
            g(&self.llm_fallbacks_total),
            g(&self.hybrid_fill_total),
            g(&self.shadow_comparisons_total),
            g(&self.shadow_matches_total),
            g(&self.shadow_false_hit_prose_total),
            g(&self.load_shed_total),
            g(&self.step2_skipped_total),
            g(&self.batch_count_total),
            g(&self.batch_size_sum),
            self.pad_waste_ratio(),
            g(&self.tokens_saved_est_total),
        )
    }
}
