// SPDX-License-Identifier: Apache-2.0
//! Gateway observability & Fail-Closed resource/latency metrics (`/metrics`).

use crate::ffi::asm_lib;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

pub struct GatewayMetrics {
    pub started_at: Instant,
    pub total_requests: AtomicU64,
    pub chat_requests: AtomicU64,
    pub responses_requests: AtomicU64,
    pub inc_tok_raw_hits: AtomicU64,
    pub inc_tok_msg_hits: AtomicU64,
    pub inc_tok_misses: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_reused_prefix_tokens: AtomicU64,
    pub total_generated_tokens: AtomicU64,
    pub total_vision_images: AtomicU64,
    pub total_vision_sentinel_hits: AtomicU64,
    pub dsml_tool_calls_emitted: AtomicU64,
    pub dsml_params_flushed: AtomicU64,
    frontend_us_samples: Mutex<Vec<u64>>,
    dsml_flush_us_samples: Mutex<Vec<u64>>,
}

impl GatewayMetrics {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            total_requests: AtomicU64::new(0),
            chat_requests: AtomicU64::new(0),
            responses_requests: AtomicU64::new(0),
            inc_tok_raw_hits: AtomicU64::new(0),
            inc_tok_msg_hits: AtomicU64::new(0),
            inc_tok_misses: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_reused_prefix_tokens: AtomicU64::new(0),
            total_generated_tokens: AtomicU64::new(0),
            total_vision_images: AtomicU64::new(0),
            total_vision_sentinel_hits: AtomicU64::new(0),
            dsml_tool_calls_emitted: AtomicU64::new(0),
            dsml_params_flushed: AtomicU64::new(0),
            frontend_us_samples: Mutex::new(Vec::with_capacity(256)),
            dsml_flush_us_samples: Mutex::new(Vec::with_capacity(256)),
        }
    }

    pub fn record_frontend_us(&self, us: u64) {
        if let Ok(mut g) = self.frontend_us_samples.lock() {
            if g.len() >= 4096 {
                g.drain(..2048);
            }
            g.push(us);
        }
    }

    pub fn record_dsml_flush_us(&self, us: u64) {
        self.dsml_params_flushed.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut g) = self.dsml_flush_us_samples.lock() {
            if g.len() >= 4096 {
                g.drain(..2048);
            }
            g.push(us);
        }
    }

    fn percentiles(samples: &[u64]) -> (f64, f64, f64, u64) {
        if samples.is_empty() {
            return (0.0, 0.0, 0.0, 0);
        }
        let mut s = samples.to_vec();
        s.sort_unstable();
        let n = s.len();
        let p50 = s[(n.saturating_sub(1)) * 50 / 100] as f64;
        let p95 = s[(n.saturating_sub(1)) * 95 / 100] as f64;
        let p99 = s[(n.saturating_sub(1)) * 99 / 100] as f64;
        let max = *s.last().unwrap_or(&0);
        (p50, p95, p99, max)
    }

    pub fn snapshot_json(
        &self,
        radix_stats: (u64, u64, u64, u64),
        backend_metrics: Option<Value>,
    ) -> Value {
        let mem = asm_lib().read_host_mem();
        let (fe_p50, fe_p95, fe_p99, fe_max) = self
            .frontend_us_samples
            .lock()
            .map(|g| Self::percentiles(&g))
            .unwrap_or((0.0, 0.0, 0.0, 0));
        let (ds_p50, ds_p95, ds_p99, ds_max) = self
            .dsml_flush_us_samples
            .lock()
            .map(|g| Self::percentiles(&g))
            .unwrap_or((0.0, 0.0, 0.0, 0));

        json!({
            "engine": "ds41-asm-server",
            "uptime_s": self.started_at.elapsed().as_secs_f64(),
            "requests": {
                "total": self.total_requests.load(Ordering::Relaxed),
                "chat": self.chat_requests.load(Ordering::Relaxed),
                "responses": self.responses_requests.load(Ordering::Relaxed),
            },
            "inc_tokenizer": {
                "raw_blake3_hits": self.inc_tok_raw_hits.load(Ordering::Relaxed),
                "msg_chain_hits": self.inc_tok_msg_hits.load(Ordering::Relaxed),
                "misses": self.inc_tok_misses.load(Ordering::Relaxed),
                "total_prompt_tokens": self.total_prompt_tokens.load(Ordering::Relaxed),
                "total_reused_prefix_tokens": self.total_reused_prefix_tokens.load(Ordering::Relaxed),
                "frontend_cpu_us_p50": fe_p50,
                "frontend_cpu_us_p95": fe_p95,
                "frontend_cpu_us_p99": fe_p99,
                "frontend_cpu_us_max": fe_max,
            },
            "vision_sentinel": {
                "images_processed": self.total_vision_images.load(Ordering::Relaxed),
                "sentinel_hits": self.total_vision_sentinel_hits.load(Ordering::Relaxed),
                "radix_lookups": radix_stats.0,
                "radix_matched_tokens": radix_stats.1,
                "radix_sentinel_hits": radix_stats.2,
                "false_prefix_invalidations": radix_stats.3,
            },
            "dsml_sse": {
                "tool_calls_emitted": self.dsml_tool_calls_emitted.load(Ordering::Relaxed),
                "params_flushed": self.dsml_params_flushed.load(Ordering::Relaxed),
                "param_close_to_sse_us_p50": ds_p50,
                "param_close_to_sse_us_p95": ds_p95,
                "param_close_to_sse_us_p99": ds_p99,
                "param_close_to_sse_us_max": ds_max,
            },
            "generation": {
                "total_generated_tokens": self.total_generated_tokens.load(Ordering::Relaxed),
            },
            "host_memory": {
                "mem_total_kb": mem.mem_total_kb,
                "mem_available_kb": mem.mem_available_kb,
                "mlocked_kb": mem.mlocked_kb,
                "mlocked_gib": (mem.mlocked_kb as f64) / (1024.0 * 1024.0),
                "hugepages_total": mem.hugepages_total,
                "swap_total_kb": mem.swap_total_kb,
                "swap_free_kb": mem.swap_free_kb,
            },
            "backend": backend_metrics.unwrap_or(Value::Null),
        })
    }

    pub fn render_prometheus(&self, radix_stats: (u64, u64, u64, u64)) -> String {
        let mem = asm_lib().read_host_mem();
        let (fe_p50, _, _, _) = self
            .frontend_us_samples
            .lock()
            .map(|g| Self::percentiles(&g))
            .unwrap_or((0.0, 0.0, 0.0, 0));
        let (ds_p50, _, _, _) = self
            .dsml_flush_us_samples
            .lock()
            .map(|g| Self::percentiles(&g))
            .unwrap_or((0.0, 0.0, 0.0, 0));
        format!(
            "# HELP ds41_requests_total Total HTTP inference requests\n\
             # TYPE ds41_requests_total counter\n\
             ds41_requests_total {}\n\
             ds41_inc_tok_raw_blake3_hits {}\n\
             ds41_inc_tok_msg_chain_hits {}\n\
             ds41_inc_tok_misses {}\n\
             ds41_frontend_cpu_us_p50 {:.2}\n\
             ds41_dsml_param_close_to_sse_us_p50 {:.2}\n\
             ds41_vision_false_prefix_invalidations {}\n\
             ds41_host_mlocked_kb {}\n\
             ds41_host_hugepages_total {}\n\
             ds41_host_swap_free_kb {}\n\
             ds41_generated_tokens_total {}\n",
            self.total_requests.load(Ordering::Relaxed),
            self.inc_tok_raw_hits.load(Ordering::Relaxed),
            self.inc_tok_msg_hits.load(Ordering::Relaxed),
            self.inc_tok_misses.load(Ordering::Relaxed),
            fe_p50,
            ds_p50,
            radix_stats.3,
            mem.mlocked_kb,
            mem.hugepages_total,
            mem.swap_free_kb,
            self.total_generated_tokens.load(Ordering::Relaxed),
        )
    }
}
