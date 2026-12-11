//! v4.1 ModernBERT Prefix-Causal KV Cache primitives.
//!
//! Kept isolated from the v4 bidirectional forward path so v4 behavior is
//! completely unchanged.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Result, Tensor};

/// Cached post-RoPE key/value pair for a single ModernBERT layer.
/// Shape of `k` and `v`: `(1, num_attention_heads, prefix_len, attention_head_size)`.
#[derive(Clone)]
pub struct LayerKv {
    pub k: Tensor,
    pub v: Tensor,
}

impl LayerKv {
    pub fn byte_size(&self) -> usize {
        let elem_bytes = self.k.dtype().size_in_bytes();
        (self.k.elem_count() + self.v.elem_count()) * elem_bytes
    }
}

/// Complete prefix KV cache across all ModernBERT layers.
#[derive(Clone)]
pub struct PrefixKvCache {
    pub prefix_len: usize,
    pub dtype: DType,
    pub layers: Vec<LayerKv>,
    pub h_prefix: Option<Tensor>,
    pub bytes: usize,
}

impl PrefixKvCache {
    pub fn from_layers(prefix_len: usize, dtype: DType, layers: Vec<LayerKv>) -> Self {
        let bytes = layers.iter().map(|l| l.byte_size()).sum();
        Self {
            prefix_len,
            dtype,
            layers,
            h_prefix: None,
            bytes,
        }
    }

    pub fn with_h_prefix(mut self, h_prefix: Tensor) -> Self {
        let extra = h_prefix.elem_count() * h_prefix.dtype().size_in_bytes();
        self.bytes = self.bytes.saturating_add(extra);
        self.h_prefix = Some(h_prefix);
        self
    }
}

struct PoolInner {
    map: HashMap<(u64, DType), Arc<PrefixKvCache>>,
    order: VecDeque<(u64, DType)>,
    bytes_used: usize,
}

/// Thread-safe byte-budgeted LRU pool for `PrefixKvCache` entries keyed by `(schema_digest, dtype)`.
pub struct PrefixKvPool {
    max_bytes: usize,
    inner: Mutex<PoolInner>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl PrefixKvPool {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1),
            inner: Mutex::new(PoolInner {
                map: HashMap::new(),
                order: VecDeque::new(),
                bytes_used: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub fn get(&self, digest: u64, dtype: DType) -> Option<Arc<PrefixKvCache>> {
        let key = (digest, dtype);
        let mut guard = self.inner.lock().ok()?;
        if let Some(entry) = guard.map.get(&key).cloned() {
            guard.order.retain(|&k| k != key);
            guard.order.push_back(key);
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(entry);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn insert(&self, digest: u64, cache: Arc<PrefixKvCache>) {
        if cache.bytes > self.max_bytes {
            return;
        }
        let key = (digest, cache.dtype);
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if let Some(old) = guard.map.remove(&key) {
            guard.bytes_used = guard.bytes_used.saturating_sub(old.bytes);
            guard.order.retain(|&k| k != key);
        }
        while guard.bytes_used + cache.bytes > self.max_bytes {
            let Some(oldest) = guard.order.pop_front() else {
                break;
            };
            if let Some(removed) = guard.map.remove(&oldest) {
                guard.bytes_used = guard.bytes_used.saturating_sub(removed.bytes);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        guard.bytes_used += cache.bytes;
        guard.map.insert(key, cache);
        guard.order.push_back(key);
    }

    pub fn stats(&self) -> (u64, u64, u64, usize) {
        let bytes_used = self.inner.lock().map(|g| g.bytes_used).unwrap_or(0);
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.evictions.load(Ordering::Relaxed),
            bytes_used,
        )
    }
}

/// Rectangular sliding-window additive mask `(1, 1, suffix_len, prefix_len + suffix_len)`.
/// Query `i` (`0..suffix_len`, global position `prefix_len + i`) can attend to key `j`
/// (`0..prefix_len + suffix_len`) iff `|(prefix_len + i) - j| <= radius`.
pub fn build_rectangular_local_mask(
    prefix_len: usize,
    suffix_len: usize,
    radius: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let total_len = prefix_len + suffix_len;
    let mut mask = vec![0.0_f32; suffix_len * total_len];
    for i in 0..suffix_len {
        let q_pos = prefix_len + i;
        let row_off = i * total_len;
        for j in 0..total_len {
            if q_pos.abs_diff(j) > radius {
                mask[row_off + j] = -1e4_f32;
            }
        }
    }
    let t = Tensor::from_vec(mask, (1, 1, suffix_len, total_len), device)?;
    if dtype != DType::F32 {
        t.to_dtype(dtype)
    } else {
        Ok(t)
    }
}

/// Full block-causal additive mask `(1, 1, P + S, P + S)` for global layers:
/// prefix tokens `0..P` attend only to `0..P`; suffix tokens `P..P+S` attend to all `0..P+S`.
pub fn build_block_causal_global_mask(
    prefix_len: usize,
    suffix_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let total_len = prefix_len + suffix_len;
    let mut mask = vec![0.0_f32; total_len * total_len];
    for i in 0..prefix_len {
        let row_off = i * total_len;
        for j in prefix_len..total_len {
            mask[row_off + j] = -1e4_f32;
        }
    }
    let t = Tensor::from_vec(mask, (1, 1, total_len, total_len), device)?;
    if dtype != DType::F32 {
        t.to_dtype(dtype)
    } else {
        Ok(t)
    }
}

/// Full block-causal + sliding-window additive mask `(1, 1, P + S, P + S)` for local layers.
pub fn build_block_causal_local_mask(
    prefix_len: usize,
    suffix_len: usize,
    radius: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let total_len = prefix_len + suffix_len;
    let mut mask = vec![0.0_f32; total_len * total_len];
    for i in 0..total_len {
        let row_off = i * total_len;
        for j in 0..total_len {
            let block_masked = i < prefix_len && j >= prefix_len;
            let window_masked = i.abs_diff(j) > radius;
            if block_masked || window_masked {
                mask[row_off + j] = -1e4_f32;
            }
        }
    }
    let t = Tensor::from_vec(mask, (1, 1, total_len, total_len), device)?;
    if dtype != DType::F32 {
        t.to_dtype(dtype)
    } else {
        Ok(t)
    }
}
