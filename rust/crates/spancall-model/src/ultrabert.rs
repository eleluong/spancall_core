use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{
    embedding, linear_b,
    ops::{sdpa, softmax_last_dim},
    Linear, RmsNorm, VarBuilder,
};
use serde::Deserialize;

use crate::engine::SpanCallEncoder;
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::kv_cache::{
    build_block_causal_global_mask, build_block_causal_local_mask, build_rectangular_local_mask,
    LayerKv, PrefixKvCache,
};
use crate::quant::{EmbeddingLayer, LinearLayer, QuantBundleContext};

#[inline]
fn ensure_contiguous(t: &Tensor) -> Result<(Tensor, bool)> {
    if t.is_contiguous() {
        Ok((t.clone(), true))
    } else {
        Ok((t.contiguous()?, false))
    }
}

/// Optional fused CUDA kernel parameters passed from encoder forward passes.
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct FusedCudaCfg<'a> {
    radius: usize,
    block_p: usize,
    key_pad: Option<&'a Tensor>,
}

#[inline]
fn fused_cuda_enabled(dev: &Device, dtype: DType, head_dim: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        if !dev.is_cuda() || dtype != DType::F16 || head_dim > 128 || head_dim % 32 != 0 {
            return false;
        }
        std::env::var("SPANCALL_DISABLE_CUDA_FUSED").map(|v| v != "1").unwrap_or(true)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dev, dtype, head_dim);
        false
    }
}

const MAX_LOCAL_MASK_CACHE_ENTRIES: usize = 64;

fn default_hidden_size() -> usize {
    1024
}
fn default_num_layers() -> usize {
    24
}
fn default_num_heads() -> usize {
    8
}
fn default_intermediate_size() -> usize {
    3072
}
fn default_vocab_size() -> usize {
    50368
}
fn default_max_pos() -> usize {
    32768
}
fn default_rms_eps() -> f64 {
    1e-6
}
fn default_global_rope_theta() -> f64 {
    2_560_000.0
}
fn default_local_rope_theta() -> f64 {
    10_000.0
}
fn default_local_attention() -> usize {
    128
}
fn default_global_every_n() -> usize {
    3
}

/// `rope_theta` in `dmis-lab/UltraBERT-380M`'s `config.json` is a per-layer
/// array (e.g. `[10000.0, 10000.0, 2560000.0, ...]`), while synthetic/legacy
/// configs may provide a single scalar `f64`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum RopeThetaSpec {
    Scalar(f64),
    PerLayer(Vec<f64>),
}

impl Default for RopeThetaSpec {
    fn default() -> Self {
        Self::Scalar(default_global_rope_theta())
    }
}

/// Configuration for `dmis-lab/UltraBERT-380M` (and variants).
///
/// Mirrors `config.json` from Hugging Face (`trust_remote_code=True`).
/// Alternating local-128 (two layers) + global (every 3rd layer) bidirectional
/// attention with per-layer RoPE bases, RMSNorm, and SwiGLU FFN.
#[derive(Debug, Clone, Deserialize)]
pub struct UltraBertConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_theta: RopeThetaSpec,
    #[serde(default)]
    pub global_rope_theta: Option<f64>,
    #[serde(default = "default_local_rope_theta")]
    pub local_rope_theta: f64,
    #[serde(default = "default_local_attention")]
    pub local_attention: usize,
    #[serde(default = "default_global_every_n")]
    pub global_attn_every_n_layers: usize,
    #[serde(default)]
    pub attention_windows: Option<Vec<Option<usize>>>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
}

impl UltraBertConfig {
    pub fn effective_head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    pub fn layer_window(&self, layer_idx: usize) -> Option<usize> {
        if let Some(ref wins) = self.attention_windows {
            if let Some(w) = wins.get(layer_idx) {
                return *w;
            }
        }
        let n = self.global_attn_every_n_layers.max(1);
        if (layer_idx + 1) % n == 0 {
            None
        } else {
            Some(self.local_attention)
        }
    }

    pub fn layer_rope_theta(&self, layer_idx: usize) -> f64 {
        match &self.rope_theta {
            RopeThetaSpec::PerLayer(thetas) => {
                if let Some(&t) = thetas.get(layer_idx) {
                    return t;
                }
                if self.layer_window(layer_idx).is_some() {
                    self.local_rope_theta
                } else {
                    self.global_rope_theta.unwrap_or_else(default_global_rope_theta)
                }
            }
            RopeThetaSpec::Scalar(global_fallback) => {
                if self.layer_window(layer_idx).is_some() {
                    self.local_rope_theta
                } else {
                    self.global_rope_theta.unwrap_or(*global_fallback)
                }
            }
        }
    }
}

struct RotaryCache {
    /// Cached `(cos, sin)` F32 tables keyed by `theta.to_bits()`.
    tables: HashMap<u64, (Tensor, Tensor)>,
}

impl RotaryCache {
    fn new(head_dim: usize, max_len: usize, thetas: &[f64], device: &Device) -> Result<Self> {
        let mut tables = HashMap::new();
        for &theta in thetas {
            let key = theta.to_bits();
            if !tables.contains_key(&key) {
                tables.insert(key, Self::build_tables(head_dim, max_len, theta, device)?);
            }
        }
        Ok(Self { tables })
    }

    fn build_tables(
        head_dim: usize,
        max_len: usize,
        theta: f64,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0_f32 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32))
            .collect();
        let inv_freq_t = Tensor::from_vec(inv_freq, (1, half), device)?;
        let pos: Vec<f32> = (0..max_len).map(|p| p as f32).collect();
        let pos_t = Tensor::from_vec(pos, (max_len, 1), device)?;
        let freqs = pos_t.matmul(&inv_freq_t)?; // [L, half]
        // Keep cos/sin in F32 (matching ModernBertEncoder and HF apply_rotary_pos_emb)
        // because BF16/F16 quantize long-range rotary products.
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;
        Ok((cos, sin))
    }

    #[allow(dead_code)]
    fn slice(&self, seq_len: usize, theta: f64) -> Result<(Tensor, Tensor)> {
        self.slice_range(0, seq_len, theta)
    }

    fn slice_range(&self, start: usize, len: usize, theta: f64) -> Result<(Tensor, Tensor)> {
        let (cos, sin) = self
            .tables
            .get(&theta.to_bits())
            .ok_or_else(|| candle_core::Error::Msg(format!("missing RoPE table for theta={theta}")))?;
        Ok((
            cos.narrow(0, start, len)?.contiguous()?,
            sin.narrow(0, start, len)?.contiguous()?,
        ))
    }

    /// Applies RoPE using pre-sliced `(cos, sin)`.
    /// Runs natively in F16 on GPU/Metal when `(cos, sin)` are F16 and `q/k` are F16
    /// (avoiding F16->F32->F16 round-trips); otherwise runs in F32 for precision.
    fn apply_rotary_emb_qkv_f32(
        q: &Tensor,
        k: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        if q.dtype() == DType::F16 && cos.dtype() == DType::F16 && !q.device().is_cpu() {
            let (q_c, _) = ensure_contiguous(q)?;
            let (k_c, _) = ensure_contiguous(k)?;
            let q_embed = candle_nn::rotary_emb::rope(&q_c, cos, sin)?;
            let k_embed = candle_nn::rotary_emb::rope(&k_c, cos, sin)?;
            return Ok((q_embed, k_embed));
        }
        let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
        let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
        let cos_f32 = if cos.dtype() == DType::F32 {
            cos.clone()
        } else {
            cos.to_dtype(DType::F32)?
        };
        let sin_f32 = if sin.dtype() == DType::F32 {
            sin.clone()
        } else {
            sin.to_dtype(DType::F32)?
        };
        let q_embed = candle_nn::rotary_emb::rope(&q_f32, &cos_f32, &sin_f32)?;
        let k_embed = candle_nn::rotary_emb::rope(&k_f32, &cos_f32, &sin_f32)?;
        Ok((q_embed, k_embed))
    }
}

enum AttnProj {
    Fused { wqkv: LinearLayer, wo: LinearLayer },
    Split { q: LinearLayer, k: LinearLayer, v: LinearLayer, o: LinearLayer },
}

struct UltraBertAttention {
    proj: AttnProj,
    num_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    rope_theta: f64,
    scale: f64,
}

impl UltraBertAttention {
    fn load(
        vb: VarBuilder,
        cfg: &UltraBertConfig,
        window: Option<usize>,
        rope_theta: f64,
        qctx: Option<&QuantBundleContext>,
        attn_prefix: &str,
        layer_idx: usize,
    ) -> anyhow::Result<Self> {
        let d = cfg.hidden_size;
        let bias = cfg.attention_bias;
        let head_dim = cfg.effective_head_dim();
        let q_out = cfg.num_attention_heads * head_dim;
        let kv_heads = cfg.num_key_value_heads.unwrap_or(cfg.num_attention_heads);
        let kv_out = kv_heads * head_dim;
        let load_lin = |in_d, out_d, name: &str| -> anyhow::Result<LinearLayer> {
            match qctx {
                Some(ctx) => ctx.load_linear(
                    in_d,
                    out_d,
                    bias,
                    vb.pp(name),
                    &format!("{attn_prefix}.{name}"),
                    Some(layer_idx),
                ),
                None => Ok(LinearLayer::Dense(linear_b(in_d, out_d, bias, vb.pp(name))?)),
            }
        };
        let proj = if vb.contains_tensor("Wqkv.weight") {
            AttnProj::Fused {
                wqkv: load_lin(d, d * 3, "Wqkv")?,
                wo: load_lin(d, d, "Wo")?,
            }
        } else {
            let o_name = if vb.contains_tensor("o_proj.weight") {
                "o_proj"
            } else {
                "out_proj"
            };
            let q = load_lin(d, q_out, "q_proj")?;
            let k = load_lin(d, kv_out, "k_proj")?;
            let v = load_lin(d, kv_out, "v_proj")?;
            let o = load_lin(q_out, d, o_name)?;
            // Fuse dense q_proj + k_proj + v_proj into a single Wqkv GEMM at load time
            // when MHA (q_out == kv_out == d), unlocking fused Metal/CUDA QKV+RoPE kernels!
            if q_out == kv_out && q_out == d {
                match (q, k, v) {
                    (LinearLayer::Dense(ql), LinearLayer::Dense(kl), LinearLayer::Dense(vl)) => {
                        let fused_w =
                            Tensor::cat(&[ql.weight(), kl.weight(), vl.weight()], 0)?.contiguous()?;
                        let fused_b = match (ql.bias(), kl.bias(), vl.bias()) {
                            (Some(qb), Some(kb), Some(vb_t)) => {
                                Some(Tensor::cat(&[qb, kb, vb_t], 0)?.contiguous()?)
                            }
                            _ => None,
                        };
                        AttnProj::Fused {
                            wqkv: LinearLayer::Dense(Linear::new(fused_w, fused_b)),
                            wo: o,
                        }
                    }
                    (q, k, v) => AttnProj::Split { q, k, v, o },
                }
            } else {
                AttnProj::Split { q, k, v, o }
            }
        };
        Ok(Self {
            proj,
            num_heads: cfg.num_attention_heads,
            head_dim,
            window,
            rope_theta,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn project_qkv(&self, xs_c: &Tensor, b: usize, l: usize) -> Result<(Tensor, Tensor, Tensor)> {
        match &self.proj {
            AttnProj::Fused { wqkv, .. } => {
                let qkv = wqkv.forward(xs_c)?;
                let qkv = qkv
                    .reshape((b, l, 3, self.num_heads, self.head_dim))?
                    .permute((2, 0, 3, 1, 4))?;
                Ok((qkv.get(0)?, qkv.get(1)?, qkv.get(2)?))
            }
            AttnProj::Split { q, k, v, .. } => {
                let q = q.forward(xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                let k = k.forward(xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                let v = v.forward(xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                Ok((q, k, v))
            }
        }
    }

    fn project_out(&self, merged_c: &Tensor) -> Result<Tensor> {
        match &self.proj {
            AttnProj::Fused { wo, .. } => wo.forward(merged_c),
            AttnProj::Split { o, .. } => o.forward(merged_c),
        }
    }

    fn attend_qkv(
        &self,
        q_embed: &Tensor,
        k_embed: &Tensor,
        v: &Tensor,
        attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        orig_dtype: DType,
        b: usize,
        q_len: usize,
        k_len: usize,
    ) -> Result<Tensor> {
        let dev = v.device();
        if use_metal_sdpa {
            let q_dt = if q_embed.dtype() == orig_dtype {
                q_embed.clone()
            } else {
                q_embed.to_dtype(orig_dtype)?
            };
            let k_dt = if k_embed.dtype() == orig_dtype {
                k_embed.clone()
            } else {
                k_embed.to_dtype(orig_dtype)?
            };
            let sdpa_mask = match attention_mask {
                Some(mask) => Some(mask.broadcast_as((b, self.num_heads, q_len, k_len))?),
                None => None,
            };
            sdpa(&q_dt, &k_dt, v, sdpa_mask.as_ref(), false, self.scale as f32, 1.0)
        } else if matches!(orig_dtype, DType::F16 | DType::BF16) && !dev.is_cpu() {
            // Execute heavy QK^T and PV matmuls in native F16/BF16 Tensor Cores,
            // keeping softmax + mask addition in F32 for numerical stability.
            let q_dt = if q_embed.dtype() == orig_dtype {
                q_embed.clone()
            } else {
                q_embed.to_dtype(orig_dtype)?
            };
            let k_dt_base = if k_embed.dtype() == orig_dtype {
                k_embed.clone()
            } else {
                k_embed.to_dtype(orig_dtype)?
            };
            let k_dt = k_dt_base.transpose(D::Minus2, D::Minus1)?.contiguous()?;
            let mut att = (q_dt.matmul(&k_dt)?.to_dtype(DType::F32)? * self.scale)?;
            if let Some(mask) = attention_mask {
                att = att.broadcast_add(mask)?;
            }
            let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
            att.matmul(v)
        } else {
            let q_f32 = q_embed.to_dtype(DType::F32)?;
            let k_f32 = k_embed.to_dtype(DType::F32)?;
            let mut att = (q_f32.matmul(&k_f32.transpose(D::Minus2, D::Minus1)?.contiguous()?)? * self.scale)?;
            if let Some(mask) = attention_mask {
                att = att.broadcast_add(mask)?;
            }
            let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
            att.matmul(v)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let orig_dtype = xs.dtype();
        let is_local = self.window.is_some();
        let (b, l, d) = xs.dims3()?;
        let (xs_c, was_c) = ensure_contiguous(xs)?;

        #[cfg(feature = "cuda")]
        if fused_cuda_enabled(dev, orig_dtype, self.head_dim) {
            if let AttnProj::Fused { wqkv, wo } = &self.proj {
                let qkv_proj = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::QkvProj,
                    was_c,
                    origin,
                    || wqkv.forward(&xs_c),
                )?;
                let qkv_split = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::RopeApply,
                    true,
                    origin,
                    || {
                        crate::cuda_fused::fused_rope_split_f16(
                            &qkv_proj,
                            cos,
                            sin,
                            b,
                            l,
                            self.num_heads,
                            self.head_dim,
                        )
                    },
                )?;
                let q = qkv_split.get(0)?;
                let k = qkv_split.get(1)?;
                let v = qkv_split.get(2)?;
                let merged = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnCore,
                    true,
                    origin,
                    || {
                        if is_local && l >= 2048 {
                            crate::cuda_fused::fused_banded_attn_f16(
                                &q,
                                &k,
                                &v,
                                self.scale as f32,
                                0,
                                0,
                                fused.radius,
                                fused.block_p,
                                fused.key_pad,
                            )
                        } else {
                            let att_raw = q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
                            let att = crate::cuda_fused::fused_scale_mask_softmax_f16(
                                &att_raw,
                                self.scale as f32,
                                0,
                                0,
                                if is_local { fused.radius } else { 0 },
                                fused.block_p,
                                fused.key_pad,
                            )?;
                            att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, l, d))
                        }
                    },
                )?;
                let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
                return trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnProj,
                    proj_was_c,
                    origin,
                    || wo.forward(&merged_c),
                );
            }
        }
        let _ = fused;

        #[cfg(target_os = "macos")]
        if crate::metal_fused::metal_fused_enabled(dev, orig_dtype) {
            if let AttnProj::Fused { wqkv, wo } = &self.proj {
                let qkv_proj = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::QkvProj,
                    was_c,
                    origin,
                    || wqkv.forward(&xs_c),
                )?;
                let mut k_opt: Option<Tensor> = None;
                let mut v_opt: Option<Tensor> = None;
                let q = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::RopeApply,
                    true,
                    origin,
                    || {
                        let (q, k, v) = crate::metal_fused::fused_rope_split_f16(
                            &qkv_proj,
                            cos,
                            sin,
                            b,
                            l,
                            self.num_heads,
                            self.head_dim,
                        )?;
                        k_opt = Some(k);
                        v_opt = Some(v);
                        Ok(q)
                    },
                )?;
                let k = k_opt.unwrap();
                let v = v_opt.unwrap();
                let merged = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnCore,
                    true,
                    origin,
                    || {
                        if let Some(radius) = self.window {
                            // Use analytic O(L*W) banded kernel on long sequences (L >= 4096) where
                            // skipping >95% of keys beats Metal simdgroup_matrix SDPA and avoids
                            // materializing a large O(L^2) mask.
                            if l >= 4096 && self.head_dim <= 128 && self.head_dim % 32 == 0 {
                                return crate::metal_fused::fused_banded_attn_f16(
                                    &q,
                                    &k,
                                    &v,
                                    self.scale as f32,
                                    0,
                                    0,
                                    radius,
                                    fused.block_p,
                                    fused.key_pad,
                                );
                            }
                        }
                        let attn_out = self.attend_qkv(
                            &q,
                            &k,
                            &v,
                            attention_mask,
                            use_metal_sdpa,
                            orig_dtype,
                            b,
                            l,
                            l,
                        )?;
                        attn_out.transpose(1, 2)?.contiguous()?.reshape((b, l, d))
                    },
                )?;
                let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
                return trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnProj,
                    proj_was_c,
                    origin,
                    || wo.forward(&merged_c),
                );
            }
        }
        let mut k_opt: Option<Tensor> = None;
        let mut v_opt: Option<Tensor> = None;
        let q = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::QkvProj,
            was_c,
            origin,
            || {
                let (q, k, v) = self.project_qkv(&xs_c, b, l)?;
                k_opt = Some(k);
                v_opt = Some(v);
                Ok(q)
            },
        )?;
        let k = k_opt.expect("k");
        let (v, _) = ensure_contiguous(&v_opt.expect("v"))?;

        let mut k_embed_opt: Option<Tensor> = None;
        let q_embed = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::RopeApply,
            false,
            origin,
            || {
                let (qe, ke) = RotaryCache::apply_rotary_emb_qkv_f32(&q, &k, cos, sin)?;
                k_embed_opt = Some(ke);
                Ok(qe)
            },
        )?;
        let k_embed = k_embed_opt.expect("k_embed");

        let merged = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnCore,
            v.is_contiguous(),
            origin,
            || {
                let attn_out = self.attend_qkv(
                    &q_embed,
                    &k_embed,
                    &v,
                    attention_mask,
                    use_metal_sdpa,
                    orig_dtype,
                    b,
                    l,
                    l,
                )?;
                attn_out.transpose(1, 2)?.contiguous()?.reshape((b, l, d))
            },
        )?;
        let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
        trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnProj,
            proj_was_c,
            origin,
            || self.project_out(&merged_c),
        )
    }

    /// v4.1 prefix prefill pass: attends over prefix `[0..P)` and returns `(attn_out, LayerKv)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefix_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, LayerKv)> {
        let dev = xs.device();
        let orig_dtype = xs.dtype();
        let is_local = self.window.is_some();
        let (b, l, d) = xs.dims3()?;
        let (xs_c, was_c) = ensure_contiguous(xs)?;

        #[cfg(feature = "cuda")]
        if fused_cuda_enabled(dev, orig_dtype, self.head_dim) {
            if let AttnProj::Fused { wqkv, wo } = &self.proj {
                let qkv_proj = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::QkvProj,
                    was_c,
                    origin,
                    || wqkv.forward(&xs_c),
                )?;
                let qkv_split = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::RopeApply,
                    true,
                    origin,
                    || {
                        crate::cuda_fused::fused_rope_split_f16(
                            &qkv_proj,
                            cos,
                            sin,
                            b,
                            l,
                            self.num_heads,
                            self.head_dim,
                        )
                    },
                )?;
                let q = qkv_split.get(0)?;
                let k = qkv_split.get(1)?;
                let v = qkv_split.get(2)?;
                let layer_kv = LayerKv {
                    k: k.clone(),
                    v: v.clone(),
                };
                let merged = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnCore,
                    true,
                    origin,
                    || {
                        if is_local && l >= 2048 {
                            crate::cuda_fused::fused_banded_attn_f16(
                                &q,
                                &k,
                                &v,
                                self.scale as f32,
                                0,
                                0,
                                fused.radius,
                                0,
                                None,
                            )
                        } else {
                            let att_raw = q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
                            let att = crate::cuda_fused::fused_scale_mask_softmax_f16(
                                &att_raw,
                                self.scale as f32,
                                0,
                                0,
                                if is_local { fused.radius } else { 0 },
                                0,
                                None,
                            )?;
                            att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, l, d))
                        }
                    },
                )?;
                let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
                let out = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnProj,
                    proj_was_c,
                    origin,
                    || wo.forward(&merged_c),
                )?;
                return Ok((out, layer_kv));
            }
        }
        let _ = fused;

        let mut k_opt: Option<Tensor> = None;
        let mut v_opt: Option<Tensor> = None;
        let q = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::QkvProj,
            was_c,
            origin,
            || {
                let (q, k, v) = self.project_qkv(&xs_c, b, l)?;
                k_opt = Some(k);
                v_opt = Some(v);
                Ok(q)
            },
        )?;
        let k = k_opt.expect("k");
        let (v, _) = ensure_contiguous(&v_opt.expect("v"))?;

        let mut k_embed_opt: Option<Tensor> = None;
        let q_embed = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::RopeApply,
            false,
            origin,
            || {
                let (qe, ke) = RotaryCache::apply_rotary_emb_qkv_f32(&q, &k, cos, sin)?;
                k_embed_opt = Some(ke);
                Ok(qe)
            },
        )?;
        let k_embed = k_embed_opt.expect("k_embed");

        let k_cache = if orig_dtype != DType::F32 && !dev.is_cpu() {
            k_embed.to_dtype(orig_dtype)?.contiguous()?
        } else {
            k_embed.contiguous()?
        };
        let layer_kv = LayerKv {
            k: k_cache,
            v: v.clone(),
        };

        let merged = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnCore,
            v.is_contiguous(),
            origin,
            || {
                let attn_out = self.attend_qkv(
                    &q_embed,
                    &k_embed,
                    &v,
                    attention_mask,
                    use_metal_sdpa,
                    orig_dtype,
                    b,
                    l,
                    l,
                )?;
                attn_out.transpose(1, 2)?.contiguous()?.reshape((b, l, d))
            },
        )?;
        let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
        let out = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnProj,
            proj_was_c,
            origin,
            || self.project_out(&merged_c),
        )?;
        Ok((out, layer_kv))
    }

    /// v4.1 suffix pass attending to cached prefix `kv` + suffix tokens `[P..P+S)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_suffix_with_kv_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        prefix_kv: &LayerKv,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let orig_dtype = xs.dtype();
        let is_local = self.window.is_some();
        let (b, s_len, d) = xs.dims3()?;
        let p_len = prefix_kv.k.dim(2)?;
        let total_len = p_len + s_len;
        let (xs_c, was_c) = ensure_contiguous(xs)?;

        #[cfg(feature = "cuda")]
        if fused_cuda_enabled(dev, orig_dtype, self.head_dim) {
            if let AttnProj::Fused { wqkv, wo } = &self.proj {
                let qkv_proj = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::QkvProj,
                    was_c,
                    origin,
                    || wqkv.forward(&xs_c),
                )?;
                let qkv_split = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::RopeApply,
                    true,
                    origin,
                    || {
                        crate::cuda_fused::fused_rope_split_f16(
                            &qkv_proj,
                            cos,
                            sin,
                            b,
                            s_len,
                            self.num_heads,
                            self.head_dim,
                        )
                    },
                )?;
                let q = qkv_split.get(0)?;
                let k_suf = qkv_split.get(1)?;
                let v_suf = qkv_split.get(2)?;
                let k_pref = if prefix_kv.k.dtype() == orig_dtype {
                    prefix_kv.k.clone()
                } else {
                    prefix_kv.k.to_dtype(orig_dtype)?
                };
                let v_pref = if prefix_kv.v.dtype() == orig_dtype {
                    prefix_kv.v.clone()
                } else {
                    prefix_kv.v.to_dtype(orig_dtype)?
                };
                let k_total = Tensor::cat(&[&k_pref, &k_suf], 2)?.contiguous()?;
                let v_total = Tensor::cat(&[&v_pref, &v_suf], 2)?.contiguous()?;
                let merged = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnCore,
                    true,
                    origin,
                    || {
                        if is_local && (p_len + s_len) >= 2048 {
                            crate::cuda_fused::fused_banded_attn_f16(
                                &q,
                                &k_total,
                                &v_total,
                                self.scale as f32,
                                p_len,
                                0,
                                fused.radius,
                                0,
                                None,
                            )
                        } else {
                            let att_raw = q.matmul(&k_total.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
                            let att = crate::cuda_fused::fused_scale_mask_softmax_f16(
                                &att_raw,
                                self.scale as f32,
                                p_len,
                                0,
                                if is_local { fused.radius } else { 0 },
                                0,
                                None,
                            )?;
                            att.matmul(&v_total)?.transpose(1, 2)?.contiguous()?.reshape((b, s_len, d))
                        }
                    },
                )?;
                let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
                return trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnProj,
                    proj_was_c,
                    origin,
                    || wo.forward(&merged_c),
                );
            }
        }
        let _ = fused;

        let mut k_opt: Option<Tensor> = None;
        let mut v_opt: Option<Tensor> = None;
        let q = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::QkvProj,
            was_c,
            origin,
            || {
                let (q, k, v) = self.project_qkv(&xs_c, b, s_len)?;
                k_opt = Some(k);
                v_opt = Some(v);
                Ok(q)
            },
        )?;
        let k_suf = k_opt.expect("k_suf");
        let (v_suf, _) = ensure_contiguous(&v_opt.expect("v_suf"))?;

        let mut k_embed_opt: Option<Tensor> = None;
        let q_embed = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::RopeApply,
            false,
            origin,
            || {
                let (qe, ke) = RotaryCache::apply_rotary_emb_qkv_f32(&q, &k_suf, cos, sin)?;
                k_embed_opt = Some(ke);
                Ok(qe)
            },
        )?;
        let k_suf_embed = k_embed_opt.expect("k_suf_embed");

        let k_dt = k_suf_embed.dtype();
        let k_pref = if prefix_kv.k.dtype() == k_dt {
            prefix_kv.k.clone()
        } else {
            prefix_kv.k.to_dtype(k_dt)?
        };
        let k_total = Tensor::cat(&[&k_pref, &k_suf_embed], 2)?;
        let v_pref = if prefix_kv.v.dtype() == orig_dtype {
            prefix_kv.v.clone()
        } else {
            prefix_kv.v.to_dtype(orig_dtype)?
        };
        let v_total = Tensor::cat(&[&v_pref, &v_suf], 2)?.contiguous()?;

        let merged = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnCore,
            v_total.is_contiguous(),
            origin,
            || {
                let attn_out = self.attend_qkv(
                    &q_embed,
                    &k_total,
                    &v_total,
                    attention_mask,
                    use_metal_sdpa,
                    orig_dtype,
                    b,
                    s_len,
                    total_len,
                )?;
                attn_out.transpose(1, 2)?.contiguous()?.reshape((b, s_len, d))
            },
        )?;
        let (merged_c, proj_was_c) = ensure_contiguous(&merged)?;
        trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnProj,
            proj_was_c,
            origin,
            || self.project_out(&merged_c),
        )
    }
}

fn build_sliding_window_bias(
    l: usize,
    window_radius: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    // Use -1e4 (matching ModernBertEncoder) so casting to F16 stays finite (never -inf).
    let neg = -1e4_f32;
    let mut buf = vec![0.0_f32; l * l];
    for i in 0..l {
        for j in 0..l {
            if i.abs_diff(j) > window_radius {
                buf[i * l + j] = neg;
            }
        }
    }
    let t = Tensor::from_vec(buf, (1, 1, l, l), device)?;
    if dtype != DType::F32 {
        t.to_dtype(dtype)
    } else {
        Ok(t)
    }
}

struct FusedRmsNorm {
    inner: RmsNorm,
    weight: Tensor,
    eps: f64,
}

impl FusedRmsNorm {
    fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        let inner = RmsNorm::new(weight.clone(), eps);
        Ok(Self { inner, weight, eps })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if fused_cuda_enabled(xs.device(), xs.dtype(), 64)
            && self.weight.dtype() == DType::F16
        {
            return crate::cuda_fused::fused_rmsnorm_f16(xs, &self.weight, self.eps);
        }
        #[cfg(target_os = "macos")]
        if crate::metal_fused::metal_fused_enabled(xs.device(), xs.dtype())
            && self.weight.dtype() == DType::F16
        {
            return crate::metal_fused::fused_rmsnorm_f16(xs, &self.weight, self.eps);
        }
        self.inner.forward(xs)
    }
}

enum GateUpProj {
    Fused(LinearLayer),
    Split {
        gate_proj: LinearLayer,
        up_proj: LinearLayer,
    },
}

struct UltraBertSwiGlu {
    gate_up: GateUpProj,
    down_proj: LinearLayer,
}

impl UltraBertSwiGlu {
    fn load(
        vb: VarBuilder,
        cfg: &UltraBertConfig,
        qctx: Option<&QuantBundleContext>,
        mlp_prefix: &str,
        layer_idx: usize,
    ) -> anyhow::Result<Self> {
        let d = cfg.hidden_size;
        let m = cfg.intermediate_size;
        let b = cfg.mlp_bias;
        let load_lin = |in_d, out_d, name: &str| -> anyhow::Result<LinearLayer> {
            match qctx {
                Some(ctx) => ctx.load_linear(
                    in_d,
                    out_d,
                    b,
                    vb.pp(name),
                    &format!("{mlp_prefix}.{name}"),
                    Some(layer_idx),
                ),
                None => Ok(LinearLayer::Dense(linear_b(in_d, out_d, b, vb.pp(name))?)),
            }
        };
        let gate_proj = load_lin(d, m, "gate_proj")?;
        let up_proj = load_lin(d, m, "up_proj")?;
        let down_proj = load_lin(m, d, "down_proj")?;

        // Fuse dense gate_proj + up_proj into one [2*M, D] GEMM on Metal F16 and CUDA F16
        // where fused `swiglu_f16` avoids strided `.chunk()` overhead and cuts 24 GEMMs/pass.
        #[cfg(target_os = "macos")]
        let fuse_dense = crate::metal_fused::metal_fused_enabled(vb.device(), vb.dtype());
        #[cfg(all(not(target_os = "macos"), feature = "cuda"))]
        let fuse_dense = fused_cuda_enabled(vb.device(), vb.dtype(), 64);
        #[cfg(all(not(target_os = "macos"), not(feature = "cuda")))]
        let fuse_dense = false;

        let gate_up = if fuse_dense {
            match (gate_proj, up_proj) {
                (LinearLayer::Dense(g), LinearLayer::Dense(u)) => {
                    let fused_w = Tensor::cat(&[g.weight(), u.weight()], 0)?.contiguous()?;
                    let fused_b = match (g.bias(), u.bias()) {
                        (Some(gb), Some(ub)) => Some(Tensor::cat(&[gb, ub], 0)?.contiguous()?),
                        _ => None,
                    };
                    GateUpProj::Fused(LinearLayer::Dense(Linear::new(fused_w, fused_b)))
                }
                (gate_proj, up_proj) => GateUpProj::Split { gate_proj, up_proj },
            }
        } else {
            GateUpProj::Split { gate_proj, up_proj }
        };

        Ok(Self { gate_up, down_proj })
    }

    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let (x, was_c) = ensure_contiguous(xs)?;
        let act = match &self.gate_up {
            GateUpProj::Fused(gu_lin) => {
                let gu = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpWi,
                    was_c,
                    origin,
                    || gu_lin.forward(&x),
                )?;
                trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpAct,
                    gu.is_contiguous(),
                    origin,
                    || {
                        #[cfg(feature = "cuda")]
                        if fused_cuda_enabled(dev, gu.dtype(), 64) {
                            return crate::cuda_fused::fused_swiglu_f16(&gu);
                        }
                        #[cfg(target_os = "macos")]
                        if crate::metal_fused::metal_fused_enabled(dev, gu.dtype()) {
                            return crate::metal_fused::fused_swiglu_f16(&gu);
                        }
                        let chunks = gu.chunk(2, D::Minus1)?;
                        chunks[0].silu()? * &chunks[1]
                    },
                )?
            }
            GateUpProj::Split { gate_proj, up_proj } => {
                let mut up_opt: Option<Tensor> = None;
                let gate = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpWi,
                    was_c,
                    origin,
                    || {
                        let g = gate_proj.forward(&x)?;
                        up_opt = Some(up_proj.forward(&x)?);
                        Ok(g)
                    },
                )?;
                let up = up_opt.expect("up_proj");
                trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpAct,
                    gate.is_contiguous(),
                    origin,
                    || gate.silu()? * &up,
                )?
            }
        };
        let (act_c, act_was_c) = ensure_contiguous(&act)?;
        trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::MlpWo,
            act_was_c,
            origin,
            || self.down_proj.forward(&act_c),
        )
    }
}

struct UltraBertLayer {
    attn_norm: Option<FusedRmsNorm>,
    attn: UltraBertAttention,
    mlp_norm: FusedRmsNorm,
    mlp: UltraBertSwiGlu,
}

impl UltraBertLayer {
    fn load(
        vb: VarBuilder,
        cfg: &UltraBertConfig,
        layer_idx: usize,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        let attn_norm = if vb.contains_tensor("attn_norm.weight") {
            Some(FusedRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("attn_norm"))?)
        } else if vb.contains_tensor("input_layernorm.weight") {
            Some(FusedRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?)
        } else {
            None
        };
        let (attn_vb, attn_sub) = if vb.contains_tensor("attn.Wqkv.weight") || vb.contains_tensor("attn.q_proj.weight") {
            (vb.pp("attn"), "attn")
        } else {
            (vb.pp("self_attn"), "self_attn")
        };
        let attn_prefix = format!("backbone.layers.{layer_idx}.{attn_sub}");
        let attn = UltraBertAttention::load(
            attn_vb,
            cfg,
            cfg.layer_window(layer_idx),
            cfg.layer_rope_theta(layer_idx),
            qctx,
            &attn_prefix,
            layer_idx,
        )?;
        let mlp_norm_vb = if vb.contains_tensor("mlp_norm.weight") {
            vb.pp("mlp_norm")
        } else {
            vb.pp("post_attention_layernorm")
        };
        let mlp_norm = FusedRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, mlp_norm_vb)?;
        let mlp_prefix = format!("backbone.layers.{layer_idx}.mlp");
        let mlp = UltraBertSwiGlu::load(vb.pp("mlp"), cfg, qctx, &mlp_prefix, layer_idx)?;
        Ok(Self {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook_prenorm<H: ModelHook>(
        &self,
        xs: &Tensor,
        pre_normed: Option<&Tensor>,
        next_norm: Option<&FusedRmsNorm>,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let is_local = self.attn.window.is_some();
        let normed = match pre_normed {
            Some(n) => n.clone(),
            None => self.apply_attn_norm(xs, layer_idx, is_local, pass, origin, hook)?,
        };
        let attn_out = self.attn.forward_with_hook(
            &normed,
            attention_mask,
            cos,
            sin,
            use_metal_sdpa,
            fused,
            layer_idx,
            pass,
            origin,
            hook,
        )?;
        self.finish_mlp_with_hook_fused(xs, attn_out, next_norm, layer_idx, is_local, pass, origin, hook)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (out, _) = self.forward_with_hook_prenorm(
            xs,
            None,
            None,
            attention_mask,
            cos,
            sin,
            use_metal_sdpa,
            fused,
            layer_idx,
            pass,
            origin,
            hook,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefix_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, LayerKv)> {
        let is_local = self.attn.window.is_some();
        let normed = self.apply_attn_norm(xs, layer_idx, is_local, pass, origin, hook)?;
        let (attn_out, kv) = self.attn.forward_prefix_with_hook(
            &normed,
            attention_mask,
            cos,
            sin,
            use_metal_sdpa,
            fused,
            layer_idx,
            pass,
            origin,
            hook,
        )?;
        let out = self.finish_mlp_with_hook(xs, attn_out, layer_idx, is_local, pass, origin, hook)?;
        Ok((out, kv))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_suffix_with_kv_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        prefix_kv: &LayerKv,
        attention_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let is_local = self.attn.window.is_some();
        let normed = self.apply_attn_norm(xs, layer_idx, is_local, pass, origin, hook)?;
        let attn_out = self.attn.forward_suffix_with_kv_hook(
            &normed,
            prefix_kv,
            attention_mask,
            cos,
            sin,
            use_metal_sdpa,
            fused,
            layer_idx,
            pass,
            origin,
            hook,
        )?;
        self.finish_mlp_with_hook(xs, attn_out, layer_idx, is_local, pass, origin, hook)
    }

    fn apply_attn_norm<H: ModelHook>(
        &self,
        xs: &Tensor,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        match &self.attn_norm {
            Some(n) => trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnNorm,
                xs.is_contiguous(),
                origin,
                || n.forward(xs),
            ),
            None => Ok(xs.clone()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mlp_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        attn_out: Tensor,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (out, _) = self.finish_mlp_with_hook_fused(
            xs,
            attn_out,
            None,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mlp_with_hook_fused<H: ModelHook>(
        &self,
        xs: &Tensor,
        attn_out: Tensor,
        next_norm: Option<&FusedRmsNorm>,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let dev = xs.device();
        #[cfg(feature = "cuda")]
        let use_cuda_add_norm = fused_cuda_enabled(dev, attn_out.dtype(), 64)
            && self.mlp_norm.weight.dtype() == DType::F16;
        #[cfg(not(feature = "cuda"))]
        let use_cuda_add_norm = false;
        #[cfg(target_os = "macos")]
        let use_metal_add_norm = crate::metal_fused::metal_fused_enabled(dev, attn_out.dtype())
            && self.mlp_norm.weight.dtype() == DType::F16;
        #[cfg(not(target_os = "macos"))]
        let use_metal_add_norm = false;

        let (post_attn, mlp_in) = if use_cuda_add_norm {
            #[cfg(feature = "cuda")]
            {
                let mut post_opt: Option<Tensor> = None;
                let mlp_in = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpNorm,
                    attn_out.is_contiguous(),
                    origin,
                    || {
                        let (sum_t, norm_t) = crate::cuda_fused::fused_add_rmsnorm_f16(
                            &attn_out,
                            xs,
                            &self.mlp_norm.weight,
                            self.mlp_norm.eps,
                        )?;
                        post_opt = Some(sum_t);
                        Ok(norm_t)
                    },
                )?;
                (post_opt.unwrap(), mlp_in)
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!()
        } else if use_metal_add_norm {
            #[cfg(target_os = "macos")]
            {
                let mut post_opt: Option<Tensor> = None;
                let mlp_in = trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpNorm,
                    attn_out.is_contiguous(),
                    origin,
                    || {
                        let (sum_t, norm_t) = crate::metal_fused::fused_add_rmsnorm_f16(
                            &attn_out,
                            xs,
                            &self.mlp_norm.weight,
                            self.mlp_norm.eps,
                        )?;
                        post_opt = Some(sum_t);
                        Ok(norm_t)
                    },
                )?;
                (post_opt.unwrap(), mlp_in)
            }
            #[cfg(not(target_os = "macos"))]
            unreachable!()
        } else {
            let post_attn = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnResidual,
                attn_out.is_contiguous(),
                origin,
                || xs + attn_out,
            )?;
            let mlp_in = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::MlpNorm,
                post_attn.is_contiguous(),
                origin,
                || self.mlp_norm.forward(&post_attn),
            )?;
            (post_attn, mlp_in)
        };

        let mlp_out = self
            .mlp
            .forward_with_hook(&mlp_in, layer_idx, is_local, pass, origin, hook)?;

        #[cfg(feature = "cuda")]
        if use_cuda_add_norm {
            if let Some(nn) = next_norm {
                if nn.weight.dtype() == DType::F16 {
                    let mut next_normed_opt: Option<Tensor> = None;
                    let sum_t = trace_tensor_op(
                        hook,
                        dev,
                        pass,
                        Some(layer_idx),
                        Some(is_local),
                        OpKind::MlpResidual,
                        mlp_out.is_contiguous(),
                        origin,
                        || {
                            let (sum_t, norm_t) = crate::cuda_fused::fused_add_rmsnorm_f16(
                                &mlp_out,
                                &post_attn,
                                &nn.weight,
                                nn.eps,
                            )?;
                            next_normed_opt = Some(norm_t);
                            Ok(sum_t)
                        },
                    )?;
                    return Ok((sum_t, next_normed_opt));
                }
            }
        }
        #[cfg(target_os = "macos")]
        if use_metal_add_norm {
            if let Some(nn) = next_norm {
                if nn.weight.dtype() == DType::F16 {
                    let mut next_normed_opt: Option<Tensor> = None;
                    let sum_t = trace_tensor_op(
                        hook,
                        dev,
                        pass,
                        Some(layer_idx),
                        Some(is_local),
                        OpKind::MlpResidual,
                        mlp_out.is_contiguous(),
                        origin,
                        || {
                            let (sum_t, norm_t) = crate::metal_fused::fused_add_rmsnorm_f16(
                                &mlp_out,
                                &post_attn,
                                &nn.weight,
                                nn.eps,
                            )?;
                            next_normed_opt = Some(norm_t);
                            Ok(sum_t)
                        },
                    )?;
                    return Ok((sum_t, next_normed_opt));
                }
            }
        }
        let _ = next_norm;
        let out = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::MlpResidual,
            mlp_out.is_contiguous(),
            origin,
            || &post_attn + mlp_out,
        )?;
        Ok((out, None))
    }
}

pub struct UltraBertEncoder {
    word_embeddings: EmbeddingLayer,
    emb_norm: Option<FusedRmsNorm>,
    layers: Vec<UltraBertLayer>,
    final_norm: FusedRmsNorm,
    rope: RotaryCache,
    hidden_size: usize,
    max_position_embeddings: usize,
    device: Device,
    local_mask_cache: Mutex<(HashMap<(usize, usize, DType), Tensor>, VecDeque<(usize, usize, DType)>)>,
}

impl UltraBertEncoder {
    /// Load UltraBERT trunk from `vb.pp("backbone")`, discarding any MLM heads.
    pub fn load(vb: VarBuilder, config_json: &str) -> anyhow::Result<Self> {
        Self::load_with_quant(vb, config_json, None)
    }

    pub fn load_with_quant(
        vb: VarBuilder,
        config_json: &str,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        let cfg: UltraBertConfig = serde_json::from_str(config_json)?;
        let root = vb.pp("backbone");
        let emb_vb = root.pp("embeddings");
        let word_embeddings = if emb_vb.contains_tensor("tok_embeddings.weight") {
            match qctx {
                Some(ctx) => ctx.load_embedding(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    emb_vb.pp("tok_embeddings"),
                    "backbone.embeddings.tok_embeddings",
                )?,
                None => EmbeddingLayer::Dense(embedding(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    emb_vb.pp("tok_embeddings"),
                )?),
            }
        } else {
            match qctx {
                Some(ctx) => ctx.load_embedding(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    root.pp("embed_tokens"),
                    "backbone.embed_tokens",
                )?,
                None => EmbeddingLayer::Dense(embedding(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    root.pp("embed_tokens"),
                )?),
            }
        };
        let emb_norm = if emb_vb.contains_tensor("norm.weight") {
            Some(FusedRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, emb_vb.pp("norm"))?)
        } else {
            None
        };

        let layers_vb = root.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(UltraBertLayer::load(layers_vb.pp(i), &cfg, i, qctx)?);
        }

        let final_norm_vb = if root.contains_tensor("final_norm.weight") {
            root.pp("final_norm")
        } else {
            root.pp("norm")
        };
        let final_norm = FusedRmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, final_norm_vb)?;

        let head_dim = cfg.effective_head_dim();
        let device = root.device().clone();
        let layer_thetas: Vec<f64> = (0..cfg.num_hidden_layers)
            .map(|i| cfg.layer_rope_theta(i))
            .collect();
        let rope = RotaryCache::new(
            head_dim,
            cfg.max_position_embeddings,
            &layer_thetas,
            &device,
        )?;

        Ok(Self {
            word_embeddings,
            emb_norm,
            layers,
            final_norm,
            rope,
            hidden_size: cfg.hidden_size,
            max_position_embeddings: cfg.max_position_embeddings,
            device,
            local_mask_cache: Mutex::new((HashMap::new(), VecDeque::new())),
        })
    }

    fn local_window_bias(&self, seq_len: usize, window: usize, dtype: DType) -> Result<Option<Tensor>> {
        // UltraBERT's `create_local_attention_mask` uses `tril(w).triu(-w)`, i.e. |i - j| <= w.
        if seq_len <= window + 1 {
            return Ok(None);
        }
        let key = (seq_len, window, dtype);
        if let Ok(cache) = self.local_mask_cache.lock() {
            if let Some(t) = cache.0.get(&key) {
                return Ok(Some(t.clone()));
            }
        }
        let mask = build_sliding_window_bias(seq_len, window, dtype, &self.device)?;
        if let Ok(mut cache) = self.local_mask_cache.lock() {
            let (map, order) = &mut *cache;
            if !map.contains_key(&key) {
                while map.len() >= MAX_LOCAL_MASK_CACHE_ENTRIES {
                    if let Some(oldest) = order.pop_front() {
                        map.remove(&oldest);
                    } else {
                        break;
                    }
                }
                map.insert(key, mask.clone());
                order.push_back(key);
            }
        }
        Ok(Some(mask))
    }

    fn embed_tokens<H: ModelHook>(
        &self,
        input_ids: &Tensor,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = input_ids.device();
        let mut h = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::Embed,
            input_ids.is_contiguous(),
            origin,
            || self.word_embeddings.forward(input_ids),
        )?;
        if let Some(ref norm) = self.emb_norm {
            h = trace_tensor_op(
                hook,
                dev,
                pass,
                None,
                None,
                OpKind::EmbedNorm,
                h.is_contiguous(),
                origin,
                || norm.forward(&h),
            )?;
        }
        Ok(h)
    }

    fn slice_ropes_for_range(
        &self,
        start: usize,
        len: usize,
        target_dtype: DType,
        use_fused_cuda: bool,
    ) -> Result<HashMap<u64, (Tensor, Tensor)>> {
        // Use native F16 cos/sin on Metal/GPU for sequences <= 4096 when NOT using fused
        // CUDA/Metal RoPE kernels (fused kernels take F32 cos/sin and accumulate in F32).
        #[cfg(target_os = "macos")]
        let use_metal_fused = crate::metal_fused::metal_fused_enabled(&self.device, target_dtype);
        #[cfg(not(target_os = "macos"))]
        let use_metal_fused = false;

        let cast_f16 = !use_fused_cuda
            && !use_metal_fused
            && target_dtype == DType::F16
            && !self.device.is_cpu()
            && (start + len) <= 4096;
        let mut slices = HashMap::new();
        for layer in &self.layers {
            let key = layer.attn.rope_theta.to_bits();
            if !slices.contains_key(&key) {
                let (cos, sin) = self.rope.slice_range(start, len, layer.attn.rope_theta)?;
                if cast_f16 {
                    slices.insert(key, (cos.to_dtype(DType::F16)?, sin.to_dtype(DType::F16)?));
                } else {
                    slices.insert(key, (cos, sin));
                }
            }
        }
        Ok(slices)
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings
    }

    pub fn forward_with_hook<H: ModelHook>(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        let origin = Instant::now();
        let dev = input_ids.device();
        let seq_len = input_ids.dim(1)?;
        let mut h = self.embed_tokens(input_ids, pass, origin, hook)?;

        let head_dim = self
            .layers
            .first()
            .map(|l| l.attn.head_dim)
            .unwrap_or(64);
        let use_metal_sdpa = h.device().is_metal()
            && seq_len > 8
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(h.dtype(), DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa { h.dtype() } else { DType::F32 };
        let use_fused = fused_cuda_enabled(dev, h.dtype(), head_dim);
        #[cfg(target_os = "macos")]
        let use_metal_banded = seq_len >= 4096
            && crate::metal_fused::metal_fused_enabled(dev, h.dtype())
            && head_dim <= 128
            && head_dim % 32 == 0;
        #[cfg(not(target_os = "macos"))]
        let use_metal_banded = false;

        let key_pad_u32 = if (use_fused || use_metal_banded) && has_padding {
            Some(attention_mask.to_dtype(DType::U32)?.contiguous()?)
        } else {
            None
        };

        // Pre-compute global & per-window combined masks once in the exact target dtype.
        let pad_bias = if has_padding && !use_fused {
            Some(trace_tensor_op(
                hook,
                dev,
                pass,
                None,
                None,
                OpKind::MaskPrep,
                attention_mask.is_contiguous(),
                origin,
                || {
                    let m = attention_mask.to_dtype(DType::F32)?;
                    let inv = (1.0 - m)?;
                    let scaled = (inv * (-1e4_f64))?.unsqueeze(1)?.unsqueeze(1)?;
                    if mask_dtype != DType::F32 {
                        scaled.to_dtype(mask_dtype)
                    } else {
                        Ok(scaled)
                    }
                },
            )?)
        } else {
            None
        };

        let mut win_masks: HashMap<usize, Option<Tensor>> = HashMap::new();
        if !use_fused && !use_metal_banded {
            for layer in &self.layers {
                if let Some(w) = layer.attn.window {
                    if !win_masks.contains_key(&w) {
                        let wb = self.local_window_bias(seq_len, w, mask_dtype)?;
                        let combined = match (wb, pad_bias.as_ref()) {
                            (Some(w_t), Some(p_t)) => Some(w_t.broadcast_add(p_t)?),
                            (Some(w_t), None) => Some(w_t),
                            (None, Some(p_t)) => Some(p_t.clone()),
                            (None, None) => None,
                        };
                        win_masks.insert(w, combined);
                    }
                }
            }
        }

        // Hoist RoPE (cos, sin) slicing once per unique theta for this seq_len.
        let rope_slices = self.slice_ropes_for_range(0, seq_len, h.dtype(), use_fused)?;

        let n_layers = self.layers.len();
        let mut pre_normed: Option<Tensor> = None;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_slices[&layer.attn.rope_theta.to_bits()];
            let layer_mask = match layer.attn.window {
                Some(w) => win_masks.get(&w).and_then(|opt| opt.as_ref()),
                None => pad_bias.as_ref(),
            };
            let fused_cfg = FusedCudaCfg {
                radius: layer.attn.window.unwrap_or(0),
                block_p: 0,
                key_pad: key_pad_u32.as_ref(),
            };
            let next_norm = if layer_idx + 1 < n_layers {
                self.layers[layer_idx + 1].attn_norm.as_ref()
            } else {
                Some(&self.final_norm)
            };
            let (next_h, next_pre) = layer.forward_with_hook_prenorm(
                &h,
                pre_normed.as_ref(),
                next_norm,
                layer_mask,
                cos,
                sin,
                use_metal_sdpa,
                fused_cfg,
                layer_idx,
                pass,
                origin,
                hook,
            )?;
            h = next_h;
            pre_normed = next_pre;
        }
        trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            h.is_contiguous(),
            origin,
            || match pre_normed.take() {
                Some(final_h) => Ok(final_h),
                None => self.final_norm.forward(&h),
            },
        )
    }

    /// v4.1 Prefix-Causal prefill: encodes `prefix_ids` `(1, P)` and returns `(H_prefix, PrefixKvCache)`.
    pub fn forward_prefix_with_hook<H: ModelHook>(
        &self,
        prefix_ids: &Tensor,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<(Tensor, PrefixKvCache)> {
        let origin = Instant::now();
        let dev = prefix_ids.device();
        let p_len = prefix_ids.dim(1)?;
        let mut h = self.embed_tokens(prefix_ids, pass, origin, hook)?;
        let dtype = h.dtype();

        let head_dim = self.layers.first().map(|l| l.attn.head_dim).unwrap_or(64);
        let use_metal_sdpa = h.device().is_metal()
            && p_len > 8
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa { dtype } else { DType::F32 };
        let use_fused = fused_cuda_enabled(dev, dtype, head_dim);

        let mut win_masks: HashMap<usize, Option<Tensor>> = HashMap::new();
        if !use_fused {
            for layer in &self.layers {
                if let Some(w) = layer.attn.window {
                    if !win_masks.contains_key(&w) {
                        win_masks.insert(w, self.local_window_bias(p_len, w, mask_dtype)?);
                    }
                }
            }
        }
        let rope_slices = self.slice_ropes_for_range(0, p_len, dtype, use_fused)?;

        let mut layer_kvs = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_slices[&layer.attn.rope_theta.to_bits()];
            let layer_mask = layer
                .attn
                .window
                .and_then(|w| win_masks.get(&w).and_then(|opt| opt.as_ref()));
            let fused_cfg = FusedCudaCfg {
                radius: layer.attn.window.unwrap_or(0),
                block_p: 0,
                key_pad: None,
            };
            let (next_h, kv) = layer.forward_prefix_with_hook(
                &h,
                layer_mask,
                cos,
                sin,
                use_metal_sdpa,
                fused_cfg,
                layer_idx,
                pass,
                origin,
                hook,
            )?;
            h = next_h;
            layer_kvs.push(kv);
        }
        let h_prefix = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            h.is_contiguous(),
            origin,
            || self.final_norm.forward(&h),
        )?;
        let cache = PrefixKvCache::from_layers(p_len, dtype, layer_kvs)
            .with_h_prefix(h_prefix.clone());
        Ok((h_prefix, cache))
    }

    /// v4.1 Prefix-Causal cached suffix pass: encodes `suffix_ids` `(1, S)` attending to `kv`.
    pub fn forward_suffix_with_kv_hook<H: ModelHook>(
        &self,
        suffix_ids: &Tensor,
        kv: &PrefixKvCache,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        let origin = Instant::now();
        let dev = suffix_ids.device();
        let p_len = kv.prefix_len;
        let s_len = suffix_ids.dim(1)?;
        let mut h = self.embed_tokens(suffix_ids, pass, origin, hook)?;
        let dtype = h.dtype();

        let head_dim = self.layers.first().map(|l| l.attn.head_dim).unwrap_or(64);
        let use_metal_sdpa = h.device().is_metal()
            && s_len > 8
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa { dtype } else { DType::F32 };
        let use_fused = fused_cuda_enabled(dev, dtype, head_dim);

        let mut rect_masks: HashMap<usize, Tensor> = HashMap::new();
        if !use_fused {
            for layer in &self.layers {
                if let Some(w) = layer.attn.window {
                    if !rect_masks.contains_key(&w) && (p_len + s_len) > w + 1 {
                        rect_masks.insert(
                            w,
                            build_rectangular_local_mask(p_len, s_len, w, mask_dtype, dev)?,
                        );
                    }
                }
            }
        }
        let rope_slices = self.slice_ropes_for_range(p_len, s_len, dtype, use_fused)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_slices[&layer.attn.rope_theta.to_bits()];
            let layer_mask = layer.attn.window.and_then(|w| rect_masks.get(&w));
            let fused_cfg = FusedCudaCfg {
                radius: layer.attn.window.unwrap_or(0),
                block_p: 0,
                key_pad: None,
            };
            h = layer.forward_suffix_with_kv_hook(
                &h,
                &kv.layers[layer_idx],
                layer_mask,
                cos,
                sin,
                use_metal_sdpa,
                fused_cfg,
                layer_idx,
                pass,
                origin,
                hook,
            )?;
        }
        trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            h.is_contiguous(),
            origin,
            || self.final_norm.forward(&h),
        )
    }

    /// v4.1 uncached block-causal reference pass over `full_ids` `(1, P + S)`.
    pub fn forward_block_causal_with_hook<H: ModelHook>(
        &self,
        full_ids: &Tensor,
        prefix_len: usize,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        let origin = Instant::now();
        let dev = full_ids.device();
        let total_len = full_ids.dim(1)?;
        let suffix_len = total_len.saturating_sub(prefix_len);
        let mut h = self.embed_tokens(full_ids, pass, origin, hook)?;
        let dtype = h.dtype();

        let head_dim = self.layers.first().map(|l| l.attn.head_dim).unwrap_or(64);
        let use_metal_sdpa = h.device().is_metal()
            && total_len > 8
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa { dtype } else { DType::F32 };
        let use_fused = fused_cuda_enabled(dev, dtype, head_dim);

        let global_mask = if !use_fused {
            Some(build_block_causal_global_mask(
                prefix_len,
                suffix_len,
                mask_dtype,
                dev,
            )?)
        } else {
            None
        };
        let mut local_masks: HashMap<usize, Tensor> = HashMap::new();
        if !use_fused {
            for layer in &self.layers {
                if let Some(w) = layer.attn.window {
                    if !local_masks.contains_key(&w) {
                        local_masks.insert(
                            w,
                            build_block_causal_local_mask(prefix_len, suffix_len, w, mask_dtype, dev)?,
                        );
                    }
                }
            }
        }
        let rope_slices = self.slice_ropes_for_range(0, total_len, dtype, use_fused)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (cos, sin) = &rope_slices[&layer.attn.rope_theta.to_bits()];
            let layer_mask = match layer.attn.window {
                Some(w) => local_masks.get(&w),
                None => global_mask.as_ref(),
            };
            let fused_cfg = FusedCudaCfg {
                radius: layer.attn.window.unwrap_or(0),
                block_p: prefix_len,
                key_pad: None,
            };
            h = layer.forward_with_hook(
                &h,
                layer_mask,
                cos,
                sin,
                use_metal_sdpa,
                fused_cfg,
                layer_idx,
                pass,
                origin,
                hook,
            )?;
        }
        trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            h.is_contiguous(),
            origin,
            || self.final_norm.forward(&h),
        )
    }

    fn forward_impl(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.forward_with_hook(input_ids, attention_mask, has_padding, "forward", &mut hook)
    }
}

impl SpanCallEncoder for UltraBertEncoder {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings
    }

    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let has_padding = attention_mask
            .to_dtype(DType::U32)?
            .to_vec2::<u32>()?
            .iter()
            .any(|row| row.iter().any(|&v| v == 0));
        self.forward_impl(input_ids, attention_mask, has_padding)
    }

    fn forward_with_padding(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
    ) -> Result<Tensor> {
        self.forward_impl(input_ids, attention_mask, has_padding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    #[test]
    fn test_sliding_window_bias_uses_one_sided_radius() -> Result<()> {
        // UltraBERT create_local_attention_mask: tril(w).triu(-w) -> |i - j| <= w allowed.
        let m = build_sliding_window_bias(6, 2, DType::F32, &Device::Cpu)?;
        let vals = m.squeeze(0)?.squeeze(0)?.to_vec2::<f32>()?;
        assert_eq!(vals[0][2], 0.0);
        assert!(vals[0][3] <= -1e4 && vals[0][3].is_finite());
        assert_eq!(vals[3][1], 0.0);
        assert!(vals[3][0] <= -1e4 && vals[3][0].is_finite());

        // Verify F16 mask stays finite (never overflows to -inf on Metal SDPA).
        let m16 = build_sliding_window_bias(6, 2, DType::F16, &Device::Cpu)?;
        let vals16 = m16.to_dtype(DType::F32)?.squeeze(0)?.squeeze(0)?.to_vec2::<f32>()?;
        assert_eq!(vals16[0][2], 0.0);
        assert!(vals16[0][3] <= -1e4 && vals16[0][3].is_finite());
        Ok(())
    }

    #[test]
    fn test_ultrabert_config_parses_per_layer_rope_theta_array() -> anyhow::Result<()> {
        // Mirrors live `dmis-lab/UltraBERT-380M` config.json (array `rope_theta`,
        // `attention_windows`, `head_dim`, `num_key_value_heads`, no `max_position_embeddings`).
        let cfg_str = r#"{
            "vocab_size": 49152,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 3,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "attention_windows": [128, 128, null],
            "rope_theta": [10000.0, 10000.0, 2560000.0]
        }"#;
        let cfg: UltraBertConfig = serde_json::from_str(cfg_str)?;
        assert_eq!(cfg.effective_head_dim(), 128);
        assert_eq!(cfg.layer_window(0), Some(128));
        assert_eq!(cfg.layer_window(1), Some(128));
        assert_eq!(cfg.layer_window(2), None);
        assert_eq!(cfg.layer_rope_theta(0), 10000.0);
        assert_eq!(cfg.layer_rope_theta(2), 2560000.0);
        Ok(())
    }

    #[test]
    fn test_ultrabert_padding_invariance() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let cfg = r#"{
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "max_position_embeddings": 64,
            "attention_windows": [2, 2, null],
            "rope_theta": [10000.0, 10000.0, 2560000.0]
        }"#;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // Touch weights via load so VarMap initializes them deterministically.
        let enc = UltraBertEncoder::load(vb, cfg)?;

        let ids_short = Tensor::new(&[[1u32, 2, 3, 4]], &dev)?;
        let mask_short = Tensor::new(&[[1u32, 1, 1, 1]], &dev)?;
        let out_short = enc.forward_with_padding(&ids_short, &mask_short, false)?;

        let ids_pad = Tensor::new(&[[1u32, 2, 3, 4, 0, 0]], &dev)?;
        let mask_pad = Tensor::new(&[[1u32, 1, 1, 1, 0, 0]], &dev)?;
        let out_pad = enc.forward_with_padding(&ids_pad, &mask_pad, true)?.narrow(1, 0, 4)?;

        let diff = (out_short - out_pad)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "padded output diverged from unpadded: max_diff={diff}");
        Ok(())
    }

    #[test]
    fn test_ultrabert_prefix_kv_matches_block_causal_full() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let cfg = r#"{
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "max_position_embeddings": 64,
            "attention_windows": [2, 2, null],
            "rope_theta": [10000.0, 10000.0, 2560000.0]
        }"#;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let enc = UltraBertEncoder::load(vb, cfg)?;

        let prefix = Tensor::new(&[[1u32, 2, 3, 4, 5]], &dev)?;
        let suffix = Tensor::new(&[[6u32, 7, 8]], &dev)?;
        let full = Tensor::new(&[[1u32, 2, 3, 4, 5, 6, 7, 8]], &dev)?;

        let mut hook = NoopHook;
        let (h_pref, kv) = enc.forward_prefix_with_hook(&prefix, "prefill", &mut hook)?;
        let h_suf = enc.forward_suffix_with_kv_hook(&suffix, &kv, "kv_suffix", &mut hook)?;
        let h_cat = Tensor::cat(&[&h_pref, &h_suf], 1)?;

        let h_ref = enc.forward_block_causal_with_hook(&full, 5, "block_causal", &mut hook)?;
        let diff = (h_cat - h_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "UltraBERT PrefixKvCache diverged from block-causal ref: max_diff={diff}");
        Ok(())
    }
}
