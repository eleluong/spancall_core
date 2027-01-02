use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{
    embedding, linear_no_bias,
    ops::{sdpa, softmax_last_dim},
    LayerNorm, VarBuilder,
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

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy)]
struct FusedCudaCfg<'a> {
    enabled: bool,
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
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("SPANCALL_FUSED_CUDA")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dev, dtype, head_dim);
        false
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RopeSubConfig {
    rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RopeParameters {
    full_attention: Option<RopeSubConfig>,
    sliding_attention: Option<RopeSubConfig>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawModernBertConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    #[serde(default)]
    layer_norm_eps: Option<f64>,
    #[serde(default)]
    norm_eps: Option<f64>,
    #[serde(default = "default_global_every_n")]
    global_attn_every_n_layers: usize,
    #[serde(default)]
    global_rope_theta: Option<f64>,
    #[serde(default = "default_local_attn")]
    local_attention: usize,
    #[serde(default)]
    local_rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
}

fn default_global_every_n() -> usize {
    3
}
fn default_local_attn() -> usize {
    128
}

#[derive(Debug, Clone)]
pub struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f64,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f64,
    pub local_attention: usize,
    pub local_rope_theta: f64,
    pub layer_types: Option<Vec<String>>,
}

impl ModernBertConfig {
    pub fn from_json_str(s: &str) -> anyhow::Result<Self> {
        let raw: RawModernBertConfig = serde_json::from_str(s)?;
        let layer_norm_eps = raw.layer_norm_eps.or(raw.norm_eps).unwrap_or(1e-5);
        let global_rope_theta = raw
            .global_rope_theta
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|rp| rp.full_attention.as_ref())
                    .map(|f| f.rope_theta)
            })
            .unwrap_or(160_000.0);
        let local_rope_theta = raw
            .local_rope_theta
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|rp| rp.sliding_attention.as_ref())
                    .map(|sl| sl.rope_theta)
            })
            .unwrap_or(10_000.0);
        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            intermediate_size: raw.intermediate_size,
            max_position_embeddings: raw.max_position_embeddings,
            layer_norm_eps,
            global_attn_every_n_layers: raw.global_attn_every_n_layers.max(1),
            global_rope_theta,
            local_attention: raw.local_attention,
            local_rope_theta,
            layer_types: raw.layer_types,
        })
    }

    pub fn layer_uses_local_attention(&self, layer_id: usize) -> bool {
        if let Some(ref types) = self.layer_types {
            if let Some(t) = types.get(layer_id) {
                return t == "sliding_attention";
            }
        }
        layer_id % self.global_attn_every_n_layers != 0
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(config: &ModernBertConfig, rope_theta: f64, dev: &Device) -> Result<Self> {
        let dim = config.hidden_size / config.num_attention_heads;
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0_f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        // Keep sin/cos in F32 and cast q/k to F32 around rope (matching HF `apply_rotary_pos_emb`)
        // because BF16's 7 mantissa bits quantize positions and distort rotary products.
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let max_seq_len = config.max_position_embeddings;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    /// Slice `(cos, sin)` once per forward pass instead of per layer.
    fn slice(&self, seq_len: usize) -> Result<(Tensor, Tensor)> {
        self.slice_range(0, seq_len)
    }

    /// Slice `(cos, sin)` over `[start, start + len)` for KV-cached suffix positions.
    fn slice_range(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        let cos = self.cos.narrow(0, start, len)?.contiguous()?;
        let sin = self.sin.narrow(0, start, len)?.contiguous()?;
        Ok((cos, sin))
    }

    /// Applies RoPE in F32 using pre-sliced `(cos, sin)` and returns
    /// `(q_f32, k_f32)`.
    fn apply_rotary_emb_qkv_f32(
        q: &Tensor,
        k: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
        let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
        let q_embed = candle_nn::rotary_emb::rope(&q_f32, cos, sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k_f32, cos, sin)?;
        Ok((q_embed, k_embed))
    }
}

struct ModernBertAttention {
    qkv: LinearLayer,
    proj: LinearLayer,
    num_attention_heads: usize,
    attention_head_size: usize,
}

impl ModernBertAttention {
    fn load(
        vb: VarBuilder,
        config: &ModernBertConfig,
        qctx: Option<&QuantBundleContext>,
        layer_idx: usize,
    ) -> anyhow::Result<Self> {
        let num_attention_heads = config.num_attention_heads;
        let attention_head_size = config.hidden_size / config.num_attention_heads;
        let qkv = match qctx {
            Some(ctx) => ctx.load_linear(
                config.hidden_size,
                config.hidden_size * 3,
                false,
                vb.pp("Wqkv"),
                &format!("backbone.layers.{layer_idx}.attn.Wqkv"),
                Some(layer_idx),
            )?,
            None => LinearLayer::Dense(linear_no_bias(
                config.hidden_size,
                config.hidden_size * 3,
                vb.pp("Wqkv"),
            )?),
        };
        let proj = match qctx {
            Some(ctx) => ctx.load_linear(
                config.hidden_size,
                config.hidden_size,
                false,
                vb.pp("Wo"),
                &format!("backbone.layers.{layer_idx}.attn.Wo"),
                Some(layer_idx),
            )?,
            None => LinearLayer::Dense(linear_no_bias(
                config.hidden_size,
                config.hidden_size,
                vb.pp("Wo"),
            )?),
        };
        Ok(Self {
            qkv,
            proj,
            num_attention_heads,
            attention_head_size,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook<H: ModelHook>(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = hidden_states.device();
        let orig_dtype = hidden_states.dtype();
        let (b, seq_len, d) = hidden_states.dims3()?;
        let (hs_c, hs_was_contig) = ensure_contiguous(hidden_states)?;

        #[cfg(feature = "cuda")]
        if fused.enabled {
            let scale = (self.attention_head_size as f64).powf(-0.5);
            let qkv_proj = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::QkvProj,
                hs_was_contig,
                origin,
                || hs_c.apply(&self.qkv),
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
                        seq_len,
                        self.num_attention_heads,
                        self.attention_head_size,
                    )
                },
            )?;
            let q = qkv_split.get(0)?;
            let k = qkv_split.get(1)?;
            let v = qkv_split.get(2)?;
            let xs = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnCore,
                true,
                origin,
                || {
                    if is_local && seq_len >= 2048 {
                        crate::cuda_fused::fused_banded_attn_f16(
                            &q,
                            &k,
                            &v,
                            scale as f32,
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
                            scale as f32,
                            0,
                            0,
                            if is_local { fused.radius } else { 0 },
                            fused.block_p,
                            fused.key_pad,
                        )?;
                        att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))
                    }
                },
            )?;
            let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
            return trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnProj,
                proj_was_contig,
                origin,
                || xs_c.apply(&self.proj),
            );
        }
        #[cfg(target_os = "macos")]
        if crate::metal_fused::metal_fused_enabled(dev, orig_dtype) {
            let qkv_proj = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::QkvProj,
                hs_was_contig,
                origin,
                || hs_c.apply(&self.qkv),
            )?;
            let mut k_opt: Option<Tensor> = None;
            let mut v_opt: Option<Tensor> = None;
            let q_dt = trace_tensor_op(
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
                        seq_len,
                        self.num_attention_heads,
                        self.attention_head_size,
                    )?;
                    k_opt = Some(k);
                    v_opt = Some(v);
                    Ok(q)
                },
            )?;
            let k_dt = k_opt.unwrap();
            let v = v_opt.unwrap();
            let scale = (self.attention_head_size as f64).powf(-0.5);
            let xs = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnCore,
                true,
                origin,
                || {
                    if is_local
                        && seq_len >= 4096
                        && fused.radius > 0
                        && self.attention_head_size <= 128
                        && self.attention_head_size % 32 == 0
                    {
                        return crate::metal_fused::fused_banded_attn_f16(
                            &q_dt,
                            &k_dt,
                            &v,
                            scale as f32,
                            0,
                            0,
                            fused.radius,
                            fused.block_p,
                            fused.key_pad,
                        );
                    }
                    let raw = if use_metal_sdpa {
                        let sdpa_mask = match attention_mask {
                            Some(mask) => Some(mask.broadcast_as((
                                b,
                                self.num_attention_heads,
                                seq_len,
                                seq_len,
                            ))?),
                            None => None,
                        };
                        sdpa(&q_dt, &k_dt, &v, sdpa_mask.as_ref(), false, scale as f32, 1.0)?
                    } else {
                        let k_t = k_dt.transpose(D::Minus2, D::Minus1)?.contiguous()?;
                        let mut att = (q_dt.matmul(&k_t)?.to_dtype(DType::F32)? * scale)?;
                        if let Some(mask) = attention_mask {
                            att = att.broadcast_add(mask)?;
                        }
                        let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                        att.matmul(&v)?
                    };
                    raw.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))
                },
            )?;
            let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
            return trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnProj,
                proj_was_contig,
                origin,
                || xs_c.apply(&self.proj),
            );
        }
        let _ = fused;
        let qkv = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::QkvProj,
            hs_was_contig,
            origin,
            || {
                hs_c.apply(&self.qkv)?
                    .reshape((
                        b,
                        seq_len,
                        3,
                        self.num_attention_heads,
                        self.attention_head_size,
                    ))?
                    .permute((2, 0, 3, 1, 4))
            },
        )?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let (v, _) = ensure_contiguous(&qkv.get(2)?)?;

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
                let (qe, ke) = RotaryEmbedding::apply_rotary_emb_qkv_f32(&q, &k, cos, sin)?;
                k_embed_opt = Some(ke);
                Ok(qe)
            },
        )?;
        let k_embed = k_embed_opt.expect("k_embed set by RopeApply");

        let scale = (self.attention_head_size as f64).powf(-0.5);
        let attn_was_contig = v.is_contiguous();
        let xs = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnCore,
            attn_was_contig,
            origin,
            || {
                let raw = if use_metal_sdpa {
                    let q_dt = q_embed.to_dtype(orig_dtype)?;
                    let k_dt = k_embed.to_dtype(orig_dtype)?;
                    let sdpa_mask = match attention_mask {
                        Some(mask) => Some(mask.broadcast_as((
                            b,
                            self.num_attention_heads,
                            seq_len,
                            seq_len,
                        ))?),
                        None => None,
                    };
                    sdpa(&q_dt, &k_dt, &v, sdpa_mask.as_ref(), false, scale as f32, 1.0)?
                } else if matches!(orig_dtype, DType::F16 | DType::BF16) && !dev.is_cpu() {
                    // Phase 1: execute heavy QK^T and PV matmuls in native F16/BF16 Tensor Cores,
                    // keeping softmax + mask addition in F32 for numerical stability.
                    let q_dt = q_embed.to_dtype(orig_dtype)?;
                    let k_dt = k_embed.to_dtype(orig_dtype)?.transpose(D::Minus2, D::Minus1)?.contiguous()?;
                    let mut att = (q_dt.matmul(&k_dt)?.to_dtype(DType::F32)? * scale)?;
                    if let Some(mask) = attention_mask {
                        att = att.broadcast_add(mask)?;
                    }
                    let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                    att.matmul(&v)?
                } else {
                    let q_scaled = (q_embed * scale)?;
                    let mut att = q_scaled.matmul(
                        &k_embed.transpose(D::Minus2, D::Minus1)?.contiguous()?,
                    )?;
                    if let Some(mask) = attention_mask {
                        att = att.broadcast_add(mask)?;
                    }
                    let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                    att.matmul(&v)?
                };
                raw.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))
            },
        )?;
        let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
        trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnProj,
            proj_was_contig,
            origin,
            || xs_c.apply(&self.proj),
        )
    }

    /// v4.1 Prefix-Causal prefill: runs attention over `0..P` and captures post-RoPE `(K, V)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefix_with_hook<H: ModelHook>(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, LayerKv)> {
        let dev = hidden_states.device();
        let orig_dtype = hidden_states.dtype();
        let (b, seq_len, d) = hidden_states.dims3()?;
        let (hs_c, hs_was_contig) = ensure_contiguous(hidden_states)?;

        #[cfg(feature = "cuda")]
        if fused.enabled {
            let scale = (self.attention_head_size as f64).powf(-0.5);
            let qkv_proj = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::QkvProj,
                hs_was_contig,
                origin,
                || hs_c.apply(&self.qkv),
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
                        seq_len,
                        self.num_attention_heads,
                        self.attention_head_size,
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
            let xs = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnCore,
                true,
                origin,
                || {
                    if is_local && seq_len >= 2048 {
                        crate::cuda_fused::fused_banded_attn_f16(
                            &q,
                            &k,
                            &v,
                            scale as f32,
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
                            scale as f32,
                            0,
                            0,
                            if is_local { fused.radius } else { 0 },
                            0,
                            None,
                        )?;
                        att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))
                    }
                },
            )?;
            let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
            let out = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnProj,
                proj_was_contig,
                origin,
                || xs_c.apply(&self.proj),
            )?;
            return Ok((out, layer_kv));
        }
        let _ = fused;
        let qkv = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::QkvProj,
            hs_was_contig,
            origin,
            || {
                hs_c.apply(&self.qkv)?
                    .reshape((b, seq_len, 3, self.num_attention_heads, self.attention_head_size))?
                    .permute((2, 0, 3, 1, 4))
            },
        )?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let (v, _) = ensure_contiguous(&qkv.get(2)?)?;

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
                let (qe, ke) = RotaryEmbedding::apply_rotary_emb_qkv_f32(&q, &k, cos, sin)?;
                k_embed_opt = Some(ke);
                Ok(qe)
            },
        )?;
        let k_embed = k_embed_opt.expect("k_embed set by RopeApply");
        let k_cache = if orig_dtype != DType::F32 && !dev.is_cpu() {
            k_embed.to_dtype(orig_dtype)?.contiguous()?
        } else {
            k_embed.contiguous()?
        };
        let layer_kv = LayerKv {
            k: k_cache.clone(),
            v: v.clone(),
        };

        let scale = (self.attention_head_size as f64).powf(-0.5);
        let xs = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnCore,
            v.is_contiguous(),
            origin,
            || {
                let raw = if use_metal_sdpa {
                    let q_dt = q_embed.to_dtype(orig_dtype)?;
                    let sdpa_mask = match attention_mask {
                        Some(mask) => Some(mask.broadcast_as((b, self.num_attention_heads, seq_len, seq_len))?),
                        None => None,
                    };
                    sdpa(&q_dt, &k_cache, &v, sdpa_mask.as_ref(), false, scale as f32, 1.0)?
                } else if matches!(orig_dtype, DType::F16 | DType::BF16) && !dev.is_cpu() {
                    let q_dt = q_embed.to_dtype(orig_dtype)?;
                    let k_dt = k_cache.transpose(D::Minus2, D::Minus1)?.contiguous()?;
                    let mut att = (q_dt.matmul(&k_dt)?.to_dtype(DType::F32)? * scale)?;
                    if let Some(mask) = attention_mask {
                        att = att.broadcast_add(mask)?;
                    }
                    let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                    att.matmul(&v)?
                } else {
                    let q_scaled = (q_embed * scale)?;
                    let mut att = q_scaled.matmul(&k_cache.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
                    if let Some(mask) = attention_mask {
                        att = att.broadcast_add(mask)?;
                    }
                    let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                    att.matmul(&v)?
                };
                raw.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))
            },
        )?;
        let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
        let out = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnProj,
            proj_was_contig,
            origin,
            || xs_c.apply(&self.proj),
        )?;
        Ok((out, layer_kv))
    }

    /// v4.1 Prefix-Causal cached decode: encodes suffix `P..P+S` and attends to `cat(kv, new)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_suffix_with_kv_hook<H: ModelHook>(
        &self,
        hidden_states: &Tensor,
        kv: &LayerKv,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = hidden_states.device();
        let orig_dtype = hidden_states.dtype();
        let (b, s_len, d) = hidden_states.dims3()?;
        let (hs_c, hs_was_contig) = ensure_contiguous(hidden_states)?;

        #[cfg(feature = "cuda")]
        if fused.enabled {
            let scale = (self.attention_head_size as f64).powf(-0.5);
            let p_len = kv.k.dim(2)?;
            let qkv_proj = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::QkvProj,
                hs_was_contig,
                origin,
                || hs_c.apply(&self.qkv),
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
                        self.num_attention_heads,
                        self.attention_head_size,
                    )
                },
            )?;
            let q = qkv_split.get(0)?;
            let k_new = qkv_split.get(1)?;
            let v_new = qkv_split.get(2)?;

            let (k_total, v_total, k_off) = if is_local && p_len > fused.radius {
                let off = p_len - fused.radius;
                let kp = kv.k.narrow(2, off, fused.radius)?;
                let vp = kv.v.narrow(2, off, fused.radius)?;
                (
                    Tensor::cat(&[&kp, &k_new], 2)?.contiguous()?,
                    Tensor::cat(&[&vp, &v_new], 2)?.contiguous()?,
                    off,
                )
            } else {
                (
                    Tensor::cat(&[&kv.k, &k_new], 2)?.contiguous()?,
                    Tensor::cat(&[&kv.v, &v_new], 2)?.contiguous()?,
                    0usize,
                )
            };

            let xs = trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnCore,
                true,
                origin,
                || {
                    if is_local && k_total.dim(2)? >= 2048 {
                        crate::cuda_fused::fused_banded_attn_f16(
                            &q,
                            &k_total,
                            &v_total,
                            scale as f32,
                            p_len,
                            k_off,
                            fused.radius,
                            0,
                            None,
                        )
                    } else {
                        let att_raw = q.matmul(&k_total.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
                        let att = crate::cuda_fused::fused_scale_mask_softmax_f16(
                            &att_raw,
                            scale as f32,
                            p_len,
                            k_off,
                            if is_local { fused.radius } else { 0 },
                            0,
                            None,
                        )?;
                        att.matmul(&v_total)?
                            .transpose(1, 2)?
                            .contiguous()?
                            .reshape((b, s_len, d))
                    }
                },
            )?;
            let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
            return trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnProj,
                proj_was_contig,
                origin,
                || xs_c.apply(&self.proj),
            );
        }
        let _ = fused;
        let qkv = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::QkvProj,
            hs_was_contig,
            origin,
            || {
                hs_c.apply(&self.qkv)?
                    .reshape((b, s_len, 3, self.num_attention_heads, self.attention_head_size))?
                    .permute((2, 0, 3, 1, 4))
            },
        )?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let (v_new, _) = ensure_contiguous(&qkv.get(2)?)?;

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
                let (qe, ke) = RotaryEmbedding::apply_rotary_emb_qkv_f32(&q, &k, cos, sin)?;
                k_embed_opt = Some(ke);
                Ok(qe)
            },
        )?;
        let k_embed = k_embed_opt.expect("k_embed set by RopeApply");
        let k_new = if kv.k.dtype() != k_embed.dtype() {
            k_embed.to_dtype(kv.k.dtype())?.contiguous()?
        } else {
            k_embed.contiguous()?
        };

        let k_total = Tensor::cat(&[&kv.k, &k_new], 2)?.contiguous()?;
        let v_total = Tensor::cat(&[&kv.v, &v_new], 2)?.contiguous()?;
        let total_len = k_total.dim(2)?;
        let scale = (self.attention_head_size as f64).powf(-0.5);

        let xs = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnCore,
            v_total.is_contiguous(),
            origin,
            || {
                let raw = if use_metal_sdpa {
                    let q_dt = q_embed.to_dtype(orig_dtype)?;
                    let k_dt = if k_total.dtype() != orig_dtype {
                        k_total.to_dtype(orig_dtype)?
                    } else {
                        k_total
                    };
                    let v_dt = if v_total.dtype() != orig_dtype {
                        v_total.to_dtype(orig_dtype)?
                    } else {
                        v_total
                    };
                    let sdpa_mask = match attention_mask {
                        Some(mask) => Some(mask.broadcast_as((
                            b,
                            self.num_attention_heads,
                            s_len,
                            total_len,
                        ))?),
                        None => None,
                    };
                    sdpa(&q_dt, &k_dt, &v_dt, sdpa_mask.as_ref(), false, scale as f32, 1.0)?
                } else if matches!(orig_dtype, DType::F16 | DType::BF16) && !dev.is_cpu() {
                    let q_dt = q_embed.to_dtype(orig_dtype)?;
                    let k_dt = k_total.to_dtype(orig_dtype)?.transpose(D::Minus2, D::Minus1)?.contiguous()?;
                    let mut att = (q_dt.matmul(&k_dt)?.to_dtype(DType::F32)? * scale)?;
                    if let Some(mask) = attention_mask {
                        att = att.broadcast_add(mask)?;
                    }
                    let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                    att.matmul(&v_total.to_dtype(orig_dtype)?)?
                } else {
                    let q_scaled = (q_embed * scale)?;
                    let mut att = q_scaled.matmul(
                        &k_total.to_dtype(DType::F32)?.transpose(D::Minus2, D::Minus1)?.contiguous()?,
                    )?;
                    if let Some(mask) = attention_mask {
                        att = att.broadcast_add(mask)?;
                    }
                    let att = softmax_last_dim(&att)?.to_dtype(orig_dtype)?;
                    att.matmul(&v_total)?
                };
                raw.transpose(1, 2)?.contiguous()?.reshape((b, s_len, d))
            },
        )?;
        let (xs_c, proj_was_contig) = ensure_contiguous(&xs)?;
        trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::AttnProj,
            proj_was_contig,
            origin,
            || xs_c.apply(&self.proj),
        )
    }
}

/// Bias-free LayerNorm backed by Candle's fused `ops::layer_norm` kernel on CPU/CUDA
/// and custom bias-free `metal_fused::fused_layernorm_f16` on Metal F16.
struct FusedNoBiasLayerNorm {
    inner: LayerNorm,
    weight: Tensor,
    eps: f64,
}

impl FusedNoBiasLayerNorm {
    fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        let zero_bias = Tensor::zeros(size, weight.dtype(), weight.device())?;
        Ok(Self {
            inner: LayerNorm::new(weight.clone(), zero_bias, eps),
            weight,
            eps,
        })
    }
}

impl Module for FusedNoBiasLayerNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if fused_cuda_enabled(xs.device(), xs.dtype(), 64)
            && self.weight.dtype() == DType::F16
        {
            return crate::cuda_fused::fused_layernorm_f16(xs, &self.weight, self.eps);
        }
        #[cfg(target_os = "macos")]
        if crate::metal_fused::metal_fused_enabled(xs.device(), xs.dtype())
            && self.weight.dtype() == DType::F16
        {
            return crate::metal_fused::fused_layernorm_f16(xs, &self.weight, self.eps);
        }
        self.inner.forward(&xs.contiguous()?)
    }
}

struct ModernBertMLP {
    wi: LinearLayer,
    wo: LinearLayer,
}

impl ModernBertMLP {
    fn load(
        vb: VarBuilder,
        config: &ModernBertConfig,
        qctx: Option<&QuantBundleContext>,
        layer_idx: usize,
    ) -> anyhow::Result<Self> {
        let wi = match qctx {
            Some(ctx) => ctx.load_linear(
                config.hidden_size,
                config.intermediate_size * 2,
                false,
                vb.pp("Wi"),
                &format!("backbone.layers.{layer_idx}.mlp.Wi"),
                Some(layer_idx),
            )?,
            None => LinearLayer::Dense(linear_no_bias(
                config.hidden_size,
                config.intermediate_size * 2,
                vb.pp("Wi"),
            )?),
        };
        let wo = match qctx {
            Some(ctx) => ctx.load_linear(
                config.intermediate_size,
                config.hidden_size,
                false,
                vb.pp("Wo"),
                &format!("backbone.layers.{layer_idx}.mlp.Wo"),
                Some(layer_idx),
            )?,
            None => LinearLayer::Dense(linear_no_bias(
                config.intermediate_size,
                config.hidden_size,
                vb.pp("Wo"),
            )?),
        };
        Ok(Self { wi, wo })
    }
}

impl ModernBertMLP {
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
        let (xs_c, was_c) = ensure_contiguous(xs)?;
        let proj = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::MlpWi,
            was_c,
            origin,
            || xs_c.apply(&self.wi),
        )?;
        #[cfg(feature = "cuda")]
        if proj.dtype() == DType::F16 {
            if let LinearLayer::Int8Cuda(ref cuda_wo) = self.wo {
                return trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::MlpWo,
                    proj.is_contiguous(),
                    origin,
                    || cuda_wo.forward_geglu_f16(&proj),
                );
            }
        }
        let act = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::MlpAct,
            proj.is_contiguous(),
            origin,
            || {
                #[cfg(feature = "cuda")]
                if fused_cuda_enabled(dev, proj.dtype(), 64) {
                    return crate::cuda_fused::fused_geglu_f16(&proj);
                }
                #[cfg(target_os = "macos")]
                if crate::metal_fused::metal_fused_enabled(dev, proj.dtype()) {
                    return crate::metal_fused::fused_geglu_f16(&proj);
                }
                let chunks = proj.chunk(2, D::Minus1)?;
                let dt = chunks[0].dtype();
                // Phase 1: run gelu_erf natively in F16 on GPU/Metal (avoiding F32 round-trip);
                // keep F32 round-trip for BF16/CPU where native gelu_erf precision/support differs.
                let gelu = if dt == DType::F16 && !dev.is_cpu() {
                    chunks[0].gelu_erf()?
                } else if dt == DType::F32 {
                    chunks[0].gelu_erf()?
                } else {
                    chunks[0].to_dtype(DType::F32)?.gelu_erf()?.to_dtype(dt)?
                };
                gelu * &chunks[1]
            },
        )?;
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
            || act_c.apply(&self.wo),
        )
    }
}

struct ModernBertLayer {
    attn: ModernBertAttention,
    mlp: ModernBertMLP,
    attn_norm: Option<FusedNoBiasLayerNorm>,
    mlp_norm: FusedNoBiasLayerNorm,
    uses_local_attention: bool,
}

impl ModernBertLayer {
    fn load(
        vb: VarBuilder,
        config: &ModernBertConfig,
        uses_local_attention: bool,
        qctx: Option<&QuantBundleContext>,
        layer_idx: usize,
    ) -> anyhow::Result<Self> {
        let attn = ModernBertAttention::load(vb.pp("attn"), config, qctx, layer_idx)?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config, qctx, layer_idx)?;
        let attn_norm = if vb.contains_tensor("attn_norm.weight") {
            Some(FusedNoBiasLayerNorm::load(
                config.hidden_size,
                config.layer_norm_eps,
                vb.pp("attn_norm"),
            )?)
        } else {
            None
        };
        let mlp_norm = FusedNoBiasLayerNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("mlp_norm"),
        )?;
        Ok(Self {
            attn,
            mlp,
            attn_norm,
            mlp_norm,
            uses_local_attention,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook_prenorm<H: ModelHook>(
        &self,
        xs: &Tensor,
        pre_normed: Option<&Tensor>,
        next_norm: Option<&FusedNoBiasLayerNorm>,
        global_rope: (&Tensor, &Tensor),
        local_rope: (&Tensor, &Tensor),
        global_attention_mask: Option<&Tensor>,
        local_attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let dev = xs.device();
        let is_local = self.uses_local_attention;
        let residual = xs.clone();
        let normed = match pre_normed {
            Some(n) => n.clone(),
            None => match &self.attn_norm {
                Some(norm) => trace_tensor_op(
                    hook,
                    dev,
                    pass,
                    Some(layer_idx),
                    Some(is_local),
                    OpKind::AttnNorm,
                    xs.is_contiguous(),
                    origin,
                    || xs.apply(norm),
                )?,
                None => xs.clone(),
            },
        };
        let (attention_mask, (cos, sin)) = if is_local {
            (local_attention_mask, local_rope)
        } else {
            (global_attention_mask, global_rope)
        };
        let attn_out = self.attn.forward_with_hook(
            &normed,
            cos,
            sin,
            attention_mask,
            use_metal_sdpa,
            fused,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )?;
        self.finish_mlp_with_hook_fused(
            attn_out,
            &residual,
            next_norm,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        global_rope: (&Tensor, &Tensor),
        local_rope: (&Tensor, &Tensor),
        global_attention_mask: Option<&Tensor>,
        local_attention_mask: Option<&Tensor>,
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
            global_rope,
            local_rope,
            global_attention_mask,
            local_attention_mask,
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
        global_rope: (&Tensor, &Tensor),
        local_rope: (&Tensor, &Tensor),
        global_attention_mask: Option<&Tensor>,
        local_attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, LayerKv)> {
        let dev = xs.device();
        let is_local = self.uses_local_attention;
        let residual = xs.clone();
        let normed = match &self.attn_norm {
            Some(norm) => trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnNorm,
                xs.is_contiguous(),
                origin,
                || xs.apply(norm),
            )?,
            None => xs.clone(),
        };
        let (attention_mask, (cos, sin)) = if is_local {
            (local_attention_mask, local_rope)
        } else {
            (global_attention_mask, global_rope)
        };
        let (attn_out, lkv) = self.attn.forward_prefix_with_hook(
            &normed,
            cos,
            sin,
            attention_mask,
            use_metal_sdpa,
            fused,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )?;
        let out = self.finish_mlp_with_hook(
            attn_out,
            &residual,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )?;
        Ok((out, lkv))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_suffix_with_kv_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        kv: &LayerKv,
        global_rope: (&Tensor, &Tensor),
        local_rope: (&Tensor, &Tensor),
        global_attention_mask: Option<&Tensor>,
        local_attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
        fused: FusedCudaCfg<'_>,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let is_local = self.uses_local_attention;
        let residual = xs.clone();
        let normed = match &self.attn_norm {
            Some(norm) => trace_tensor_op(
                hook,
                dev,
                pass,
                Some(layer_idx),
                Some(is_local),
                OpKind::AttnNorm,
                xs.is_contiguous(),
                origin,
                || xs.apply(norm),
            )?,
            None => xs.clone(),
        };
        let (attention_mask, (cos, sin)) = if is_local {
            (local_attention_mask, local_rope)
        } else {
            (global_attention_mask, global_rope)
        };
        let attn_out = self.attn.forward_suffix_with_kv_hook(
            &normed,
            kv,
            cos,
            sin,
            attention_mask,
            use_metal_sdpa,
            fused,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )?;
        self.finish_mlp_with_hook(
            attn_out,
            &residual,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn finish_mlp_with_hook<H: ModelHook>(
        &self,
        attn_out: Tensor,
        residual: &Tensor,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (out, _) = self.finish_mlp_with_hook_fused(
            attn_out,
            residual,
            None,
            layer_idx,
            is_local,
            pass,
            origin,
            hook,
        )?;
        Ok(out)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn finish_mlp_with_hook_fused<H: ModelHook>(
        &self,
        attn_out: Tensor,
        residual: &Tensor,
        next_norm: Option<&FusedNoBiasLayerNorm>,
        layer_idx: usize,
        is_local: bool,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let dev = residual.device();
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
                        let (sum_t, norm_t) = crate::cuda_fused::fused_add_layernorm_f16(
                            &attn_out,
                            residual,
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
                        let (sum_t, norm_t) = crate::metal_fused::fused_add_layernorm_f16(
                            &attn_out,
                            residual,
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
                || attn_out + residual,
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
                || post_attn.apply(&self.mlp_norm),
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
                            let (sum_t, norm_t) = crate::cuda_fused::fused_add_layernorm_f16(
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
                            let (sum_t, norm_t) = crate::metal_fused::fused_add_layernorm_f16(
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

/// Key-side padding bias `[B, 1, 1, L]` in F32 (`0.0` for keep, `-1e4` for pad).
fn prepare_key_padding_mask(mask: &Tensor) -> Result<Tensor> {
    let expanded = mask.unsqueeze(1)?.unsqueeze(2)?.to_dtype(DType::F32)?;
    let inverted = (1.0 - expanded)?;
    inverted * (-1e4_f64)
}

fn get_local_attention_mask(
    seq_len: usize,
    max_distance: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut mask = vec![0.0_f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            if i.abs_diff(j) > max_distance {
                mask[i * seq_len + j] = -1e4_f32;
            }
        }
    }
    Tensor::from_vec(mask, (1, 1, seq_len, seq_len), device)
}

const MAX_LOCAL_MASK_CACHE_ENTRIES: usize = 16;

pub struct ModernBertEncoder {
    word_embeddings: EmbeddingLayer,
    norm: FusedNoBiasLayerNorm,
    layers: Vec<ModernBertLayer>,
    final_norm: FusedNoBiasLayerNorm,
    global_rotary_emb: RotaryEmbedding,
    local_rotary_emb: RotaryEmbedding,
    local_attention_size: usize,
    hidden_size: usize,
    attention_head_size: usize,
    max_position_embeddings: usize,
    device: Device,
    /// Bounded FIFO-evicted `[1, 1, L, L]` sliding-window bias cache keyed by `(seq_len, dtype)`.
    local_mask_cache: Mutex<(HashMap<(usize, DType), Tensor>, VecDeque<(usize, DType)>)>,
}

impl ModernBertEncoder {
    /// Load ModernBERT trunk from `vb.pp("backbone")` (matching `export_candle_bundle`).
    pub fn load(vb: VarBuilder, config_json: &str) -> anyhow::Result<Self> {
        Self::load_with_quant(vb, config_json, None)
    }

    pub fn load_with_quant(
        vb: VarBuilder,
        config_json: &str,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        let config = ModernBertConfig::from_json_str(config_json)?;
        let root = vb.pp("backbone");

        let word_embeddings = match qctx {
            Some(ctx) => ctx.load_embedding(
                config.vocab_size,
                config.hidden_size,
                root.pp("embeddings.tok_embeddings"),
                "backbone.embeddings.tok_embeddings",
            )?,
            None => EmbeddingLayer::Dense(embedding(
                config.vocab_size,
                config.hidden_size,
                root.pp("embeddings.tok_embeddings"),
            )?),
        };
        let norm = FusedNoBiasLayerNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            root.pp("embeddings.norm"),
        )?;

        let global_rotary_emb = RotaryEmbedding::new(
            &config,
            config.global_rope_theta,
            root.device(),
        )?;
        let local_rotary_emb = RotaryEmbedding::new(
            &config,
            config.local_rope_theta,
            root.device(),
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_id in 0..config.num_hidden_layers {
            let layer_uses_local_attention = config.layer_uses_local_attention(layer_id);
            layers.push(ModernBertLayer::load(
                root.pp(format!("layers.{layer_id}")),
                &config,
                layer_uses_local_attention,
                qctx,
                layer_id,
            )?);
        }

        let final_norm = FusedNoBiasLayerNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            root.pp("final_norm"),
        )?;

        let device = root.device().clone();
        let attention_head_size = config.hidden_size / config.num_attention_heads;
        Ok(Self {
            word_embeddings,
            norm,
            layers,
            final_norm,
            global_rotary_emb,
            local_rotary_emb,
            local_attention_size: config.local_attention,
            hidden_size: config.hidden_size,
            attention_head_size,
            max_position_embeddings: config.max_position_embeddings,
            device,
            local_mask_cache: Mutex::new((HashMap::new(), VecDeque::new())),
        })
    }

    fn local_attention_mask(&self, seq_len: usize, dtype: DType) -> Result<Tensor> {
        let key = (seq_len, dtype);
        if let Ok(cache) = self.local_mask_cache.lock() {
            if let Some(t) = cache.0.get(&key) {
                return Ok(t.clone());
            }
        }
        let mask_f32 = get_local_attention_mask(
            seq_len,
            self.local_attention_size / 2,
            &self.device,
        )?;
        let mask = if dtype != DType::F32 {
            mask_f32.to_dtype(dtype)?
        } else {
            mask_f32
        };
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
        Ok(mask)
    }
}

impl ModernBertEncoder {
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

        let emb = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::Embed,
            input_ids.is_contiguous(),
            origin,
            || input_ids.apply(&self.word_embeddings),
        )?;
        let mut xs = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::EmbedNorm,
            emb.is_contiguous(),
            origin,
            || emb.apply(&self.norm),
        )?;

        let fused = FusedCudaCfg {
            enabled: fused_cuda_enabled(xs.device(), xs.dtype(), self.attention_head_size),
            radius: self.local_attention_size / 2,
            block_p: 0,
            key_pad: if has_padding { Some(attention_mask) } else { None },
        };
        let use_metal_sdpa = !fused.enabled
            && xs.device().is_metal()
            && seq_len > 8
            && matches!(self.attention_head_size, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa {
            xs.dtype()
        } else {
            DType::F32
        };

        let mut global_mask_opt: Option<Tensor> = None;
        let mut local_mask_opt: Option<Tensor> = None;
        #[cfg(target_os = "macos")]
        let use_metal_banded = seq_len >= 4096
            && crate::metal_fused::metal_fused_enabled(xs.device(), xs.dtype())
            && self.attention_head_size <= 128
            && self.attention_head_size % 32 == 0;
        #[cfg(not(target_os = "macos"))]
        let use_metal_banded = false;
        let needs_sliding = !use_metal_banded && seq_len > self.local_attention_size / 2 + 1;
        if !fused.enabled && (has_padding || needs_sliding) {
            // Prepare both global and local masks under MaskPrep timing when hooks are enabled.
            let prep_dummy = trace_tensor_op(
                hook,
                dev,
                pass,
                None,
                None,
                OpKind::MaskPrep,
                true,
                origin,
                || {
                    let global_mask_f32 = if has_padding {
                        Some(prepare_key_padding_mask(attention_mask)?)
                    } else {
                        None
                    };
                    let global_mask = match &global_mask_f32 {
                        Some(m) if mask_dtype != DType::F32 => Some(m.to_dtype(mask_dtype)?),
                        Some(m) => Some(m.clone()),
                        None => None,
                    };
                    let local_mask = match (&global_mask, needs_sliding) {
                        (Some(gm), true) => {
                            Some(gm.broadcast_add(&self.local_attention_mask(seq_len, mask_dtype)?)?)
                        }
                        (Some(gm), false) => Some(gm.clone()),
                        (None, true) => Some(self.local_attention_mask(seq_len, mask_dtype)?),
                        (None, false) => None,
                    };
                    global_mask_opt = global_mask;
                    local_mask_opt = local_mask;
                    Ok(xs.narrow(1, 0, 1)?)
                },
            );
            let _ = prep_dummy?;
        }

        let (mut g_cos_opt, mut g_sin_opt, mut l_cos_opt, mut l_sin_opt) = (None, None, None, None);
        let _ = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::RopeSlice,
            true,
            origin,
            || {
                let (gc, gs) = self.global_rotary_emb.slice(seq_len)?;
                let (lc, ls) = self.local_rotary_emb.slice(seq_len)?;
                g_cos_opt = Some(gc);
                g_sin_opt = Some(gs);
                l_cos_opt = Some(lc);
                l_sin_opt = Some(ls);
                Ok(xs.narrow(1, 0, 1)?)
            },
        )?;
        let g_cos = g_cos_opt.expect("g_cos");
        let g_sin = g_sin_opt.expect("g_sin");
        let l_cos = l_cos_opt.expect("l_cos");
        let l_sin = l_sin_opt.expect("l_sin");

        let n_layers = self.layers.len();
        let mut pre_normed: Option<Tensor> = None;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let next_norm = if layer_idx + 1 < n_layers {
                self.layers[layer_idx + 1].attn_norm.as_ref()
            } else {
                Some(&self.final_norm)
            };
            let (next_xs, next_pre) = layer.forward_with_hook_prenorm(
                &xs,
                pre_normed.as_ref(),
                next_norm,
                (&g_cos, &g_sin),
                (&l_cos, &l_sin),
                global_mask_opt.as_ref(),
                local_mask_opt.as_ref(),
                use_metal_sdpa,
                fused,
                layer_idx,
                pass,
                origin,
                hook,
            )?;
            xs = next_xs;
            pre_normed = next_pre;
        }
        trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            xs.is_contiguous(),
            origin,
            || match pre_normed.take() {
                Some(final_h) => Ok(final_h),
                None => xs.apply(&self.final_norm),
            },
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

    /// v4.1 Prefix-Causal prefill: encodes `prefix_ids` `(1, P)` and captures per-layer KV cache.
    pub fn forward_prefix_with_hook<H: ModelHook>(
        &self,
        prefix_ids: &Tensor,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<(Tensor, PrefixKvCache)> {
        let origin = Instant::now();
        let dev = prefix_ids.device();
        let prefix_len = prefix_ids.dim(1)?;

        let emb = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::Embed,
            prefix_ids.is_contiguous(),
            origin,
            || prefix_ids.apply(&self.word_embeddings),
        )?;
        let mut xs = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::EmbedNorm,
            emb.is_contiguous(),
            origin,
            || emb.apply(&self.norm),
        )?;
        let cache_dtype = xs.dtype();
        let fused = FusedCudaCfg {
            enabled: fused_cuda_enabled(xs.device(), xs.dtype(), self.attention_head_size),
            radius: self.local_attention_size / 2,
            block_p: 0,
            key_pad: None,
        };

        let use_metal_sdpa = !fused.enabled
            && xs.device().is_metal()
            && prefix_len > 8
            && matches!(self.attention_head_size, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa { xs.dtype() } else { DType::F32 };
        let needs_sliding = prefix_len > self.local_attention_size / 2 + 1;
        let local_mask_opt = if !fused.enabled && needs_sliding {
            Some(self.local_attention_mask(prefix_len, mask_dtype)?)
        } else {
            None
        };

        let (g_cos, g_sin) = self.global_rotary_emb.slice_range(0, prefix_len)?;
        let (l_cos, l_sin) = self.local_rotary_emb.slice_range(0, prefix_len)?;

        let mut layer_kvs = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (next_xs, lkv) = layer.forward_prefix_with_hook(
                &xs,
                (&g_cos, &g_sin),
                (&l_cos, &l_sin),
                None,
                local_mask_opt.as_ref(),
                use_metal_sdpa,
                fused,
                layer_idx,
                pass,
                origin,
                hook,
            )?;
            xs = next_xs;
            layer_kvs.push(lkv);
        }
        let out = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            xs.is_contiguous(),
            origin,
            || xs.apply(&self.final_norm),
        )?;
        let kv_cache = PrefixKvCache::from_layers(prefix_len, cache_dtype, layer_kvs)
            .with_h_prefix(out.clone());
        Ok((out, kv_cache))
    }

    /// v4.1 Prefix-Causal cached decode: encodes `suffix_ids` `(1, S)` using `kv` (`0..P`).
    pub fn forward_suffix_with_kv_hook<H: ModelHook>(
        &self,
        suffix_ids: &Tensor,
        kv: &PrefixKvCache,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        let origin = Instant::now();
        let dev = suffix_ids.device();
        let s_len = suffix_ids.dim(1)?;
        let p_len = kv.prefix_len;
        if kv.layers.len() != self.layers.len() {
            candle_core::bail!(
                "PrefixKvCache layer count mismatch: cache={} encoder={}",
                kv.layers.len(),
                self.layers.len()
            );
        }

        let emb = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::Embed,
            suffix_ids.is_contiguous(),
            origin,
            || suffix_ids.apply(&self.word_embeddings),
        )?;
        let mut xs = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::EmbedNorm,
            emb.is_contiguous(),
            origin,
            || emb.apply(&self.norm),
        )?;

        // Rectangular (S, P+S) attention uses explicit F16/BF16 matmul + F32 softmax on GPU/CPU
        // for guaranteed rectangular mask compatibility without Metal SDPA shape limits.
        let use_metal_sdpa = false;
        let radius = self.local_attention_size / 2;
        let fused = FusedCudaCfg {
            enabled: fused_cuda_enabled(xs.device(), xs.dtype(), self.attention_head_size),
            radius,
            block_p: 0,
            key_pad: None,
        };
        let needs_sliding = (p_len + s_len) > radius + 1;
        let local_mask_opt = if !fused.enabled && needs_sliding {
            Some(build_rectangular_local_mask(
                p_len,
                s_len,
                radius,
                DType::F32,
                dev,
            )?)
        } else {
            None
        };

        let (g_cos, g_sin) = self.global_rotary_emb.slice_range(p_len, s_len)?;
        let (l_cos, l_sin) = self.local_rotary_emb.slice_range(p_len, s_len)?;

        for (layer_idx, (layer, lkv)) in self.layers.iter().zip(kv.layers.iter()).enumerate() {
            xs = layer.forward_suffix_with_kv_hook(
                &xs,
                lkv,
                (&g_cos, &g_sin),
                (&l_cos, &l_sin),
                None,
                local_mask_opt.as_ref(),
                use_metal_sdpa,
                fused,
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
            xs.is_contiguous(),
            origin,
            || xs.apply(&self.final_norm),
        )
    }

    /// v4.1 Uncached block-causal reference over full `prefix + suffix` `(1, P+S)` sequence.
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

        let emb = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::Embed,
            full_ids.is_contiguous(),
            origin,
            || full_ids.apply(&self.word_embeddings),
        )?;
        let mut xs = trace_tensor_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::EmbedNorm,
            emb.is_contiguous(),
            origin,
            || emb.apply(&self.norm),
        )?;

        let radius = self.local_attention_size / 2;
        let fused = FusedCudaCfg {
            enabled: fused_cuda_enabled(xs.device(), xs.dtype(), self.attention_head_size),
            radius,
            block_p: prefix_len,
            key_pad: None,
        };
        let use_metal_sdpa = !fused.enabled
            && xs.device().is_metal()
            && total_len > 8
            && matches!(self.attention_head_size, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa { xs.dtype() } else { DType::F32 };
        let (global_mask, local_mask) = if fused.enabled {
            (None, None)
        } else {
            let gm = build_block_causal_global_mask(prefix_len, suffix_len, mask_dtype, dev)?;
            let lm = if total_len > radius + 1 {
                build_block_causal_local_mask(prefix_len, suffix_len, radius, mask_dtype, dev)?
            } else {
                gm.clone()
            };
            (Some(gm), Some(lm))
        };

        let (g_cos, g_sin) = self.global_rotary_emb.slice_range(0, total_len)?;
        let (l_cos, l_sin) = self.local_rotary_emb.slice_range(0, total_len)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            xs = layer.forward_with_hook(
                &xs,
                (&g_cos, &g_sin),
                (&l_cos, &l_sin),
                global_mask.as_ref(),
                local_mask.as_ref(),
                use_metal_sdpa,
                fused,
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
            xs.is_contiguous(),
            origin,
            || xs.apply(&self.final_norm),
        )
    }
}

impl SpanCallEncoder for ModernBertEncoder {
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
    fn test_modernbert_config_parses_layer_types() {
        let cfg_json = r#"{
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "local_attention": 8,
            "layer_types": ["full_attention", "sliding_attention", "full_attention", "sliding_attention"]
        }"#;
        let cfg = ModernBertConfig::from_json_str(cfg_json).unwrap();
        assert!(!cfg.layer_uses_local_attention(0));
        assert!(cfg.layer_uses_local_attention(1));
        assert!(!cfg.layer_uses_local_attention(2));
        assert!(cfg.layer_uses_local_attention(3));
    }

    #[test]
    fn test_modernbert_padding_invariance() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let cfg_json = r#"{
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "local_attention": 8,
            "global_attn_every_n_layers": 2
        }"#;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        // Pre-populate deterministic weights by loading once (VarMap auto-initialises).
        let enc = ModernBertEncoder::load(vb, cfg_json)?;

        let seqs: Vec<Vec<u32>> = vec![
            (1..=12).collect(),
            (5..25).collect(),
            (2..9).collect(),
        ];
        let max_l = seqs.iter().map(|s| s.len()).max().unwrap();

        // Single-item B=1 reference outputs.
        let mut singles: Vec<Vec<Vec<f32>>> = Vec::new();
        for s in &seqs {
            let ids = Tensor::from_vec(s.clone(), (1, s.len()), &dev)?;
            let mask = Tensor::ones((1, s.len()), DType::U32, &dev)?;
            let h = enc.forward(&ids, &mask)?.to_vec3::<f32>()?;
            singles.push(h.into_iter().next().unwrap());
        }

        // Batched B=3 right-padded to max_l.
        let mut flat_ids = vec![0u32; seqs.len() * max_l];
        let mut flat_mask = vec![0u32; seqs.len() * max_l];
        for (bi, s) in seqs.iter().enumerate() {
            flat_ids[bi * max_l..bi * max_l + s.len()].copy_from_slice(s);
            flat_mask[bi * max_l..bi * max_l + s.len()].fill(1);
        }
        let ids_b = Tensor::from_vec(flat_ids, (seqs.len(), max_l), &dev)?;
        let mask_b = Tensor::from_vec(flat_mask, (seqs.len(), max_l), &dev)?;
        let h_batch = enc.forward(&ids_b, &mask_b)?.to_vec3::<f32>()?;

        for (bi, s) in seqs.iter().enumerate() {
            for ti in 0..s.len() {
                for di in 0..32 {
                    let diff = (h_batch[bi][ti][di] - singles[bi][ti][di]).abs();
                    assert!(
                        diff < 1e-4,
                        "padding drift at row={bi} tok={ti} dim={di}: batch={} single={} diff={diff}",
                        h_batch[bi][ti][di],
                        singles[bi][ti][di]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_modernbert_prefix_kv_matches_block_causal_full() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        // Exercise both global layers (0, 2) and sliding-window layers (1, 3 with radius=8)
        // across P=24 + S=10 = 34 > radius+1 so rectangular local masking is tested too.
        let cfg_json = r#"{
            "vocab_size": 128,
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "local_attention": 16,
            "global_attn_every_n_layers": 2
        }"#;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let enc = ModernBertEncoder::load(vb, cfg_json)?;

        let p_len = 24usize;
        let s_len = 10usize;
        let prefix_vec: Vec<u32> = (1..=p_len as u32).collect();
        let suffix_vec: Vec<u32> = (40..(40 + s_len as u32)).collect();
        let mut full_vec = prefix_vec.clone();
        full_vec.extend_from_slice(&suffix_vec);

        let prefix_ids = Tensor::from_vec(prefix_vec, (1, p_len), &dev)?;
        let suffix_ids = Tensor::from_vec(suffix_vec, (1, s_len), &dev)?;
        let full_ids = Tensor::from_vec(full_vec, (1, p_len + s_len), &dev)?;

        let mut hook = NoopHook;
        let full_h = enc
            .forward_block_causal_with_hook(&full_ids, p_len, "full", &mut hook)?
            .to_vec3::<f32>()?;
        let (_prefix_h, kv) = enc.forward_prefix_with_hook(&prefix_ids, "prefill", &mut hook)?;
        let suffix_h = enc
            .forward_suffix_with_kv_hook(&suffix_ids, &kv, "suffix", &mut hook)?
            .to_vec3::<f32>()?;

        assert_eq!(kv.prefix_len, p_len);
        assert_eq!(kv.layers.len(), 4);
        let mut max_abs = 0.0_f32;
        for ti in 0..s_len {
            for di in 0..32 {
                let d = (suffix_h[0][ti][di] - full_h[0][p_len + ti][di]).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
        assert!(
            max_abs < 1e-4,
            "KV-cached suffix drifted from uncached block-causal reference: max_abs={max_abs}"
        );
        Ok(())
    }
}
