//! Candle implementation of the T5Gemma 2 text-only bidirectional encoder
//! (`T5Gemma2TextEncoder` from `google/t5gemma-2-270m-270m` / `google/t5gemma-2-1b-1b`).
//!
//! Architecture (Gemma 3 bidirectional encoder blocks):
//! - Scaled token embeddings (`embed_tokens(x) * sqrt(hidden_size)`)
//! - Pre + Post `T5Gemma2RMSNorm`: `x_f32 * rsqrt(mean(x_f32^2) + eps) * (1 + weight_f32)`
//! - Multi-Query / Grouped-Query self-attention with per-head `q_norm` & `k_norm`
//! - Dual RoPE frequencies (`sliding_attention` default theta=10k, `full_attention` linear factor=8 theta=1M)
//! - Bidirectional 5:1 interleaved sliding-window / full attention
//! - GeGLU MLP (`gelu_pytorch_tanh(gate_proj(x)) * up_proj(x) -> down_proj`)
//! - Supports FP32 / FP16 / BF16 and INT8 quantization via `LinearLayer` / `EmbeddingLayer`.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{embedding, linear_b, linear_no_bias, Linear, VarBuilder};
use serde::Deserialize;

#[cfg(feature = "cuda")]
use crate::cuda_fused;
use crate::engine::SpanCallEncoder;
use crate::hooks::{trace_op, ModelHook, NoopHook, OpKind};
#[cfg(target_os = "macos")]
use crate::metal_fused;
use crate::quant::{EmbeddingLayer, LinearLayer, QuantBundleContext};

fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_sliding_window() -> usize {
    512
}
fn default_query_pre_attn_scalar() -> f64 {
    256.0
}
fn default_max_pos() -> usize {
    32768
}
fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_rope_factor() -> f64 {
    1.0
}
fn default_rope_type() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_factor")]
    pub factor: f64,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            rope_type: default_rope_type(),
            factor: default_rope_factor(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct T5Gemma2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_query_pre_attn_scalar")]
    pub query_pre_attn_scalar: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attn_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub rope_parameters: HashMap<String, RopeParams>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

impl T5Gemma2TextConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    pub fn layer_type(&self, layer_idx: usize) -> &str {
        self.layer_types
            .get(layer_idx)
            .map(String::as_str)
            .unwrap_or("full_attention")
    }

    pub fn rope_params_for(&self, layer_type: &str) -> RopeParams {
        if let Some(p) = self.rope_parameters.get(layer_type) {
            return p.clone();
        }
        if layer_type == "full_attention" {
            RopeParams {
                rope_theta: 1_000_000.0,
                rope_type: "default".to_string(),
                factor: 1.0,
            }
        } else {
            RopeParams::default()
        }
    }
}

/// Gemma / T5Gemma2 RMSNorm: `output = norm(x.float()) * (1.0 + weight.float())`, cast back to `x.dtype()`.
/// Uses fused Metal FP16 `fused_rmsnorm_f16` kernel when available.
struct T5Gemma2RmsNorm {
    weight_plus_one_f32: Tensor,
    #[cfg(target_os = "macos")]
    weight_plus_one_f16: Option<Tensor>,
    eps: f64,
}

impl T5Gemma2RmsNorm {
    fn load(vb: VarBuilder, dim: usize, eps: f64) -> Result<Self> {
        let w = vb.get(dim, "weight")?.to_dtype(DType::F32)?;
        let weight_plus_one_f32 = (w + 1.0)?;
        #[cfg(target_os = "macos")]
        let weight_plus_one_f16 = if weight_plus_one_f32.device().is_metal() {
            Some(weight_plus_one_f32.to_dtype(DType::F16)?)
        } else {
            None
        };
        Ok(Self {
            weight_plus_one_f32,
            #[cfg(target_os = "macos")]
            weight_plus_one_f16,
            eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if metal_fused::metal_fused_enabled(x.device(), x.dtype()) {
            if let Some(ref w16) = self.weight_plus_one_f16 {
                let rank = x.rank();
                if rank == 3 {
                    return metal_fused::fused_rmsnorm_f16(x, w16, self.eps);
                } else if rank == 4 {
                    let (b, h, l, d) = x.dims4()?;
                    let flat = x.contiguous()?.reshape((b * h, l, d))?;
                    let out = metal_fused::fused_rmsnorm_f16(&flat, w16, self.eps)?;
                    return out.reshape((b, h, l, d));
                }
            }
        }
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let var = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (var + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?;
        let scaled = normed.broadcast_mul(&self.weight_plus_one_f32)?;
        scaled.to_dtype(orig_dtype)
    }
}

struct RopeCache {
    inv_freq: Vec<f32>,
    cached: Mutex<HashMap<(usize, DType), (Tensor, Tensor)>>,
}

impl RopeCache {
    fn new(head_dim: usize, params: &RopeParams) -> Self {
        let half = head_dim / 2;
        let factor = if params.rope_type == "linear" && params.factor > 0.0 {
            params.factor
        } else {
            1.0
        };
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exp = (2 * i) as f64 / (head_dim as f64);
            let freq = 1.0 / (params.rope_theta.powf(exp) * factor);
            inv_freq.push(freq as f32);
        }
        Self {
            inv_freq,
            cached: Mutex::new(HashMap::new()),
        }
    }

    fn cos_sin(&self, seq_len: usize, dtype: DType, device: &Device) -> Result<(Tensor, Tensor)> {
        {
            let guard = self.cached.lock().unwrap();
            if let Some((c, s)) = guard.get(&(seq_len, dtype)) {
                return Ok((c.clone(), s.clone()));
            }
        }
        let half = self.inv_freq.len();
        let dim = half * 2;
        let mut cos_v = Vec::with_capacity(seq_len * dim);
        let mut sin_v = Vec::with_capacity(seq_len * dim);
        for pos in 0..seq_len {
            let p = pos as f32;
            // HuggingFace `emb = cat((freqs, freqs), dim=-1)`
            for _rep in 0..2 {
                for &f in &self.inv_freq {
                    let ang = p * f;
                    cos_v.push(ang.cos());
                    sin_v.push(ang.sin());
                }
            }
        }
        let cos = Tensor::from_vec(cos_v, (1, 1, seq_len, dim), device)?.to_dtype(dtype)?;
        let sin = Tensor::from_vec(sin_v, (1, 1, seq_len, dim), device)?.to_dtype(dtype)?;
        {
            let mut guard = self.cached.lock().unwrap();
            guard.insert((seq_len, dtype), (cos.clone(), sin.clone()));
        }
        Ok((cos, sin))
    }
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last_dim = x.dim(D::Minus1)?;
    let half = last_dim / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn apply_rotary_pos_emb(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let q_embed = (q.broadcast_mul(cos)? + rotate_half(q)?.broadcast_mul(sin)?)?;
    let k_embed = (k.broadcast_mul(cos)? + rotate_half(k)?.broadcast_mul(sin)?)?;
    Ok((q_embed, k_embed))
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, l, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, l, d))?
        .reshape((b, n_kv * n_rep, l, d))
}

fn load_linear_maybe_quant(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: VarBuilder,
    full_prefix: &str,
    layer_idx: usize,
    qctx: Option<&QuantBundleContext>,
) -> anyhow::Result<LinearLayer> {
    if let Some(q) = qctx {
        q.load_linear(in_dim, out_dim, bias, vb, full_prefix, Some(layer_idx))
    } else if bias {
        Ok(LinearLayer::Dense(linear_b(in_dim, out_dim, true, vb)?))
    } else {
        Ok(LinearLayer::Dense(linear_no_bias(in_dim, out_dim, vb)?))
    }
}

struct T5Gemma2SelfAttention {
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    q_norm: T5Gemma2RmsNorm,
    k_norm: T5Gemma2RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    scaling: f64,
    softcapping: Option<f64>,
    is_sliding: bool,
}

impl T5Gemma2SelfAttention {
    fn load(
        vb: VarBuilder,
        cfg: &T5Gemma2TextConfig,
        layer_idx: usize,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        let head_dim = cfg.head_dim();
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let bias = cfg.attention_bias;
        let base = format!("backbone.layers.{layer_idx}.self_attn");

        let q_proj = load_linear_maybe_quant(
            cfg.hidden_size,
            num_heads * head_dim,
            bias,
            vb.pp("q_proj"),
            &format!("{base}.q_proj"),
            layer_idx,
            qctx,
        )?;
        let k_proj = load_linear_maybe_quant(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            bias,
            vb.pp("k_proj"),
            &format!("{base}.k_proj"),
            layer_idx,
            qctx,
        )?;
        let v_proj = load_linear_maybe_quant(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            bias,
            vb.pp("v_proj"),
            &format!("{base}.v_proj"),
            layer_idx,
            qctx,
        )?;
        let o_proj = load_linear_maybe_quant(
            num_heads * head_dim,
            cfg.hidden_size,
            bias,
            vb.pp("o_proj"),
            &format!("{base}.o_proj"),
            layer_idx,
            qctx,
        )?;
        let q_norm = T5Gemma2RmsNorm::load(vb.pp("q_norm"), head_dim, cfg.rms_norm_eps)?;
        let k_norm = T5Gemma2RmsNorm::load(vb.pp("k_norm"), head_dim, cfg.rms_norm_eps)?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            num_kv_groups: num_heads / num_kv_heads,
            head_dim,
            scaling: cfg.query_pre_attn_scalar.powf(-0.5),
            softcapping: cfg.attn_logit_softcapping,
            is_sliding: cfg.layer_type(layer_idx) == "sliding_attention",
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, l, _) = hidden_states.dims3()?;
        let orig_dtype = hidden_states.dtype();

        let q = self
            .q_proj
            .forward(hidden_states)?
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(hidden_states)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(hidden_states)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.q_norm.forward(&q)?;
        let k = self.k_norm.forward(&k)?;
        let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;

        let k = repeat_kv(&k, self.num_kv_groups)?;
        let v = repeat_kv(&v, self.num_kv_groups)?;

        // Compute attention scores & softmax in F32 for exact numerical stability
        // across CPU, Metal FP16, and CUDA BF16/FP16.
        let q_f32 = q.to_dtype(DType::F32)?;
        let k_f32 = k.to_dtype(DType::F32)?;
        let v_f32 = v.to_dtype(DType::F32)?;

        let mut scores = (q_f32.matmul(&k_f32.transpose(2, 3)?.contiguous()?)? * self.scaling)?;
        if let Some(cap) = self.softcapping {
            if cap > 0.0 {
                scores = ((scores / cap)?.tanh()? * cap)?;
            }
        }
        if let Some(bias) = attn_bias {
            scores = scores.broadcast_add(bias)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs
            .matmul(&v_f32)?
            .to_dtype(orig_dtype)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;

        self.o_proj.forward(&ctx)
    }
}

enum GateUpProj {
    /// Dense fused `[2*I, D]` projection (1 matmul + fused `geglu_f16` on Metal/CUDA FP16).
    Fused(Linear, usize),
    /// Separate quantized/dense projections (used for INT8 bundles).
    Separate {
        gate_proj: LinearLayer,
        up_proj: LinearLayer,
    },
}

struct T5Gemma2Mlp {
    gate_up: GateUpProj,
    down_proj: LinearLayer,
}

impl T5Gemma2Mlp {
    fn load(
        vb: VarBuilder,
        cfg: &T5Gemma2TextConfig,
        layer_idx: usize,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        let base = format!("backbone.layers.{layer_idx}.mlp");
        let gate_up = if qctx.is_none() {
            let gw = vb.pp("gate_proj").get((cfg.intermediate_size, cfg.hidden_size), "weight")?;
            let uw = vb.pp("up_proj").get((cfg.intermediate_size, cfg.hidden_size), "weight")?;
            let combined = Tensor::cat(&[&gw, &uw], 0)?;
            GateUpProj::Fused(Linear::new(combined, None), cfg.intermediate_size)
        } else {
            let gate_proj = load_linear_maybe_quant(
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                vb.pp("gate_proj"),
                &format!("{base}.gate_proj"),
                layer_idx,
                qctx,
            )?;
            let up_proj = load_linear_maybe_quant(
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                vb.pp("up_proj"),
                &format!("{base}.up_proj"),
                layer_idx,
                qctx,
            )?;
            GateUpProj::Separate { gate_proj, up_proj }
        };
        let down_proj = load_linear_maybe_quant(
            cfg.intermediate_size,
            cfg.hidden_size,
            false,
            vb.pp("down_proj"),
            &format!("{base}.down_proj"),
            layer_idx,
            qctx,
        )?;
        Ok(Self { gate_up, down_proj })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let act = match &self.gate_up {
            GateUpProj::Fused(lin, inter) => {
                let gu = lin.forward(x)?;
                #[cfg(target_os = "macos")]
                if metal_fused::metal_fused_enabled(gu.device(), gu.dtype()) {
                    return self.down_proj.forward(&metal_fused::fused_geglu_f16(&gu)?);
                }
                #[cfg(feature = "cuda")]
                if gu.device().is_cuda() && gu.dtype() == DType::F16 {
                    return self.down_proj.forward(&cuda_fused::fused_geglu_f16(&gu)?);
                }
                let gate = gu.narrow(D::Minus1, 0, *inter)?.gelu()?;
                let up = gu.narrow(D::Minus1, *inter, *inter)?;
                (gate * up)?
            }
            GateUpProj::Separate { gate_proj, up_proj } => {
                let gate = gate_proj.forward(x)?.gelu()?;
                let up = up_proj.forward(x)?;
                (gate * up)?
            }
        };
        self.down_proj.forward(&act)
    }
}

struct T5Gemma2EncoderLayer {
    self_attn: T5Gemma2SelfAttention,
    pre_self_attn_layernorm: T5Gemma2RmsNorm,
    post_self_attn_layernorm: T5Gemma2RmsNorm,
    mlp: T5Gemma2Mlp,
    pre_feedforward_layernorm: T5Gemma2RmsNorm,
    post_feedforward_layernorm: T5Gemma2RmsNorm,
}

impl T5Gemma2EncoderLayer {
    fn load(
        vb: VarBuilder,
        cfg: &T5Gemma2TextConfig,
        layer_idx: usize,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            self_attn: T5Gemma2SelfAttention::load(vb.pp("self_attn"), cfg, layer_idx, qctx)?,
            pre_self_attn_layernorm: T5Gemma2RmsNorm::load(
                vb.pp("pre_self_attn_layernorm"),
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?,
            post_self_attn_layernorm: T5Gemma2RmsNorm::load(
                vb.pp("post_self_attn_layernorm"),
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?,
            mlp: T5Gemma2Mlp::load(vb.pp("mlp"), cfg, layer_idx, qctx)?,
            pre_feedforward_layernorm: T5Gemma2RmsNorm::load(
                vb.pp("pre_feedforward_layernorm"),
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?,
            post_feedforward_layernorm: T5Gemma2RmsNorm::load(
                vb.pp("post_feedforward_layernorm"),
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = hidden_states;
        let h = self.pre_self_attn_layernorm.forward(hidden_states)?;
        let h = self.self_attn.forward(&h, cos, sin, attn_bias)?;
        let h = self.post_self_attn_layernorm.forward(&h)?;
        let hidden_states = (residual + h)?;

        let residual = &hidden_states;
        let h = self.pre_feedforward_layernorm.forward(&hidden_states)?;
        let h = self.mlp.forward(&h)?;
        let h = self.post_feedforward_layernorm.forward(&h)?;
        residual + h
    }
}

/// Build bidirectional additive F32 attention bias `[B, 1, 1, L]` for full attention
/// when padding is present, or `None` when unpadded.
fn build_full_attn_bias(attention_mask: &Tensor, has_padding: bool) -> Result<Option<Tensor>> {
    if !has_padding {
        return Ok(None);
    }
    let (b, l) = attention_mask.dims2()?;
    let keep = attention_mask.to_dtype(DType::F32)?;
    let inv = (1.0 - keep)?;
    let bias = (inv * (-1e9_f64))?.reshape((b, 1, 1, l))?;
    Ok(Some(bias))
}

/// Build bidirectional sliding-window additive F32 attention bias `[B, 1, L, L]`
/// matching `transformers.models.t5gemma2.modeling_t5gemma2.sliding_window_mask_function(..., is_causal=False)`:
/// `left_window = (W + 1) / 2`, `right_window = W / 2 + 1`.
fn build_sliding_attn_bias(
    attention_mask: &Tensor,
    sliding_window: usize,
    has_padding: bool,
) -> Result<Option<Tensor>> {
    let (_b, l) = attention_mask.dims2()?;
    let left_w = (sliding_window + 1) / 2;
    let right_w = sliding_window / 2 + 1;
    // If every pair (q, k) is within the window and there is no padding, mask is all-zeros.
    if !has_padding && l <= left_w && l <= right_w {
        return Ok(None);
    }
    let dev = attention_mask.device();
    let mut win_v = vec![0.0_f32; l * l];
    for q in 0..l {
        for k in 0..l {
            let allowed = if q >= k {
                (q - k) < left_w
            } else {
                (k - q) < right_w
            };
            if !allowed {
                win_v[q * l + k] = -1e9_f32;
            }
        }
    }
    let win = Tensor::from_vec(win_v, (1, 1, l, l), dev)?;
    if let Some(pad_bias) = build_full_attn_bias(attention_mask, has_padding)? {
        Ok(Some(win.broadcast_add(&pad_bias)?))
    } else {
        Ok(Some(win))
    }
}

pub struct T5Gemma2Encoder {
    config: T5Gemma2TextConfig,
    embed_tokens: EmbeddingLayer,
    embed_scale: f64,
    layers: Vec<T5Gemma2EncoderLayer>,
    norm: T5Gemma2RmsNorm,
    rope_full: RopeCache,
    rope_sliding: RopeCache,
}

impl T5Gemma2Encoder {
    pub fn load_with_quant(
        vb: VarBuilder,
        config_json: &str,
        qctx: Option<&QuantBundleContext>,
    ) -> anyhow::Result<Self> {
        let cfg: T5Gemma2TextConfig = serde_json::from_str(config_json)?;
        let bb = vb.pp("backbone");
        let embed_tokens = if let Some(q) = qctx {
            q.load_embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                bb.pp("embed_tokens"),
                "backbone.embed_tokens",
            )?
        } else {
            EmbeddingLayer::Dense(embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                bb.pp("embed_tokens"),
            )?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(T5Gemma2EncoderLayer::load(
                bb.pp(format!("layers.{i}")),
                &cfg,
                i,
                qctx,
            )?);
        }
        let norm = T5Gemma2RmsNorm::load(bb.pp("norm"), cfg.hidden_size, cfg.rms_norm_eps)?;
        let rope_full = RopeCache::new(cfg.head_dim(), &cfg.rope_params_for("full_attention"));
        let rope_sliding =
            RopeCache::new(cfg.head_dim(), &cfg.rope_params_for("sliding_attention"));

        Ok(Self {
            embed_scale: (cfg.hidden_size as f64).sqrt(),
            config: cfg,
            embed_tokens,
            layers,
            norm,
            rope_full,
            rope_sliding,
        })
    }

    pub fn forward_with_hook<H: ModelHook>(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        let (b, seq_len) = input_ids.dims2()?;
        let dev = input_ids.device();
        let origin = Instant::now();
        let d = self.config.hidden_size;

        let mut hidden = trace_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::Embed,
            vec![b, seq_len, d],
            "f32",
            b * seq_len * d * 4,
            origin,
            || {
                let e = self.embed_tokens.forward(input_ids)?;
                // PyTorch: `super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)`
                let scale_t = Tensor::new(self.embed_scale as f32, dev)?.to_dtype(e.dtype())?;
                e.broadcast_mul(&scale_t)
            },
        )?;
        let dtype = hidden.dtype();
        let dt_str = match dtype {
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => "f32",
        };
        let elem_bytes = dtype.size_in_bytes();

        let (cos_full, sin_full) = self.rope_full.cos_sin(seq_len, dtype, dev)?;
        let (cos_sliding, sin_sliding) = self.rope_sliding.cos_sin(seq_len, dtype, dev)?;

        let full_bias = build_full_attn_bias(attention_mask, has_padding)?;
        let sliding_bias =
            build_sliding_attn_bias(attention_mask, self.config.sliding_window, has_padding)?;

        for (i, layer) in self.layers.iter().enumerate() {
            let (cos, sin, bias) = if layer.self_attn.is_sliding {
                (&cos_sliding, &sin_sliding, sliding_bias.as_ref())
            } else {
                (&cos_full, &sin_full, full_bias.as_ref())
            };
            hidden = trace_op(
                hook,
                dev,
                pass,
                Some(i),
                Some(layer.self_attn.is_sliding),
                OpKind::AttnCore,
                vec![b, seq_len, d],
                dt_str,
                b * seq_len * d * elem_bytes,
                origin,
                || layer.forward(&hidden, cos, sin, bias),
            )?;
        }

        trace_op(
            hook,
            dev,
            pass,
            None,
            None,
            OpKind::FinalNorm,
            vec![b, seq_len, d],
            dt_str,
            b * seq_len * d * elem_bytes,
            origin,
            || self.norm.forward(&hidden),
        )
    }
}

impl SpanCallEncoder for T5Gemma2Encoder {
    fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    fn max_position_embeddings(&self) -> usize {
        self.config.max_position_embeddings
    }

    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.forward_with_hook(input_ids, attention_mask, true, "forward", &mut hook)
    }

    fn forward_with_padding(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.forward_with_hook(input_ids, attention_mask, has_padding, "forward", &mut hook)
    }
}
