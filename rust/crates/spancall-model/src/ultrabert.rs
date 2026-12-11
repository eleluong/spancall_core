use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{
    embedding, linear_b,
    ops::{sdpa, softmax_last_dim},
    rms_norm, RmsNorm, VarBuilder,
};
use serde::Deserialize;

use crate::engine::SpanCallEncoder;
use crate::hooks::{trace_tensor_op, ModelHook, NoopHook, OpKind};
use crate::quant::{EmbeddingLayer, LinearLayer, QuantBundleContext};

#[inline]
fn ensure_contiguous(t: &Tensor) -> Result<(Tensor, bool)> {
    if t.is_contiguous() {
        Ok((t.clone(), true))
    } else {
        Ok((t.contiguous()?, false))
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

    fn apply(&self, x: &Tensor, seq_len: usize, theta: f64) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let (cos, sin) = self
            .tables
            .get(&theta.to_bits())
            .ok_or_else(|| candle_core::Error::Msg(format!("missing RoPE table for theta={theta}")))?;
        let cos = cos.narrow(0, 0, seq_len)?.contiguous()?;
        let sin = sin.narrow(0, 0, seq_len)?.contiguous()?;
        // x is [B, H, L, D]; rotary_emb expects [L, D/2]
        let x_f32 = x.to_dtype(DType::F32)?.contiguous()?;
        candle_nn::rotary_emb::rope(&x_f32, &cos, &sin)?.to_dtype(orig_dtype)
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
            AttnProj::Split {
                q: load_lin(d, q_out, "q_proj")?,
                k: load_lin(d, kv_out, "k_proj")?,
                v: load_lin(d, kv_out, "v_proj")?,
                o: load_lin(q_out, d, o_name)?,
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

    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        attention_bias_mask: Option<&Tensor>,
        window_bias: Option<&Tensor>,
        rope: &RotaryCache,
        use_metal_sdpa: bool,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let is_local = self.window.is_some();
        let (b, l, d) = xs.dims3()?;
        let (xs_c, was_c) = ensure_contiguous(xs)?;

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
                let (q, k, v) = match &self.proj {
                    AttnProj::Fused { wqkv, .. } => {
                        let qkv = wqkv.forward(&xs_c)?;
                        let qkv = qkv.reshape((b, l, 3, self.num_heads, self.head_dim))?;
                        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
                        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
                        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
                        (q, k, v)
                    }
                    AttnProj::Split { q, k, v, .. } => {
                        let q = q.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                        let k = k.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                        let v = v.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                        (q, k, v)
                    }
                };
                k_opt = Some(k);
                v_opt = Some(v);
                Ok(q)
            },
        )?;
        let k = k_opt.expect("k");
        let (v, _) = ensure_contiguous(&v_opt.expect("v"))?;

        let mut k_rope_opt: Option<Tensor> = None;
        let q = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::RopeApply,
            false,
            origin,
            || {
                let qr = rope.apply(&q, l, self.rope_theta)?;
                let kr = rope.apply(&k, l, self.rope_theta)?;
                k_rope_opt = Some(kr);
                Ok(qr)
            },
        )?;
        let k = k_rope_opt.expect("k_rope");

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
                let attn_out = if use_metal_sdpa {
                    let combined_mask = match (window_bias, attention_bias_mask) {
                        (Some(wb), Some(pm)) => Some(wb.broadcast_add(pm)?),
                        (Some(wb), None) => Some(wb.clone()),
                        (None, Some(pm)) => Some(pm.clone()),
                        (None, None) => None,
                    };
                    let sdpa_mask = match combined_mask {
                        Some(m) => Some(
                            m.to_dtype(v.dtype())?
                                .broadcast_as((b, self.num_heads, l, l))?,
                        ),
                        None => None,
                    };
                    sdpa(&q, &k, &v, sdpa_mask.as_ref(), false, self.scale as f32, 1.0)?
                } else {
                    self.dense_sdpa(&q, &k, &v, window_bias, attention_bias_mask)?
                };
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
            || match &self.proj {
                AttnProj::Fused { wo, .. } => wo.forward(&merged_c),
                AttnProj::Split { o, .. } => o.forward(&merged_c),
            },
        )
    }

    fn dense_sdpa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window_bias: Option<&Tensor>,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let orig_dtype = v.dtype();
        let mut scores = if matches!(orig_dtype, DType::F16 | DType::BF16) && !v.device().is_cpu() {
            // Native F16/BF16 Tensor Core matmul, F32 softmax for numerical stability.
            let k_t = k.transpose(2, 3)?.contiguous()?;
            (q.matmul(&k_t)?.to_dtype(DType::F32)? * self.scale)?
        } else {
            let q_f32 = q.to_dtype(DType::F32)?;
            let k_f32 = k.to_dtype(DType::F32)?;
            (q_f32.matmul(&k_f32.transpose(2, 3)?.contiguous()?)? * self.scale)?
        };
        if let Some(wb) = window_bias {
            scores = scores.broadcast_add(wb)?;
        }
        if let Some(pm) = pad_mask {
            scores = scores.broadcast_add(pm)?;
        }
        let probs = softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
        probs.matmul(v)
    }
}

fn build_sliding_window_bias(
    l: usize,
    window_radius: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let neg = -1e9_f32;
    let mut buf = vec![0.0_f32; l * l];
    for i in 0..l {
        for j in 0..l {
            if i.abs_diff(j) > window_radius {
                buf[i * l + j] = neg;
            }
        }
    }
    Tensor::from_vec(buf, (1, 1, l, l), device)?.to_dtype(dtype)
}

struct UltraBertSwiGlu {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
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
        Ok(Self {
            gate_proj: load_lin(d, m, "gate_proj")?,
            up_proj: load_lin(d, m, "up_proj")?,
            down_proj: load_lin(m, d, "down_proj")?,
        })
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
                let g = self.gate_proj.forward(&x)?;
                up_opt = Some(self.up_proj.forward(&x)?);
                Ok(g)
            },
        )?;
        let up = up_opt.expect("up_proj");
        let act = trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::MlpAct,
            gate.is_contiguous(),
            origin,
            || gate.silu()? * &up,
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
            || self.down_proj.forward(&act_c),
        )
    }
}

struct UltraBertLayer {
    attn_norm: Option<RmsNorm>,
    attn: UltraBertAttention,
    mlp_norm: RmsNorm,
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
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("attn_norm"))?)
        } else if vb.contains_tensor("input_layernorm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?)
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
        let mlp_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, mlp_norm_vb)?;
        let mlp_prefix = format!("backbone.layers.{layer_idx}.mlp");
        let mlp = UltraBertSwiGlu::load(vb.pp("mlp"), cfg, qctx, &mlp_prefix, layer_idx)?;
        Ok(Self {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
        })
    }

    fn forward_with_hook<H: ModelHook>(
        &self,
        xs: &Tensor,
        pad_mask: Option<&Tensor>,
        window_bias: Option<&Tensor>,
        rope: &RotaryCache,
        use_metal_sdpa: bool,
        layer_idx: usize,
        pass: &'static str,
        origin: Instant,
        hook: &mut H,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let is_local = self.attn.window.is_some();
        let normed = match &self.attn_norm {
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
            )?,
            None => xs.clone(),
        };
        let attn_out = self.attn.forward_with_hook(
            &normed,
            pad_mask,
            window_bias,
            rope,
            use_metal_sdpa,
            layer_idx,
            pass,
            origin,
            hook,
        )?;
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
        let mlp_out = self
            .mlp
            .forward_with_hook(&mlp_in, layer_idx, is_local, pass, origin, hook)?;
        trace_tensor_op(
            hook,
            dev,
            pass,
            Some(layer_idx),
            Some(is_local),
            OpKind::MlpResidual,
            mlp_out.is_contiguous(),
            origin,
            || &post_attn + mlp_out,
        )
    }
}

pub struct UltraBertEncoder {
    word_embeddings: EmbeddingLayer,
    emb_norm: Option<RmsNorm>,
    layers: Vec<UltraBertLayer>,
    final_norm: RmsNorm,
    rope: RotaryCache,
    hidden_size: usize,
    max_position_embeddings: usize,
    device: Device,
    local_mask_cache: Mutex<(HashMap<(usize, usize), Tensor>, VecDeque<(usize, usize)>)>,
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
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, emb_vb.pp("norm"))?)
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
        let final_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, final_norm_vb)?;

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

    fn local_window_bias(&self, seq_len: usize, window: usize) -> Result<Option<Tensor>> {
        // UltraBERT's `create_local_attention_mask` uses `tril(w).triu(-w)`, i.e. |i - j| <= w.
        if seq_len <= window + 1 {
            return Ok(None);
        }
        let key = (seq_len, window);
        if let Ok(cache) = self.local_mask_cache.lock() {
            if let Some(t) = cache.0.get(&key) {
                return Ok(Some(t.clone()));
            }
        }
        let mask = build_sliding_window_bias(seq_len, window, DType::F32, &self.device)?;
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

        let head_dim = self
            .layers
            .first()
            .map(|l| l.attn.head_dim)
            .unwrap_or(64);
        let use_metal_sdpa = h.device().is_metal()
            && seq_len > 8
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(h.dtype(), DType::BF16 | DType::F16 | DType::F32);

        let pad_bias = if has_padding {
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
                    let ones = Tensor::ones_like(&m)?;
                    let inv = (ones - m)?;
                    let neg = if use_metal_sdpa && h.dtype() == DType::F16 {
                        -1e4_f64
                    } else {
                        -1e9_f64
                    };
                    let scaled = (inv * neg)?;
                    scaled.unsqueeze(1)?.unsqueeze(1)
                },
            )?)
        } else {
            None
        };

        // Pre-fetch cached sliding-window masks once per unique window size for this seq_len.
        let mut win_biases: HashMap<usize, Option<Tensor>> = HashMap::new();
        for layer in &self.layers {
            if let Some(w) = layer.attn.window {
                if !win_biases.contains_key(&w) {
                    win_biases.insert(w, self.local_window_bias(seq_len, w)?);
                }
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let wb = layer
                .attn
                .window
                .and_then(|w| win_biases.get(&w).and_then(|opt| opt.as_ref()));
            h = layer.forward_with_hook(
                &h,
                pad_bias.as_ref(),
                wb,
                &self.rope,
                use_metal_sdpa,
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
        assert!(vals[0][3] < -1e6);
        assert_eq!(vals[3][1], 0.0);
        assert!(vals[3][0] < -1e6);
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
}
