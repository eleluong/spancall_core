use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{embedding, linear_b, ops::softmax_last_dim, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use serde::Deserialize;

use crate::engine::SpanCallEncoder;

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
    Fused { wqkv: Linear, wo: Linear },
    Split { q: Linear, k: Linear, v: Linear, o: Linear },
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
    fn load(vb: VarBuilder, cfg: &UltraBertConfig, window: Option<usize>, rope_theta: f64) -> Result<Self> {
        let d = cfg.hidden_size;
        let bias = cfg.attention_bias;
        let head_dim = cfg.effective_head_dim();
        let q_out = cfg.num_attention_heads * head_dim;
        let kv_heads = cfg.num_key_value_heads.unwrap_or(cfg.num_attention_heads);
        let kv_out = kv_heads * head_dim;
        let proj = if vb.contains_tensor("Wqkv.weight") {
            AttnProj::Fused {
                wqkv: linear_b(d, d * 3, bias, vb.pp("Wqkv"))?,
                wo: linear_b(d, d, bias, vb.pp("Wo"))?,
            }
        } else {
            let o_name = if vb.contains_tensor("o_proj.weight") {
                "o_proj"
            } else {
                "out_proj"
            };
            AttnProj::Split {
                q: linear_b(d, q_out, bias, vb.pp("q_proj"))?,
                k: linear_b(d, kv_out, bias, vb.pp("k_proj"))?,
                v: linear_b(d, kv_out, bias, vb.pp("v_proj"))?,
                o: linear_b(q_out, d, bias, vb.pp(o_name))?,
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

    fn forward(
        &self,
        xs: &Tensor,
        attention_bias_mask: Option<&Tensor>,
        window_bias: Option<&Tensor>,
        rope: &RotaryCache,
    ) -> Result<Tensor> {
        let (b, l, d) = xs.dims3()?;
        let (q, k, v) = match &self.proj {
            AttnProj::Fused { wqkv, .. } => {
                let qkv = wqkv.forward(&xs.contiguous()?)?;
                let qkv = qkv.reshape((b, l, 3, self.num_heads, self.head_dim))?;
                let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
                let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
                let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
                (q, k, v)
            }
            AttnProj::Split { q, k, v, .. } => {
                let xs_c = xs.contiguous()?;
                let q = q.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                let k = k.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                let v = v.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                (q, k, v)
            }
        };

        let q = rope.apply(&q, l, self.rope_theta)?;
        let k = rope.apply(&k, l, self.rope_theta)?;
        let v = v.contiguous()?;

        #[cfg(feature = "flash-attn")]
        let attn_out = {
            // Only use non-varlen FlashAttention when there is no padding mask;
            // padded batches fall back to dense SDPA so real tokens never attend to pad.
            if attention_bias_mask.is_none()
                && xs.device().is_cuda()
                && (q.dtype() == DType::F16 || q.dtype() == DType::BF16)
            {
                let q_fa = q.transpose(1, 2)?.contiguous()?;
                let k_fa = k.transpose(1, 2)?.contiguous()?;
                let v_fa = v.transpose(1, 2)?.contiguous()?;
                let out = match self.window {
                    // UltraBERT's `attention_windows[i]` is already the one-sided radius
                    // (`tril(w).triu(-w)` -> |i - j| <= w), NOT the full diameter.
                    Some(w) => candle_flash_attn::flash_attn_windowed(
                        &q_fa,
                        &k_fa,
                        &v_fa,
                        self.scale as f32,
                        Some(w),
                        Some(w),
                    )?,
                    None => candle_flash_attn::flash_attn(&q_fa, &k_fa, &v_fa, self.scale as f32, false)?,
                };
                out.transpose(1, 2)?
            } else {
                self.dense_sdpa(&q, &k, &v, window_bias, attention_bias_mask)?
            }
        };

        #[cfg(not(feature = "flash-attn"))]
        let attn_out = self.dense_sdpa(&q, &k, &v, window_bias, attention_bias_mask)?;

        let merged = attn_out.transpose(1, 2)?.contiguous()?.reshape((b, l, d))?;
        match &self.proj {
            AttnProj::Fused { wo, .. } => wo.forward(&merged),
            AttnProj::Split { o, .. } => o.forward(&merged),
        }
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
        let q_f32 = q.to_dtype(DType::F32)?;
        let k_f32 = k.to_dtype(DType::F32)?;
        let mut scores = (q_f32.matmul(&k_f32.transpose(2, 3)?.contiguous()?)? * self.scale)?;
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
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl UltraBertSwiGlu {
    fn load(vb: VarBuilder, cfg: &UltraBertConfig) -> Result<Self> {
        let d = cfg.hidden_size;
        let m = cfg.intermediate_size;
        let b = cfg.mlp_bias;
        Ok(Self {
            gate_proj: linear_b(d, m, b, vb.pp("gate_proj"))?,
            up_proj: linear_b(d, m, b, vb.pp("up_proj"))?,
            down_proj: linear_b(m, d, b, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x = xs.contiguous()?;
        let gate = self.gate_proj.forward(&x)?.silu()?;
        let up = self.up_proj.forward(&x)?;
        self.down_proj.forward(&(gate * up)?.contiguous()?)
    }
}

struct UltraBertLayer {
    attn_norm: Option<RmsNorm>,
    attn: UltraBertAttention,
    mlp_norm: RmsNorm,
    mlp: UltraBertSwiGlu,
}

impl UltraBertLayer {
    fn load(vb: VarBuilder, cfg: &UltraBertConfig, layer_idx: usize) -> Result<Self> {
        let attn_norm = if vb.contains_tensor("attn_norm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("attn_norm"))?)
        } else if vb.contains_tensor("input_layernorm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?)
        } else {
            None
        };
        let attn_vb = if vb.contains_tensor("attn.Wqkv.weight") || vb.contains_tensor("attn.q_proj.weight") {
            vb.pp("attn")
        } else {
            vb.pp("self_attn")
        };
        let attn = UltraBertAttention::load(
            attn_vb,
            cfg,
            cfg.layer_window(layer_idx),
            cfg.layer_rope_theta(layer_idx),
        )?;
        let mlp_norm_vb = if vb.contains_tensor("mlp_norm.weight") {
            vb.pp("mlp_norm")
        } else {
            vb.pp("post_attention_layernorm")
        };
        let mlp_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, mlp_norm_vb)?;
        let mlp = UltraBertSwiGlu::load(vb.pp("mlp"), cfg)?;
        Ok(Self {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        pad_mask: Option<&Tensor>,
        window_bias: Option<&Tensor>,
        rope: &RotaryCache,
    ) -> Result<Tensor> {
        let normed = match &self.attn_norm {
            Some(n) => n.forward(xs)?,
            None => xs.clone(),
        };
        let xs = (xs + self.attn.forward(&normed, pad_mask, window_bias, rope)?)?;
        let m = self.mlp.forward(&self.mlp_norm.forward(&xs)?)?;
        xs + m
    }
}

pub struct UltraBertEncoder {
    word_embeddings: Embedding,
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
        let cfg: UltraBertConfig = serde_json::from_str(config_json)?;
        let root = vb.pp("backbone");
        let emb_vb = root.pp("embeddings");
        let word_embeddings = if emb_vb.contains_tensor("tok_embeddings.weight") {
            embedding(cfg.vocab_size, cfg.hidden_size, emb_vb.pp("tok_embeddings"))?
        } else {
            embedding(cfg.vocab_size, cfg.hidden_size, root.pp("embed_tokens"))?
        };
        let emb_norm = if emb_vb.contains_tensor("norm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, emb_vb.pp("norm"))?)
        } else {
            None
        };

        let layers_vb = root.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(UltraBertLayer::load(layers_vb.pp(i), &cfg, i)?);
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

    fn forward_impl(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
    ) -> Result<Tensor> {
        let seq_len = input_ids.dim(1)?;
        let mut h = self.word_embeddings.forward(input_ids)?;
        if let Some(ref norm) = self.emb_norm {
            h = norm.forward(&h)?;
        }

        // Convert binary attention_mask [B, L] (1=keep, 0=pad) into additive F32 [B, 1, 1, L] bias
        // only when the batch actually has padding (letting unpadded batches use FlashAttention).
        let pad_bias = if has_padding {
            let m = attention_mask.to_dtype(DType::F32)?;
            let ones = Tensor::ones_like(&m)?;
            let inv = (ones - m)?;
            let scaled = (inv * (-1e9_f64))?;
            Some(scaled.unsqueeze(1)?.unsqueeze(1)?)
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

        for layer in &self.layers {
            let wb = layer
                .attn
                .window
                .and_then(|w| win_biases.get(&w).and_then(|opt| opt.as_ref()));
            h = layer.forward(&h, pad_bias.as_ref(), wb, &self.rope)?;
        }
        self.final_norm.forward(&h)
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
