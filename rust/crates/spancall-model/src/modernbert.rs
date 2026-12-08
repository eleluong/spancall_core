use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{
    embedding, linear_no_bias,
    ops::{sdpa, softmax_last_dim},
    Embedding, LayerNorm, Linear, VarBuilder,
};
use serde::Deserialize;

use crate::engine::SpanCallEncoder;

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
        let cos = self.cos.narrow(0, 0, seq_len)?.contiguous()?;
        let sin = self.sin.narrow(0, 0, seq_len)?.contiguous()?;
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
    qkv: Linear,
    proj: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
}

impl ModernBertAttention {
    fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let num_attention_heads = config.num_attention_heads;
        let attention_head_size = config.hidden_size / config.num_attention_heads;
        let qkv = linear_no_bias(config.hidden_size, config.hidden_size * 3, vb.pp("Wqkv"))?;
        let proj = linear_no_bias(config.hidden_size, config.hidden_size, vb.pp("Wo"))?;
        Ok(Self {
            qkv,
            proj,
            num_attention_heads,
            attention_head_size,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
    ) -> Result<Tensor> {
        let orig_dtype = hidden_states.dtype();
        let (b, seq_len, d) = hidden_states.dims3()?;
        let qkv = hidden_states
            .contiguous()?
            .apply(&self.qkv)?
            .reshape((
                b,
                seq_len,
                3,
                self.num_attention_heads,
                self.attention_head_size,
            ))?
            .permute((2, 0, 3, 1, 4))?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let v = qkv.get(2)?.contiguous()?;

        let (q_f32, k_f32) = RotaryEmbedding::apply_rotary_emb_qkv_f32(&q, &k, cos, sin)?;

        let scale = (self.attention_head_size as f64).powf(-0.5);
        let xs = if use_metal_sdpa {
            let q_dt = q_f32.to_dtype(orig_dtype)?;
            let k_dt = k_f32.to_dtype(orig_dtype)?;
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
            let q_f32 = (q_f32 * scale)?;
            let mut att = q_f32.matmul(&k_f32.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
            if let Some(mask) = attention_mask {
                att = att.broadcast_add(mask)?;
            }
            let att = softmax_last_dim(&att.contiguous()?)?.to_dtype(orig_dtype)?;
            att.matmul(&v)?
        };
        let xs = xs.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))?;
        xs.apply(&self.proj)
    }
}

/// Bias-free LayerNorm backed by Candle's single fused `ops::layer_norm` kernel
/// (which requires `bias.is_some()` and accumulates mean/var in F32 internally).
/// Passing a pre-allocated zero bias avoids the ~12-kernel unfused fallback.
struct FusedNoBiasLayerNorm(LayerNorm);

impl FusedNoBiasLayerNorm {
    fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        let zero_bias = Tensor::zeros(size, weight.dtype(), weight.device())?;
        Ok(Self(LayerNorm::new(weight, zero_bias, eps)))
    }
}

impl Module for FusedNoBiasLayerNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.0.forward(&xs.contiguous()?)
    }
}

struct ModernBertMLP {
    wi: Linear,
    wo: Linear,
}

impl ModernBertMLP {
    fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let wi = linear_no_bias(
            config.hidden_size,
            config.intermediate_size * 2,
            vb.pp("Wi"),
        )?;
        let wo = linear_no_bias(config.intermediate_size, config.hidden_size, vb.pp("Wo"))?;
        Ok(Self { wi, wo })
    }
}

impl Module for ModernBertMLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.contiguous()?.apply(&self.wi)?;
        let xs = xs.chunk(2, D::Minus1)?;
        let dt = xs[0].dtype();
        let gelu = xs[0].to_dtype(DType::F32)?.gelu_erf()?.to_dtype(dt)?;
        let act = (gelu * &xs[1])?.contiguous()?;
        act.apply(&self.wo)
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
    ) -> Result<Self> {
        let attn = ModernBertAttention::load(vb.pp("attn"), config)?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config)?;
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

    fn forward(
        &self,
        xs: &Tensor,
        global_rope: (&Tensor, &Tensor),
        local_rope: (&Tensor, &Tensor),
        global_attention_mask: Option<&Tensor>,
        local_attention_mask: Option<&Tensor>,
        use_metal_sdpa: bool,
    ) -> Result<Tensor> {
        let residual = xs.clone();
        let xs = match &self.attn_norm {
            Some(norm) => xs.apply(norm)?,
            None => xs.clone(),
        };
        let (attention_mask, (cos, sin)) = if self.uses_local_attention {
            (local_attention_mask, local_rope)
        } else {
            (global_attention_mask, global_rope)
        };
        let xs = (self
            .attn
            .forward(&xs, cos, sin, attention_mask, use_metal_sdpa)?
            + residual)?;
        let mlp_out = xs.apply(&self.mlp_norm)?.apply(&self.mlp)?;
        xs + mlp_out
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
    word_embeddings: Embedding,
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
    /// Bounded FIFO-evicted `[1, 1, L, L]` sliding-window bias cache keyed by sequence length.
    ///
    /// Building this is `O(L^2)` on the host; at long context that dominates
    /// forward latency and allocates hundreds of MB per call, so we memoise up
    /// to `MAX_LOCAL_MASK_CACHE_ENTRIES` distinct lengths.
    local_mask_cache: Mutex<(HashMap<usize, Tensor>, VecDeque<usize>)>,
}

impl ModernBertEncoder {
    /// Load ModernBERT trunk from `vb.pp("backbone")` (matching `export_candle_bundle`).
    pub fn load(vb: VarBuilder, config_json: &str) -> anyhow::Result<Self> {
        let config = ModernBertConfig::from_json_str(config_json)?;
        let root = vb.pp("backbone");

        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            root.pp("embeddings.tok_embeddings"),
        )?;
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

    fn local_attention_mask(&self, seq_len: usize) -> Result<Tensor> {
        if let Ok(cache) = self.local_mask_cache.lock() {
            if let Some(t) = cache.0.get(&seq_len) {
                return Ok(t.clone());
            }
        }
        let mask = get_local_attention_mask(
            seq_len,
            self.local_attention_size / 2,
            &self.device,
        )?;
        if let Ok(mut cache) = self.local_mask_cache.lock() {
            let (map, order) = &mut *cache;
            if !map.contains_key(&seq_len) {
                while map.len() >= MAX_LOCAL_MASK_CACHE_ENTRIES {
                    if let Some(oldest) = order.pop_front() {
                        map.remove(&oldest);
                    } else {
                        break;
                    }
                }
                map.insert(seq_len, mask.clone());
                order.push_back(seq_len);
            }
        }
        Ok(mask)
    }
}

impl ModernBertEncoder {
    fn forward_impl(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
    ) -> Result<Tensor> {
        let seq_len = input_ids.dim(1)?;
        let mut xs = input_ids
            .apply(&self.word_embeddings)?
            .apply(&self.norm)?;

        let use_metal_sdpa = xs.device().is_metal()
            && seq_len > 8
            && matches!(self.attention_head_size, 32 | 64 | 72 | 80 | 96 | 128 | 256)
            && matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32);
        let mask_dtype = if use_metal_sdpa {
            xs.dtype()
        } else {
            DType::F32
        };

        let global_mask_f32 = if has_padding {
            Some(prepare_key_padding_mask(attention_mask)?)
        } else {
            None
        };

        let needs_sliding = seq_len > self.local_attention_size / 2 + 1;
        let local_mask_f32 = match (&global_mask_f32, needs_sliding) {
            (Some(gm), true) => Some(gm.broadcast_add(&self.local_attention_mask(seq_len)?)?),
            (Some(gm), false) => Some(gm.clone()),
            (None, true) => Some(self.local_attention_mask(seq_len)?),
            (None, false) => None,
        };

        let global_mask = match global_mask_f32 {
            Some(m) if mask_dtype != DType::F32 => Some(m.to_dtype(mask_dtype)?),
            other => other,
        };
        let local_mask = match local_mask_f32 {
            Some(m) if mask_dtype != DType::F32 => Some(m.to_dtype(mask_dtype)?),
            other => other,
        };

        let (g_cos, g_sin) = self.global_rotary_emb.slice(seq_len)?;
        let (l_cos, l_sin) = self.local_rotary_emb.slice(seq_len)?;

        for layer in &self.layers {
            xs = layer.forward(
                &xs,
                (&g_cos, &g_sin),
                (&l_cos, &l_sin),
                global_mask.as_ref(),
                local_mask.as_ref(),
                use_metal_sdpa,
            )?;
        }
        xs.apply(&self.final_norm)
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
}
