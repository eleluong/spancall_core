use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;

use crate::config::{BackboneKind, ResolveConfig};
use crate::heads::{LeanPointerHead, ToolHead};
use crate::modernbert::ModernBertEncoder;
use crate::ultrabert::UltraBertEncoder;

pub trait SpanCallEncoder: Send + Sync {
    fn hidden_size(&self) -> usize;
    fn max_position_embeddings(&self) -> usize;
    /// Returns contextual token representations `H` of shape `[B, L, d]`.
    ///
    /// Contract:
    /// - `input_ids`: `I64`/`U32` tensor of shape `[B, L]`.
    /// - `attention_mask`: same shape `[B, L]`, binary (`1` = keep, `0` = pad).
    ///
    /// Implementations are responsible for converting the binary mask into
    /// whatever additive bias layout their attention expects (ModernBERT uses
    /// `[B, 1, L, L]`, UltraBERT uses the key-side `[B, 1, 1, L]`); callers
    /// must never pass a pre-expanded bias.
    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor>;

    /// Like `forward`, but lets callers pass a precomputed `has_padding` flag
    /// from CPU so implementations avoid a mid-forward GPU->CPU sync on
    /// `attention_mask`.
    fn forward_with_padding(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        _has_padding: bool,
    ) -> Result<Tensor> {
        self.forward(input_ids, attention_mask)
    }
}

pub struct Step1Output {
    pub tool_logits: Vec<Vec<f32>>,
    pub enc_ms: f64,
    pub heads_ms: f64,
}

pub struct Step2Output {
    pub span_logits: Vec<Vec<Vec<f32>>>,
    pub enc_ms: f64,
    pub heads_ms: f64,
}

/// One Step-1 row for the ragged batch API. Rows may have different sequence
/// lengths `L` and candidate tool counts `T`; they are right-padded for a
/// single encoder forward and scored per row.
pub struct Step1Row {
    pub input_ids: Vec<u32>,
    pub tool_positions: Vec<i64>,
    pub cls_position: i64,
}

/// One Step-2 row for the ragged batch API. `cand_starts`/`cand_ends` are
/// `[K][C]` (rectangular within a row); rows may have different `L`, `K` and
/// `C`, and are right-padded internally.
pub struct Step2Row {
    pub input_ids: Vec<u32>,
    pub param_positions: Vec<i64>,
    pub cand_starts: Vec<Vec<i64>>,
    pub cand_ends: Vec<Vec<i64>>,
}

pub struct SpanCallEngine {
    pub resolve_config: ResolveConfig,
    pub device: Device,
    pub backbone_dtype: DType,
    encoder: Box<dyn SpanCallEncoder>,
    tool_head: ToolHead,
    pointer_head: LeanPointerHead,
}

impl SpanCallEngine {
    /// Load a Candle bundle (`model.safetensors`, `config.json`, `resolve_config.json`).
    ///
    /// Mixed-precision invariant (`docs/deployment_candle.md` §3):
    /// - Encoder backbone loads in `backbone_dtype` (`BF16`/`F16`/`F32`).
    /// - `ToolHead` and `LeanPointerHead` ALWAYS load & execute in `DType::F32`.
    pub fn load(model_dir: impl AsRef<Path>, device: Device, backbone_dtype: DType) -> anyhow::Result<Self> {
        let dir = model_dir.as_ref();
        let rc_text = std::fs::read_to_string(dir.join("resolve_config.json"))?;
        let resolve_config: ResolveConfig = serde_json::from_str(&rc_text)?;
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
        let weights_path = dir.join("model.safetensors");

        // SAFETY: weights file is immutable during inference lifetime.
        let vb_backbone = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights_path], backbone_dtype, &device)?
        };
        let vb_heads = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::F32, &device)?
        };

        let encoder: Box<dyn SpanCallEncoder> = match resolve_config.backbone_kind()? {
            BackboneKind::ModernBert => Box::new(ModernBertEncoder::load(vb_backbone, &cfg_text)?),
            BackboneKind::UltraBert => Box::new(UltraBertEncoder::load(vb_backbone, &cfg_text)?),
        };

        let hidden_dim = if resolve_config.hidden_dim > 0 {
            resolve_config.hidden_dim
        } else {
            encoder.hidden_size()
        };
        let tool_head = ToolHead::load(vb_heads.pp("tool_head"), hidden_dim)?;
        let pointer_head = LeanPointerHead::load(
            vb_heads.pp("pointer_head"),
            hidden_dim,
            resolve_config.head_dim,
            resolve_config.max_span_width,
        )?;

        Ok(Self {
            resolve_config,
            device,
            backbone_dtype,
            encoder,
            tool_head,
            pointer_head,
        })
    }

    /// Validates a batch is rectangular and within the backbone's context
    /// window. Returns `Ok(seq_len)` or a human-readable error, so callers can
    /// surface a 400 rather than an opaque tensor reshape failure.
    pub fn validate_batch(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
    ) -> std::result::Result<usize, String> {
        if input_ids.is_empty() {
            return Err("empty batch".to_string());
        }
        if input_ids.len() != attention_mask.len() {
            return Err(format!(
                "batch size mismatch: input_ids={} attention_mask={}",
                input_ids.len(),
                attention_mask.len()
            ));
        }
        let seq_len = input_ids[0].len();
        if seq_len == 0 {
            return Err("empty sequence".to_string());
        }
        let max_pos = self.encoder.max_position_embeddings();
        if seq_len > max_pos {
            return Err(format!(
                "sequence length {seq_len} exceeds max_position_embeddings {max_pos}"
            ));
        }
        for (i, (ids, mask)) in input_ids.iter().zip(attention_mask.iter()).enumerate() {
            if ids.len() != seq_len || mask.len() != seq_len {
                return Err(format!(
                    "ragged batch at row {i}: expected {seq_len} tokens, got ids={} mask={}",
                    ids.len(),
                    mask.len()
                ));
            }
        }
        Ok(seq_len)
    }

    pub fn encode(&self, input_ids: &[Vec<u32>], attention_mask: &[Vec<u32>]) -> Result<Tensor> {
        let b = input_ids.len();
        let l = self
            .validate_batch(input_ids, attention_mask)
            .map_err(candle_core::Error::Msg)?;
        let flat_ids: Vec<u32> = input_ids.iter().flat_map(|r| r.iter().copied()).collect();
        let flat_mask: Vec<u32> = attention_mask.iter().flat_map(|r| r.iter().copied()).collect();
        let has_padding = flat_mask.iter().any(|&v| v == 0);
        let ids_t = Tensor::from_vec(flat_ids, (b, l), &self.device)?;
        let mask_t = Tensor::from_vec(flat_mask, (b, l), &self.device)?;
        self.encoder.forward_with_padding(&ids_t, &mask_t, has_padding)
    }

    pub fn forward_step1(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        tool_positions: &[Vec<i64>],
        cls_positions: Option<&[i64]>,
    ) -> Result<Step1Output> {
        let t_enc = Instant::now();
        let h = self.encode(input_ids, attention_mask)?;
        self.device.synchronize()?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_heads = Instant::now();
        let b = tool_positions.len();
        let row_lens: Vec<usize> = input_ids.iter().map(|r| r.len()).collect();
        let tool_slices: Vec<&[i64]> = tool_positions.iter().map(|r| r.as_slice()).collect();
        let default_cls;
        let cls_slice: &[i64] = match cls_positions {
            Some(cp) => cp,
            None => {
                default_cls = vec![0i64; b];
                &default_cls
            }
        };
        let tool_logits = self
            .tool_head
            .forward_flat(&h, &row_lens, &tool_slices, cls_slice)?;
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
        Ok(Step1Output {
            tool_logits,
            enc_ms,
            heads_ms,
        })
    }

    /// Encodes several ragged Step-1 rows in ONE padded forward pass.
    ///
    /// Returns one `[T]` tool-logit vector per row plus the amortised encode
    /// and head times (`total / pending.len()`). Rows with empty
    /// `tool_positions` short-circuit to empty logits without touching the
    /// backbone.
    pub fn forward_step1_ragged(
        &self,
        rows: &[Step1Row],
        pad_token_id: u32,
    ) -> Result<(Vec<Vec<f32>>, f64, f64)> {
        let mut results: Vec<Option<Vec<f32>>> = vec![None; rows.len()];
        let mut pending: Vec<usize> = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            if r.tool_positions.is_empty() || r.input_ids.is_empty() {
                results[i] = Some(Vec::new());
            } else {
                pending.push(i);
            }
        }
        if pending.is_empty() {
            return Ok((
                results.into_iter().map(|r| r.unwrap_or_default()).collect(),
                0.0,
                0.0,
            ));
        }

        let max_l = pending
            .iter()
            .map(|&i| rows[i].input_ids.len())
            .max()
            .unwrap_or(0);
        let b = pending.len();
        let mut flat_ids = vec![pad_token_id; b * max_l];
        let mut flat_mask = vec![0u32; b * max_l];
        for (bi, &ri) in pending.iter().enumerate() {
            let ids = &rows[ri].input_ids;
            flat_ids[bi * max_l..bi * max_l + ids.len()].copy_from_slice(ids);
            flat_mask[bi * max_l..bi * max_l + ids.len()].fill(1);
        }
        let has_padding = flat_mask.iter().any(|&v| v == 0);
        let ids_t = Tensor::from_vec(flat_ids, (b, max_l), &self.device)?;
        let mask_t = Tensor::from_vec(flat_mask, (b, max_l), &self.device)?;
        let t_enc = Instant::now();
        let h = self.encoder.forward_with_padding(&ids_t, &mask_t, has_padding)?;
        self.device.synchronize()?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_heads = Instant::now();
        let row_lens: Vec<usize> = pending.iter().map(|&ri| rows[ri].input_ids.len()).collect();
        let tool_slices: Vec<&[i64]> = pending
            .iter()
            .map(|&ri| rows[ri].tool_positions.as_slice())
            .collect();
        let cls_positions: Vec<i64> = pending.iter().map(|&ri| rows[ri].cls_position).collect();
        let batched_logits =
            self.tool_head
                .forward_flat(&h, &row_lens, &tool_slices, &cls_positions)?;
        for (&ri, logits) in pending.iter().zip(batched_logits.into_iter()) {
            results[ri] = Some(logits);
        }
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
        let share = |ms: f64| ms / b as f64;
        Ok((
            results.into_iter().map(|r| r.unwrap_or_default()).collect(),
            share(enc_ms),
            share(heads_ms),
        ))
    }

    /// Encodes several ragged Step-2 rows in ONE padded forward pass.
    ///
    /// Returns one `[K][C]` span-logit matrix per row plus the amortised encode
    /// and head times (`total / batch_size`, matching the Python reference's
    /// `_run_encoded_batches` accounting). Padding is masked out, and
    /// `param_positions`/candidate indices are row-local so they stay valid
    /// after right-padding. A row with `K == 0` or `C == 0` short-circuits to
    /// empty logits without touching the backbone.
    pub fn forward_step2_ragged(
        &self,
        rows: &[Step2Row],
        pad_token_id: u32,
    ) -> Result<(Vec<Vec<Vec<f32>>>, f64, f64)> {
        // Split out rows that need no compute; they still occupy a result slot.
        let mut results: Vec<Option<Vec<Vec<f32>>>> = vec![None; rows.len()];
        let mut pending: Vec<usize> = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            let k = r.param_positions.len();
            let c = r.cand_starts.first().map(|v| v.len()).unwrap_or(0);
            if k == 0 || c == 0 {
                results[i] = Some(vec![vec![]; k]);
            } else {
                pending.push(i);
            }
        }
        if pending.is_empty() {
            return Ok((
                results.into_iter().map(|r| r.unwrap_or_default()).collect(),
                0.0,
                0.0,
            ));
        }

        let max_l = pending
            .iter()
            .map(|&i| rows[i].input_ids.len())
            .max()
            .unwrap_or(0);
        let b = pending.len();
        let mut flat_ids = vec![pad_token_id; b * max_l];
        let mut flat_mask = vec![0u32; b * max_l];
        for (bi, &ri) in pending.iter().enumerate() {
            let ids = &rows[ri].input_ids;
            flat_ids[bi * max_l..bi * max_l + ids.len()].copy_from_slice(ids);
            flat_mask[bi * max_l..bi * max_l + ids.len()].fill(1);
        }
        let has_padding = flat_mask.iter().any(|&v| v == 0);
        let ids_t = Tensor::from_vec(flat_ids, (b, max_l), &self.device)?;
        let mask_t = Tensor::from_vec(flat_mask, (b, max_l), &self.device)?;
        let t_enc = Instant::now();
        let h = self.encoder.forward_with_padding(&ids_t, &mask_t, has_padding)?;
        self.device.synchronize()?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        // Gather only unique candidate positions across all pending rows in one
        // GPU pass (zero padding, single D2H sync) and score on CPU.
        let t_heads = Instant::now();
        let row_lens: Vec<usize> = pending.iter().map(|&ri| rows[ri].input_ids.len()).collect();
        let param_slices: Vec<&[i64]> = pending
            .iter()
            .map(|&ri| rows[ri].param_positions.as_slice())
            .collect();
        let starts_slices: Vec<&[Vec<i64>]> = pending
            .iter()
            .map(|&ri| rows[ri].cand_starts.as_slice())
            .collect();
        let ends_slices: Vec<&[Vec<i64>]> = pending
            .iter()
            .map(|&ri| rows[ri].cand_ends.as_slice())
            .collect();
        let batched_logits = self.pointer_head.score_batch_sparse(
            &h,
            &row_lens,
            &param_slices,
            &starts_slices,
            &ends_slices,
        )?;
        for (&ri, logits) in pending.iter().zip(batched_logits.into_iter()) {
            results[ri] = Some(logits);
        }
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
        let share = |ms: f64| ms / b as f64;
        Ok((
            results.into_iter().map(|r| r.unwrap_or_default()).collect(),
            share(enc_ms),
            share(heads_ms),
        ))
    }

    pub fn forward_step2(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        param_positions: &[Vec<i64>],
        cand_starts: &[Vec<Vec<i64>>],
        cand_ends: &[Vec<Vec<i64>>],
    ) -> Result<Step2Output> {
        let t_enc = Instant::now();
        let h = self.encode(input_ids, attention_mask)?;
        self.device.synchronize()?;
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_heads = Instant::now();
        let b = param_positions.len();
        let k = param_positions.first().map(|r| r.len()).unwrap_or(0);
        let c = cand_starts
            .first()
            .and_then(|r| r.first())
            .map(|r| r.len())
            .unwrap_or(0);
        if k == 0 || c == 0 {
            let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
            return Ok(Step2Output {
                span_logits: vec![vec![vec![]; k]; b],
                enc_ms,
                heads_ms,
            });
        }

        let row_lens: Vec<usize> = input_ids.iter().map(|r| r.len()).collect();
        let param_slices: Vec<&[i64]> = param_positions.iter().map(|r| r.as_slice()).collect();
        let starts_slices: Vec<&[Vec<i64>]> = cand_starts.iter().map(|r| r.as_slice()).collect();
        let ends_slices: Vec<&[Vec<i64>]> = cand_ends.iter().map(|r| r.as_slice()).collect();
        let span_logits = self.pointer_head.score_batch_sparse(
            &h,
            &row_lens,
            &param_slices,
            &starts_slices,
            &ends_slices,
        )?;
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;

        Ok(Step2Output {
            span_logits,
            enc_ms,
            heads_ms,
        })
    }
}
