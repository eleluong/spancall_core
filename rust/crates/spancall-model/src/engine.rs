use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;

use crate::config::{resolve_compute_type, BackboneKind, ComputeType, ResolveConfig};
use crate::heads::{LeanPointerHead, ToolHead};
use crate::hooks::{trace_op, ModelHook, NoopHook, OpKind};
use crate::kv_cache::{PrefixKvCache, PrefixKvPool};
use crate::modernbert::ModernBertEncoder;
use crate::quant::{safetensors_has_int8, QuantBundleContext};
use crate::t5gemma2::T5Gemma2Encoder;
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

pub enum BackboneEncoder {
    ModernBert(ModernBertEncoder),
    UltraBert(UltraBertEncoder),
    T5Gemma2(T5Gemma2Encoder),
}

impl BackboneEncoder {
    pub fn hidden_size(&self) -> usize {
        match self {
            Self::ModernBert(e) => e.hidden_size(),
            Self::UltraBert(e) => e.hidden_size(),
            Self::T5Gemma2(e) => e.hidden_size(),
        }
    }

    pub fn max_position_embeddings(&self) -> usize {
        match self {
            Self::ModernBert(e) => e.max_position_embeddings(),
            Self::UltraBert(e) => e.max_position_embeddings(),
            Self::T5Gemma2(e) => e.max_position_embeddings(),
        }
    }

    pub fn forward_with_hook<H: ModelHook>(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        match self {
            Self::ModernBert(e) => {
                e.forward_with_hook(input_ids, attention_mask, has_padding, pass, hook)
            }
            Self::UltraBert(e) => {
                e.forward_with_hook(input_ids, attention_mask, has_padding, pass, hook)
            }
            Self::T5Gemma2(e) => {
                e.forward_with_hook(input_ids, attention_mask, has_padding, pass, hook)
            }
        }
    }

    pub fn forward_with_padding(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        has_padding: bool,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        self.forward_with_hook(input_ids, attention_mask, has_padding, "forward", &mut hook)
    }
}

/// Default resident byte budget for cached ModernBERT prefix K/V entries (2 GiB).
pub const DEFAULT_KV_POOL_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub struct SpanCallEngine {
    pub resolve_config: ResolveConfig,
    pub device: Device,
    pub backbone_dtype: DType,
    pub encoder: BackboneEncoder,
    pub tool_head: ToolHead,
    pub pointer_head: LeanPointerHead,
    pub kv_pool: PrefixKvPool,
}

impl SpanCallEngine {
    /// Construct an engine from already-loaded components (e.g. synthetic benchmarks).
    pub fn from_parts(
        resolve_config: ResolveConfig,
        device: Device,
        backbone_dtype: DType,
        encoder: BackboneEncoder,
        tool_head: ToolHead,
        pointer_head: LeanPointerHead,
    ) -> Self {
        Self {
            resolve_config,
            device,
            backbone_dtype,
            encoder,
            tool_head,
            pointer_head,
            kv_pool: PrefixKvPool::new(DEFAULT_KV_POOL_BYTES),
        }
    }

    /// Load a Candle bundle (`model.safetensors`, `config.json`, `resolve_config.json`).
    ///
    /// Mixed-precision invariant (`docs/deployment_candle.md` §3):
    /// - Encoder backbone loads in `backbone_dtype` (`BF16`/`F16`/`F32`), or expands/runs
    ///   INT8 weights if the bundle is quantized.
    /// - `ToolHead` and `LeanPointerHead` ALWAYS load & execute in `DType::F32`.
    pub fn load(model_dir: impl AsRef<Path>, device: Device, backbone_dtype: DType) -> anyhow::Result<Self> {
        let ct = match backbone_dtype {
            DType::F16 => ComputeType::Float16,
            DType::BF16 => ComputeType::BFloat16,
            _ => ComputeType::Float32,
        };
        let dir = model_dir.as_ref();
        let weights_path = dir.join("model.safetensors");
        if safetensors_has_int8(&weights_path).unwrap_or(false) {
            return Self::load_with_compute_type(dir, device, ComputeType::Auto);
        }
        Self::load_with_compute_type(dir, device, ct)
    }

    /// Load a bundle with explicit or implicit CTranslate2-style `ComputeType` resolution.
    pub fn load_with_compute_type(
        model_dir: impl AsRef<Path>,
        device: Device,
        requested_compute_type: ComputeType,
    ) -> anyhow::Result<Self> {
        let dir = model_dir.as_ref();
        let rc_text = std::fs::read_to_string(dir.join("resolve_config.json"))?;
        let resolve_config: ResolveConfig = serde_json::from_str(&rc_text)?;
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
        let weights_path = dir.join("model.safetensors");

        let bundle_is_int8 = resolve_config
            .quantization
            .as_deref()
            .map(|q| q.eq_ignore_ascii_case("int8"))
            .unwrap_or(false)
            || safetensors_has_int8(&weights_path).unwrap_or(false);
        let eff_ct = resolve_compute_type(requested_compute_type, bundle_is_int8, &device);
        let backbone_dtype = if device.is_cpu() {
            DType::F32
        } else {
            eff_ct.output_dtype()
        };

        // SAFETY: weights file is immutable during inference lifetime.
        let vb_backbone = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights_path], backbone_dtype, &device)?
        };
        let vb_heads = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::F32, &device)?
        };

        let qctx = if bundle_is_int8 || eff_ct.is_int8() {
            Some(QuantBundleContext::from_file(
                &weights_path,
                eff_ct,
                &resolve_config.fp16_layers,
                device.clone(),
            )?)
        } else {
            None
        };

        let encoder = match resolve_config.backbone_kind()? {
            BackboneKind::ModernBert => BackboneEncoder::ModernBert(
                ModernBertEncoder::load_with_quant(vb_backbone, &cfg_text, qctx.as_ref())?,
            ),
            BackboneKind::UltraBert => BackboneEncoder::UltraBert(
                UltraBertEncoder::load_with_quant(vb_backbone, &cfg_text, qctx.as_ref())?,
            ),
            BackboneKind::T5Gemma2 => BackboneEncoder::T5Gemma2(
                T5Gemma2Encoder::load_with_quant(vb_backbone, &cfg_text, qctx.as_ref())?,
            ),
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
            kv_pool: PrefixKvPool::new(DEFAULT_KV_POOL_BYTES),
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
        let mut hook = NoopHook;
        self.encode_with_hook(input_ids, attention_mask, "forward", &mut hook)
    }

    pub fn encode_with_hook<H: ModelHook>(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        pass: &'static str,
        hook: &mut H,
    ) -> Result<Tensor> {
        let b = input_ids.len();
        let l = self
            .validate_batch(input_ids, attention_mask)
            .map_err(candle_core::Error::Msg)?;
        let flat_ids: Vec<u32> = input_ids.iter().flat_map(|r| r.iter().copied()).collect();
        let flat_mask: Vec<u32> = attention_mask.iter().flat_map(|r| r.iter().copied()).collect();
        let has_padding = flat_mask.iter().any(|&v| v == 0);
        let ids_t = Tensor::from_vec(flat_ids, (b, l), &self.device)?;
        let mask_t = Tensor::from_vec(flat_mask, (b, l), &self.device)?;
        self.encoder
            .forward_with_hook(&ids_t, &mask_t, has_padding, pass, hook)
    }

    pub fn forward_step1(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        tool_positions: &[Vec<i64>],
        cls_positions: Option<&[i64]>,
    ) -> Result<Step1Output> {
        let mut hook = NoopHook;
        self.forward_step1_with_hook(input_ids, attention_mask, tool_positions, cls_positions, &mut hook)
    }

    pub fn forward_step1_with_hook<H: ModelHook>(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        tool_positions: &[Vec<i64>],
        cls_positions: Option<&[i64]>,
        hook: &mut H,
    ) -> Result<Step1Output> {
        let (out, _h) = self.forward_step1_with_hidden_and_hook(
            input_ids,
            attention_mask,
            tool_positions,
            cls_positions,
            hook,
        )?;
        Ok(out)
    }

    /// Runs Step-1 encoding and `ToolHead`, returning both logits and the `(B, L, d)` hidden states
    /// so `single_pass` mode can score `PointerHead` without running the backbone twice.
    pub fn forward_step1_with_hidden_and_hook<H: ModelHook>(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        tool_positions: &[Vec<i64>],
        cls_positions: Option<&[i64]>,
        hook: &mut H,
    ) -> Result<(Step1Output, Tensor)> {
        let t_enc = Instant::now();
        let h = self.encode_with_hook(input_ids, attention_mask, "step1", hook)?;
        if hook.sync_per_op() {
            self.device.synchronize()?;
        }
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
        let total_t: usize = tool_slices.iter().map(|s| s.len()).sum();
        let tool_logits = trace_op(
            hook,
            &self.device,
            "step1",
            None,
            None,
            OpKind::ToolHead,
            vec![b, total_t],
            "f32",
            total_t * 4,
            t_heads,
            || self.tool_head.forward_flat(&h, &row_lens, &tool_slices, cls_slice),
        )?;
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
        Ok((
            Step1Output {
                tool_logits,
                enc_ms,
                heads_ms,
            },
            h,
        ))
    }

    /// Encodes several ragged Step-1 rows in ONE padded forward pass.
    pub fn forward_step1_ragged(
        &self,
        rows: &[Step1Row],
        pad_token_id: u32,
    ) -> Result<(Vec<Vec<f32>>, f64, f64)> {
        let mut hook = NoopHook;
        self.forward_step1_ragged_with_hook(rows, pad_token_id, &mut hook)
    }

    pub fn forward_step1_ragged_with_hook<H: ModelHook>(
        &self,
        rows: &[Step1Row],
        pad_token_id: u32,
        hook: &mut H,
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
        let h = self
            .encoder
            .forward_with_hook(&ids_t, &mask_t, has_padding, "step1", hook)?;
        if hook.sync_per_op() {
            self.device.synchronize()?;
        }
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_heads = Instant::now();
        let row_lens: Vec<usize> = pending.iter().map(|&ri| rows[ri].input_ids.len()).collect();
        let tool_slices: Vec<&[i64]> = pending
            .iter()
            .map(|&ri| rows[ri].tool_positions.as_slice())
            .collect();
        let cls_positions: Vec<i64> = pending.iter().map(|&ri| rows[ri].cls_position).collect();
        let total_t: usize = tool_slices.iter().map(|s| s.len()).sum();
        let batched_logits = trace_op(
            hook,
            &self.device,
            "step1",
            None,
            None,
            OpKind::ToolHead,
            vec![b, total_t],
            "f32",
            total_t * 4,
            t_heads,
            || {
                self.tool_head
                    .forward_flat(&h, &row_lens, &tool_slices, &cls_positions)
            },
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

    pub fn forward_step2_ragged(
        &self,
        rows: &[Step2Row],
        pad_token_id: u32,
    ) -> Result<(Vec<Vec<Vec<f32>>>, f64, f64)> {
        let mut hook = NoopHook;
        self.forward_step2_ragged_with_hook(rows, pad_token_id, &mut hook)
    }

    pub fn forward_step2_ragged_with_hook<H: ModelHook>(
        &self,
        rows: &[Step2Row],
        pad_token_id: u32,
        hook: &mut H,
    ) -> Result<(Vec<Vec<Vec<f32>>>, f64, f64)> {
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
        let h = self
            .encoder
            .forward_with_hook(&ids_t, &mask_t, has_padding, "step2", hook)?;
        if hook.sync_per_op() {
            self.device.synchronize()?;
        }
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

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
        let total_k: usize = param_slices.iter().map(|s| s.len()).sum();
        let batched_logits = trace_op(
            hook,
            &self.device,
            "step2",
            None,
            None,
            OpKind::PointerHead,
            vec![b, total_k],
            "f32",
            total_k * 4,
            t_heads,
            || {
                self.pointer_head.score_batch_sparse(
                    &h,
                    &row_lens,
                    &param_slices,
                    &starts_slices,
                    &ends_slices,
                )
            },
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
        let mut hook = NoopHook;
        self.forward_step2_with_hook(
            input_ids,
            attention_mask,
            param_positions,
            cand_starts,
            cand_ends,
            &mut hook,
        )
    }

    pub fn forward_step2_with_hook<H: ModelHook>(
        &self,
        input_ids: &[Vec<u32>],
        attention_mask: &[Vec<u32>],
        param_positions: &[Vec<i64>],
        cand_starts: &[Vec<Vec<i64>>],
        cand_ends: &[Vec<Vec<i64>>],
        hook: &mut H,
    ) -> Result<Step2Output> {
        let t_enc = Instant::now();
        let h = self.encode_with_hook(input_ids, attention_mask, "step2", hook)?;
        if hook.sync_per_op() {
            self.device.synchronize()?;
        }
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let row_lens: Vec<usize> = input_ids.iter().map(|r| r.len()).collect();
        let (span_logits, heads_ms) = self.score_pointer_from_hidden_with_hook(
            &h,
            &row_lens,
            param_positions,
            cand_starts,
            cand_ends,
            hook,
        )?;

        Ok(Step2Output {
            span_logits,
            enc_ms,
            heads_ms,
        })
    }

    /// Scores `PointerHead` directly from precomputed hidden states `h: (B, L, d)` without re-encoding.
    pub fn forward_pointer_from_hidden_with_hook<H: ModelHook>(
        &self,
        h: &Tensor,
        param_positions: &[Vec<i64>],
        cand_starts: &[Vec<Vec<i64>>],
        cand_ends: &[Vec<Vec<i64>>],
        hook: &mut H,
    ) -> Result<(Vec<Vec<Vec<f32>>>, f64)> {
        let (b, seq_len, _) = h.dims3()?;
        let row_lens = vec![seq_len; b];
        self.score_pointer_from_hidden_with_hook(
            h,
            &row_lens,
            param_positions,
            cand_starts,
            cand_ends,
            hook,
        )
    }

    fn score_pointer_from_hidden_with_hook<H: ModelHook>(
        &self,
        h: &Tensor,
        row_lens: &[usize],
        param_positions: &[Vec<i64>],
        cand_starts: &[Vec<Vec<i64>>],
        cand_ends: &[Vec<Vec<i64>>],
        hook: &mut H,
    ) -> Result<(Vec<Vec<Vec<f32>>>, f64)> {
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
            return Ok((vec![vec![vec![]; k]; b], heads_ms));
        }

        let param_slices: Vec<&[i64]> = param_positions.iter().map(|r| r.as_slice()).collect();
        let starts_slices: Vec<&[Vec<i64>]> = cand_starts.iter().map(|r| r.as_slice()).collect();
        let ends_slices: Vec<&[Vec<i64>]> = cand_ends.iter().map(|r| r.as_slice()).collect();
        let total_k: usize = param_slices.iter().map(|s| s.len()).sum();
        let span_logits = trace_op(
            hook,
            &self.device,
            "step2",
            None,
            None,
            OpKind::PointerHead,
            vec![b, total_k],
            "f32",
            total_k * 4,
            t_heads,
            || {
                self.pointer_head.score_batch_sparse(
                    h,
                    row_lens,
                    &param_slices,
                    &starts_slices,
                    &ends_slices,
                )
            },
        )?;
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
        Ok((span_logits, heads_ms))
    }

    /// v4.1 Prefix-Causal prefill: encodes `prefix_ids` `(P)` and returns `(H_prefix, PrefixKvCache)`.
    pub fn encode_prefix_modernbert(&self, prefix_ids: &[u32]) -> Result<(Tensor, PrefixKvCache)> {
        let mut hook = NoopHook;
        let ids_t = Tensor::from_vec(prefix_ids.to_vec(), (1, prefix_ids.len()), &self.device)?;
        match &self.encoder {
            BackboneEncoder::ModernBert(enc) => enc.forward_prefix_with_hook(&ids_t, "prefill", &mut hook),
            BackboneEncoder::UltraBert(enc) => enc.forward_prefix_with_hook(&ids_t, "prefill", &mut hook),
            BackboneEncoder::T5Gemma2(_) => candle_core::bail!(
                "prefix-causal KV prefill is not yet implemented for T5Gemma2Encoder"
            ),
        }
    }

    /// v4.1 Prefix-Causal cached suffix pass: encodes `suffix_ids` `(S)` attending to `kv`.
    pub fn encode_suffix_with_kv_modernbert(
        &self,
        suffix_ids: &[u32],
        kv: &PrefixKvCache,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        let ids_t = Tensor::from_vec(suffix_ids.to_vec(), (1, suffix_ids.len()), &self.device)?;
        match &self.encoder {
            BackboneEncoder::ModernBert(enc) => {
                enc.forward_suffix_with_kv_hook(&ids_t, kv, "kv_suffix", &mut hook)
            }
            BackboneEncoder::UltraBert(enc) => {
                enc.forward_suffix_with_kv_hook(&ids_t, kv, "kv_suffix", &mut hook)
            }
            BackboneEncoder::T5Gemma2(_) => candle_core::bail!(
                "prefix-causal KV suffix is not yet implemented for T5Gemma2Encoder"
            ),
        }
    }

    /// v4.1 Prefix-Causal uncached block-causal reference pass over `full_ids` `(P+S)`.
    pub fn encode_block_causal_modernbert(
        &self,
        full_ids: &[u32],
        prefix_len: usize,
    ) -> Result<Tensor> {
        let mut hook = NoopHook;
        let ids_t = Tensor::from_vec(full_ids.to_vec(), (1, full_ids.len()), &self.device)?;
        match &self.encoder {
            BackboneEncoder::ModernBert(enc) => {
                enc.forward_block_causal_with_hook(&ids_t, prefix_len, "block_causal", &mut hook)
            }
            BackboneEncoder::UltraBert(enc) => {
                enc.forward_block_causal_with_hook(&ids_t, prefix_len, "block_causal", &mut hook)
            }
            BackboneEncoder::T5Gemma2(_) => candle_core::bail!(
                "prefix-causal block-causal pass is not yet implemented for T5Gemma2Encoder"
            ),
        }
    }

    /// Encode `(prefix_ids || suffix_ids)` using the engine's `PrefixKvPool` keyed by `(schema_digest, dtype)`.
    ///
    /// Returns `(H_full [1, P+S, d], cache_hit)`: on miss, prefill computes `(H_prefix, PrefixKvCache)`
    /// and inserts it into `kv_pool`; on hit with matching `prefix_len`, only `suffix_ids` runs.
    pub fn encode_with_prefix_cache_modernbert(
        &self,
        schema_digest: u64,
        prefix_ids: &[u32],
        suffix_ids: &[u32],
    ) -> Result<(Tensor, bool)> {
        if let Some(kv) = self.kv_pool.get(schema_digest, self.backbone_dtype) {
            if kv.prefix_len == prefix_ids.len() {
                if let Some(ref h_prefix) = kv.h_prefix {
                    let h_suffix = self.encode_suffix_with_kv_modernbert(suffix_ids, &kv)?;
                    let h_full = Tensor::cat(&[h_prefix, &h_suffix], 1)?.contiguous()?;
                    return Ok((h_full, true));
                }
            }
        }
        let (h_prefix, kv) = self.encode_prefix_modernbert(prefix_ids)?;
        let kv_arc = Arc::new(kv);
        self.kv_pool.insert(schema_digest, Arc::clone(&kv_arc));
        let h_suffix = self.encode_suffix_with_kv_modernbert(suffix_ids, &kv_arc)?;
        let h_full = Tensor::cat(&[&h_prefix, &h_suffix], 1)?.contiguous()?;
        Ok((h_full, false))
    }

    /// Runs Step-1 encoding via `PrefixKvPool` (v4.1 prefix-causal ModernBERT) and scores `ToolHead`.
    /// Returns `(Step1Output, h_full, cache_hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step1_with_prefix_cache_and_hook<H: ModelHook>(
        &self,
        schema_digest: u64,
        prefix_ids: &[u32],
        suffix_ids: &[u32],
        tool_positions: &[Vec<i64>],
        cls_positions: Option<&[i64]>,
        hook: &mut H,
    ) -> Result<(Step1Output, Tensor, bool)> {
        let t_enc = Instant::now();
        let (h, cache_hit) =
            self.encode_with_prefix_cache_modernbert(schema_digest, prefix_ids, suffix_ids)?;
        if hook.sync_per_op() {
            self.device.synchronize()?;
        }
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_heads = Instant::now();
        let total_len = prefix_ids.len() + suffix_ids.len();
        let row_lens = vec![total_len];
        let tool_slices: Vec<&[i64]> = tool_positions.iter().map(|r| r.as_slice()).collect();
        let default_cls;
        let cls_slice: &[i64] = match cls_positions {
            Some(cp) => cp,
            None => {
                default_cls = vec![0i64];
                &default_cls
            }
        };
        let total_t: usize = tool_slices.iter().map(|s| s.len()).sum();
        let tool_logits = trace_op(
            hook,
            &self.device,
            "step1",
            None,
            None,
            OpKind::ToolHead,
            vec![1, total_t],
            "f32",
            total_t * 4,
            t_heads,
            || self.tool_head.forward_flat(&h, &row_lens, &tool_slices, cls_slice),
        )?;
        let heads_ms = t_heads.elapsed().as_secs_f64() * 1000.0;
        Ok((
            Step1Output {
                tool_logits,
                enc_ms,
                heads_ms,
            },
            h,
            cache_hit,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    #[test]
    fn test_engine_prefix_kv_pool_round_trip() -> anyhow::Result<()> {
        let dev = Device::Cpu;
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
        let enc = ModernBertEncoder::load(vb.clone(), cfg_json)?;
        let tool_head = ToolHead::load(vb.pp("tool_head"), 32)?;
        let pointer_head = LeanPointerHead::load(vb.pp("pointer_head"), 32, 16, 8)?;
        let resolve_cfg: ResolveConfig = serde_json::from_str("{}")?;
        let engine = SpanCallEngine::from_parts(
            resolve_cfg,
            dev,
            DType::F32,
            BackboneEncoder::ModernBert(enc),
            tool_head,
            pointer_head,
        );

        let prefix: Vec<u32> = (1..=20u32).collect();
        let suffix: Vec<u32> = (40..50u32).collect();
        let mut full = prefix.clone();
        full.extend_from_slice(&suffix);

        let ref_h = engine
            .encode_block_causal_modernbert(&full, prefix.len())?
            .to_vec3::<f32>()?;

        let (miss_h, hit1) = engine.encode_with_prefix_cache_modernbert(0xBEEF, &prefix, &suffix)?;
        assert!(!hit1);
        let (hit_h, hit2) = engine.encode_with_prefix_cache_modernbert(0xBEEF, &prefix, &suffix)?;
        assert!(hit2);

        let (hits, misses, evictions, used_bytes) = engine.kv_pool.stats();
        assert_eq!((hits, misses, evictions), (1, 1, 0));
        assert!(used_bytes > 0);

        let miss_v = miss_h.to_vec3::<f32>()?;
        let hit_v = hit_h.to_vec3::<f32>()?;
        let mut max_abs = 0.0_f32;
        for ti in 0..full.len() {
            for di in 0..32 {
                max_abs = max_abs
                    .max((miss_v[0][ti][di] - ref_h[0][ti][di]).abs())
                    .max((hit_v[0][ti][di] - ref_h[0][ti][di]).abs());
            }
        }
        assert!(
            max_abs < 1e-4,
            "PrefixKvPool output drifted from block-causal ref: max_abs={max_abs}"
        );
        Ok(())
    }

    #[test]
    fn test_engine_prefix_kv_pool_round_trip_ultrabert() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let cfg_json = r#"{
            "vocab_size": 128,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "attention_windows": [8, 8, null],
            "rope_theta": [10000.0, 10000.0, 2560000.0]
        }"#;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let enc = UltraBertEncoder::load(vb.clone(), cfg_json)?;
        let tool_head = ToolHead::load(vb.pp("tool_head"), 32)?;
        let pointer_head = LeanPointerHead::load(vb.pp("pointer_head"), 32, 16, 8)?;
        let resolve_cfg: ResolveConfig = serde_json::from_str("{}")?;
        let engine = SpanCallEngine::from_parts(
            resolve_cfg,
            dev,
            DType::F32,
            BackboneEncoder::UltraBert(enc),
            tool_head,
            pointer_head,
        );

        let prefix: Vec<u32> = (1..=20u32).collect();
        let suffix: Vec<u32> = (40..50u32).collect();
        let mut full = prefix.clone();
        full.extend_from_slice(&suffix);

        let ref_h = engine
            .encode_block_causal_modernbert(&full, prefix.len())?
            .to_vec3::<f32>()?;

        let (miss_h, hit1) = engine.encode_with_prefix_cache_modernbert(0xCAFE, &prefix, &suffix)?;
        assert!(!hit1);
        let (hit_h, hit2) = engine.encode_with_prefix_cache_modernbert(0xCAFE, &prefix, &suffix)?;
        assert!(hit2);

        let (hits, misses, evictions, used_bytes) = engine.kv_pool.stats();
        assert_eq!((hits, misses, evictions), (1, 1, 0));
        assert!(used_bytes > 0);

        let miss_v = miss_h.to_vec3::<f32>()?;
        let hit_v = hit_h.to_vec3::<f32>()?;
        let mut max_abs = 0.0_f32;
        for ti in 0..full.len() {
            for di in 0..32 {
                max_abs = max_abs
                    .max((miss_v[0][ti][di] - ref_h[0][ti][di]).abs())
                    .max((hit_v[0][ti][di] - ref_h[0][ti][di]).abs());
            }
        }
        assert!(
            max_abs < 1e-4,
            "UltraBERT PrefixKvPool output drifted from block-causal ref: max_abs={max_abs}"
        );
        Ok(())
    }
}
