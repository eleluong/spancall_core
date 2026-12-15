use std::collections::{HashMap, HashSet};
use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{embedding, linear_b, Embedding, Linear, VarBuilder};
use rayon::prelude::*;
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::config::ComputeType;

/// Symmetric per-row INT8 weight matrix (`W_q[n, k] = round(w_scale[n] * W[n, k])`).
#[derive(Debug, Clone)]
pub struct Int8Weight {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub out_features: usize,
    pub in_features: usize,
}

impl Int8Weight {
    pub fn from_f32_slice(weights: &[f32], out_features: usize, in_features: usize) -> Self {
        assert_eq!(weights.len(), out_features * in_features);
        let mut data = vec![0i8; out_features * in_features];
        let mut scales = vec![1.0f32; out_features];
        for n in 0..out_features {
            let row = &weights[n * in_features..(n + 1) * in_features];
            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs > 1e-8 { 127.0 / max_abs } else { 1.0 };
            scales[n] = scale;
            let dst = &mut data[n * in_features..(n + 1) * in_features];
            for k in 0..in_features {
                dst[k] = (row[k] * scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self {
            data,
            scales,
            out_features,
            in_features,
        }
    }

    pub fn to_dense_f32_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_features * self.in_features];
        for n in 0..self.out_features {
            let inv_scale = 1.0 / self.scales[n].max(1e-12);
            let src = &self.data[n * self.in_features..(n + 1) * self.in_features];
            let dst = &mut out[n * self.in_features..(n + 1) * self.in_features];
            for k in 0..self.in_features {
                dst[k] = (src[k] as f32) * inv_scale;
            }
        }
        out
    }

    /// Expand INT8 weight into a dense Candle `Tensor` on `device` in `dtype` (used for Metal FP16 expand-on-load).
    pub fn to_tensor(&self, dtype: DType, device: &Device) -> Result<Tensor> {
        let f32_vals = self.to_dense_f32_vec();
        let t = Tensor::from_vec(f32_vals, (self.out_features, self.in_features), device)?;
        if dtype != DType::F32 {
            t.to_dtype(dtype)
        } else {
            Ok(t)
        }
    }
}

/// CPU W8A8 Linear layer: dynamic per-row activation quantization + Rayon `i8*i8 -> i32` dot products.
#[derive(Debug, Clone)]
pub struct Int8CpuLinear {
    pub weight: Int8Weight,
    pub bias: Option<Vec<f32>>,
    pub out_dtype: DType,
}

impl Int8CpuLinear {
    pub fn new(weight: Int8Weight, bias: Option<Vec<f32>>, out_dtype: DType) -> Self {
        Self {
            weight,
            bias,
            out_dtype,
        }
    }
}

#[inline]
fn dot_i8_acc_i32(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len();
    let chunks = n / 8;
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    for c in 0..chunks {
        let base = c * 8;
        s0 += (a[base] as i32) * (b[base] as i32) + (a[base + 1] as i32) * (b[base + 1] as i32);
        s1 += (a[base + 2] as i32) * (b[base + 2] as i32)
            + (a[base + 3] as i32) * (b[base + 3] as i32);
        s2 += (a[base + 4] as i32) * (b[base + 4] as i32)
            + (a[base + 5] as i32) * (b[base + 5] as i32);
        s3 += (a[base + 6] as i32) * (b[base + 6] as i32)
            + (a[base + 7] as i32) * (b[base + 7] as i32);
    }
    let mut sum = s0 + s1 + s2 + s3;
    for i in (chunks * 8)..n {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

impl Module for Int8CpuLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig_dims = xs.dims().to_vec();
        let orig_dtype = xs.dtype();
        let dev = xs.device();
        let k_dim = *orig_dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("Int8CpuLinear expects rank >= 1".into()))?;
        if k_dim != self.weight.in_features {
            candle_core::bail!(
                "Int8CpuLinear shape mismatch: got K={k_dim}, expected {}",
                self.weight.in_features
            );
        }
        let m_dim: usize = orig_dims[..orig_dims.len() - 1].iter().product();
        let x_f32 = xs
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((m_dim, k_dim))?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let n_dim = self.weight.out_features;
        let w_data = &self.weight.data;
        let w_scales = &self.weight.scales;
        let bias = self.bias.as_deref();

        // Quantize activation rows & compute W8A8 GEMM in parallel across rows.
        let mut out_f32 = vec![0.0f32; m_dim * n_dim];
        out_f32
            .par_chunks_mut(n_dim)
            .enumerate()
            .for_each(|(m, out_row)| {
                let x_row = &x_f32[m * k_dim..(m + 1) * k_dim];
                let max_abs = x_row.iter().fold(0.0f32, |mx, &v| mx.max(v.abs()));
                let a_scale = if max_abs > 1e-8 { 127.0 / max_abs } else { 1.0 };
                let inv_a = 1.0 / a_scale;
                let mut x_q = vec![0i8; k_dim];
                for k in 0..k_dim {
                    x_q[k] = (x_row[k] * a_scale).round().clamp(-127.0, 127.0) as i8;
                }
                for n in 0..n_dim {
                    let w_row = &w_data[n * k_dim..(n + 1) * k_dim];
                    let acc = dot_i8_acc_i32(&x_q, w_row);
                    let mut val = (acc as f32) * inv_a / w_scales[n].max(1e-12);
                    if let Some(b) = bias {
                        val += b[n];
                    }
                    out_row[n] = val;
                }
            });

        let mut new_dims = orig_dims;
        *new_dims.last_mut().unwrap() = n_dim;
        let t = Tensor::from_vec(out_f32, new_dims, dev)?;
        if orig_dtype != DType::F32 {
            t.to_dtype(orig_dtype)
        } else {
            Ok(t)
        }
    }
}

/// Pluggable Linear layer: dense Candle `Linear`, CPU W8A8 INT8, or CUDA W8A8 INT8.
pub enum LinearLayer {
    Dense(Linear),
    Int8Cpu(Int8CpuLinear),
    #[cfg(feature = "cuda")]
    Int8Cuda(crate::cuda_int8::CudaInt8Linear),
}

impl Module for LinearLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => l.forward(xs),
            Self::Int8Cpu(l) => l.forward(xs),
            #[cfg(feature = "cuda")]
            Self::Int8Cuda(l) => l.forward(xs),
        }
    }
}

/// Symmetric per-row INT8 embedding table (`[vocab_size, hidden_size]`).
/// Shrinks 50k × 1024 vocab table from ~205 MB (F32) to ~51 MB (I8) and dequantizes only gathered rows.
#[derive(Debug, Clone)]
pub struct Int8Embedding {
    pub weight: Int8Weight,
    pub out_dtype: DType,
    pub device: Device,
}

impl Int8Embedding {
    pub fn forward(&self, indexes: &Tensor) -> Result<Tensor> {
        let dims = indexes.dims().to_vec();
        let flat_ids = indexes
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let d = self.weight.in_features;
        let v = self.weight.out_features;
        let mut out = vec![0.0f32; flat_ids.len() * d];
        for (row_idx, &tok) in flat_ids.iter().enumerate() {
            let tid = (tok as usize).min(v.saturating_sub(1));
            let inv_scale = 1.0 / self.weight.scales[tid].max(1e-12);
            let src = &self.weight.data[tid * d..(tid + 1) * d];
            let dst = &mut out[row_idx * d..(row_idx + 1) * d];
            for k in 0..d {
                dst[k] = (src[k] as f32) * inv_scale;
            }
        }
        let mut out_dims = dims;
        out_dims.push(d);
        let t = Tensor::from_vec(out, out_dims, &self.device)?;
        if self.out_dtype != DType::F32 {
            t.to_dtype(self.out_dtype)
        } else {
            Ok(t)
        }
    }
}

pub enum EmbeddingLayer {
    Dense(Embedding),
    Int8(Int8Embedding),
}

impl Module for EmbeddingLayer {
    fn forward(&self, indexes: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(e) => e.forward(indexes),
            Self::Int8(e) => e.forward(indexes),
        }
    }
}

/// Reader over raw `safetensors` bytes for loading `I8` weights + `F32` `weight_scale` tensors
/// (bypassing `candle_core::DType`, which has no `I8` variant in 0.9).
pub struct QuantBundleContext {
    raw_bytes: Vec<u8>,
    pub compute_type: ComputeType,
    pub fp16_layers: HashSet<usize>,
    pub device: Device,
}

impl QuantBundleContext {
    pub fn from_file(
        safetensors_path: impl AsRef<Path>,
        compute_type: ComputeType,
        fp16_layers: &[usize],
        device: Device,
    ) -> anyhow::Result<Self> {
        let raw_bytes = std::fs::read(safetensors_path.as_ref())?;
        Ok(Self {
            raw_bytes,
            compute_type,
            fp16_layers: fp16_layers.iter().copied().collect(),
            device,
        })
    }

    pub fn from_bytes(
        raw_bytes: Vec<u8>,
        compute_type: ComputeType,
        fp16_layers: &[usize],
        device: Device,
    ) -> Self {
        Self {
            raw_bytes,
            compute_type,
            fp16_layers: fp16_layers.iter().copied().collect(),
            device,
        }
    }

    pub fn is_layer_dense_override(&self, layer_idx: Option<usize>) -> bool {
        layer_idx.map(|i| self.fp16_layers.contains(&i)).unwrap_or(false)
    }

    pub fn bundle_has_int8(&self) -> anyhow::Result<bool> {
        if self.raw_bytes.is_empty() {
            return Ok(false);
        }
        let st = SafeTensors::deserialize(&self.raw_bytes)?;
        Ok(st
            .tensors()
            .into_iter()
            .any(|(_, view)| view.dtype() == StDtype::I8))
    }

    pub fn try_read_int8_weight(&self, weight_key: &str) -> anyhow::Result<Option<Int8Weight>> {
        if self.raw_bytes.is_empty() {
            return Ok(None);
        }
        let st = SafeTensors::deserialize(&self.raw_bytes)?;
        let Ok(w_view) = st.tensor(weight_key) else {
            return Ok(None);
        };
        if w_view.dtype() != StDtype::I8 {
            return Ok(None);
        }
        let shape = w_view.shape();
        if shape.len() != 2 {
            anyhow::bail!("Expected 2D weight for {weight_key}, got {:?}", shape);
        }
        let (out_features, in_features) = (shape[0], shape[1]);
        let scale_key = format!("{weight_key}_scale");
        let s_view = st
            .tensor(&scale_key)
            .map_err(|_| anyhow::anyhow!("Missing scale tensor {scale_key} for INT8 {weight_key}"))?;
        if s_view.dtype() != StDtype::F32 {
            anyhow::bail!("Expected F32 scale for {scale_key}, got {:?}", s_view.dtype());
        }
        let data: Vec<i8> = w_view.data().iter().map(|&b| b as i8).collect();
        let scales = bytes_to_f32_vec(s_view.data())?;
        if scales.len() != out_features {
            anyhow::bail!(
                "Scale length mismatch for {scale_key}: {} vs {out_features}",
                scales.len()
            );
        }
        Ok(Some(Int8Weight {
            data,
            scales,
            out_features,
            in_features,
        }))
    }

    pub fn load_linear(
        &self,
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: VarBuilder,
        full_prefix: &str,
        layer_idx: Option<usize>,
    ) -> anyhow::Result<LinearLayer> {
        let weight_key = format!("{full_prefix}.weight");
        let dense_override = self.is_layer_dense_override(layer_idx);
        if let Some(i8_w) = self.try_read_int8_weight(&weight_key)? {
            let bias_vec = if bias {
                let b_t = vb.get(out_dim, "bias")?;
                Some(b_t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
            } else {
                None
            };
            // Implicit conversion: expand to dense F16/F32 if ComputeType is non-int8 or layer is in fp16_layers.
            if dense_override || !self.compute_type.is_int8() {
                let target_dt = if self.device.is_cpu() {
                    DType::F32
                } else {
                    self.compute_type.output_dtype()
                };
                let w_t = i8_w.to_tensor(target_dt, &self.device)?;
                let b_t = if bias {
                    Some(vb.get(out_dim, "bias")?.to_dtype(target_dt)?)
                } else {
                    None
                };
                return Ok(LinearLayer::Dense(Linear::new(w_t, b_t)));
            }
            #[cfg(feature = "cuda")]
            if self.device.is_cuda() {
                let cuda_lin = crate::cuda_int8::CudaInt8Linear::new(
                    i8_w,
                    bias_vec,
                    self.compute_type.output_dtype(),
                    &self.device,
                )?;
                return Ok(LinearLayer::Int8Cuda(cuda_lin));
            }
            return Ok(LinearLayer::Int8Cpu(Int8CpuLinear::new(
                i8_w,
                bias_vec,
                self.compute_type.output_dtype(),
            )));
        }

        // Dense tensor in safetensors: optionally quantize on model loading if compute_type is int8!
        let lin = linear_b(in_dim, out_dim, bias, vb.clone())?;
        if self.compute_type.is_int8() && !dense_override {
            let w_f32 = lin
                .weight()
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let i8_w = Int8Weight::from_f32_slice(&w_f32, out_dim, in_dim);
            let bias_vec = if let Some(b) = lin.bias() {
                Some(b.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
            } else {
                None
            };
            #[cfg(feature = "cuda")]
            if self.device.is_cuda() {
                let cuda_lin = crate::cuda_int8::CudaInt8Linear::new(
                    i8_w,
                    bias_vec,
                    self.compute_type.output_dtype(),
                    &self.device,
                )?;
                return Ok(LinearLayer::Int8Cuda(cuda_lin));
            }
            return Ok(LinearLayer::Int8Cpu(Int8CpuLinear::new(
                i8_w,
                bias_vec,
                self.compute_type.output_dtype(),
            )));
        }
        Ok(LinearLayer::Dense(lin))
    }

    pub fn load_embedding(
        &self,
        vocab_size: usize,
        hidden_size: usize,
        vb: VarBuilder,
        full_prefix: &str,
    ) -> anyhow::Result<EmbeddingLayer> {
        let weight_key = format!("{full_prefix}.weight");
        let out_dt = if self.device.is_cpu() {
            DType::F32
        } else {
            self.compute_type.output_dtype()
        };
        if let Some(i8_w) = self.try_read_int8_weight(&weight_key)? {
            // Keep INT8 compact gather on CPU; on GPU (CUDA/Metal), expand to dense out_dt on load
            // so embedding lookup stays 100% on-device with zero CPU roundtrips.
            if !self.compute_type.is_int8() || !self.device.is_cpu() {
                let w_t = i8_w.to_tensor(out_dt, &self.device)?;
                return Ok(EmbeddingLayer::Dense(Embedding::new(w_t, hidden_size)));
            }
            return Ok(EmbeddingLayer::Int8(Int8Embedding {
                weight: i8_w,
                out_dtype: out_dt,
                device: self.device.clone(),
            }));
        }
        let emb = embedding(vocab_size, hidden_size, vb)?;
        if self.compute_type.is_int8() && self.device.is_cpu() {
            let w_f32 = emb
                .embeddings()
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let i8_w = Int8Weight::from_f32_slice(&w_f32, vocab_size, hidden_size);
            return Ok(EmbeddingLayer::Int8(Int8Embedding {
                weight: i8_w,
                out_dtype: out_dt,
                device: self.device.clone(),
            }));
        }
        Ok(EmbeddingLayer::Dense(emb))
    }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        anyhow::bail!("F32 byte slice length {} not divisible by 4", bytes.len());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Inspect a safetensors file to detect if any backbone weight is stored as `I8`.
pub fn safetensors_has_int8(path: impl AsRef<Path>) -> anyhow::Result<bool> {
    let raw = std::fs::read(path.as_ref())?;
    let st = SafeTensors::deserialize(&raw)?;
    Ok(st
        .tensors()
        .into_iter()
        .any(|(_, v)| v.dtype() == StDtype::I8))
}

/// Helper to build a serialized in-memory safetensors buffer (used in unit tests).
pub fn serialize_test_int8_safetensors(
    tensors: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)>,
) -> anyhow::Result<Vec<u8>> {
    use safetensors::tensor::TensorView;
    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(tensors.len());
    let owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(k, (dt, sh, b))| (k, dt, sh, b))
        .collect();
    for (k, dt, sh, b) in &owned {
        views.push((k.clone(), TensorView::new(*dt, sh.clone(), b)?));
    }
    Ok(safetensors::tensor::serialize(views, None)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int8_cpu_linear_matches_dense_f32() -> anyhow::Result<()> {
        let m = 4;
        let k = 32;
        let n = 16;
        let w: Vec<f32> = (0..(n * k))
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 23 + 3) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.08).collect();

        let w_t = Tensor::from_vec(w.clone(), (n, k), &Device::Cpu)?;
        let b_t = Tensor::from_vec(bias.clone(), n, &Device::Cpu)?;
        let dense = Linear::new(w_t, Some(b_t));

        let i8_w = Int8Weight::from_f32_slice(&w, n, k);
        let q_lin = Int8CpuLinear::new(i8_w, Some(bias), DType::F32);

        let x_t = Tensor::from_vec(x, (1, m, k), &Device::Cpu)?;
        let y_dense = dense.forward(&x_t)?;
        let y_quant = q_lin.forward(&x_t)?;
        let diff = (y_dense - y_quant)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 0.05, "Int8CpuLinear drift too large: {diff}");
        Ok(())
    }

    #[test]
    fn test_int8_embedding_matches_dense() -> anyhow::Result<()> {
        let v = 16;
        let d = 16;
        let w: Vec<f32> = (0..(v * d))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.04)
            .collect();
        let w_t = Tensor::from_vec(w.clone(), (v, d), &Device::Cpu)?;
        let dense = Embedding::new(w_t, d);
        let quant = Int8Embedding {
            weight: Int8Weight::from_f32_slice(&w, v, d),
            out_dtype: DType::F32,
            device: Device::Cpu,
        };
        let ids = Tensor::new(&[[1u32, 5, 11, 0]], &Device::Cpu)?;
        let diff = (dense.forward(&ids)? - quant.forward(&ids)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 0.01, "Int8Embedding drift: {diff}");
        Ok(())
    }

    #[test]
    fn test_modernbert_int8_safetensors_bundle_and_fp16_layers() -> anyhow::Result<()> {
        use crate::hooks::ParityTapCollector;
        use crate::modernbert::ModernBertEncoder;
        use candle_nn::VarMap;

        let dev = Device::Cpu;
        let cfg = r#"{
            "vocab_size": 32,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "local_attention": 8,
            "global_attn_every_n_layers": 2
        }"#;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let _ = ModernBertEncoder::load(vb.clone(), cfg)?;

        // Populate deterministic weights and export both dense and INT8 safetensors buffers.
        let mut raw_tensors: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let n = var.elem_count();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 17 + name.len() * 11) % 31) as f32 - 15.0) * 0.03)
                .collect();
            var.set(&Tensor::from_vec(vals.clone(), var.shape(), &dev)?)?;
            let dims = var.dims().to_vec();
            let full_key = name.clone();
            let is_quantizable = dims.len() == 2
                && (full_key.contains(".attn.") || full_key.contains(".mlp.") || full_key.contains("tok_embeddings"));
            if is_quantizable {
                let qw = Int8Weight::from_f32_slice(&vals, dims[0], dims[1]);
                let i8_bytes: Vec<u8> = qw.data.iter().map(|&v| v as u8).collect();
                let sc_bytes: Vec<u8> = qw.scales.iter().flat_map(|f| f.to_le_bytes()).collect();
                raw_tensors.insert(full_key.clone(), (StDtype::I8, dims, i8_bytes));
                raw_tensors.insert(format!("{full_key}_scale"), (StDtype::F32, vec![qw.out_features], sc_bytes));
            } else {
                let f_bytes: Vec<u8> = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
                raw_tensors.insert(full_key, (StDtype::F32, dims, f_bytes));
            }
        }
        let st_bytes = serialize_test_int8_safetensors(raw_tensors)?;
        let fp32_enc = ModernBertEncoder::load(vb, cfg)?;

        let qctx = QuantBundleContext::from_bytes(st_bytes, ComputeType::Int8Float32, &[0], dev.clone());
        assert!(qctx.bundle_has_int8()?);
        let vb_st = VarBuilder::from_buffered_safetensors(qctx.raw_bytes.clone(), DType::F32, &dev)?;
        let int8_enc = ModernBertEncoder::load_with_quant(vb_st, cfg, Some(&qctx))?;

        let ids = Tensor::new(&[[1u32, 2, 3, 4, 5, 6]], &dev)?;
        let mask = Tensor::ones((1, 6), DType::U32, &dev)?;
        let mut ref_tap = ParityTapCollector::layers_and_final();
        let mut q_tap = ParityTapCollector::layers_and_final();
        let _ = fp32_enc.forward_with_hook(&ids, &mask, false, "step1", &mut ref_tap)?;
        let _ = int8_enc.forward_with_hook(&ids, &mask, false, "step1", &mut q_tap)?;

        let diffs = ref_tap.compare(&q_tap);
        assert_eq!(diffs.len(), 3); // 2 layers + final_norm
        // Layer 0 was in fp16_layers -> only embedding int8 noise (~0.02-0.05) propagates.
        assert!(diffs[0].max_abs_diff < 0.06, "layer 0 dense override diff={}", diffs[0].max_abs_diff);
        assert!(diffs[0].cosine_sim > 0.998, "layer 0 cosine_sim={}", diffs[0].cosine_sim);
        // Layer 1 & final_norm -> high cosine similarity!
        for d in &diffs {
            assert!(d.cosine_sim > 0.99, "cosine_sim too low on {:?}: {}", d.layer_idx, d.cosine_sim);
        }
        Ok(())
    }

    #[test]
    fn test_ultrabert_int8_safetensors_bundle_and_fp16_layers() -> anyhow::Result<()> {
        use crate::hooks::ParityTapCollector;
        use crate::ultrabert::UltraBertEncoder;
        use candle_nn::VarMap;

        let dev = Device::Cpu;
        let cfg = r#"{
            "vocab_size": 32,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "attention_windows": [8, null],
            "rope_theta": [10000.0, 2560000.0]
        }"#;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let _ = UltraBertEncoder::load(vb.clone(), cfg)?;

        let mut raw_tensors: HashMap<String, (StDtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let n = var.elem_count();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 17 + name.len() * 11) % 31) as f32 - 15.0) * 0.03)
                .collect();
            var.set(&Tensor::from_vec(vals.clone(), var.shape(), &dev)?)?;
            let dims = var.dims().to_vec();
            let full_key = name.clone();
            let is_quantizable = dims.len() == 2
                && (full_key.contains(".attn.")
                    || full_key.contains(".self_attn.")
                    || full_key.contains(".mlp.")
                    || full_key.contains("tok_embeddings")
                    || full_key.contains("embed_tokens"));
            if is_quantizable {
                let qw = Int8Weight::from_f32_slice(&vals, dims[0], dims[1]);
                let i8_bytes: Vec<u8> = qw.data.iter().map(|&v| v as u8).collect();
                let sc_bytes: Vec<u8> = qw.scales.iter().flat_map(|f| f.to_le_bytes()).collect();
                raw_tensors.insert(full_key.clone(), (StDtype::I8, dims, i8_bytes));
                raw_tensors.insert(format!("{full_key}_scale"), (StDtype::F32, vec![qw.out_features], sc_bytes));
            } else {
                let f_bytes: Vec<u8> = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
                raw_tensors.insert(full_key, (StDtype::F32, dims, f_bytes));
            }
        }
        let st_bytes = serialize_test_int8_safetensors(raw_tensors)?;
        let fp32_enc = UltraBertEncoder::load(vb, cfg)?;

        let qctx = QuantBundleContext::from_bytes(st_bytes, ComputeType::Int8Float32, &[0], dev.clone());
        assert!(qctx.bundle_has_int8()?);
        let vb_st = VarBuilder::from_buffered_safetensors(qctx.raw_bytes.clone(), DType::F32, &dev)?;
        let int8_enc = UltraBertEncoder::load_with_quant(vb_st, cfg, Some(&qctx))?;

        let ids = Tensor::new(&[[1u32, 2, 3, 4, 5, 6]], &dev)?;
        let mask = Tensor::ones((1, 6), DType::U32, &dev)?;
        let mut ref_tap = ParityTapCollector::layers_and_final();
        let mut q_tap = ParityTapCollector::layers_and_final();
        let _ = fp32_enc.forward_with_hook(&ids, &mask, false, "step1", &mut ref_tap)?;
        let _ = int8_enc.forward_with_hook(&ids, &mask, false, "step1", &mut q_tap)?;

        let diffs = ref_tap.compare(&q_tap);
        assert_eq!(diffs.len(), 3); // 2 layers + final_norm
        assert!(diffs[0].cosine_sim > 0.998, "ultrabert layer 0 cosine_sim={}", diffs[0].cosine_sim);
        for d in &diffs {
            assert!(d.cosine_sim > 0.99, "ultrabert cosine_sim too low on {:?}: {}", d.layer_idx, d.cosine_sim);
        }
        Ok(())
    }
}
