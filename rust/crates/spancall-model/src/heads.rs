use std::collections::HashMap;

use candle_core::{DType, IndexOp, Result, Tensor};
use candle_nn::{embedding, layer_norm, linear, Embedding, LayerNorm, Linear, Module, VarBuilder};

/// H1 — Scores candidate `<|tool|>` anchors over `[H_tau_t; H_CLS]`.
///
/// Mirrors `spancall/model/heads.py::ToolHead`:
///   `mlp.0`: Linear(2 * d, d)
///   `GELU`
///   `mlp.2`: Linear(d, 1)
///
/// Executes strictly in `DType::F32` and calls `.contiguous()` before every
/// linear projection (Metal safety: candle#3138).
pub struct ToolHead {
    fc1: Linear,
    fc2: Linear,
    pub hidden_dim: usize,
}

impl ToolHead {
    pub fn load(vb: VarBuilder, hidden_dim: usize) -> Result<Self> {
        let mlp = vb.pp("mlp");
        let fc1 = linear(hidden_dim * 2, hidden_dim, mlp.pp("0"))?;
        let fc2 = linear(hidden_dim, 1, mlp.pp("2"))?;
        Ok(Self {
            fc1,
            fc2,
            hidden_dim,
        })
    }

    /// `tool_token_embeddings`: `[B, T, d]`, `cls_embedding`: `[B, d]` (or `[B, 1, d]`).
    /// Returns `[B, T]` F32 logits.
    pub fn forward(
        &self,
        tool_token_embeddings: &Tensor,
        cls_embedding: Option<&Tensor>,
    ) -> Result<Tensor> {
        let tool_h = tool_token_embeddings.to_dtype(DType::F32)?.contiguous()?;
        let (b, t, d) = tool_h.dims3()?;
        let cls = match cls_embedding {
            Some(c) => {
                let c = c.to_dtype(DType::F32)?;
                if c.rank() == 2 {
                    c.unsqueeze(1)?
                } else {
                    c
                }
            }
            None => tool_h.mean_keepdim(1)?,
        };
        let cls = cls.expand((b, t, d))?.contiguous()?;
        let inp = Tensor::cat(&[&tool_h, &cls], 2)?.contiguous()?;
        let h = self.fc1.forward(&inp)?.gelu_erf()?;
        let logits = self.fc2.forward(&h.contiguous()?)?.squeeze(2)?;
        Ok(logits)
    }

    /// Batched ragged Step-1 forward without per-row GPU syncs or padding.
    ///
    /// Flattens `h` (`[B, max_l, d]`) to `[B * max_l, d]`, gathers all
    /// `Σ T_i` tool anchors and their corresponding CLS anchors in a single
    /// `index_select`, runs `fc1 -> GELU -> fc2` once, and performs a single
    /// D2H transfer.
    pub fn forward_flat(
        &self,
        h: &Tensor,
        row_lens: &[usize],
        tool_positions: &[&[i64]],
        cls_positions: &[i64],
    ) -> Result<Vec<Vec<f32>>> {
        let (b, max_l, d) = h.dims3()?;
        let total_t: usize = tool_positions.iter().map(|p| p.len()).sum();
        if total_t == 0 {
            return Ok(vec![Vec::new(); b]);
        }

        let mut all_idx = Vec::with_capacity(total_t * 2);
        let mut cls_idx = Vec::with_capacity(total_t);
        for bi in 0..b {
            let max_pos = row_lens[bi].saturating_sub(1) as i64;
            let base = (bi * max_l) as u32;
            let cls_flat = base + cls_positions[bi].clamp(0, max_pos) as u32;
            for &pos in tool_positions[bi] {
                all_idx.push(base + pos.clamp(0, max_pos) as u32);
                cls_idx.push(cls_flat);
            }
        }
        all_idx.extend_from_slice(&cls_idx);

        let h_flat = if h.is_contiguous() {
            h.reshape((b * max_l, d))?
        } else {
            h.contiguous()?.reshape((b * max_l, d))?
        };
        let idx_t = Tensor::from_vec(all_idx, total_t * 2, h.device())?;
        let gathered = h_flat
            .index_select(&idx_t, 0)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let tool_h = gathered.narrow(0, 0, total_t)?;
        let cls_h = gathered.narrow(0, total_t, total_t)?;
        let inp = Tensor::cat(&[&tool_h, &cls_h], 1)?.contiguous()?;
        let hidden = self.fc1.forward(&inp)?.gelu_erf()?;
        let logits_flat = self
            .fc2
            .forward(&hidden.contiguous()?)?
            .squeeze(1)?
            .to_vec1::<f32>()?;

        let mut out = Vec::with_capacity(b);
        let mut offset = 0usize;
        for positions in tool_positions {
            let len = positions.len();
            out.push(logits_flat[offset..offset + len].to_vec());
            offset += len;
        }
        Ok(out)
    }
}

/// Lean H3 — Boundary-factorized span pointer strictly over candidate spans.
///
/// Mirrors `spancall/lean/model.py::LeanPointerHead`:
///   `q_k = query_proj(query_norm(H_pi_k))`
///   `K_s = start_proj(H)`, `K_e = end_proj(H)`
///   `M(k, c) = (q_k^T K_{s,i} + q_k^T K_{e,j}) / sqrt(d_h) + width_bias[min(j - i, W_max)]`
///
/// Invalid / `-1`-padded candidate slots are masked to `-1e4`.
pub struct LeanPointerHead {
    query_norm: LayerNorm,
    query_proj: Linear,
    start_proj: Linear,
    end_proj: Linear,
    width_bias: Embedding,
    width_bias_cpu: Vec<f32>,
    pub hidden_dim: usize,
    pub head_dim: usize,
    pub max_span_width: usize,
    scale: f64,
}

impl LeanPointerHead {
    pub fn load(
        vb: VarBuilder,
        hidden_dim: usize,
        head_dim: usize,
        max_span_width: usize,
    ) -> Result<Self> {
        let query_norm = layer_norm(hidden_dim, 1e-5, vb.pp("query_norm"))?;
        let query_proj = linear(hidden_dim, head_dim, vb.pp("query_proj"))?;
        let start_proj = linear(hidden_dim, head_dim, vb.pp("start_proj"))?;
        let end_proj = linear(hidden_dim, head_dim, vb.pp("end_proj"))?;
        let width_bias = embedding(max_span_width + 1, 1, vb.pp("width_bias"))?;
        let width_bias_cpu = width_bias
            .embeddings()
            .to_dtype(DType::F32)?
            .squeeze(1)?
            .to_vec1::<f32>()?;
        Ok(Self {
            query_norm,
            query_proj,
            start_proj,
            end_proj,
            width_bias,
            width_bias_cpu,
            hidden_dim,
            head_dim,
            max_span_width,
            scale: (head_dim as f64).sqrt(),
        })
    }

    /// Computes `[B, K, C]` span logits given:
    /// - `param_token_embeddings`: `[B, K, d]`
    /// - `sequence_embeddings`: `[B, L, d]`
    /// - `cand_starts` / `cand_ends`: `[B, K, C]` I64 tensors (padded with `-1`)
    pub fn forward(
        &self,
        param_token_embeddings: &Tensor,
        sequence_embeddings: &Tensor,
        cand_starts: &Tensor,
        cand_ends: &Tensor,
    ) -> Result<Tensor> {
        let param_h = param_token_embeddings.to_dtype(DType::F32)?.contiguous()?;
        let seq_h = sequence_embeddings.to_dtype(DType::F32)?.contiguous()?;

        let q_normed = self.query_norm.forward(&param_h)?.contiguous()?;
        let q = self.query_proj.forward(&q_normed)?.contiguous()?; // [B, K, d_h]
        let k_s = self.start_proj.forward(&seq_h)?.contiguous()?; // [B, L, d_h]
        let k_e = self.end_proj.forward(&seq_h)?.contiguous()?; // [B, L, d_h]

        let k_s_t = k_s.transpose(1, 2)?.contiguous()?;
        let k_e_t = k_e.transpose(1, 2)?.contiguous()?;

        let start_logits = (q.matmul(&k_s_t)? / self.scale)?; // [B, K, L]
        let end_logits = (q.matmul(&k_e_t)? / self.scale)?; // [B, K, L]

        self.score_candidates(&start_logits, &end_logits, cand_starts, cand_ends)
    }

    pub fn score_candidates(
        &self,
        start_logits: &Tensor,
        end_logits: &Tensor,
        cand_starts: &Tensor,
        cand_ends: &Tensor,
    ) -> Result<Tensor> {
        let (b, k, l) = start_logits.dims3()?;
        let (_, _, c) = cand_starts.dims3()?;
        if c == 0 || l == 0 {
            return Tensor::zeros((b, k, c), DType::F32, start_logits.device());
        }

        let dev = start_logits.device();
        let max_l = (l - 1) as i64;
        let zero = Tensor::zeros_like(cand_starts)?;
        let max_l_t = Tensor::full(max_l, cand_starts.shape(), dev)?;
        let safe_s = cand_starts.maximum(&zero)?.minimum(&max_l_t)?;
        let safe_e = cand_ends.maximum(&zero)?.minimum(&max_l_t)?;

        let safe_s_u32 = safe_s.to_dtype(DType::U32)?;
        let safe_e_u32 = safe_e.to_dtype(DType::U32)?;

        let s_ij = start_logits.gather(&safe_s_u32, 2)?;
        let e_ij = end_logits.gather(&safe_e_u32, 2)?;

        let w_max_t = Tensor::full(self.max_span_width as i64, cand_starts.shape(), dev)?;
        let width = cand_ends
            .sub(cand_starts)?
            .maximum(&zero)?
            .minimum(&w_max_t)?
            .to_dtype(DType::U32)?;
        let r = self.width_bias.forward(&width)?.squeeze(3)?; // [B, K, C]

        let scores = ((s_ij + e_ij)? + r)?;

        // Valid mask: (s >= 0) & (e >= 0) & (s < L) & (e < L)
        let l_t = Tensor::full(l as i64, cand_starts.shape(), dev)?;
        let valid_s0 = cand_starts.ge(&zero)?;
        let valid_e0 = cand_ends.ge(&zero)?;
        let valid_sl = cand_starts.lt(&l_t)?;
        let valid_el = cand_ends.lt(&l_t)?;
        let valid = valid_s0
            .mul(&valid_e0)?
            .mul(&valid_sl)?
            .mul(&valid_el)?;

        let neg_inf = Tensor::full(-1e4_f32, scores.shape(), dev)?;
        valid.where_cond(&scores, &neg_inf)
    }

    /// Sparse, batched Step-2 scoring across ragged rows in a single GPU pass.
    ///
    /// Compared to `forward()` + `score_candidates()`, this:
    /// 1. Gathers only the `Σ K_i` param tokens and `Σ U_s_i` / `Σ U_e_i` unique
    ///    valid candidate boundary positions from `h` (`[B, max_l, d]`) *before*
    ///    casting to `F32` or projecting (`O(U·d·d_h)` instead of `O(L·d·d_h)`).
    /// 2. Runs `query_norm`/`query_proj`/`start_proj`/`end_proj` once across the
    ///    whole batch with zero padding and performs a single D2H transfer.
    /// 3. Computes dot products, width bias (from cached CPU weights), and
    ///    out-of-bounds/`-1` masking in a host Rust loop, replacing ~28 tiny
    ///    GPU kernels and per-row syncs.
    pub fn score_batch_sparse(
        &self,
        h: &Tensor,
        row_lens: &[usize],
        param_positions: &[&[i64]],
        cand_starts: &[&[Vec<i64>]],
        cand_ends: &[&[Vec<i64>]],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let (b, max_l, d) = h.dims3()?;

        struct RowPlan {
            k_offset: usize,
            k_len: usize,
            us_offset: usize,
            us_len: usize,
            ue_offset: usize,
            ue_len: usize,
            l_i: i64,
            start_map: HashMap<i64, usize>,
            end_map: HashMap<i64, usize>,
        }

        let mut flat_param_idx: Vec<u32> = Vec::new();
        let mut flat_start_idx: Vec<u32> = Vec::new();
        let mut flat_end_idx: Vec<u32> = Vec::new();
        let mut plans: Vec<RowPlan> = Vec::with_capacity(b);

        for bi in 0..b {
            let l_i = row_lens[bi];
            let l_i_i64 = l_i as i64;
            let max_pos = l_i.saturating_sub(1) as i64;
            let base = (bi * max_l) as u32;

            let k_offset = flat_param_idx.len();
            let k_len = param_positions[bi].len();
            for &pos in param_positions[bi] {
                flat_param_idx.push(base + pos.clamp(0, max_pos) as u32);
            }

            let us_offset = flat_start_idx.len();
            let ue_offset = flat_end_idx.len();
            let mut start_map: HashMap<i64, usize> = HashMap::new();
            let mut end_map: HashMap<i64, usize> = HashMap::new();

            for k in 0..k_len {
                let starts_k = &cand_starts[bi][k];
                let ends_k = &cand_ends[bi][k];
                for (&s, &e) in starts_k.iter().zip(ends_k.iter()) {
                    if s >= 0 && e >= 0 && s < l_i_i64 && e < l_i_i64 {
                        let next_us = start_map.len();
                        start_map.entry(s).or_insert_with(|| {
                            flat_start_idx.push(base + s as u32);
                            next_us
                        });
                        let next_ue = end_map.len();
                        end_map.entry(e).or_insert_with(|| {
                            flat_end_idx.push(base + e as u32);
                            next_ue
                        });
                    }
                }
            }

            let us_len = start_map.len();
            let ue_len = end_map.len();
            plans.push(RowPlan {
                k_offset,
                k_len,
                us_offset,
                us_len,
                ue_offset,
                ue_len,
                l_i: l_i_i64,
                start_map,
                end_map,
            });
        }

        let total_k = flat_param_idx.len();
        let total_us = flat_start_idx.len();
        let total_ue = flat_end_idx.len();

        // If there are no params or no valid candidate pairs anywhere in the
        // batch, every slot is invalid (-1e4) and no GPU work is needed.
        if total_k == 0 || total_us == 0 || total_ue == 0 {
            return Ok(cand_starts
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|cands| vec![-1e4_f32; cands.len()])
                        .collect()
                })
                .collect());
        }

        let total_idx = total_k + total_us + total_ue;
        let mut all_idx = Vec::with_capacity(total_idx);
        all_idx.extend_from_slice(&flat_param_idx);
        all_idx.extend_from_slice(&flat_start_idx);
        all_idx.extend_from_slice(&flat_end_idx);

        let h_flat = if h.is_contiguous() {
            h.reshape((b * max_l, d))?
        } else {
            h.contiguous()?.reshape((b * max_l, d))?
        };
        let idx_t = Tensor::from_vec(all_idx, total_idx, h.device())?;
        let gathered = h_flat
            .index_select(&idx_t, 0)?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let param_h = gathered.narrow(0, 0, total_k)?.contiguous()?;
        let start_h = gathered.narrow(0, total_k, total_us)?.contiguous()?;
        let end_h = gathered
            .narrow(0, total_k + total_us, total_ue)?
            .contiguous()?;

        let q_normed = self.query_norm.forward(&param_h)?.contiguous()?;
        let q = self.query_proj.forward(&q_normed)?;
        let k_s = self.start_proj.forward(&start_h)?;
        let k_e = self.end_proj.forward(&end_h)?;

        let all_proj = Tensor::cat(&[&q, &k_s, &k_e], 0)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let dh = self.head_dim;
        let q_buf = &all_proj[0..total_k * dh];
        let ks_buf = &all_proj[total_k * dh..(total_k + total_us) * dh];
        let ke_buf = &all_proj[(total_k + total_us) * dh..];
        let inv_scale = 1.0_f32 / (self.scale as f32);

        let mut results: Vec<Vec<Vec<f32>>> = Vec::with_capacity(b);
        let mut s_scores: Vec<f32> = Vec::new();
        let mut e_scores: Vec<f32> = Vec::new();

        for (bi, plan) in plans.iter().enumerate() {
            s_scores.resize(plan.us_len, 0.0);
            e_scores.resize(plan.ue_len, 0.0);

            let mut row_out: Vec<Vec<f32>> = Vec::with_capacity(plan.k_len);
            for k in 0..plan.k_len {
                let starts_k = &cand_starts[bi][k];
                let ends_k = &cand_ends[bi][k];
                let c_len = starts_k.len();
                if c_len == 0 || plan.us_len == 0 || plan.ue_len == 0 {
                    row_out.push(vec![-1e4_f32; c_len]);
                    continue;
                }

                let q_vec = &q_buf[(plan.k_offset + k) * dh..(plan.k_offset + k + 1) * dh];
                for u in 0..plan.us_len {
                    let ks_vec = &ks_buf[(plan.us_offset + u) * dh..(plan.us_offset + u + 1) * dh];
                    s_scores[u] = dot_f32(q_vec, ks_vec) * inv_scale;
                }
                for u in 0..plan.ue_len {
                    let ke_vec = &ke_buf[(plan.ue_offset + u) * dh..(plan.ue_offset + u + 1) * dh];
                    e_scores[u] = dot_f32(q_vec, ke_vec) * inv_scale;
                }

                let mut scores_k = Vec::with_capacity(c_len);
                for (&s, &e) in starts_k.iter().zip(ends_k.iter()) {
                    if s < 0 || e < 0 || s >= plan.l_i || e >= plan.l_i {
                        scores_k.push(-1e4_f32);
                    } else {
                        let su = plan.start_map[&s];
                        let eu = plan.end_map[&e];
                        let w = ((e - s).max(0) as usize).min(self.max_span_width);
                        scores_k.push(s_scores[su] + e_scores[eu] + self.width_bias_cpu[w]);
                    }
                }
                row_out.push(scores_k);
            }
            results.push(row_out);
        }

        Ok(results)
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Gather `[B, N, d]` rows from `[B, L, d]` using `[B, N]` I64 token positions.
pub fn gather_token_embeddings(h: &Tensor, positions: &Tensor) -> Result<Tensor> {
    let (b, l, d) = h.dims3()?;
    let (_, n) = positions.dims2()?;
    let dev = h.device();
    let max_l = (l.saturating_sub(1)) as i64;
    let zero = Tensor::zeros_like(positions)?;
    let max_t = Tensor::full(max_l, positions.shape(), dev)?;
    let clamped = positions.maximum(&zero)?.minimum(&max_t)?.to_dtype(DType::U32)?;
    let idx = clamped.unsqueeze(2)?.expand((b, n, d))?.contiguous()?;
    let gathered = h.contiguous()?.gather(&idx, 1)?;
    Ok(gathered.contiguous()?)
}

/// Extract row 0 `[B, d]` from `[B, L, d]`, contiguous for Metal safety.
pub fn extract_cls_embedding(h: &Tensor, cls_positions: Option<&Tensor>) -> Result<Tensor> {
    match cls_positions {
        Some(pos) => {
            let p2 = if pos.rank() == 1 {
                pos.unsqueeze(1)?
            } else {
                pos.clone()
            };
            gather_token_embeddings(h, &p2)?.squeeze(1)?.contiguous()
        }
        None => h.i((.., 0, ..))?.contiguous(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    #[test]
    fn test_pointer_head_padding_mask() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let head = LeanPointerHead::load(vb.pp("pointer_head"), 8, 4, 4)?;
        let param_h = Tensor::zeros((1, 1, 8), DType::F32, &dev)?;
        let seq_h = Tensor::zeros((1, 5, 8), DType::F32, &dev)?;
        let starts = Tensor::new(&[[[0i64, -1i64]]], &dev)?;
        let ends = Tensor::new(&[[[2i64, -1i64]]], &dev)?;
        let out = head.forward(&param_h, &seq_h, &starts, &ends)?;
        let vals = out.to_vec3::<f32>()?;
        assert!((vals[0][0][1] - (-1e4_f32)).abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn test_tool_head_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let head = ToolHead::load(vb.pp("tool_head"), 8)?;
        let tool_h = Tensor::zeros((1, 3, 8), DType::F32, &dev)?;
        let cls_h = Tensor::zeros((1, 8), DType::F32, &dev)?;
        let out = head.forward(&tool_h, Some(&cls_h))?;
        assert_eq!(out.dims(), &[1, 3]);
        Ok(())
    }

    #[test]
    fn test_tool_head_forward_flat_matches_dense() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let d = 8;
        let head = ToolHead::load(vb.pp("tool_head"), d)?;

        // Populate non-zero deterministic weights.
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let n = var.elem_count();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + name.len() * 13) % 29) as f32 - 14.0) * 0.05)
                .collect();
            var.set(&Tensor::from_vec(vals, var.shape(), &dev)?)?;
        }

        // B = 2, max_l = 6, ragged row_lens = [4, 6], ragged T = [2, 3].
        let h_vals: Vec<f32> = (0..(2 * 6 * d))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let h = Tensor::from_vec(h_vals, (2, 6, d), &dev)?;

        let row_lens = [4usize, 6usize];
        let tp0 = [1i64, 3i64];
        let tp1 = [0i64, 2i64, 5i64];
        let tool_pos: [&[i64]; 2] = [&tp0, &tp1];
        let cls_pos = [0i64, 1i64];

        let flat_out = head.forward_flat(&h, &row_lens, &tool_pos, &cls_pos)?;
        assert_eq!(flat_out.len(), 2);
        assert_eq!(flat_out[0].len(), 2);
        assert_eq!(flat_out[1].len(), 3);

        // Compare each row against the dense reference path.
        for bi in 0..2 {
            let h_row = h.narrow(0, bi, 1)?.narrow(1, 0, row_lens[bi])?;
            let pos_t = Tensor::from_vec(tool_pos[bi].to_vec(), (1, tool_pos[bi].len()), &dev)?;
            let tool_h = gather_token_embeddings(&h_row, &pos_t)?;
            let cls_t = Tensor::from_vec(vec![cls_pos[bi]], 1, &dev)?;
            let cls_h = extract_cls_embedding(&h_row, Some(&cls_t))?;
            let dense = head.forward(&tool_h, Some(&cls_h))?.to_vec2::<f32>()?;
            for (a, b) in flat_out[bi].iter().zip(dense[0].iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "row {bi}: flat={a} vs dense={b}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_pointer_head_sparse_matches_dense() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let d = 8;
        let dh = 4;
        let max_w = 3;
        // Build head first to register variables, then set non-zero weights and reload
        // so `width_bias_cpu` reflects the updated weights.
        let _ = LeanPointerHead::load(vb.pp("pointer_head"), d, dh, max_w)?;
        for (name, var) in varmap.data().lock().unwrap().iter() {
            let n = var.elem_count();
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 41 + name.len() * 19) % 31) as f32 - 15.0) * 0.05)
                .collect();
            var.set(&Tensor::from_vec(vals, var.shape(), &dev)?)?;
        }
        let head = LeanPointerHead::load(vb.pp("pointer_head"), d, dh, max_w)?;

        // B = 3, max_l = 7, ragged row_lens = [5, 7, 4]
        let h_vals: Vec<f32> = (0..(3 * 7 * d))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
            .collect();
        let h = Tensor::from_vec(h_vals, (3, 7, d), &dev)?;

        let row_lens = [5usize, 7usize, 4usize];
        let pp0 = [1i64, 2i64];
        let pp1 = [0i64];
        let pp2 = [1i64];
        let param_pos: [&[i64]; 3] = [&pp0, &pp1, &pp2];

        // Row 0: valid spans, width > max_w, e < s, -1 padding, and s == l_i (5 < max_l=7, must mask!)
        let cs0 = vec![vec![0, 0, 3, -1, 5], vec![1, 2, -1, 0, 4]];
        let ce0 = vec![vec![1, 4, 1, -1, 5], vec![3, 2, -1, 6, 4]];
        // Row 1: valid spans across longer sequence
        let cs1 = vec![vec![1, 2, 0]];
        let ce1 = vec![vec![6, 5, 2]];
        // Row 2: all-invalid row
        let cs2 = vec![vec![-1, 4]];
        let ce2 = vec![vec![-1, 4]];

        let cand_starts: [&[Vec<i64>]; 3] = [&cs0, &cs1, &cs2];
        let cand_ends: [&[Vec<i64>]; 3] = [&ce0, &ce1, &ce2];

        let sparse =
            head.score_batch_sparse(&h, &row_lens, &param_pos, &cand_starts, &cand_ends)?;

        for bi in 0..3 {
            let h_row = h.narrow(0, bi, 1)?.narrow(1, 0, row_lens[bi])?;
            let k = param_pos[bi].len();
            let c = cand_starts[bi][0].len();
            let pos_t = Tensor::from_vec(param_pos[bi].to_vec(), (1, k), &dev)?;
            let param_h = gather_token_embeddings(&h_row, &pos_t)?;
            let flat_s: Vec<i64> = cand_starts[bi].iter().flatten().copied().collect();
            let flat_e: Vec<i64> = cand_ends[bi].iter().flatten().copied().collect();
            let starts_t = Tensor::from_vec(flat_s, (1, k, c), &dev)?;
            let ends_t = Tensor::from_vec(flat_e, (1, k, c), &dev)?;
            let dense = head
                .forward(&param_h, &h_row, &starts_t, &ends_t)?
                .to_vec3::<f32>()?;
            for ki in 0..k {
                for ci in 0..c {
                    let a = sparse[bi][ki][ci];
                    let b = dense[0][ki][ci];
                    assert!(
                        (a - b).abs() < 1e-5,
                        "row {bi} k={ki} c={ci}: sparse={a} vs dense={b}"
                    );
                }
            }
        }
        Ok(())
    }
}
