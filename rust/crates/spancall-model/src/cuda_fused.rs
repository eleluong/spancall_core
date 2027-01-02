//! Fused CUDA NVRTC kernels for ModernBERT (no FlashAttention dependency).
//!
//! All ops execute 100% on-device via `candle_core::CustomOp1` / `CustomOp3`
//! returning `CudaStorage` directly (zero PCIe transfers, zero host syncs):
//! - `fused_rope_split_f16`: splits `[B, L, 3*H*D]` F16 QKV + F32 `(cos, sin)` -> `[3, B, H, L, D]` F16
//! - `fused_banded_attn_f16`: tiled local sliding-window attention (any radius, F32 accumulation, analytic mask)
//! - `fused_scale_mask_softmax_f16`: single-pass F16->F16 scale + analytic mask + F32 softmax
//! - `fused_geglu_f16`: fused `gelu_erf(a) * b` on `[B, L, 2*I]` F16 -> `[B, L, I]` F16

use std::sync::OnceLock;

use candle_core::cuda_backend::cudarc;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Result, Shape,
    Tensor,
};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use half::f16;

const FUSED_MODULE_NAME: &str = "spancall_modernbert_fused_v1";

const FUSED_CUDA_SRC: &str = r#"
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ bool is_masked(
    int q_pos,
    int k_pos,
    int radius,
    int block_p,
    const unsigned int* key_pad_row,
    int k_idx
) {
    if (radius > 0) {
        int diff = q_pos - k_pos;
        if (diff < 0) diff = -diff;
        if (diff > radius) return true;
    }
    if (block_p > 0 && q_pos < block_p && k_pos >= block_p) {
        return true;
    }
    if (key_pad_row != nullptr && key_pad_row[k_idx] == 0U) {
        return true;
    }
    return false;
}

// qkv: [B, L, 3 * H * D] (f16)
// cos, sin: [L, D/2] (f32)
// out: [3, B, H, L, D] (f16)
extern "C" __global__ void rope_split_f16(
    const unsigned short* __restrict__ qkv,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    unsigned short* __restrict__ out,
    int B,
    int L,
    int H,
    int D
) {
    int l = blockIdx.x;
    int bh = blockIdx.y;
    if (l >= L || bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int half_d = D / 2;

    size_t qkv_base = ((size_t)b * (size_t)L + (size_t)l) * (size_t)(3 * H * D);
    size_t q_in_off = qkv_base + (size_t)h * (size_t)D;
    size_t k_in_off = qkv_base + (size_t)(H * D) + (size_t)h * (size_t)D;
    size_t v_in_off = qkv_base + (size_t)(2 * H * D) + (size_t)h * (size_t)D;

    size_t plane = (size_t)B * (size_t)H * (size_t)L * (size_t)D;
    size_t out_off = ((size_t)bh * (size_t)L + (size_t)l) * (size_t)D;
    size_t cs_off = (size_t)l * (size_t)half_d;

    for (int d = threadIdx.x; d < half_d; d += blockDim.x) {
        float c = cos_t[cs_off + d];
        float s = sin_t[cs_off + d];

        float q0 = f16_to_f32(qkv[q_in_off + d]);
        float q1 = f16_to_f32(qkv[q_in_off + half_d + d]);
        out[out_off + d] = f32_to_f16(q0 * c - q1 * s);
        out[out_off + half_d + d] = f32_to_f16(q1 * c + q0 * s);

        float k0 = f16_to_f32(qkv[k_in_off + d]);
        float k1 = f16_to_f32(qkv[k_in_off + half_d + d]);
        out[plane + out_off + d] = f32_to_f16(k0 * c - k1 * s);
        out[plane + out_off + half_d + d] = f32_to_f16(k1 * c + k0 * s);

        out[2 * plane + out_off + d] = qkv[v_in_off + d];
        out[2 * plane + out_off + half_d + d] = qkv[v_in_off + half_d + d];
    }
}

// Local banded attention for D <= 128 and D % 32 == 0.
// q: [B, H, Lq, D], k: [B, H, Lk, D], v: [B, H, Lk, D] (f16)
// out: [B, Lq, H * D] (f16)
// Grid: (ceil(Lq / 8), B * H, 1), Block: (32, 8, 1) -> 8 warps = 256 threads.
extern "C" __global__ void banded_attn_f16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const unsigned int* __restrict__ key_pad, // nullptr if no padding, else [B, Lk]
    unsigned short* __restrict__ out,
    int B,
    int H,
    int Lq,
    int Lk,
    int D,
    float scale,
    int q_off,
    int k_off,
    int radius,
    int block_p
) {
    const int BQ = 8;
    const int TK = 64;
    __shared__ unsigned short s_k[64 * 128];
    __shared__ unsigned short s_v[64 * 128];

    int q_block = blockIdx.x * BQ;
    int bh = blockIdx.y;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;

    int lane = threadIdx.x; // 0..31
    int warp = threadIdx.y; // 0..7
    int qi = q_block + warp;
    int tid = warp * 32 + lane; // 0..255

    int d_iters = D / 32; // 1..4
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const unsigned int* key_pad_row = (key_pad != nullptr) ? (key_pad + (size_t)b * (size_t)Lk) : nullptr;
    size_t q_head_base = (size_t)bh * (size_t)Lq * (size_t)D;
    size_t kv_head_base = (size_t)bh * (size_t)Lk * (size_t)D;

    if (qi < Lq) {
        size_t q_row = q_head_base + (size_t)qi * (size_t)D;
        for (int i = 0; i < d_iters; ++i) {
            q_reg[i] = f16_to_f32(q[q_row + lane + i * 32]);
        }
    }

    // Union of visible keys for queries [q_block, min(Lq, q_block + BQ) - 1]
    int q_first = q_off + q_block;
    int q_last = q_off + min(Lq - 1, q_block + BQ - 1);
    int k_min = q_first - radius - k_off;
    int k_max = q_last + radius - k_off + 1;
    if (k_min < 0) k_min = 0;
    if (k_max > Lk) k_max = Lk;

    int q_pos = q_off + qi;

    for (int t_start = k_min; t_start < k_max; t_start += TK) {
        int t_len = min(TK, k_max - t_start);
        int total_elems = t_len * D;
        for (int idx = tid; idx < total_elems; idx += 256) {
            int row = idx / D;
            int col = idx % D;
            size_t g_idx = kv_head_base + (size_t)(t_start + row) * (size_t)D + (size_t)col;
            s_k[row * 128 + col] = k[g_idx];
            s_v[row * 128 + col] = v[g_idx];
        }
        __syncthreads();

        if (qi < Lq) {
            for (int tk = 0; tk < t_len; ++tk) {
                int kj = t_start + tk;
                int k_pos = k_off + kj;
                bool masked = is_masked(q_pos, k_pos, radius, block_p, key_pad_row, kj);

                float dot = 0.0f;
                if (!masked) {
                    int s_off = tk * 128 + lane;
                    for (int i = 0; i < d_iters; ++i) {
                        dot += q_reg[i] * f16_to_f32(s_k[s_off + i * 32]);
                    }
                }
                // Warp reduction
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffU, dot, offset);
                }

                float score = masked ? -1e4f : (dot * scale);
                float m_new = fmaxf(m_max, score);
                float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_sum = l_sum * alpha + p;
                m_max = m_new;

                int v_off = tk * 128 + lane;
                for (int i = 0; i < d_iters; ++i) {
                    float vv = masked ? 0.0f : f16_to_f32(s_v[v_off + i * 32]);
                    acc[i] = acc[i] * alpha + p * vv;
                }
            }
        }
        __syncthreads();
    }

    if (qi < Lq) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        size_t out_row = ((size_t)b * (size_t)Lq + (size_t)qi) * (size_t)(H * D) + (size_t)h * (size_t)D;
        for (int i = 0; i < d_iters; ++i) {
            out[out_row + lane + i * 32] = f32_to_f16(acc[i] * inv_l);
        }
    }
}

// att: [B, H, Lq, Lk] (f16) -> out: [B, H, Lq, Lk] (f16)
extern "C" __global__ void scale_mask_softmax_f16(
    const unsigned short* __restrict__ att,
    const unsigned int* __restrict__ key_pad, // nullptr if no padding, else [B, Lk]
    unsigned short* __restrict__ out,
    int B,
    int H,
    int Lq,
    int Lk,
    float scale,
    int q_off,
    int k_off,
    int radius,
    int block_p
) {
    int qi = blockIdx.x;
    int bh = blockIdx.y;
    if (qi >= Lq || bh >= B * H) return;
    int b = bh / H;

    const unsigned int* key_pad_row = (key_pad != nullptr) ? (key_pad + (size_t)b * (size_t)Lk) : nullptr;
    size_t row_off = ((size_t)bh * (size_t)Lq + (size_t)qi) * (size_t)Lk;
    const unsigned short* row_in = att + row_off;
    unsigned short* row_out = out + row_off;
    int q_pos = q_off + qi;

    __shared__ float s_reduce[256];
    int tid = threadIdx.x;

    float local_max = -1e30f;
    for (int j = tid; j < Lk; j += blockDim.x) {
        float v = f16_to_f32(row_in[j]) * scale;
        if (is_masked(q_pos, k_off + j, radius, block_p, key_pad_row, j)) {
            v += -1e4f;
        }
        if (v > local_max) local_max = v;
    }
    s_reduce[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && s_reduce[tid + stride] > s_reduce[tid]) {
            s_reduce[tid] = s_reduce[tid + stride];
        }
        __syncthreads();
    }
    float row_max = s_reduce[0];

    float local_sum = 0.0f;
    for (int j = tid; j < Lk; j += blockDim.x) {
        float v = f16_to_f32(row_in[j]) * scale;
        if (is_masked(q_pos, k_off + j, radius, block_p, key_pad_row, j)) {
            v += -1e4f;
        }
        local_sum += expf(v - row_max);
    }
    s_reduce[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_reduce[tid] += s_reduce[tid + stride];
        }
        __syncthreads();
    }
    float inv_sum = (s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

    for (int j = tid; j < Lk; j += blockDim.x) {
        float v = f16_to_f32(row_in[j]) * scale;
        if (is_masked(q_pos, k_off + j, radius, block_p, key_pad_row, j)) {
            v += -1e4f;
        }
        row_out[j] = f32_to_f16(expf(v - row_max) * inv_sum);
    }
}

// x: [M, 2 * I] (f16) -> out: [M, I] (f16)
extern "C" __global__ void geglu_f16(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int M,
    int I
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || i >= I) return;
    size_t in_idx = (size_t)m * (size_t)(2 * I) + (size_t)i;
    size_t out_idx = (size_t)m * (size_t)I + (size_t)i;
    float a = f16_to_f32(x[in_idx]);
    float b = f16_to_f32(x[in_idx + (size_t)I]);
    float gelu = 0.5f * a * (1.0f + erff(a * 0.7071067811865475f));
    out[out_idx] = f32_to_f16(gelu * b);
}

// x: [M, 2 * I] (f16) -> out: [M, I] (f16)
extern "C" __global__ void swiglu_f16(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int M,
    int I
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || i >= I) return;
    size_t in_idx = (size_t)m * (size_t)(2 * I) + (size_t)i;
    size_t out_idx = (size_t)m * (size_t)I + (size_t)i;
    float a = f16_to_f32(x[in_idx]);
    float b = f16_to_f32(x[in_idx + (size_t)I]);
    float silu = a / (1.0f + expf(-a));
    out[out_idx] = f32_to_f16(silu * b);
}

__device__ __forceinline__ float block_reduce_sum_256(float val) {
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffU, val, offset);
    }
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    float total = (threadIdx.x < 8) ? s_warp[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int offset = 4; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffU, total, offset);
        }
        if (lane == 0) s_warp[0] = total;
    }
    __syncthreads();
    return s_warp[0];
}

// x: [rows, D] (f16), w: [D] (f16) -> out: [rows, D] (f16)
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void rmsnorm_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    size_t base = (size_t)row * (size_t)D;
    const unsigned short* x_row = x + base;
    unsigned short* out_row = out + base;

    float reg[8];
    float sum_sq = 0.0f;
    int k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float v = f16_to_f32(x_row[col]);
        sum_sq += v * v;
        if (k < 8) reg[k] = v;
        ++k;
    }
    float total_sq = block_reduce_sum_256(sum_sq);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);

    k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float v = (k < 8) ? reg[k] : f16_to_f32(x_row[col]);
        float wv = f16_to_f32(w[col]);
        out_row[col] = f32_to_f16(v * inv_rms * wv);
        ++k;
    }
}

// Bias-free LayerNorm: x: [rows, D] (f16), w: [D] (f16) -> out: [rows, D] (f16)
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void layernorm_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    size_t base = (size_t)row * (size_t)D;
    const unsigned short* x_row = x + base;
    unsigned short* out_row = out + base;

    float reg[8];
    float sum = 0.0f;
    int k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float v = f16_to_f32(x_row[col]);
        sum += v;
        if (k < 8) reg[k] = v;
        ++k;
    }
    float mean = block_reduce_sum_256(sum) / (float)D;

    float sum_var = 0.0f;
    k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float v = (k < 8) ? reg[k] : f16_to_f32(x_row[col]);
        float diff = v - mean;
        sum_var += diff * diff;
        if (k < 8) reg[k] = diff;
        ++k;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(sum_var) / (float)D + eps);

    k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float diff = (k < 8) ? reg[k] : (f16_to_f32(x_row[col]) - mean);
        float wv = f16_to_f32(w[col]);
        out_row[col] = f32_to_f16(diff * inv_std * wv);
        ++k;
    }
}

// Fused residual add + RMSNorm:
// x: [rows, D] (f16), r: [rows, D] (f16), w: [D] (f16)
// out: [2, rows, D] (f16) -> plane 0: x + r, plane 1: rmsnorm(x + r, w, eps)
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void add_rmsnorm_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ r,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    size_t plane = (size_t)rows * (size_t)D;
    size_t base = (size_t)row * (size_t)D;
    const unsigned short* x_row = x + base;
    const unsigned short* r_row = r + base;
    unsigned short* sum_row = out + base;
    unsigned short* norm_row = out + plane + base;

    float reg[8];
    float sum_sq = 0.0f;
    int k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float s = f16_to_f32(x_row[col]) + f16_to_f32(r_row[col]);
        sum_row[col] = f32_to_f16(s);
        sum_sq += s * s;
        if (k < 8) reg[k] = s;
        ++k;
    }
    float total_sq = block_reduce_sum_256(sum_sq);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);

    k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float s = (k < 8) ? reg[k] : (f16_to_f32(x_row[col]) + f16_to_f32(r_row[col]));
        float wv = f16_to_f32(w[col]);
        norm_row[col] = f32_to_f16(s * inv_rms * wv);
        ++k;
    }
}

// Fused residual add + bias-free LayerNorm:
// x: [rows, D] (f16), r: [rows, D] (f16), w: [D] (f16)
// out: [2, rows, D] (f16) -> plane 0: x + r, plane 1: layernorm(x + r, w, eps)
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void add_layernorm_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ r,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    size_t plane = (size_t)rows * (size_t)D;
    size_t base = (size_t)row * (size_t)D;
    const unsigned short* x_row = x + base;
    const unsigned short* r_row = r + base;
    unsigned short* sum_row = out + base;
    unsigned short* norm_row = out + plane + base;

    float reg[8];
    float sum = 0.0f;
    int k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float s = f16_to_f32(x_row[col]) + f16_to_f32(r_row[col]);
        sum_row[col] = f32_to_f16(s);
        sum += s;
        if (k < 8) reg[k] = s;
        ++k;
    }
    float mean = block_reduce_sum_256(sum) / (float)D;

    float sum_var = 0.0f;
    k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float s = (k < 8) ? reg[k] : (f16_to_f32(x_row[col]) + f16_to_f32(r_row[col]));
        float diff = s - mean;
        sum_var += diff * diff;
        if (k < 8) reg[k] = diff;
        ++k;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(sum_var) / (float)D + eps);

    k = 0;
    for (int col = threadIdx.x; col < D; col += 256) {
        float diff = (k < 8) ? reg[k] : ((f16_to_f32(x_row[col]) + f16_to_f32(r_row[col])) - mean);
        float wv = f16_to_f32(w[col]);
        norm_row[col] = f32_to_f16(diff * inv_std * wv);
        ++k;
    }
}
"#;

static FUSED_PTX_SRC: OnceLock<std::result::Result<String, String>> = OnceLock::new();

fn compiled_ptx_src() -> Result<&'static str> {
    let res = FUSED_PTX_SRC.get_or_init(|| {
        cudarc::nvrtc::compile_ptx(FUSED_CUDA_SRC)
            .map(|ptx| ptx.to_src())
            .map_err(|e| format!("nvrtc compile_ptx FUSED_CUDA_SRC failed: {e}"))
    });
    match res {
        Ok(s) => Ok(s.as_str()),
        Err(msg) => candle_core::bail!("{msg}"),
    }
}

struct RopeSplitOp {
    b: usize,
    l: usize,
    h: usize,
    d: usize,
}

impl CustomOp3 for RopeSplitOp {
    fn name(&self) -> &'static str {
        "spancall_fused_rope_split_f16"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("RopeSplitOp only supports CUDA")
    }

    fn cuda_fwd(
        &self,
        qkv_s: &CudaStorage,
        qkv_l: &Layout,
        cos_s: &CudaStorage,
        cos_l: &Layout,
        sin_s: &CudaStorage,
        sin_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if !qkv_l.is_contiguous() || !cos_l.is_contiguous() || !sin_l.is_contiguous() {
            candle_core::bail!("RopeSplitOp expects contiguous inputs");
        }
        let dev = &qkv_s.device;
        let qkv_slice = qkv_s.as_cuda_slice::<f16>()?.slice(qkv_l.start_offset()..);
        let cos_slice = cos_s.as_cuda_slice::<f32>()?.slice(cos_l.start_offset()..);
        let sin_slice = sin_s.as_cuda_slice::<f32>()?.slice(sin_l.start_offset()..);

        let total = 3 * self.b * self.h * self.l * self.d;
        let mut out = unsafe { dev.alloc::<f16>(total)? };
        let func = dev.get_or_load_custom_func(
            "rope_split_f16",
            FUSED_MODULE_NAME,
            compiled_ptx_src()?,
        )?;
        let half_d = (self.d / 2).max(1) as u32;
        let threads = half_d.min(256);
        let cfg = LaunchConfig {
            grid_dim: (self.l as u32, (self.b * self.h) as u32, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let b_i = self.b as i32;
        let l_i = self.l as i32;
        let h_i = self.h as i32;
        let d_i = self.d as i32;
        unsafe {
            let mut launch = func.builder();
            launch
                .arg(&qkv_slice)
                .arg(&cos_slice)
                .arg(&sin_slice)
                .arg(&mut out)
                .arg(&b_i)
                .arg(&l_i)
                .arg(&h_i)
                .arg(&d_i);
            launch
                .launch(cfg)
                .map_err(|e| candle_core::Error::Msg(format!("rope_split_f16: {e}")))?;
        }
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&[3, self.b, self.h, self.l, self.d]),
        ))
    }
}

/// Fused QKV split + F32 RoPE for F16 `[B, L, 3*H*D]` -> `[3, B, H, L, D]` F16.
pub fn fused_rope_split_f16(
    qkv: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    b: usize,
    l: usize,
    h: usize,
    d: usize,
) -> Result<Tensor> {
    let qkv_c = qkv.contiguous()?;
    let cos_c = cos.contiguous()?;
    let sin_c = sin.contiguous()?;
    qkv_c.apply_op3_no_bwd(&cos_c, &sin_c, &RopeSplitOp { b, l, h, d })
}

struct BandedAttnOp {
    scale: f32,
    q_off: usize,
    k_off: usize,
    radius: usize,
    block_p: usize,
    key_pad: Option<Tensor>,
}

impl CustomOp3 for BandedAttnOp {
    fn name(&self) -> &'static str {
        "spancall_fused_banded_attn_f16"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("BandedAttnOp only supports CUDA")
    }

    fn cuda_fwd(
        &self,
        q_s: &CudaStorage,
        q_l: &Layout,
        k_s: &CudaStorage,
        k_l: &Layout,
        v_s: &CudaStorage,
        v_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if !q_l.is_contiguous() || !k_l.is_contiguous() || !v_l.is_contiguous() {
            candle_core::bail!("BandedAttnOp expects contiguous q/k/v");
        }
        let (b, h, lq, d) = q_l.shape().dims4()?;
        let (_bk, _hk, lk, _dk) = k_l.shape().dims4()?;
        if d > 128 || d % 32 != 0 {
            candle_core::bail!("BandedAttnOp requires head_dim <= 128 and divisible by 32, got {d}");
        }
        let dev = &q_s.device;
        let q_slice = q_s.as_cuda_slice::<f16>()?.slice(q_l.start_offset()..);
        let k_slice = k_s.as_cuda_slice::<f16>()?.slice(k_l.start_offset()..);
        let v_slice = v_s.as_cuda_slice::<f16>()?.slice(v_l.start_offset()..);

        let pad_guard = match &self.key_pad {
            Some(kp) => Some(kp.storage_and_layout()),
            None => None,
        };
        let key_pad_ptr: u64 = if let Some((ref st, ref lay)) = pad_guard {
            let candle_core::Storage::Cuda(cs) = &**st else {
                candle_core::bail!("key_pad must be CUDA tensor");
            };
            use cudarc::driver::DevicePtr;
            let slice = cs.as_cuda_slice::<u32>()?.slice(lay.start_offset()..);
            let stream = dev.cuda_stream();
            let (ptr, _sync) = slice.device_ptr(&stream);
            ptr
        } else {
            0u64
        };

        let mut out = unsafe { dev.alloc::<f16>(b * lq * h * d)? };
        let func = dev.get_or_load_custom_func(
            "banded_attn_f16",
            FUSED_MODULE_NAME,
            compiled_ptx_src()?,
        )?;
        let cfg = LaunchConfig {
            grid_dim: ((lq as u32).div_ceil(8), (b * h) as u32, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let b_i = b as i32;
        let h_i = h as i32;
        let lq_i = lq as i32;
        let lk_i = lk as i32;
        let d_i = d as i32;
        let q_off_i = self.q_off as i32;
        let k_off_i = self.k_off as i32;
        let radius_i = self.radius as i32;
        let block_p_i = self.block_p as i32;
        unsafe {
            let mut launch = func.builder();
            launch
                .arg(&q_slice)
                .arg(&k_slice)
                .arg(&v_slice)
                .arg(&key_pad_ptr)
                .arg(&mut out)
                .arg(&b_i)
                .arg(&h_i)
                .arg(&lq_i)
                .arg(&lk_i)
                .arg(&d_i)
                .arg(&self.scale)
                .arg(&q_off_i)
                .arg(&k_off_i)
                .arg(&radius_i)
                .arg(&block_p_i);
            launch
                .launch(cfg)
                .map_err(|e| candle_core::Error::Msg(format!("banded_attn_f16: {e}")))?;
        }
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&[b, lq, h * d]),
        ))
    }
}

/// Fused local sliding-window attention on CUDA F16:
/// `q: [B, H, Lq, D]`, `k: [B, H, Lk, D]`, `v: [B, H, Lk, D]` -> `[B, Lq, H * D]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_banded_attn_f16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    q_off: usize,
    k_off: usize,
    radius: usize,
    block_p: usize,
    key_pad_u32: Option<&Tensor>,
) -> Result<Tensor> {
    let q_c = q.contiguous()?;
    let k_c = k.contiguous()?;
    let v_c = v.contiguous()?;
    let kp_c = match key_pad_u32 {
        Some(kp) => Some(kp.to_dtype(DType::U32)?.contiguous()?),
        None => None,
    };
    q_c.apply_op3_no_bwd(
        &k_c,
        &v_c,
        &BandedAttnOp {
            scale,
            q_off,
            k_off,
            radius,
            block_p,
            key_pad: kp_c,
        },
    )
}

struct ScaleMaskSoftmaxOp {
    scale: f32,
    q_off: usize,
    k_off: usize,
    radius: usize,
    block_p: usize,
}

impl ScaleMaskSoftmaxOp {
    fn launch_cuda(
        &self,
        att_s: &CudaStorage,
        att_l: &Layout,
        key_pad: Option<(&CudaStorage, &Layout)>,
    ) -> Result<(CudaStorage, Shape)> {
        if !att_l.is_contiguous() {
            candle_core::bail!("ScaleMaskSoftmaxOp expects contiguous att");
        }
        let (b, h, lq, lk) = att_l.shape().dims4()?;
        let dev = &att_s.device;
        let att_slice = att_s.as_cuda_slice::<f16>()?.slice(att_l.start_offset()..);

        let key_pad_ptr: u64 = if let Some((kp_s, kp_l)) = key_pad {
            if !kp_l.is_contiguous() {
                candle_core::bail!("ScaleMaskSoftmaxOp expects contiguous key_pad");
            }
            use cudarc::driver::DevicePtr;
            let slice = kp_s.as_cuda_slice::<u32>()?.slice(kp_l.start_offset()..);
            let stream = dev.cuda_stream();
            let (ptr, _sync) = slice.device_ptr(&stream);
            ptr
        } else {
            0u64
        };

        let mut out = unsafe { dev.alloc::<f16>(b * h * lq * lk)? };
        let func = dev.get_or_load_custom_func(
            "scale_mask_softmax_f16",
            FUSED_MODULE_NAME,
            compiled_ptx_src()?,
        )?;
        let cfg = LaunchConfig {
            grid_dim: (lq as u32, (b * h) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let b_i = b as i32;
        let h_i = h as i32;
        let lq_i = lq as i32;
        let lk_i = lk as i32;
        let q_off_i = self.q_off as i32;
        let k_off_i = self.k_off as i32;
        let radius_i = self.radius as i32;
        let block_p_i = self.block_p as i32;
        unsafe {
            let mut launch = func.builder();
            launch
                .arg(&att_slice)
                .arg(&key_pad_ptr)
                .arg(&mut out)
                .arg(&b_i)
                .arg(&h_i)
                .arg(&lq_i)
                .arg(&lk_i)
                .arg(&self.scale)
                .arg(&q_off_i)
                .arg(&k_off_i)
                .arg(&radius_i)
                .arg(&block_p_i);
            launch
                .launch(cfg)
                .map_err(|e| candle_core::Error::Msg(format!("scale_mask_softmax_f16: {e}")))?;
        }
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&[b, h, lq, lk]),
        ))
    }
}

impl CustomOp1 for ScaleMaskSoftmaxOp {
    fn name(&self) -> &'static str {
        "spancall_scale_mask_softmax_f16"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("ScaleMaskSoftmaxOp only supports CUDA")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        self.launch_cuda(storage, layout, None)
    }
}

impl CustomOp2 for ScaleMaskSoftmaxOp {
    fn name(&self) -> &'static str {
        "spancall_scale_mask_softmax_pad_f16"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("ScaleMaskSoftmaxOp only supports CUDA")
    }

    fn cuda_fwd(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        self.launch_cuda(s1, l1, Some((s2, l2)))
    }
}

/// Fused F16->F16 scale + analytic mask + F32 softmax for global (or unbanded) attention.
pub fn fused_scale_mask_softmax_f16(
    att: &Tensor,
    scale: f32,
    q_off: usize,
    k_off: usize,
    radius: usize,
    block_p: usize,
    key_pad_u32: Option<&Tensor>,
) -> Result<Tensor> {
    let att_c = att.contiguous()?;
    let op = ScaleMaskSoftmaxOp {
        scale,
        q_off,
        k_off,
        radius,
        block_p,
    };
    match key_pad_u32 {
        Some(kp) => {
            let kp_c = kp.to_dtype(DType::U32)?.contiguous()?;
            att_c.apply_op2_no_bwd(&kp_c, &op)
        }
        None => att_c.apply_op1_no_bwd(&op),
    }
}

struct GateActOp {
    kernel_name: &'static str,
}

impl CustomOp1 for GateActOp {
    fn name(&self) -> &'static str {
        self.kernel_name
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} only supports CUDA", self.kernel_name)
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("{} expects contiguous input", self.kernel_name);
        }
        let dims = layout.dims();
        let last = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("GateActOp expects rank >= 1".into()))?;
        if last % 2 != 0 {
            candle_core::bail!("GateActOp expects even last dim, got {last}");
        }
        let inter = last / 2;
        let m: usize = dims[..dims.len() - 1].iter().product();
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().unwrap() = inter;

        let dev = &storage.device;
        let x_slice = storage.as_cuda_slice::<f16>()?.slice(layout.start_offset()..);
        let mut out = unsafe { dev.alloc::<f16>(m * inter)? };
        let func = dev.get_or_load_custom_func(
            self.kernel_name,
            FUSED_MODULE_NAME,
            compiled_ptx_src()?,
        )?;
        let threads = 256u32;
        let cfg = LaunchConfig {
            grid_dim: ((inter as u32).div_ceil(threads), m.max(1) as u32, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let m_i = m as i32;
        let i_i = inter as i32;
        unsafe {
            let mut launch = func.builder();
            launch.arg(&x_slice).arg(&mut out).arg(&m_i).arg(&i_i);
            launch
                .launch(cfg)
                .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", self.kernel_name)))?;
        }
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&out_dims),
        ))
    }
}

/// Fused `gelu_erf(a) * b` on F16 `[B, L, 2*I]` -> `[B, L, I]`.
pub fn fused_geglu_f16(proj: &Tensor) -> Result<Tensor> {
    let proj_c = proj.contiguous()?;
    proj_c.apply_op1_no_bwd(&GateActOp { kernel_name: "geglu_f16" })
}

/// Fused `silu(a) * b` on F16 `[B, L, 2*I]` -> `[B, L, I]`.
pub fn fused_swiglu_f16(proj: &Tensor) -> Result<Tensor> {
    let proj_c = proj.contiguous()?;
    proj_c.apply_op1_no_bwd(&GateActOp { kernel_name: "swiglu_f16" })
}

struct FusedNormOp {
    kernel_name: &'static str,
    eps: f32,
}

impl CustomOp2 for FusedNormOp {
    fn name(&self) -> &'static str {
        self.kernel_name
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} only supports CUDA", self.kernel_name)
    }

    fn cuda_fwd(
        &self,
        x_s: &CudaStorage,
        x_l: &Layout,
        w_s: &CudaStorage,
        w_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if !x_l.is_contiguous() || !w_l.is_contiguous() {
            candle_core::bail!("{} expects contiguous inputs", self.kernel_name);
        }
        let dims = x_l.dims();
        let d = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("FusedNormOp expects rank >= 1".into()))?;
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let dev = &x_s.device;
        let x_slice = x_s.as_cuda_slice::<f16>()?.slice(x_l.start_offset()..);
        let w_slice = w_s.as_cuda_slice::<f16>()?.slice(w_l.start_offset()..);
        let mut out = unsafe { dev.alloc::<f16>(rows * d)? };
        let func = dev.get_or_load_custom_func(
            self.kernel_name,
            FUSED_MODULE_NAME,
            compiled_ptx_src()?,
        )?;
        let cfg = LaunchConfig {
            grid_dim: (rows.max(1) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = rows as i32;
        let d_i = d as i32;
        let eps_f = self.eps;
        unsafe {
            let mut launch = func.builder();
            launch
                .arg(&x_slice)
                .arg(&w_slice)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&d_i)
                .arg(&eps_f);
            launch
                .launch(cfg)
                .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", self.kernel_name)))?;
        }
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(dims),
        ))
    }
}

/// Fused single-pass RMSNorm on CUDA F16 `[..., D]` with weight `[D]`.
pub fn fused_rmsnorm_f16(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };
    x_c.apply_op2_no_bwd(
        &w_c,
        &FusedNormOp {
            kernel_name: "rmsnorm_f16",
            eps: eps as f32,
        },
    )
}

/// Fused single-pass bias-free LayerNorm on CUDA F16 `[..., D]` with weight `[D]`.
pub fn fused_layernorm_f16(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };
    x_c.apply_op2_no_bwd(
        &w_c,
        &FusedNormOp {
            kernel_name: "layernorm_f16",
            eps: eps as f32,
        },
    )
}

struct FusedAddNormOp {
    kernel_name: &'static str,
    eps: f32,
}

impl CustomOp3 for FusedAddNormOp {
    fn name(&self) -> &'static str {
        self.kernel_name
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} only supports CUDA", self.kernel_name)
    }

    fn cuda_fwd(
        &self,
        x_s: &CudaStorage,
        x_l: &Layout,
        r_s: &CudaStorage,
        r_l: &Layout,
        w_s: &CudaStorage,
        w_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if !x_l.is_contiguous() || !r_l.is_contiguous() || !w_l.is_contiguous() {
            candle_core::bail!("{} expects contiguous inputs", self.kernel_name);
        }
        let dims = x_l.dims();
        let d = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("FusedAddNormOp expects rank >= 1".into()))?;
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let dev = &x_s.device;
        let x_slice = x_s.as_cuda_slice::<f16>()?.slice(x_l.start_offset()..);
        let r_slice = r_s.as_cuda_slice::<f16>()?.slice(r_l.start_offset()..);
        let w_slice = w_s.as_cuda_slice::<f16>()?.slice(w_l.start_offset()..);
        let mut out = unsafe { dev.alloc::<f16>(2 * rows * d)? };
        let func = dev.get_or_load_custom_func(
            self.kernel_name,
            FUSED_MODULE_NAME,
            compiled_ptx_src()?,
        )?;
        let cfg = LaunchConfig {
            grid_dim: (rows.max(1) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = rows as i32;
        let d_i = d as i32;
        let eps_f = self.eps;
        unsafe {
            let mut launch = func.builder();
            launch
                .arg(&x_slice)
                .arg(&r_slice)
                .arg(&w_slice)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&d_i)
                .arg(&eps_f);
            launch
                .launch(cfg)
                .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", self.kernel_name)))?;
        }
        let mut out_dims = Vec::with_capacity(dims.len() + 1);
        out_dims.push(2);
        out_dims.extend_from_slice(dims);
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev.clone()),
            Shape::from_dims(&out_dims),
        ))
    }
}

/// Fused residual add + RMSNorm on CUDA F16: returns `(x + residual, rmsnorm(x + residual))`.
pub fn fused_add_rmsnorm_f16(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let r_c = if residual.is_contiguous() { residual.clone() } else { residual.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };
    let packed = x_c.apply_op3_no_bwd(
        &r_c,
        &w_c,
        &FusedAddNormOp {
            kernel_name: "add_rmsnorm_f16",
            eps: eps as f32,
        },
    )?;
    Ok((packed.get(0)?, packed.get(1)?))
}

/// Fused residual add + bias-free LayerNorm on CUDA F16: returns `(x + residual, layernorm(x + residual))`.
pub fn fused_add_layernorm_f16(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let r_c = if residual.is_contiguous() { residual.clone() } else { residual.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };
    let packed = x_c.apply_op3_no_bwd(
        &r_c,
        &w_c,
        &FusedAddNormOp {
            kernel_name: "add_layernorm_f16",
            eps: eps as f32,
        },
    )?;
    Ok((packed.get(0)?, packed.get(1)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    #[ignore]
    fn gpu_fused_rope_split_matches_candle() -> anyhow::Result<()> {
        let dev = Device::new_cuda(0)?;
        let (b, l, h, d) = (2usize, 64usize, 16usize, 64usize);
        let qkv_vals: Vec<f32> = (0..(b * l * 3 * h * d))
            .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let cos_vals: Vec<f32> = (0..(l * d / 2)).map(|i| ((i as f32) * 0.07).cos()).collect();
        let sin_vals: Vec<f32> = (0..(l * d / 2)).map(|i| ((i as f32) * 0.07).sin()).collect();

        let qkv = Tensor::from_vec(qkv_vals, (b, l, 3 * h * d), &dev)?.to_dtype(DType::F16)?;
        let cos = Tensor::from_vec(cos_vals, (l, d / 2), &dev)?;
        let sin = Tensor::from_vec(sin_vals, (l, d / 2), &dev)?;

        let fused = fused_rope_split_f16(&qkv, &cos, &sin, b, l, h, d)?;
        let ref_qkv = qkv.reshape((b, l, 3, h, d))?.permute((2, 0, 3, 1, 4))?;
        let rq = candle_nn::rotary_emb::rope(
            &ref_qkv.get(0)?.to_dtype(DType::F32)?.contiguous()?,
            &cos,
            &sin,
        )?
        .to_dtype(DType::F16)?;
        let rk = candle_nn::rotary_emb::rope(
            &ref_qkv.get(1)?.to_dtype(DType::F32)?.contiguous()?,
            &cos,
            &sin,
        )?
        .to_dtype(DType::F16)?;
        let rv = ref_qkv.get(2)?.contiguous()?;

        for (idx, r_t) in [rq, rk, rv].iter().enumerate() {
            let diff = (fused.get(idx)? - r_t)?
                .to_dtype(DType::F32)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 5e-3, "rope_split plane {idx} diff={diff}");
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn gpu_fused_banded_and_softmax_match_dense() -> anyhow::Result<()> {
        let dev = Device::new_cuda(0)?;
        let (b, h, lq, lk, d) = (1usize, 16usize, 128usize, 384usize, 64usize);
        let q_v: Vec<f32> = (0..(b * h * lq * d)).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let k_v: Vec<f32> = (0..(b * h * lk * d)).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let v_v: Vec<f32> = (0..(b * h * lk * d)).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();

        let q = Tensor::from_vec(q_v, (b, h, lq, d), &dev)?.to_dtype(DType::F16)?;
        let k = Tensor::from_vec(k_v, (b, h, lk, d), &dev)?.to_dtype(DType::F16)?;
        let v = Tensor::from_vec(v_v, (b, h, lk, d), &dev)?.to_dtype(DType::F16)?;
        let scale = (d as f32).powf(-0.5);
        let radius = 64usize;
        let q_off = 256usize;
        let k_off = 0usize;

        let out_banded = fused_banded_attn_f16(&q, &k, &v, scale, q_off, k_off, radius, 0, None)?;
        let att_raw = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let att_sm = fused_scale_mask_softmax_f16(&att_raw, scale, q_off, k_off, radius, 0, None)?;
        let out_sm = att_sm.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, lq, h * d))?;

        let diff = (out_banded - out_sm)?
            .to_dtype(DType::F32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 2e-2, "banded vs scale_mask_softmax diff={diff}");
        Ok(())
    }
}
