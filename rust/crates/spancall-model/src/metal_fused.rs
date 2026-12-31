//! Custom fused Apple Metal shaders (MSL) for UltraBERT & ModernBERT.
//!
//! All ops execute 100% on-device via `candle_core::CustomOp*` returning `MetalStorage`
//! directly (zero CPU copies, zero host syncs, zero Candle fork):
//! - `fused_rope_split_f16`: splits `[B, L, 3*H*D]` F16 QKV + F32 `(cos, sin)` -> `(Q, K, V)` each `[B, H, L, D]` F16 (separate 0-offset buffers for Candle Metal SDPA)
//! - `fused_banded_attn_f16`: analytic `O(L*W)` sliding-window online-softmax attention directly outputting `[B, Lq, H*D]` F16
//! - `fused_swiglu_f16`: vectorized fused `silu(a) * b` on `[B, L, 2*M]` F16 -> `[B, L, M]` F16
//! - `fused_geglu_f16`: vectorized fused `gelu_erf(a) * b` on `[B, L, 2*M]` F16 -> `[B, L, M]` F16
//! - `fused_rmsnorm_f16` / `fused_add_rmsnorm_f16`: single-pass `simd_sum` RMSNorm & residual-add+RMSNorm
//! - `fused_layernorm_f16` / `fused_add_layernorm_f16`: single-pass bias-free LayerNorm & residual-add+LayerNorm

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::{DeviceId, MetalDevice, MetalStorage};
use candle_core::op::BackpropOp;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, DType, Device, Layout, Result, Shape, Storage, Tensor,
};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLResourceUsage, MTLSize};

const FUSED_METAL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RopeSplitParams {
    uint B;
    uint L;
    uint H;
    uint D;
};

// qkv: [B, L, 3 * H * D] (half)
// cos_t, sin_t: [L, D/2] (float)
// out_q, out_k, out_v: each [B, H, L, D] (half), 0-offset buffers for Metal SDPA
kernel void rope_split_f16(
    device const half* qkv [[buffer(0)]],
    device const float* cos_t [[buffer(1)]],
    device const float* sin_t [[buffer(2)]],
    device half* out_q [[buffer(3)]],
    device half* out_k [[buffer(4)]],
    device half* out_v [[buffer(5)]],
    constant RopeSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint l = tgid.x;
    uint bh = tgid.y;
    uint half_d = p.D >> 1;
    if (l >= p.L || bh >= p.B * p.H || tid >= half_d) return;

    uint b = bh / p.H;
    uint h = bh % p.H;
    uint hd = p.H * p.D;

    ulong qkv_base = (ulong(b) * ulong(p.L) + ulong(l)) * ulong(3 * hd);
    ulong q_in = qkv_base + ulong(h * p.D);
    ulong k_in = qkv_base + ulong(hd + h * p.D);
    ulong v_in = qkv_base + ulong(2 * hd + h * p.D);

    ulong out_off = (ulong(bh) * ulong(p.L) + ulong(l)) * ulong(p.D);

    float c = cos_t[ulong(l) * ulong(half_d) + ulong(tid)];
    float s = sin_t[ulong(l) * ulong(half_d) + ulong(tid)];

    float q0 = float(qkv[q_in + tid]);
    float q1 = float(qkv[q_in + tid + half_d]);
    out_q[out_off + tid] = half(q0 * c - q1 * s);
    out_q[out_off + tid + half_d] = half(q1 * c + q0 * s);

    float k0 = float(qkv[k_in + tid]);
    float k1 = float(qkv[k_in + tid + half_d]);
    out_k[out_off + tid] = half(k0 * c - k1 * s);
    out_k[out_off + tid + half_d] = half(k1 * c + k0 * s);

    out_v[out_off + tid] = qkv[v_in + tid];
    out_v[out_off + tid + half_d] = qkv[v_in + tid + half_d];
}

struct GateActParams {
    uint rows;
    uint inter;
};

// gu: [rows, 2 * inter] (half) -> out: [rows, inter] (half), 2D grid (no 64-bit div/mod)
kernel void swiglu_f16(
    device const half* gu [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant GateActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter || row >= p.rows) return;
    ulong in_base = ulong(row) * ulong(2 * p.inter);
    ulong out_idx = ulong(row) * ulong(p.inter) + ulong(col);
    float a = float(gu[in_base + col]);
    float b = float(gu[in_base + p.inter + col]);
    float silu_a = a / (1.0f + exp(-a));
    out[out_idx] = half(silu_a * b);
}

// Vectorized half4 SwiGLU when inter % 4 == 0; p.inter is in half4 units (inter / 4).
kernel void swiglu_f16_vec4(
    device const half4* gu [[buffer(0)]],
    device half4* out [[buffer(1)]],
    constant GateActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter || row >= p.rows) return;
    ulong in_base = ulong(row) * ulong(2 * p.inter);
    ulong out_idx = ulong(row) * ulong(p.inter) + ulong(col);
    float4 a = float4(gu[in_base + col]);
    float4 b = float4(gu[in_base + p.inter + col]);
    float4 silu_a = a / (1.0f + exp(-a));
    out[out_idx] = half4(silu_a * b);
}

inline float erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

inline float4 erf_approx4(float4 x) {
    float4 sign = select(float4(1.0f), float4(-1.0f), x < 0.0f);
    float4 ax = fabs(x);
    float4 t = 1.0f / (1.0f + 0.3275911f * ax);
    float4 y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

kernel void geglu_f16(
    device const half* gu [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant GateActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter || row >= p.rows) return;
    ulong in_base = ulong(row) * ulong(2 * p.inter);
    ulong out_idx = ulong(row) * ulong(p.inter) + ulong(col);
    float a = float(gu[in_base + col]);
    float b = float(gu[in_base + p.inter + col]);
    float gelu_a = 0.5f * a * (1.0f + erf_approx(a * 0.7071067811865475f));
    out[out_idx] = half(gelu_a * b);
}

// Vectorized half4 GeGLU when inter % 4 == 0; p.inter is in half4 units (inter / 4).
kernel void geglu_f16_vec4(
    device const half4* gu [[buffer(0)]],
    device half4* out [[buffer(1)]],
    constant GateActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter || row >= p.rows) return;
    ulong in_base = ulong(row) * ulong(2 * p.inter);
    ulong out_idx = ulong(row) * ulong(p.inter) + ulong(col);
    float4 a = float4(gu[in_base + col]);
    float4 b = float4(gu[in_base + p.inter + col]);
    float4 gelu_a = 0.5f * a * (1.0f + erf_approx4(a * 0.7071067811865475f));
    out[out_idx] = half4(gelu_a * b);
}

struct RmsNormParams {
    uint rows;
    uint d;
    float eps;
};

// x: [rows, d] (half), w: [d] (half) -> out: [rows, d] (half)
kernel void rmsnorm_f16(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float v = float(x[base + i]);
        local_sum += v * v;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    if (simd_lane == 0) {
        shared[simd_gid] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    for (uint i = tid; i < p.d; i += tg_size) {
        float v = float(x[base + i]);
        out[base + i] = half(v * inv_rms * float(w[i]));
    }
}

// Fused residual add + RMSNorm:
// sum_out = half(float(x) + float(res)), norm_out = rmsnorm(sum, w, eps)
// Register-caches up to 8 floats/thread (covers D <= 2048 at tg_size=256) to avoid a 2nd read.
kernel void add_rmsnorm_f16(
    device const half* x [[buffer(0)]],
    device const half* res [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device half* sum_out [[buffer(3)]],
    device half* norm_out [[buffer(4)]],
    constant RmsNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float regs[8];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float s = float(x[base + i]) + float(res[base + i]);
        sum_out[base + i] = half(s);
        local_sum += s * s;
        if (count < 8) {
            regs[count] = s;
        }
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    if (simd_lane == 0) {
        shared[simd_gid] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float s = (idx < 8) ? regs[idx] : float(sum_out[base + i]);
        norm_out[base + i] = half(s * inv_rms * float(w[i]));
        idx++;
    }
}

// Bias-free LayerNorm (ModernBERT): exact two-pass mean & variance with F32 register cache.
kernel void layernorm_f16(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float regs[8];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float v = float(x[base + i]);
        local_sum += v;
        if (count < 8) {
            regs[count] = v;
        }
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    threadgroup float shared_mean;
    threadgroup float shared_inv_std;
    if (simd_lane == 0) {
        shared[simd_gid] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared_mean = total / float(p.d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_mean;

    float local_var = 0.0f;
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float v = (idx < 8) ? regs[idx] : float(x[base + i]);
        float diff = v - mean;
        local_var += diff * diff;
        idx++;
    }
    float warp_var = simd_sum(local_var);
    if (simd_lane == 0) {
        shared[simd_gid] = warp_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared_inv_std = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = shared_inv_std;

    idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float v = (idx < 8) ? regs[idx] : float(x[base + i]);
        out[base + i] = half((v - mean) * inv_std * float(w[i]));
        idx++;
    }
}

// Fused residual add + bias-free LayerNorm (ModernBERT):
// sum_out = half(float(x) + float(res)), norm_out = layernorm(sum, w, eps)
kernel void add_layernorm_f16(
    device const half* x [[buffer(0)]],
    device const half* res [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device half* sum_out [[buffer(3)]],
    device half* norm_out [[buffer(4)]],
    constant RmsNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float regs[8];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float s = float(x[base + i]) + float(res[base + i]);
        sum_out[base + i] = half(s);
        local_sum += s;
        if (count < 8) {
            regs[count] = s;
        }
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    threadgroup float shared_mean;
    threadgroup float shared_inv_std;
    if (simd_lane == 0) {
        shared[simd_gid] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared_mean = total / float(p.d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_mean;

    float local_var = 0.0f;
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float s = (idx < 8) ? regs[idx] : float(sum_out[base + i]);
        float diff = s - mean;
        local_var += diff * diff;
        idx++;
    }
    float warp_var = simd_sum(local_var);
    if (simd_lane == 0) {
        shared[simd_gid] = warp_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared_inv_std = rsqrt(total / float(p.d) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = shared_inv_std;

    idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float s = (idx < 8) ? regs[idx] : float(sum_out[base + i]);
        norm_out[base + i] = half((s - mean) * inv_std * float(w[i]));
        idx++;
    }
}

// Vectorized half4 RMSNorm when d % 4 == 0; p.d is in half4 units (d / 4).
kernel void rmsnorm_f16_vec4(
    device const half4* x [[buffer(0)]],
    device const half4* w [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float4 regs[4];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 v = float4(x[base + i]);
        local_sum += dot(v, v);
        if (count < 4) regs[count] = v;
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    if (simd_lane == 0) shared[simd_gid] = warp_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.d * 4) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 v = (idx < 4) ? regs[idx] : float4(x[base + i]);
        out[base + i] = half4(v * inv_rms * float4(w[i]));
        idx++;
    }
}

// Vectorized half4 fused residual add + RMSNorm when d % 4 == 0; p.d is in half4 units (d / 4).
kernel void add_rmsnorm_f16_vec4(
    device const half4* x [[buffer(0)]],
    device const half4* res [[buffer(1)]],
    device const half4* w [[buffer(2)]],
    device half4* sum_out [[buffer(3)]],
    device half4* norm_out [[buffer(4)]],
    constant RmsNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float4 regs[4];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 s = float4(x[base + i]) + float4(res[base + i]);
        sum_out[base + i] = half4(s);
        local_sum += dot(s, s);
        if (count < 4) regs[count] = s;
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    if (simd_lane == 0) shared[simd_gid] = warp_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.d * 4) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared[0];
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 s = (idx < 4) ? regs[idx] : float4(sum_out[base + i]);
        norm_out[base + i] = half4(s * inv_rms * float4(w[i]));
        idx++;
    }
}

// Vectorized half4 bias-free LayerNorm when d % 4 == 0; p.d is in half4 units (d / 4).
kernel void layernorm_f16_vec4(
    device const half4* x [[buffer(0)]],
    device const half4* w [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float4 regs[4];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 v = float4(x[base + i]);
        local_sum += v.x + v.y + v.z + v.w;
        if (count < 4) regs[count] = v;
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    threadgroup float shared_mean;
    threadgroup float shared_inv_std;
    if (simd_lane == 0) shared[simd_gid] = warp_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) shared_mean = total / float(p.d * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_mean;

    float local_var = 0.0f;
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 v = (idx < 4) ? regs[idx] : float4(x[base + i]);
        float4 diff = v - mean;
        local_var += dot(diff, diff);
        idx++;
    }
    float warp_var = simd_sum(local_var);
    if (simd_lane == 0) shared[simd_gid] = warp_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) shared_inv_std = rsqrt(total / float(p.d * 4) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = shared_inv_std;

    idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 v = (idx < 4) ? regs[idx] : float4(x[base + i]);
        out[base + i] = half4((v - mean) * inv_std * float4(w[i]));
        idx++;
    }
}

// Vectorized half4 fused residual add + bias-free LayerNorm when d % 4 == 0; p.d is in half4 units (d / 4).
kernel void add_layernorm_f16_vec4(
    device const half4* x [[buffer(0)]],
    device const half4* res [[buffer(1)]],
    device const half4* w [[buffer(2)]],
    device half4* sum_out [[buffer(3)]],
    device half4* norm_out [[buffer(4)]],
    constant RmsNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.d);

    float4 regs[4];
    uint count = 0;
    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 s = float4(x[base + i]) + float4(res[base + i]);
        sum_out[base + i] = half4(s);
        local_sum += s.x + s.y + s.z + s.w;
        if (count < 4) regs[count] = s;
        count++;
    }
    float warp_sum = simd_sum(local_sum);
    threadgroup float shared[32];
    threadgroup float shared_mean;
    threadgroup float shared_inv_std;
    if (simd_lane == 0) shared[simd_gid] = warp_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_warps = (tg_size + 31) / 32;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) shared_mean = total / float(p.d * 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = shared_mean;

    float local_var = 0.0f;
    uint idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 s = (idx < 4) ? regs[idx] : float4(sum_out[base + i]);
        float4 diff = s - mean;
        local_var += dot(diff, diff);
        idx++;
    }
    float warp_var = simd_sum(local_var);
    if (simd_lane == 0) shared[simd_gid] = warp_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0) shared_inv_std = rsqrt(total / float(p.d * 4) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = shared_inv_std;

    idx = 0;
    for (uint i = tid; i < p.d; i += tg_size) {
        float4 s = (idx < 4) ? regs[idx] : float4(sum_out[base + i]);
        norm_out[base + i] = half4((s - mean) * inv_std * float4(w[i]));
        idx++;
    }
}

struct BandedAttnParams {
    uint B;
    uint H;
    uint Lq;
    uint Lk;
    uint D;
    float scale;
    int q_off;
    int k_off;
    int radius;
    int block_p;
    uint has_key_pad;
};

// Analytic O(L * W) sliding-window attention on Metal (D <= 128, D % 32 == 0).
// q: [B, H, Lq, D] (half), k: [B, H, Lk, D] (half), v: [B, H, Lk, D] (half)
// out: [B, Lq, H * D] (half) — directly merged, eliminating post-attn transpose.
// Dispatch: grid = (ceil(Lq / 8), B * H, 1), threadgroup = (256, 1, 1) (8 simdgroups x 32 lanes).
kernel void banded_attn_f16(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const uint* key_pad [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant BandedAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]
) {
    uint q_idx = tgid.x * 8 + simd_gid;
    uint bh = tgid.y;
    if (q_idx >= p.Lq || bh >= p.B * p.H) return;

    uint b = bh / p.H;
    uint h = bh % p.H;
    uint elems = p.D >> 5; // D / 32 (1, 2, 3, or 4)
    uint d_start = simd_lane * elems;

    ulong q_base = (ulong(bh) * ulong(p.Lq) + ulong(q_idx)) * ulong(p.D) + ulong(d_start);
    float q_reg[4];
    float acc[4];
    for (uint e = 0; e < elems; ++e) {
        q_reg[e] = float(q[q_base + e]);
        acc[e] = 0.0f;
    }

    int q_pos = p.q_off + int(q_idx);
    int k_start = 0;
    int k_end = int(p.Lk) - 1;
    if (p.radius > 0) {
        k_start = max(k_start, q_pos - p.radius - p.k_off);
        k_end = min(k_end, q_pos + p.radius - p.k_off);
    }
    if (p.block_p > 0 && q_pos < p.block_p) {
        k_end = min(k_end, p.block_p - 1 - p.k_off);
    }

    ulong kv_head_base = ulong(bh) * ulong(p.Lk) * ulong(p.D) + ulong(d_start);
    ulong pad_base = ulong(b) * ulong(p.Lk);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int ki = k_start; ki <= k_end; ++ki) {
        if (p.has_key_pad != 0 && key_pad[pad_base + uint(ki)] == 0u) {
            continue;
        }
        ulong kv_off = kv_head_base + ulong(ki) * ulong(p.D);
        float dot = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            dot += q_reg[e] * float(k[kv_off + e]);
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p_val = exp(score - m_new);
        l_i = l_i * alpha + p_val;
        for (uint e = 0; e < elems; ++e) {
            acc[e] = acc[e] * alpha + p_val * float(v[kv_off + e]);
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    ulong out_base = (ulong(b) * ulong(p.Lq) + ulong(q_idx)) * ulong(p.H * p.D)
        + ulong(h * p.D)
        + ulong(d_start);
    for (uint e = 0; e < elems; ++e) {
        out[out_base + e] = half(acc[e] * inv_l);
    }
}
"#;

static PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> = OnceLock::new();

fn get_pipeline(dev: &MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let map_mutex = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (dev.id(), name);
    {
        let guard = map_mutex
            .lock()
            .map_err(|_| candle_core::Error::Msg("metal_fused pipeline mutex poisoned".into()))?;
        if let Some(pl) = guard.get(&key) {
            return Ok(pl.clone());
        }
    }
    let mtl_dev = dev.metal_device();
    let lib = mtl_dev
        .new_library_with_source(FUSED_METAL_SRC, None)
        .map_err(|e| candle_core::Error::Msg(format!("MSL compile error: {e}")))?;
    let func = lib
        .get_function(name, None)
        .map_err(|e| candle_core::Error::Msg(format!("MSL function '{name}' not found: {e}")))?;
    let pl = mtl_dev
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| candle_core::Error::Msg(format!("MSL pipeline '{name}' error: {e}")))?;

    let mut guard = map_mutex
        .lock()
        .map_err(|_| candle_core::Error::Msg("metal_fused pipeline mutex poisoned".into()))?;
    guard.insert(key, pl.clone());
    Ok(pl)
}

#[inline]
pub fn metal_fused_enabled(dev: &Device, dtype: DType) -> bool {
    if !dev.is_metal() || dtype != DType::F16 {
        return false;
    }
    std::env::var("SPANCALL_DISABLE_METAL_FUSED")
        .map(|v| v != "1")
        .unwrap_or(true)
}

#[repr(C)]
struct RopeSplitParams {
    b: u32,
    l: u32,
    h: u32,
    d: u32,
}

/// Fused QKV split + F32-accumulated RoPE on Metal:
/// `qkv` `[B, L, 3*H*D]` F16 + `cos, sin` `[L, D/2]` F32 -> `(Q, K, V)` each `[B, H, L, D]` F16.
///
/// Writes to three separate 0-offset Metal buffers (in a single kernel launch) so
/// downstream `candle_nn::ops::sdpa` never hits Candle 0.9.2's element-vs-byte
/// `start_offset` bug on non-zero-offset slices.
pub fn fused_rope_split_f16(
    qkv: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    b: usize,
    l: usize,
    h: usize,
    d: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let qkv_c = if qkv.is_contiguous() { qkv.clone() } else { qkv.contiguous()? };
    let cos_c = if cos.dtype() == DType::F32 && cos.is_contiguous() {
        cos.clone()
    } else {
        cos.to_dtype(DType::F32)?.contiguous()?
    };
    let sin_c = if sin.dtype() == DType::F32 && sin.is_contiguous() {
        sin.clone()
    } else {
        sin.to_dtype(DType::F32)?.contiguous()?
    };

    let out_shape = Shape::from_dims(&[b, h, l, d]);
    let out_elems = out_shape.elem_count();

    let (q_stor, k_stor, v_stor) = {
        let (s_qkv, l_qkv) = qkv_c.storage_and_layout();
        let (s_cos, l_cos) = cos_c.storage_and_layout();
        let (s_sin, l_sin) = sin_c.storage_and_layout();
        let (m_qkv, m_cos, m_sin) = match (&*s_qkv, &*s_cos, &*s_sin) {
            (Storage::Metal(q), Storage::Metal(c), Storage::Metal(s)) => (q, c, s),
            _ => candle_core::bail!("metal_fused_rope_split_f16 requires Metal tensors"),
        };
        let dev = m_qkv.device();
        let pl = get_pipeline(dev, "rope_split_f16")?;
        let q_buf = dev.new_buffer(out_elems, DType::F16, "metal_rope_q_out")?;
        let k_buf = dev.new_buffer(out_elems, DType::F16, "metal_rope_k_out")?;
        let v_buf = dev.new_buffer(out_elems, DType::F16, "metal_rope_v_out")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(m_qkv.buffer()), l_qkv.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(m_cos.buffer()), l_cos.start_offset() * DType::F32.size_in_bytes());
        enc.set_buffer(2, Some(m_sin.buffer()), l_sin.start_offset() * DType::F32.size_in_bytes());
        enc.set_buffer(3, Some(&q_buf), 0);
        enc.set_buffer(4, Some(&k_buf), 0);
        enc.set_buffer(5, Some(&v_buf), 0);
        let params = RopeSplitParams {
            b: b as u32,
            l: l as u32,
            h: h as u32,
            d: d as u32,
        };
        enc.set_bytes(6, &params);
        enc.use_resource(m_qkv.buffer(), MTLResourceUsage::Read);
        enc.use_resource(m_cos.buffer(), MTLResourceUsage::Read);
        enc.use_resource(m_sin.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*q_buf, MTLResourceUsage::Write);
        enc.use_resource(&*k_buf, MTLResourceUsage::Write);
        enc.use_resource(&*v_buf, MTLResourceUsage::Write);
        let half_d = (d / 2).max(1);
        let grid = MTLSize {
            width: l,
            height: b * h,
            depth: 1,
        };
        let tg = MTLSize {
            width: half_d,
            height: 1,
            depth: 1,
        };
        enc.dispatch_thread_groups(grid, tg);
        (
            Storage::Metal(MetalStorage::new(q_buf, dev.clone(), out_elems, DType::F16)),
            Storage::Metal(MetalStorage::new(k_buf, dev.clone(), out_elems, DType::F16)),
            Storage::Metal(MetalStorage::new(v_buf, dev.clone(), out_elems, DType::F16)),
        )
    };

    let q = Tensor::from_storage(q_stor, out_shape.clone(), BackpropOp::none(), false);
    let k = Tensor::from_storage(k_stor, out_shape.clone(), BackpropOp::none(), false);
    let v = Tensor::from_storage(v_stor, out_shape, BackpropOp::none(), false);
    Ok((q, k, v))
}

#[repr(C)]
struct GateActParams {
    rows: u32,
    inter: u32,
}

struct FusedGateActOp {
    kernel_name: &'static str,
    b: usize,
    l: usize,
    inter: usize,
}

impl CustomOp1 for FusedGateActOp {
    fn name(&self) -> &'static str {
        self.kernel_name
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} is Metal-only", self.kernel_name)
    }

    fn metal_fwd(&self, s: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
        let dev = s.device();
        let use_vec4 = self.inter % 4 == 0 && (l.start_offset() % 4 == 0);
        let kernel = match (self.kernel_name, use_vec4) {
            ("swiglu_f16", true) => "swiglu_f16_vec4",
            ("geglu_f16", true) => "geglu_f16_vec4",
            (name, _) => name,
        };
        let eff_inter = if use_vec4 { self.inter / 4 } else { self.inter };
        let pl = get_pipeline(dev, kernel)?;
        let out_shape = Shape::from_dims(&[self.b, self.l, self.inter]);
        let out_elems = out_shape.elem_count();
        let out_buf = dev.new_buffer(out_elems, DType::F16, kernel)?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(s.buffer()), l.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(&out_buf), 0);
        let rows = self.b * self.l;
        let params = GateActParams {
            rows: rows as u32,
            inter: eff_inter as u32,
        };
        enc.set_bytes(2, &params);
        enc.use_resource(s.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*out_buf, MTLResourceUsage::Write);
        let tg_x = 256usize.min(eff_inter.next_power_of_two().max(32));
        let groups_x = (eff_inter + tg_x - 1) / tg_x;
        enc.dispatch_thread_groups(
            MTLSize { width: groups_x, height: rows, depth: 1 },
            MTLSize { width: tg_x, height: 1, depth: 1 },
        );
        Ok((MetalStorage::new(out_buf, dev.clone(), out_elems, DType::F16), out_shape))
    }
}

/// Fused SwiGLU `silu(a) * b` on contiguous `[B, L, 2*M]` F16 -> `[B, L, M]` F16.
pub fn fused_swiglu_f16(gu: &Tensor) -> Result<Tensor> {
    let (b, l, two_m) = gu.dims3()?;
    let gu_c = if gu.is_contiguous() { gu.clone() } else { gu.contiguous()? };
    gu_c.apply_op1_no_bwd(&FusedGateActOp {
        kernel_name: "swiglu_f16",
        b,
        l,
        inter: two_m / 2,
    })
}

/// Fused GeGLU `gelu_erf(a) * b` on contiguous `[B, L, 2*M]` F16 -> `[B, L, M]` F16.
pub fn fused_geglu_f16(gu: &Tensor) -> Result<Tensor> {
    let (b, l, two_m) = gu.dims3()?;
    let gu_c = if gu.is_contiguous() { gu.clone() } else { gu.contiguous()? };
    gu_c.apply_op1_no_bwd(&FusedGateActOp {
        kernel_name: "geglu_f16",
        b,
        l,
        inter: two_m / 2,
    })
}

#[repr(C)]
struct RmsNormParams {
    rows: u32,
    d: u32,
    eps: f32,
}

struct FusedNormOp {
    kernel_name: &'static str,
    b: usize,
    l: usize,
    d: usize,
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
        candle_core::bail!("{} is Metal-only", self.kernel_name)
    }

    fn metal_fwd(
        &self,
        s_x: &MetalStorage,
        l_x: &Layout,
        s_w: &MetalStorage,
        l_w: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let dev = s_x.device();
        let use_vec4 = self.d % 4 == 0 && l_x.start_offset() % 4 == 0 && l_w.start_offset() % 4 == 0;
        let kernel = match (self.kernel_name, use_vec4) {
            ("rmsnorm_f16", true) => "rmsnorm_f16_vec4",
            ("layernorm_f16", true) => "layernorm_f16_vec4",
            (name, _) => name,
        };
        let eff_d = if use_vec4 { self.d / 4 } else { self.d };
        let pl = get_pipeline(dev, kernel)?;
        let out_shape = Shape::from_dims(&[self.b, self.l, self.d]);
        let out_elems = out_shape.elem_count();
        let out_buf = dev.new_buffer(out_elems, DType::F16, kernel)?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(s_x.buffer()), l_x.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(s_w.buffer()), l_w.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(2, Some(&out_buf), 0);
        let params = RmsNormParams {
            rows: (self.b * self.l) as u32,
            d: eff_d as u32,
            eps: self.eps,
        };
        enc.set_bytes(3, &params);
        enc.use_resource(s_x.buffer(), MTLResourceUsage::Read);
        enc.use_resource(s_w.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*out_buf, MTLResourceUsage::Write);
        let tg_size = 256usize.min(eff_d.next_power_of_two().max(32));
        enc.dispatch_thread_groups(
            MTLSize { width: self.b * self.l, height: 1, depth: 1 },
            MTLSize { width: tg_size, height: 1, depth: 1 },
        );
        Ok((MetalStorage::new(out_buf, dev.clone(), out_elems, DType::F16), out_shape))
    }
}

/// Fused single-pass `simd_sum` RMSNorm on `[B, L, D]` F16 with weight `[D]` F16.
pub fn fused_rmsnorm_f16(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let (b, l, d) = x.dims3()?;
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };
    x_c.apply_op2_no_bwd(
        &w_c,
        &FusedNormOp {
            kernel_name: "rmsnorm_f16",
            b,
            l,
            d,
            eps: eps as f32,
        },
    )
}

/// Fused single-pass bias-free LayerNorm on `[B, L, D]` F16 with weight `[D]` F16.
pub fn fused_layernorm_f16(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let (b, l, d) = x.dims3()?;
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };
    x_c.apply_op2_no_bwd(
        &w_c,
        &FusedNormOp {
            kernel_name: "layernorm_f16",
            b,
            l,
            d,
            eps: eps as f32,
        },
    )
}

fn fused_add_norm_impl(
    kernel_name: &'static str,
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let (b, l, d) = x.dims3()?;
    let x_c = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
    let r_c = if residual.is_contiguous() { residual.clone() } else { residual.contiguous()? };
    let w_c = if weight.is_contiguous() { weight.clone() } else { weight.contiguous()? };

    let out_shape = Shape::from_dims(&[b, l, d]);
    let out_elems = out_shape.elem_count();

    let (sum_stor, norm_stor) = {
        let (s_x, l_x) = x_c.storage_and_layout();
        let (s_r, l_r) = r_c.storage_and_layout();
        let (s_w, l_w) = w_c.storage_and_layout();
        let (m_x, m_r, m_w) = match (&*s_x, &*s_r, &*s_w) {
            (Storage::Metal(mx), Storage::Metal(mr), Storage::Metal(mw)) => (mx, mr, mw),
            _ => candle_core::bail!("{kernel_name} requires Metal tensors"),
        };
        let dev = m_x.device();
        let use_vec4 = d % 4 == 0
            && l_x.start_offset() % 4 == 0
            && l_r.start_offset() % 4 == 0
            && l_w.start_offset() % 4 == 0;
        let kernel = match (kernel_name, use_vec4) {
            ("add_rmsnorm_f16", true) => "add_rmsnorm_f16_vec4",
            ("add_layernorm_f16", true) => "add_layernorm_f16_vec4",
            (name, _) => name,
        };
        let eff_d = if use_vec4 { d / 4 } else { d };
        let pl = get_pipeline(dev, kernel)?;
        let sum_buf = dev.new_buffer(out_elems, DType::F16, "metal_add_norm_sum")?;
        let norm_buf = dev.new_buffer(out_elems, DType::F16, "metal_add_norm_out")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(m_x.buffer()), l_x.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(m_r.buffer()), l_r.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(2, Some(m_w.buffer()), l_w.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(3, Some(&sum_buf), 0);
        enc.set_buffer(4, Some(&norm_buf), 0);
        let params = RmsNormParams {
            rows: (b * l) as u32,
            d: eff_d as u32,
            eps: eps as f32,
        };
        enc.set_bytes(5, &params);
        enc.use_resource(m_x.buffer(), MTLResourceUsage::Read);
        enc.use_resource(m_r.buffer(), MTLResourceUsage::Read);
        enc.use_resource(m_w.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*sum_buf, MTLResourceUsage::Write);
        enc.use_resource(&*norm_buf, MTLResourceUsage::Write);
        let tg_size = 256usize.min(eff_d.next_power_of_two().max(32));
        enc.dispatch_thread_groups(
            MTLSize { width: b * l, height: 1, depth: 1 },
            MTLSize { width: tg_size, height: 1, depth: 1 },
        );
        (
            Storage::Metal(MetalStorage::new(sum_buf, dev.clone(), out_elems, DType::F16)),
            Storage::Metal(MetalStorage::new(norm_buf, dev.clone(), out_elems, DType::F16)),
        )
    };

    let sum_t = Tensor::from_storage(sum_stor, out_shape.clone(), BackpropOp::none(), false);
    let norm_t = Tensor::from_storage(norm_stor, out_shape, BackpropOp::none(), false);
    Ok((sum_t, norm_t))
}

/// Fused residual add + RMSNorm on Metal F16: returns `(x + residual, rmsnorm(x + residual))`.
pub fn fused_add_rmsnorm_f16(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    fused_add_norm_impl("add_rmsnorm_f16", x, residual, weight, eps)
}

/// Fused residual add + bias-free LayerNorm on Metal F16: returns `(x + residual, layernorm(x + residual))`.
pub fn fused_add_layernorm_f16(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    fused_add_norm_impl("add_layernorm_f16", x, residual, weight, eps)
}

#[repr(C)]
struct BandedAttnParams {
    b: u32,
    h: u32,
    lq: u32,
    lk: u32,
    d: u32,
    scale: f32,
    q_off: i32,
    k_off: i32,
    radius: i32,
    block_p: i32,
    has_key_pad: u32,
}

/// Fused analytic `O(L * W)` sliding-window attention on Metal F16:
/// `q` `[B, H, Lq, D]`, `k` `[B, H, Lk, D]`, `v` `[B, H, Lk, D]` -> `[B, Lq, H * D]` F16.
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
    key_pad: Option<&Tensor>,
) -> Result<Tensor> {
    let q_c = if q.is_contiguous() { q.clone() } else { q.contiguous()? };
    let k_c = if k.is_contiguous() { k.clone() } else { k.contiguous()? };
    let v_c = if v.is_contiguous() { v.clone() } else { v.contiguous()? };
    let (b, h, lq, d) = q_c.dims4()?;
    let (_bk, _hk, lk, _dk) = k_c.dims4()?;
    if d > 128 || d % 32 != 0 {
        candle_core::bail!("metal fused_banded_attn_f16 requires D <= 128 && D % 32 == 0, got {d}");
    }
    let kp_c = match key_pad {
        Some(kp) => Some(if kp.dtype() == DType::U32 && kp.is_contiguous() {
            kp.clone()
        } else {
            kp.to_dtype(DType::U32)?.contiguous()?
        }),
        None => None,
    };

    let out_shape = Shape::from_dims(&[b, lq, h * d]);
    let out_elems = out_shape.elem_count();

    let out_stor = {
        let (s_q, l_q) = q_c.storage_and_layout();
        let (s_k, l_k) = k_c.storage_and_layout();
        let (s_v, l_v) = v_c.storage_and_layout();
        let (m_q, m_k, m_v) = match (&*s_q, &*s_k, &*s_v) {
            (Storage::Metal(mq), Storage::Metal(mk), Storage::Metal(mv)) => (mq, mk, mv),
            _ => candle_core::bail!("metal fused_banded_attn_f16 requires Metal tensors"),
        };
        let kp_guard = kp_c.as_ref().map(|t| t.storage_and_layout());
        let dev = m_q.device();
        let pl = get_pipeline(dev, "banded_attn_f16")?;
        let out_buf = dev.new_buffer(out_elems, DType::F16, "metal_banded_attn_out")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(m_q.buffer()), l_q.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(m_k.buffer()), l_k.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(2, Some(m_v.buffer()), l_v.start_offset() * DType::F16.size_in_bytes());
        let has_key_pad = if let Some((ref s_kp, ref l_kp)) = kp_guard {
            let Storage::Metal(m_kp) = &**s_kp else {
                candle_core::bail!("key_pad must be Metal tensor");
            };
            enc.set_buffer(3, Some(m_kp.buffer()), l_kp.start_offset() * DType::U32.size_in_bytes());
            enc.use_resource(m_kp.buffer(), MTLResourceUsage::Read);
            1u32
        } else {
            // Bind Q as a valid dummy buffer for slot 3 (never read when has_key_pad == 0).
            enc.set_buffer(3, Some(m_q.buffer()), 0);
            0u32
        };
        enc.set_buffer(4, Some(&out_buf), 0);
        let params = BandedAttnParams {
            b: b as u32,
            h: h as u32,
            lq: lq as u32,
            lk: lk as u32,
            d: d as u32,
            scale,
            q_off: q_off as i32,
            k_off: k_off as i32,
            radius: radius as i32,
            block_p: block_p as i32,
            has_key_pad,
        };
        enc.set_bytes(5, &params);
        enc.use_resource(m_q.buffer(), MTLResourceUsage::Read);
        enc.use_resource(m_k.buffer(), MTLResourceUsage::Read);
        enc.use_resource(m_v.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*out_buf, MTLResourceUsage::Write);
        let q_groups = (lq + 7) / 8;
        enc.dispatch_thread_groups(
            MTLSize { width: q_groups, height: b * h, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Storage::Metal(MetalStorage::new(out_buf, dev.clone(), out_elems, DType::F16))
    };

    Ok(Tensor::from_storage(out_stor, out_shape, BackpropOp::none(), false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Module;

    #[test]
    fn test_metal_fused_kernels_match_reference() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let (b, l, h, d) = (1, 64, 8, 128);
        let qkv_data: Vec<f32> = (0..(b * l * 3 * h * d))
            .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let qkv_f32 = Tensor::from_vec(qkv_data, (b, l, 3 * h * d), &dev)?;
        let qkv_f16 = qkv_f32.to_dtype(DType::F16)?;

        let half_d = d / 2;
        let cos_data: Vec<f32> = (0..(l * half_d)).map(|i| ((i as f32) * 0.1).cos()).collect();
        let sin_data: Vec<f32> = (0..(l * half_d)).map(|i| ((i as f32) * 0.1).sin()).collect();
        let cos = Tensor::from_vec(cos_data, (l, half_d), &dev)?;
        let sin = Tensor::from_vec(sin_data, (l, half_d), &dev)?;

        // 1. fused_rope_split_f16 + downstream Metal SDPA parity (catches non-zero start_offset bugs)
        let (q_f, k_f, v_f) = fused_rope_split_f16(&qkv_f16, &cos, &sin, b, l, h, d)?;
        let qkv_ref = qkv_f32.reshape((b, l, 3, h, d))?.permute((2, 0, 3, 1, 4))?;
        let q_ref = candle_nn::rotary_emb::rope(&qkv_ref.get(0)?.contiguous()?, &cos, &sin)?;
        let k_ref = candle_nn::rotary_emb::rope(&qkv_ref.get(1)?.contiguous()?, &cos, &sin)?;
        let v_ref = qkv_ref.get(2)?.contiguous()?;
        let fused_all = Tensor::stack(&[&q_f, &k_f, &v_f], 0)?;
        let ref_all = Tensor::stack(&[&q_ref, &k_ref, &v_ref], 0)?;
        let diff_rope = (fused_all.to_dtype(DType::F32)? - ref_all)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_rope < 3e-3, "metal fused_rope_split_f16 drift={diff_rope}");

        let scale = 1.0f32 / (d as f32).sqrt();
        let sdpa_out = candle_nn::ops::sdpa(&q_f, &k_f, &v_f, None, false, scale, 1.0)?
            .to_dtype(DType::F32)?;
        let att_ref = candle_nn::ops::softmax_last_dim(
            &(q_ref.matmul(&k_ref.transpose(candle_core::D::Minus2, candle_core::D::Minus1)?.contiguous()?)? * (scale as f64))?,
        )?
        .matmul(&v_ref)?;
        let diff_sdpa = (sdpa_out - att_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_sdpa < 5e-3, "metal fused_rope_split_f16 + sdpa drift={diff_sdpa}");

        // 2. fused_swiglu_f16
        let m = 3072;
        let gu_data: Vec<f32> = (0..(b * l * 2 * m))
            .map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let gu_f32 = Tensor::from_vec(gu_data, (b, l, 2 * m), &dev)?;
        let gu_f16 = gu_f32.to_dtype(DType::F16)?;
        let sw_fused = fused_swiglu_f16(&gu_f16)?.to_dtype(DType::F32)?;
        let chunks = gu_f32.chunk(2, candle_core::D::Minus1)?;
        let sw_ref = (chunks[0].silu()? * &chunks[1])?;
        let diff_sw = (sw_fused - sw_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_sw < 5e-3, "metal fused_swiglu_f16 drift={diff_sw}");

        // 3. fused_geglu_f16
        let ge_fused = fused_geglu_f16(&gu_f16)?.to_dtype(DType::F32)?;
        let ge_ref = (chunks[0].gelu_erf()? * &chunks[1])?;
        let diff_ge = (ge_fused - ge_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_ge < 5e-3, "metal fused_geglu_f16 drift={diff_ge}");

        // 4. fused_rmsnorm_f16
        let x_data: Vec<f32> = (0..(b * l * 1024))
            .map(|i| (((i * 11) % 31) as f32 - 15.0) * 0.08)
            .collect();
        let w_data: Vec<f32> = (0..1024).map(|i| 0.8 + (i as f32) * 0.0003).collect();
        let x_f32 = Tensor::from_vec(x_data, (b, l, 1024), &dev)?;
        let w_f32 = Tensor::from_vec(w_data, 1024, &dev)?;
        let rn_fused = fused_rmsnorm_f16(&x_f32.to_dtype(DType::F16)?, &w_f32.to_dtype(DType::F16)?, 1e-6)?.to_dtype(DType::F32)?;
        let rn_ref = candle_nn::RmsNorm::new(w_f32.clone(), 1e-6).forward(&x_f32)?;
        let diff_rn = (rn_fused - rn_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_rn < 5e-3, "metal fused_rmsnorm_f16 drift={diff_rn}");

        // 5. fused_add_rmsnorm_f16
        let r_data: Vec<f32> = (0..(b * l * 1024))
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.06)
            .collect();
        let r_f32 = Tensor::from_vec(r_data, (b, l, 1024), &dev)?;
        let (sum_rn, norm_rn) = fused_add_rmsnorm_f16(
            &x_f32.to_dtype(DType::F16)?,
            &r_f32.to_dtype(DType::F16)?,
            &w_f32.to_dtype(DType::F16)?,
            1e-6,
        )?;
        let sum_ref = (&x_f32 + &r_f32)?;
        let rn_add_ref = candle_nn::RmsNorm::new(w_f32.clone(), 1e-6).forward(&sum_ref)?;
        let diff_sum = (sum_rn.to_dtype(DType::F32)? - &sum_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let diff_add_rn = (norm_rn.to_dtype(DType::F32)? - rn_add_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_sum < 3e-3, "metal fused_add_rmsnorm_f16 sum drift={diff_sum}");
        assert!(diff_add_rn < 5e-3, "metal fused_add_rmsnorm_f16 norm drift={diff_add_rn}");

        // 6. fused_layernorm_f16 & fused_add_layernorm_f16
        let zero_b = Tensor::zeros(1024, DType::F32, &dev)?;
        let ln_ref_mod = candle_nn::LayerNorm::new(w_f32.clone(), zero_b, 1e-5);
        let ln_fused = fused_layernorm_f16(&x_f32.to_dtype(DType::F16)?, &w_f32.to_dtype(DType::F16)?, 1e-5)?.to_dtype(DType::F32)?;
        let ln_ref = ln_ref_mod.forward(&x_f32)?;
        let diff_ln = (ln_fused - ln_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_ln < 5e-3, "metal fused_layernorm_f16 drift={diff_ln}");

        let (sum_ln, norm_ln) = fused_add_layernorm_f16(
            &x_f32.to_dtype(DType::F16)?,
            &r_f32.to_dtype(DType::F16)?,
            &w_f32.to_dtype(DType::F16)?,
            1e-5,
        )?;
        let ln_add_ref = ln_ref_mod.forward(&sum_ref)?;
        let diff_sum_ln = (sum_ln.to_dtype(DType::F32)? - &sum_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let diff_add_ln = (norm_ln.to_dtype(DType::F32)? - ln_add_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_sum_ln < 3e-3, "metal fused_add_layernorm_f16 sum drift={diff_sum_ln}");
        assert!(diff_add_ln < 5e-3, "metal fused_add_layernorm_f16 norm drift={diff_add_ln}");

        // 7. fused_banded_attn_f16 (sliding window radius=16 on L=64)
        let radius = 16usize;
        let banded = fused_banded_attn_f16(&q_f, &k_f, &v_f, scale, 0, 0, radius, 0, None)?
            .to_dtype(DType::F32)?;
        let mut mask_vals = vec![0.0_f32; l * l];
        for i in 0..l {
            for j in 0..l {
                if i.abs_diff(j) > radius {
                    mask_vals[i * l + j] = -1e9_f32;
                }
            }
        }
        let mask_t = Tensor::from_vec(mask_vals, (1, 1, l, l), &dev)?;
        let banded_ref = candle_nn::ops::softmax_last_dim(
            &(q_ref.matmul(&k_ref.transpose(candle_core::D::Minus2, candle_core::D::Minus1)?.contiguous()?)? * (scale as f64))?
                .broadcast_add(&mask_t)?,
        )?
        .matmul(&v_ref)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, l, h * d))?;
        let diff_banded = (banded - banded_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_banded < 5e-3, "metal fused_banded_attn_f16 drift={diff_banded}");
        Ok(())
    }
}
