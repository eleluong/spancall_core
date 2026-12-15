//! Custom fused Apple Metal shaders (MSL) for UltraBERT & ModernBERT.
//!
//! All ops execute 100% on-device via `candle_core::CustomOp*` returning `MetalStorage`
//! directly (zero CPU copies, zero host syncs, zero Candle fork):
//! - `fused_rope_split_f16`: splits `[B, L, 3*H*D]` F16 QKV + F32 `(cos, sin)` -> `(Q, K, V)` each `[B, H, L, D]` F16 (separate 0-offset buffers for Candle Metal SDPA)
//! - `fused_swiglu_f16`: fused `silu(a) * b` on `[B, L, 2*M]` F16 -> `[B, L, M]` F16
//! - `fused_geglu_f16`: fused `gelu_erf(a) * b` on `[B, L, 2*M]` F16 -> `[B, L, M]` F16
//! - `fused_rmsnorm_f16`: single-pass `simd_sum` RMSNorm `[B, L, D]` F16 -> `[B, L, D]` F16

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

// gu: [rows, 2 * inter] (half) -> out: [rows, inter] (half)
kernel void swiglu_f16(
    device const half* gu [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant GateActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.rows) * ulong(p.inter);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.inter);
    ulong col = ulong(gid) % ulong(p.inter);
    ulong base = row * ulong(2 * p.inter);
    float a = float(gu[base + col]);
    float b = float(gu[base + ulong(p.inter) + col]);
    float silu_a = a / (1.0f + exp(-a));
    out[gid] = half(silu_a * b);
}

inline float erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

kernel void geglu_f16(
    device const half* gu [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant GateActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.rows) * ulong(p.inter);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.inter);
    ulong col = ulong(gid) % ulong(p.inter);
    ulong base = row * ulong(2 * p.inter);
    float a = float(gu[base + col]);
    float b = float(gu[base + ulong(p.inter) + col]);
    float gelu_a = 0.5f * a * (1.0f + erf_approx(a * 0.7071067811865475f));
    out[gid] = half(gelu_a * b);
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
    float total = 0.0f;
    if (simd_gid == 0) {
        float val = (simd_lane < n_warps) ? shared[simd_lane] : 0.0f;
        total = simd_sum(val);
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
        let pl = get_pipeline(dev, self.kernel_name)?;
        let out_shape = Shape::from_dims(&[self.b, self.l, self.inter]);
        let out_elems = out_shape.elem_count();
        let out_buf = dev.new_buffer(out_elems, DType::F16, self.kernel_name)?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(s.buffer()), l.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(&out_buf), 0);
        let params = GateActParams {
            rows: (self.b * self.l) as u32,
            inter: self.inter as u32,
        };
        enc.set_bytes(2, &params);
        enc.use_resource(s.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*out_buf, MTLResourceUsage::Write);
        let tg_size = 256usize;
        let groups = (out_elems + tg_size - 1) / tg_size;
        enc.dispatch_thread_groups(
            MTLSize { width: groups, height: 1, depth: 1 },
            MTLSize { width: tg_size, height: 1, depth: 1 },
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

struct FusedRmsNormOp {
    b: usize,
    l: usize,
    d: usize,
    eps: f32,
}

impl CustomOp2 for FusedRmsNormOp {
    fn name(&self) -> &'static str {
        "metal_fused_rmsnorm_f16"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("metal_fused_rmsnorm_f16 is Metal-only")
    }

    fn metal_fwd(
        &self,
        s_x: &MetalStorage,
        l_x: &Layout,
        s_w: &MetalStorage,
        l_w: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let dev = s_x.device();
        let pl = get_pipeline(dev, "rmsnorm_f16")?;
        let out_shape = Shape::from_dims(&[self.b, self.l, self.d]);
        let out_elems = out_shape.elem_count();
        let out_buf = dev.new_buffer(out_elems, DType::F16, "metal_rmsnorm_out")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pl);
        enc.set_buffer(0, Some(s_x.buffer()), l_x.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(1, Some(s_w.buffer()), l_w.start_offset() * DType::F16.size_in_bytes());
        enc.set_buffer(2, Some(&out_buf), 0);
        let params = RmsNormParams {
            rows: (self.b * self.l) as u32,
            d: self.d as u32,
            eps: self.eps,
        };
        enc.set_bytes(3, &params);
        enc.use_resource(s_x.buffer(), MTLResourceUsage::Read);
        enc.use_resource(s_w.buffer(), MTLResourceUsage::Read);
        enc.use_resource(&*out_buf, MTLResourceUsage::Write);
        let tg_size = 256usize.min(self.d.next_power_of_two().max(32));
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
        &FusedRmsNormOp {
            b,
            l,
            d,
            eps: eps as f32,
        },
    )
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
        let rn_ref = candle_nn::RmsNorm::new(w_f32, 1e-6).forward(&x_f32)?;
        let diff_rn = (rn_fused - rn_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_rn < 5e-3, "metal fused_rmsnorm_f16 drift={diff_rn}");
        Ok(())
    }
}
