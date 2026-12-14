//! Phase 2B: Zero-copy CUDA W8A8 INT8 Tensor Core GEMM via `cublasGemmEx` + fused PTX kernels.
//!
//! Executes `Y_i32 = X_i8 @ W_i8^T` on NVIDIA Tensor Cores (`CUDA_R_8I -> CUDA_R_32I`)
//! completely on-device via `candle_core::CustomOp1` (zero PCIe roundtrips, zero host syncs):
//! 1. `quantize_rows_{f32,f16,bf16}_to_i8`: dynamic per-row activation quantization directly from
//!    F32/F16/BF16 activations into reusable device scratch (`a_inv_scales[m] = max_abs / 127.0`).
//! 2. `cublasGemmEx`: INT8 Tensor Core GEMM using Candle's shared `CudaBlas` handle.
//! 3. `dequantize_i32_to_{f32,f16,bf16}`: fused multiply-by-inv-scale + bias directly into the
//!    returned `CudaStorage` (F32/F16/BF16).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::cuda_backend::cudarc;
use candle_core::cuda_backend::{CudaDevice, CudaStorageSlice, DeviceId};
use candle_core::{CpuStorage, CudaStorage, CustomOp1, DType, Device, Layout, Module, Result, Shape, Tensor};
use cudarc::cublas::{CudaBlas, sys as cublas_sys};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::{bf16, f16};

use crate::quant::Int8Weight;

const W8A8_MODULE_NAME: &str = "spancall_w8a8_int8_v2";

const W8A8_CUDA_SRC: &str = r#"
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

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return (unsigned short)((u >> 16) | 0x0040U);
    }
    unsigned int lsb = (u >> 16) & 1U;
    unsigned int rounding_bias = 0x7fffU + lsb;
    return (unsigned short)((u + rounding_bias) >> 16);
}

extern "C" __global__ void quantize_rows_f32_to_i8(
    const float* __restrict__ x,
    signed char* __restrict__ x_q,
    float* __restrict__ a_inv_scales,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    float local_max = 0.0f;
    const float* row = x + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(row[k]);
        if (v > local_max) local_max = v;
    }
    shared_max[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && shared_max[tid + stride] > shared_max[tid]) {
            shared_max[tid] = shared_max[tid + stride];
        }
        __syncthreads();
    }

    float max_abs = shared_max[0];
    float scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 1.0f;
    if (tid == 0) {
        a_inv_scales[m] = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    }
    signed char* dst = x_q + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float q = rintf(row[k] * scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[k] = (signed char)q;
    }
}

extern "C" __global__ void quantize_rows_f16_to_i8(
    const unsigned short* __restrict__ x,
    signed char* __restrict__ x_q,
    float* __restrict__ a_inv_scales,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    float local_max = 0.0f;
    const unsigned short* row = x + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(f16_to_f32(row[k]));
        if (v > local_max) local_max = v;
    }
    shared_max[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && shared_max[tid + stride] > shared_max[tid]) {
            shared_max[tid] = shared_max[tid + stride];
        }
        __syncthreads();
    }

    float max_abs = shared_max[0];
    float scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 1.0f;
    if (tid == 0) {
        a_inv_scales[m] = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    }
    signed char* dst = x_q + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float q = rintf(f16_to_f32(row[k]) * scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[k] = (signed char)q;
    }
}

extern "C" __global__ void quantize_rows_bf16_to_i8(
    const unsigned short* __restrict__ x,
    signed char* __restrict__ x_q,
    float* __restrict__ a_inv_scales,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    float local_max = 0.0f;
    const unsigned short* row = x + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(bf16_to_f32(row[k]));
        if (v > local_max) local_max = v;
    }
    shared_max[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && shared_max[tid + stride] > shared_max[tid]) {
            shared_max[tid] = shared_max[tid + stride];
        }
        __syncthreads();
    }

    float max_abs = shared_max[0];
    float scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 1.0f;
    if (tid == 0) {
        a_inv_scales[m] = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    }
    signed char* dst = x_q + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float q = rintf(bf16_to_f32(row[k]) * scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[k] = (signed char)q;
    }
}

extern "C" __global__ void geglu_quantize_f16_to_i8(
    const unsigned short* __restrict__ x,
    signed char* __restrict__ x_q,
    float* __restrict__ a_inv_scales,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    float local_max = 0.0f;
    const unsigned short* row = x + (size_t)m * (size_t)(2 * K);
    for (int k = tid; k < K; k += blockDim.x) {
        float a = f16_to_f32(row[k]);
        float b = f16_to_f32(row[k + K]);
        float g = 0.5f * a * (1.0f + erff(a * 0.7071067811865475f)) * b;
        float av = fabsf(g);
        if (av > local_max) local_max = av;
    }
    shared_max[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && shared_max[tid + stride] > shared_max[tid]) {
            shared_max[tid] = shared_max[tid + stride];
        }
        __syncthreads();
    }

    float max_abs = shared_max[0];
    float scale = (max_abs > 1e-8f) ? (127.0f / max_abs) : 1.0f;
    if (tid == 0) {
        a_inv_scales[m] = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    }
    signed char* dst = x_q + (size_t)m * (size_t)K;
    for (int k = tid; k < K; k += blockDim.x) {
        float a = f16_to_f32(row[k]);
        float b = f16_to_f32(row[k + K]);
        float g = 0.5f * a * (1.0f + erff(a * 0.7071067811865475f)) * b;
        float q = rintf(g * scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[k] = (signed char)q;
    }
}

extern "C" __global__ void dequantize_i32_to_f32(
    const int* __restrict__ y_i32,
    const float* __restrict__ a_inv_scales,
    const float* __restrict__ w_inv_scales,
    const float* __restrict__ bias,
    int has_bias,
    float* __restrict__ out,
    int M,
    int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float w_inv = w_inv_scales[n];
    float b = has_bias ? bias[n] : 0.0f;
    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        size_t idx = (size_t)m * (size_t)N + (size_t)n;
        out[idx] = (float)y_i32[idx] * (a_inv_scales[m] * w_inv) + b;
    }
}

extern "C" __global__ void dequantize_i32_to_f16(
    const int* __restrict__ y_i32,
    const float* __restrict__ a_inv_scales,
    const float* __restrict__ w_inv_scales,
    const float* __restrict__ bias,
    int has_bias,
    unsigned short* __restrict__ out,
    int M,
    int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float w_inv = w_inv_scales[n];
    float b = has_bias ? bias[n] : 0.0f;
    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        size_t idx = (size_t)m * (size_t)N + (size_t)n;
        float val = (float)y_i32[idx] * (a_inv_scales[m] * w_inv) + b;
        out[idx] = f32_to_f16(val);
    }
}

extern "C" __global__ void dequantize_i32_to_bf16(
    const int* __restrict__ y_i32,
    const float* __restrict__ a_inv_scales,
    const float* __restrict__ w_inv_scales,
    const float* __restrict__ bias,
    int has_bias,
    unsigned short* __restrict__ out,
    int M,
    int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float w_inv = w_inv_scales[n];
    float b = has_bias ? bias[n] : 0.0f;
    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        size_t idx = (size_t)m * (size_t)N + (size_t)n;
        float val = (float)y_i32[idx] * (a_inv_scales[m] * w_inv) + b;
        out[idx] = f32_to_bf16(val);
    }
}
"#;

static W8A8_PTX_SRC: OnceLock<std::result::Result<String, String>> = OnceLock::new();

fn compiled_ptx_src() -> anyhow::Result<&'static str> {
    let res = W8A8_PTX_SRC.get_or_init(|| {
        cudarc::nvrtc::compile_ptx(W8A8_CUDA_SRC)
            .map(|ptx| ptx.to_src())
            .map_err(|e| format!("nvrtc compile_ptx W8A8_CUDA_SRC failed: {e}"))
    });
    match res {
        Ok(s) => Ok(s.as_str()),
        Err(msg) => anyhow::bail!("{msg}"),
    }
}

/// Per-device grow-only scratchpad shared across all `CudaInt8Linear` layers on that device.
/// Eliminates per-layer `cuMemAlloc` + `cuMemset` + `cuMemFree` overhead.
struct CudaInt8Scratch {
    x_q: Option<CudaSlice<i8>>,
    a_inv_scales: Option<CudaSlice<f32>>,
    y_i32: Option<CudaSlice<i32>>,
}

impl CudaInt8Scratch {
    fn new() -> Self {
        Self {
            x_q: None,
            a_inv_scales: None,
            y_i32: None,
        }
    }

    fn ensure_capacity(
        &mut self,
        dev: &CudaDevice,
        mk: usize,
        m: usize,
        mn: usize,
    ) -> Result<()> {
        if self.x_q.as_ref().map_or(0, |s| s.len()) < mk {
            self.x_q = Some(unsafe { dev.alloc::<i8>(mk)? });
        }
        if self.a_inv_scales.as_ref().map_or(0, |s| s.len()) < m {
            self.a_inv_scales = Some(unsafe { dev.alloc::<f32>(m)? });
        }
        if self.y_i32.as_ref().map_or(0, |s| s.len()) < mn {
            self.y_i32 = Some(unsafe { dev.alloc::<i32>(mn)? });
        }
        Ok(())
    }
}

static SCRATCH_REGISTRY: OnceLock<Mutex<HashMap<DeviceId, Arc<Mutex<CudaInt8Scratch>>>>> =
    OnceLock::new();

fn device_scratch(dev_id: DeviceId) -> Arc<Mutex<CudaInt8Scratch>> {
    let map = SCRATCH_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().expect("CudaInt8Scratch registry poisoned");
    guard
        .entry(dev_id)
        .or_insert_with(|| Arc::new(Mutex::new(CudaInt8Scratch::new())))
        .clone()
}

pub struct CudaInt8Linear {
    stream: Arc<CudaStream>,
    blas: Arc<CudaBlas>,
    q_f32: CudaFunction,
    q_f16: CudaFunction,
    q_bf16: CudaFunction,
    q_geglu_f16: CudaFunction,
    deq_f32: CudaFunction,
    deq_f16: CudaFunction,
    deq_bf16: CudaFunction,
    weight_i8: CudaSlice<i8>,
    weight_inv_scale: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    scratch: Arc<Mutex<CudaInt8Scratch>>,
    out_features: usize,
    in_features: usize,
    out_dtype: DType,
}

impl CudaInt8Linear {
    pub fn new(
        weight: Int8Weight,
        bias_vec: Option<Vec<f32>>,
        out_dtype: DType,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let blas = cuda_dev.cublas_handle();
        let ptx_src = compiled_ptx_src()?;

        let q_f32 = cuda_dev
            .get_or_load_custom_func("quantize_rows_f32_to_i8", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();
        let q_f16 = cuda_dev
            .get_or_load_custom_func("quantize_rows_f16_to_i8", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();
        let q_bf16 = cuda_dev
            .get_or_load_custom_func("quantize_rows_bf16_to_i8", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();
        let q_geglu_f16 = cuda_dev
            .get_or_load_custom_func("geglu_quantize_f16_to_i8", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();
        let deq_f32 = cuda_dev
            .get_or_load_custom_func("dequantize_i32_to_f32", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();
        let deq_f16 = cuda_dev
            .get_or_load_custom_func("dequantize_i32_to_f16", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();
        let deq_bf16 = cuda_dev
            .get_or_load_custom_func("dequantize_i32_to_bf16", W8A8_MODULE_NAME, ptx_src)?
            .into_cuda_function();

        let inv_scales: Vec<f32> = weight
            .scales
            .iter()
            .map(|&s| if s > 1e-12 { 1.0 / s } else { 0.0 })
            .collect();

        let weight_i8 = stream.clone_htod(&weight.data)?;
        let weight_inv_scale = stream.clone_htod(&inv_scales)?;
        let bias = match bias_vec {
            Some(b) => Some(stream.clone_htod(&b)?),
            None => None,
        };
        let scratch = device_scratch(cuda_dev.id());

        Ok(Self {
            stream,
            blas,
            q_f32,
            q_f16,
            q_bf16,
            q_geglu_f16,
            deq_f32,
            deq_f16,
            deq_bf16,
            weight_i8,
            weight_inv_scale,
            bias,
            scratch,
            out_features: weight.out_features,
            in_features: weight.in_features,
            out_dtype,
        })
    }
}

impl CustomOp1 for CudaInt8Linear {
    fn name(&self) -> &'static str {
        "spancall_cuda_w8a8_int8_linear"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CudaInt8Linear only supports CUDA tensors")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("CudaInt8Linear expects contiguous input layout");
        }
        let dims = layout.dims();
        let k_dim = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("CudaInt8Linear expects rank >= 1".into()))?;
        if k_dim != self.in_features {
            candle_core::bail!(
                "CudaInt8Linear shape mismatch: got K={k_dim}, expected {}",
                self.in_features
            );
        }
        if k_dim % 4 != 0 || self.out_features % 4 != 0 {
            candle_core::bail!(
                "cublasGemmEx INT8 requires K ({k_dim}) and N ({}) divisible by 4",
                self.out_features
            );
        }

        let m_dim: usize = dims[..dims.len() - 1].iter().product();
        let n_dim = self.out_features;
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().unwrap() = n_dim;
        let out_shape = Shape::from_dims(&out_dims);

        let in_dtype = match &storage.slice {
            CudaStorageSlice::F16(_) => DType::F16,
            CudaStorageSlice::BF16(_) => DType::BF16,
            CudaStorageSlice::F32(_) => DType::F32,
            _ => candle_core::bail!("CudaInt8Linear only supports F16, BF16, or F32 activations"),
        };
        let target_dt = if self.out_dtype != DType::F32 {
            self.out_dtype
        } else {
            in_dtype
        };

        let dev = &storage.device;
        if m_dim == 0 {
            let empty_storage = match target_dt {
                DType::F16 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f16>(0)? }, dev.clone()),
                DType::BF16 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<bf16>(0)? }, dev.clone()),
                DType::F32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f32>(0)? }, dev.clone()),
                other => candle_core::bail!("CudaInt8Linear unsupported output dtype {:?}", other),
            };
            return Ok((empty_storage, out_shape));
        }

        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| candle_core::Error::Msg("CudaInt8Scratch lock poisoned".into()))?;
        scratch.ensure_capacity(dev, m_dim * k_dim, m_dim, m_dim * n_dim)?;

        let CudaInt8Scratch {
            x_q,
            a_inv_scales,
            y_i32,
        } = &mut *scratch;
        let x_q = x_q.as_mut().unwrap();
        let a_inv_scales = a_inv_scales.as_mut().unwrap();
        let y_i32 = y_i32.as_mut().unwrap();

        let m_i32 = m_dim as i32;
        let k_i32 = k_dim as i32;
        let n_i32 = n_dim as i32;
        let start_offset = layout.start_offset();

        unsafe {
            // 1. Dynamic per-row activation quantization directly from F16/BF16/F32 on GPU.
            let q_cfg = LaunchConfig {
                grid_dim: (m_dim as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            match &storage.slice {
                CudaStorageSlice::F16(src) => {
                    let src_view = src.slice(start_offset..);
                    let mut q_launch = self.stream.launch_builder(&self.q_f16);
                    q_launch
                        .arg(&src_view)
                        .arg(&mut *x_q)
                        .arg(&mut *a_inv_scales)
                        .arg(&m_i32)
                        .arg(&k_i32);
                    q_launch
                        .launch(q_cfg)
                        .map_err(|e| candle_core::Error::Msg(format!("quantize_rows_f16_to_i8: {e}")))?;
                }
                CudaStorageSlice::BF16(src) => {
                    let src_view = src.slice(start_offset..);
                    let mut q_launch = self.stream.launch_builder(&self.q_bf16);
                    q_launch
                        .arg(&src_view)
                        .arg(&mut *x_q)
                        .arg(&mut *a_inv_scales)
                        .arg(&m_i32)
                        .arg(&k_i32);
                    q_launch
                        .launch(q_cfg)
                        .map_err(|e| candle_core::Error::Msg(format!("quantize_rows_bf16_to_i8: {e}")))?;
                }
                CudaStorageSlice::F32(src) => {
                    let src_view = src.slice(start_offset..);
                    let mut q_launch = self.stream.launch_builder(&self.q_f32);
                    q_launch
                        .arg(&src_view)
                        .arg(&mut *x_q)
                        .arg(&mut *a_inv_scales)
                        .arg(&m_i32)
                        .arg(&k_i32);
                    q_launch
                        .launch(q_cfg)
                        .map_err(|e| candle_core::Error::Msg(format!("quantize_rows_f32_to_i8: {e}")))?;
                }
                _ => unreachable!(),
            }

            // 2. INT8 Tensor Core GEMM:
            // Row-major Y[M, N] = X_q[M, K] @ W_q[N, K]^T
            // Column-major cuBLAS: C_col[N, M] = W_col[K, N]^T @ X_col[K, M]
            {
                let alpha: i32 = 1;
                let beta: i32 = 0;
                let (w_ptr, _w_sync) = self.weight_i8.device_ptr(&self.stream);
                let (x_ptr, _x_sync) = x_q.device_ptr(&self.stream);
                let (y_ptr, _y_sync) = y_i32.device_ptr_mut(&self.stream);

                let status = cublas_sys::cublasGemmEx(
                    *self.blas.handle(),
                    cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                    cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    n_i32,
                    m_i32,
                    k_i32,
                    (&alpha as *const i32).cast(),
                    w_ptr as *const std::ffi::c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_8I,
                    k_i32,
                    x_ptr as *const std::ffi::c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_8I,
                    k_i32,
                    (&beta as *const i32).cast(),
                    y_ptr as *mut std::ffi::c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_32I,
                    n_i32,
                    cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
                if status != cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    candle_core::bail!("cublasGemmEx INT8 failed with status {:?}", status);
                }
            }

            // 3. Fused dequantization + bias directly into zero-copy Candle output storage.
            let threads = 256u32;
            let blocks_x = (n_dim as u32).div_ceil(threads);
            let blocks_y = (m_dim as u32).min(65535);
            let deq_cfg = LaunchConfig {
                grid_dim: (blocks_x, blocks_y, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            let has_bias: i32 = if self.bias.is_some() { 1 } else { 0 };
            let bias_ref = self.bias.as_ref().unwrap_or(&self.weight_inv_scale);

            let out_storage = match target_dt {
                DType::F16 => {
                    let mut out = dev.alloc::<f16>(m_dim * n_dim)?;
                    {
                        let mut deq_launch = self.stream.launch_builder(&self.deq_f16);
                        deq_launch
                            .arg(&*y_i32)
                            .arg(&*a_inv_scales)
                            .arg(&self.weight_inv_scale)
                            .arg(bias_ref)
                            .arg(&has_bias)
                            .arg(&mut out)
                            .arg(&m_i32)
                            .arg(&n_i32);
                        deq_launch
                            .launch(deq_cfg)
                            .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_f16: {e}")))?;
                    }
                    CudaStorage::wrap_cuda_slice(out, dev.clone())
                }
                DType::BF16 => {
                    let mut out = dev.alloc::<bf16>(m_dim * n_dim)?;
                    {
                        let mut deq_launch = self.stream.launch_builder(&self.deq_bf16);
                        deq_launch
                            .arg(&*y_i32)
                            .arg(&*a_inv_scales)
                            .arg(&self.weight_inv_scale)
                            .arg(bias_ref)
                            .arg(&has_bias)
                            .arg(&mut out)
                            .arg(&m_i32)
                            .arg(&n_i32);
                        deq_launch
                            .launch(deq_cfg)
                            .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_bf16: {e}")))?;
                    }
                    CudaStorage::wrap_cuda_slice(out, dev.clone())
                }
                DType::F32 => {
                    let mut out = dev.alloc::<f32>(m_dim * n_dim)?;
                    {
                        let mut deq_launch = self.stream.launch_builder(&self.deq_f32);
                        deq_launch
                            .arg(&*y_i32)
                            .arg(&*a_inv_scales)
                            .arg(&self.weight_inv_scale)
                            .arg(bias_ref)
                            .arg(&has_bias)
                            .arg(&mut out)
                            .arg(&m_i32)
                            .arg(&n_i32);
                        deq_launch
                            .launch(deq_cfg)
                            .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_f32: {e}")))?;
                    }
                    CudaStorage::wrap_cuda_slice(out, dev.clone())
                }
                other => candle_core::bail!("CudaInt8Linear unsupported output dtype {:?}", other),
            };

            Ok((out_storage, out_shape))
        }
    }
}

impl Module for CudaInt8Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        if xs.is_contiguous() {
            xs.apply_op1_no_bwd(self)
        } else {
            xs.contiguous()?.apply_op1_no_bwd(self)
        }
    }
}

struct GegluInt8Op<'a> {
    lin: &'a CudaInt8Linear,
}

impl<'a> CustomOp1 for GegluInt8Op<'a> {
    fn name(&self) -> &'static str {
        "spancall_cuda_geglu_w8a8_int8_linear"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("GegluInt8Op only supports CUDA")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("GegluInt8Op expects contiguous input");
        }
        let dims = layout.dims();
        let last = *dims
            .last()
            .ok_or_else(|| candle_core::Error::Msg("GegluInt8Op expects rank >= 1".into()))?;
        if last != self.lin.in_features * 2 {
            candle_core::bail!(
                "GegluInt8Op shape mismatch: got {}, expected 2 * {}",
                last,
                self.lin.in_features
            );
        }
        let k_dim = self.lin.in_features;
        let n_dim = self.lin.out_features;
        let m_dim: usize = dims[..dims.len() - 1].iter().product();
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().unwrap() = n_dim;
        let out_shape = Shape::from_dims(&out_dims);
        let dev = &storage.device;
        let target_dt = if self.lin.out_dtype != DType::F32 {
            self.lin.out_dtype
        } else {
            DType::F16
        };
        if m_dim == 0 {
            let empty_storage = match target_dt {
                DType::F16 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f16>(0)? }, dev.clone()),
                DType::BF16 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<bf16>(0)? }, dev.clone()),
                DType::F32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f32>(0)? }, dev.clone()),
                other => candle_core::bail!("GegluInt8Op unsupported dtype {:?}", other),
            };
            return Ok((empty_storage, out_shape));
        }

        let mut scratch = self
            .lin
            .scratch
            .lock()
            .map_err(|_| candle_core::Error::Msg("CudaInt8Scratch lock poisoned".into()))?;
        scratch.ensure_capacity(dev, m_dim * k_dim, m_dim, m_dim * n_dim)?;
        let CudaInt8Scratch {
            x_q,
            a_inv_scales,
            y_i32,
        } = &mut *scratch;
        let x_q = x_q.as_mut().unwrap();
        let a_inv_scales = a_inv_scales.as_mut().unwrap();
        let y_i32 = y_i32.as_mut().unwrap();

        let m_i32 = m_dim as i32;
        let k_i32 = k_dim as i32;
        let n_i32 = n_dim as i32;
        let src_view = storage.as_cuda_slice::<f16>()?.slice(layout.start_offset()..);

        unsafe {
            let mut q_launch = self.lin.stream.launch_builder(&self.lin.q_geglu_f16);
            q_launch
                .arg(&src_view)
                .arg(&mut *x_q)
                .arg(&mut *a_inv_scales)
                .arg(&m_i32)
                .arg(&k_i32);
            q_launch
                .launch(LaunchConfig {
                    grid_dim: (m_dim as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| candle_core::Error::Msg(format!("geglu_quantize_f16_to_i8: {e}")))?;

            {
                let alpha: i32 = 1;
                let beta: i32 = 0;
                let (w_ptr, _w_sync) = self.lin.weight_i8.device_ptr(&self.lin.stream);
                let (x_ptr, _x_sync) = x_q.device_ptr(&self.lin.stream);
                let (y_ptr, _y_sync) = y_i32.device_ptr_mut(&self.lin.stream);
                let status = cublas_sys::cublasGemmEx(
                    *self.lin.blas.handle(),
                    cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                    cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    n_i32,
                    m_i32,
                    k_i32,
                    (&alpha as *const i32).cast(),
                    w_ptr as *const std::ffi::c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_8I,
                    k_i32,
                    x_ptr as *const std::ffi::c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_8I,
                    k_i32,
                    (&beta as *const i32).cast(),
                    y_ptr as *mut std::ffi::c_void,
                    cublas_sys::cudaDataType_t::CUDA_R_32I,
                    n_i32,
                    cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                );
                if status != cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    candle_core::bail!("cublasGemmEx INT8 failed with status {:?}", status);
                }
            }

            let threads = 256u32;
            let blocks_x = (n_dim as u32).div_ceil(threads);
            let blocks_y = (m_dim as u32).min(65535);
            let deq_cfg = LaunchConfig {
                grid_dim: (blocks_x, blocks_y, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            let has_bias: i32 = if self.lin.bias.is_some() { 1 } else { 0 };
            let bias_ref = self.lin.bias.as_ref().unwrap_or(&self.lin.weight_inv_scale);
            let out_storage = match target_dt {
                DType::F16 => {
                    let mut out = dev.alloc::<f16>(m_dim * n_dim)?;
                    {
                        let mut deq_launch = self.lin.stream.launch_builder(&self.lin.deq_f16);
                        deq_launch
                            .arg(&*y_i32)
                            .arg(&*a_inv_scales)
                            .arg(&self.lin.weight_inv_scale)
                            .arg(bias_ref)
                            .arg(&has_bias)
                            .arg(&mut out)
                            .arg(&m_i32)
                            .arg(&n_i32);
                        deq_launch
                            .launch(deq_cfg)
                            .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_f16: {e}")))?;
                    }
                    CudaStorage::wrap_cuda_slice(out, dev.clone())
                }
                DType::BF16 => {
                    let mut out = dev.alloc::<bf16>(m_dim * n_dim)?;
                    {
                        let mut deq_launch = self.lin.stream.launch_builder(&self.lin.deq_bf16);
                        deq_launch
                            .arg(&*y_i32)
                            .arg(&*a_inv_scales)
                            .arg(&self.lin.weight_inv_scale)
                            .arg(bias_ref)
                            .arg(&has_bias)
                            .arg(&mut out)
                            .arg(&m_i32)
                            .arg(&n_i32);
                        deq_launch
                            .launch(deq_cfg)
                            .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_bf16: {e}")))?;
                    }
                    CudaStorage::wrap_cuda_slice(out, dev.clone())
                }
                DType::F32 => {
                    let mut out = dev.alloc::<f32>(m_dim * n_dim)?;
                    {
                        let mut deq_launch = self.lin.stream.launch_builder(&self.lin.deq_f32);
                        deq_launch
                            .arg(&*y_i32)
                            .arg(&*a_inv_scales)
                            .arg(&self.lin.weight_inv_scale)
                            .arg(bias_ref)
                            .arg(&has_bias)
                            .arg(&mut out)
                            .arg(&m_i32)
                            .arg(&n_i32);
                        deq_launch
                            .launch(deq_cfg)
                            .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_f32: {e}")))?;
                    }
                    CudaStorage::wrap_cuda_slice(out, dev.clone())
                }
                other => candle_core::bail!("GegluInt8Op unsupported dtype {:?}", other),
            };
            Ok((out_storage, out_shape))
        }
    }
}

impl CudaInt8Linear {
    /// Fused `geglu_erf(proj)` + W8A8 INT8 linear for `[..., 2*K] -> [..., N]`.
    pub fn forward_geglu_f16(&self, proj: &Tensor) -> Result<Tensor> {
        let op = GegluInt8Op { lin: self };
        if proj.is_contiguous() {
            proj.apply_op1_no_bwd(&op)
        } else {
            proj.contiguous()?.apply_op1_no_bwd(&op)
        }
    }
}
