//! Phase 2B: CUDA W8A8 INT8 Tensor Core GEMM via `cublasGemmEx` + fused PTX kernels.
//!
//! Executes `Y_i32 = X_i8 @ W_i8^T` on NVIDIA Tensor Cores (`CUDA_R_8I -> CUDA_R_32I`)
//! with two fused CUDA kernels:
//! 1. `quantize_rows_to_i8`: dynamic per-row activation quantization (`a_scale[m] = 127.0 / max_abs`).
//! 2. `dequantize_i32_to_float`: fused `Y[m, n] = Y_i32[m, n] / (a_scale[m] * w_scale[n]) + bias[n]`.

use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor};
use cudarc::cublas::{CudaBlas, sys as cublas_sys};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use crate::quant::Int8Weight;

const W8A8_CUDA_SRC: &str = r#"
extern "C" __global__ void quantize_rows_to_i8(
    const float* __restrict__ x,
    signed char* __restrict__ x_q,
    float* __restrict__ a_scales,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    float local_max = 0.0f;
    const float* row = x + m * K;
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
        a_scales[m] = scale;
    }
    signed char* dst = x_q + m * K;
    for (int k = tid; k < K; k += blockDim.x) {
        float q = rintf(row[k] * scale);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[k] = (signed char)q;
    }
}

extern "C" __global__ void dequantize_i32_to_float(
    const int* __restrict__ y_i32,
    const float* __restrict__ a_scales,
    const float* __restrict__ w_scales,
    const float* __restrict__ bias,
    int has_bias,
    float* __restrict__ out,
    int M,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int m = idx / N;
    int n = idx % N;
    float denom = a_scales[m] * w_scales[n];
    float val = (denom > 1e-12f) ? ((float)y_i32[idx] / denom) : 0.0f;
    if (has_bias) {
        val += bias[n];
    }
    out[idx] = val;
}
"#;

pub struct CudaInt8Linear {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    q_fn: CudaFunction,
    deq_fn: CudaFunction,
    weight_i8: CudaSlice<i8>,
    weight_scale: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    out_features: usize,
    in_features: usize,
    out_dtype: DType,
    device: Device,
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
        let blas = CudaBlas::new(stream.clone())?;
        let ptx = cudarc::nvrtc::compile_ptx(W8A8_CUDA_SRC)?;
        let module = stream.context().load_module(ptx)?;
        let q_fn = module.load_function("quantize_rows_to_i8")?;
        let deq_fn = module.load_function("dequantize_i32_to_float")?;

        let weight_i8 = stream.clone_htod(&weight.data)?;
        let weight_scale = stream.clone_htod(&weight.scales)?;
        let bias = match bias_vec {
            Some(b) => Some(stream.clone_htod(&b)?),
            None => None,
        };

        Ok(Self {
            stream,
            blas,
            q_fn,
            deq_fn,
            weight_i8,
            weight_scale,
            bias,
            out_features: weight.out_features,
            in_features: weight.in_features,
            out_dtype,
            device: device.clone(),
        })
    }
}

impl Module for CudaInt8Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig_dims = xs.dims().to_vec();
        let orig_dtype = xs.dtype();
        let k_dim = *orig_dims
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

        let m_dim: usize = orig_dims[..orig_dims.len() - 1].iter().product();
        let n_dim = self.out_features;
        let x_f32 = xs
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((m_dim, k_dim))?;

        let (x_storage, _layout) = x_f32.storage_and_layout();
        let candle_core::Storage::Cuda(cuda_x) = &*x_storage else {
            candle_core::bail!("CudaInt8Linear requires CUDA tensor");
        };
        let x_slice = cuda_x.as_cuda_slice::<f32>()?;

        let mut x_q = self
            .stream
            .alloc_zeros::<i8>(m_dim * k_dim)
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc x_q: {e}")))?;
        let mut a_scales = self
            .stream
            .alloc_zeros::<f32>(m_dim)
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc a_scales: {e}")))?;
        let mut y_i32 = self
            .stream
            .alloc_zeros::<i32>(m_dim * n_dim)
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc y_i32: {e}")))?;
        let mut out_f32 = self
            .stream
            .alloc_zeros::<f32>(m_dim * n_dim)
            .map_err(|e| candle_core::Error::Msg(format!("cuda alloc out_f32: {e}")))?;

        let m_i32 = m_dim as i32;
        let k_i32 = k_dim as i32;
        let n_i32 = n_dim as i32;

        unsafe {
            let mut q_launch = self.stream.launch_builder(&self.q_fn);
            q_launch
                .arg(x_slice)
                .arg(&mut x_q)
                .arg(&mut a_scales)
                .arg(&m_i32)
                .arg(&k_i32);
            q_launch
                .launch(LaunchConfig {
                    grid_dim: (m_dim as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| candle_core::Error::Msg(format!("quantize_rows_to_i8: {e}")))?;

            // Row-major Y[M, N] = X_q[M, K] @ W_q[N, K]^T
            // In column-major cuBLAS: C_col[N, M] = W_col[K, N]^T @ X_col[K, M]
            {
                let alpha: i32 = 1;
                let beta: i32 = 0;
                use cudarc::driver::{DevicePtr, DevicePtrMut};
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

            let total = (m_dim * n_dim) as u32;
            let threads = 256u32;
            let blocks = total.div_ceil(threads);
            let has_bias: i32 = if self.bias.is_some() { 1 } else { 0 };
            let bias_ref = self.bias.as_ref().unwrap_or(&self.weight_scale);
            let mut deq_launch = self.stream.launch_builder(&self.deq_fn);
            deq_launch
                .arg(&y_i32)
                .arg(&a_scales)
                .arg(&self.weight_scale)
                .arg(bias_ref)
                .arg(&has_bias)
                .arg(&mut out_f32)
                .arg(&m_i32)
                .arg(&n_i32);
            deq_launch
                .launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| candle_core::Error::Msg(format!("dequantize_i32_to_float: {e}")))?;
        }

        let out_host = self
            .stream
            .clone_dtoh(&out_f32)
            .map_err(|e| candle_core::Error::Msg(format!("cuda dtoh out_f32: {e}")))?;
        let mut new_dims = orig_dims;
        *new_dims.last_mut().unwrap() = n_dim;
        let out_t = Tensor::from_vec(out_host, new_dims, &self.device)?;
        let target_dt = if self.out_dtype != DType::F32 {
            self.out_dtype
        } else {
            orig_dtype
        };
        if target_dt != DType::F32 {
            out_t.to_dtype(target_dt)
        } else {
            Ok(out_t)
        }
    }
}
