use candle_core::{DType, Device};
use serde::{Deserialize, Serialize};

fn default_head_dim() -> usize {
    256
}
fn default_max_span_width() -> usize {
    16
}
fn default_max_seq_len() -> usize {
    8192
}
fn default_max_cands() -> Option<usize> {
    // Matches LeanResolver.__init__ default (2048); never hardcode 1024 when absent.
    Some(2048)
}
fn default_resolve_mode() -> String {
    "single_pass".to_string()
}
fn default_true() -> bool {
    true
}
fn default_max_calls() -> usize {
    1
}
fn default_call_min_prob() -> f64 {
    0.25
}
fn default_call_min_prob_ratio() -> f64 {
    0.5
}
fn default_k_recent() -> usize {
    32
}
fn default_context_budget_tokens() -> usize {
    4096
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackboneKind {
    ModernBert,
    UltraBert,
    T5Gemma2,
}

impl BackboneKind {
    /// Parses a backbone tag. Unknown tags are an error: silently defaulting a
    /// typo'd `backbone_type` to ModernBERT would fail later with confusing
    /// missing-tensor errors.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        let low = s.to_ascii_lowercase();
        if low.contains("t5gemma2") || low.contains("t5gemma-2") {
            Ok(Self::T5Gemma2)
        } else if low.contains("ultrabert") {
            Ok(Self::UltraBert)
        } else if low.contains("modernbert") || low.contains("modern-bert") {
            Ok(Self::ModernBert)
        } else {
            anyhow::bail!(
                "unknown backbone type '{s}'; expected a tag containing 'modernbert', 'ultrabert', or 't5gemma2'"
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveConfig {
    #[serde(default)]
    pub backbone_type: Option<String>,
    #[serde(default)]
    pub backbone_name: String,
    #[serde(default)]
    pub hidden_dim: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_max_span_width")]
    pub max_span_width: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_max_cands")]
    pub max_cands: Option<usize>,
    #[serde(default)]
    pub min_joint_margin: Option<f64>,
    #[serde(default = "default_resolve_mode")]
    pub resolve_mode: String,
    #[serde(default = "default_true")]
    pub collapse_guard: bool,
    #[serde(default = "default_true")]
    pub prevent_param_collapse: bool,
    #[serde(default)]
    pub backbone_dtype: Option<String>,
    #[serde(default)]
    pub head_dtype: Option<String>,
    #[serde(default)]
    pub head_param_count: Option<usize>,
    #[serde(default)]
    pub template_stamp: Option<String>,
    #[serde(default = "default_max_calls")]
    pub max_calls: usize,
    #[serde(default = "default_call_min_prob")]
    pub call_min_prob: f64,
    #[serde(default = "default_call_min_prob_ratio")]
    pub call_min_prob_ratio: f64,
    #[serde(default = "default_k_recent")]
    pub k_recent: usize,
    #[serde(default = "default_context_budget_tokens")]
    pub context_budget_tokens: usize,
    /// Token id used to right-pad shorter rows when batching several calls
    /// through one backbone forward. `0` matches most HF checkpoint defaults.
    #[serde(default)]
    pub pad_token_id: u32,
    /// Cap on `batch_rows × padded_len` for a single batched Step-2 forward.
    #[serde(default = "default_max_tokens_per_batch")]
    pub max_tokens_per_batch: usize,
    /// Optional quantization tag written by exporter (e.g. "int8", "fp16", "bf16", "fp32").
    #[serde(default)]
    pub quantization: Option<String>,
    /// Optional 0-based backbone layer indices kept in dense FP16/FP32 even in an int8 bundle.
    #[serde(default)]
    pub fp16_layers: Vec<usize>,
    /// Optional template layout mode (`None` / `"bidirectional"` for v4, `"prefix_causal"` for v4.1).
    #[serde(default)]
    pub template_mode: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeType {
    Auto,
    Float32,
    Float16,
    BFloat16,
    Int8Float32,
    Int8Float16,
    Int8BFloat16,
    /// Expands INT8 weights to FP16 on load (no activation quantization); matches FP16 latency & accuracy.
    Int8WeightOnly,
}

impl ComputeType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Float32 => "float32",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Int8Float32 => "int8_float32",
            Self::Int8Float16 => "int8_float16",
            Self::Int8BFloat16 => "int8_bfloat16",
            Self::Int8WeightOnly => "int8_weight_only",
        }
    }

    pub fn is_int8(self) -> bool {
        matches!(
            self,
            Self::Int8Float32 | Self::Int8Float16 | Self::Int8BFloat16
        )
    }

    pub fn output_dtype(self) -> DType {
        match self {
            Self::Auto | Self::Float32 | Self::Int8Float32 => DType::F32,
            Self::Float16 | Self::Int8Float16 | Self::Int8WeightOnly => DType::F16,
            Self::BFloat16 | Self::Int8BFloat16 => DType::BF16,
        }
    }
}

pub fn parse_compute_type(spec: &str) -> anyhow::Result<ComputeType> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "auto" | "default" => Ok(ComputeType::Auto),
        "fp32" | "float32" | "f32" => Ok(ComputeType::Float32),
        "fp16" | "float16" | "f16" => Ok(ComputeType::Float16),
        "bf16" | "bfloat16" => Ok(ComputeType::BFloat16),
        "int8" | "int8_float32" | "int8_fp32" => Ok(ComputeType::Int8Float32),
        "int8_float16" | "int8_fp16" => Ok(ComputeType::Int8Float16),
        "int8_bfloat16" | "int8_bf16" => Ok(ComputeType::Int8BFloat16),
        "int8_weight_only" | "int8_wo" | "int8_wo_fp16" => Ok(ComputeType::Int8WeightOnly),
        other => anyhow::bail!(
            "Unsupported compute_type '{other}'; expected auto|float32|float16|bfloat16|int8_float32|int8_float16|int8_bfloat16|int8_weight_only"
        ),
    }
}

/// Implicit hardware conversion matrix matching CTranslate2 quantization rules.
pub fn resolve_compute_type(
    requested: ComputeType,
    bundle_is_int8: bool,
    device: &Device,
) -> ComputeType {
    if device.is_metal() {
        return match requested {
            ComputeType::Float32 => ComputeType::Float32,
            ComputeType::BFloat16 | ComputeType::Int8BFloat16 => ComputeType::BFloat16,
            // Apple Silicon Metal expands stored INT8 -> F16 once on load (faster & exact vs Metal INT8).
            ComputeType::Auto
            | ComputeType::Float16
            | ComputeType::Int8Float32
            | ComputeType::Int8Float16
            | ComputeType::Int8WeightOnly => ComputeType::Float16,
        };
    }
    if device.is_cuda() {
        let has_cuda_int8 = cfg!(feature = "cuda");
        return match requested {
            ComputeType::Auto => {
                if bundle_is_int8 {
                    if has_cuda_int8 {
                        ComputeType::Int8Float16
                    } else {
                        ComputeType::Float16
                    }
                } else {
                    ComputeType::BFloat16
                }
            }
            ComputeType::Int8WeightOnly => ComputeType::Float16,
            ComputeType::Int8Float16 | ComputeType::Int8Float32 => {
                if has_cuda_int8 {
                    ComputeType::Int8Float16
                } else {
                    ComputeType::Float16
                }
            }
            ComputeType::Int8BFloat16 => {
                if has_cuda_int8 {
                    ComputeType::Int8BFloat16
                } else {
                    ComputeType::BFloat16
                }
            }
            other => other,
        };
    }
    // CPU (x86-64 / ARM64)
    match requested {
        ComputeType::Auto => {
            if bundle_is_int8 {
                ComputeType::Int8Float32
            } else {
                ComputeType::Float32
            }
        }
        ComputeType::Int8Float32
        | ComputeType::Int8Float16
        | ComputeType::Int8BFloat16
        | ComputeType::Int8WeightOnly => ComputeType::Int8Float32,
        ComputeType::Float16 | ComputeType::BFloat16 => ComputeType::Float32,
        ComputeType::Float32 => ComputeType::Float32,
    }
}

fn default_max_tokens_per_batch() -> usize {
    65_536
}

impl ResolveConfig {
    pub fn backbone_kind(&self) -> anyhow::Result<BackboneKind> {
        let tag = self
            .backbone_type
            .as_deref()
            .unwrap_or(&self.backbone_name);
        BackboneKind::parse(tag)
    }
}

pub fn parse_dtype(spec: &str, device: &Device) -> anyhow::Result<DType> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "fp32" | "float32" | "f32" => Ok(DType::F32),
        "fp16" | "float16" | "f16" => Ok(DType::F16),
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "auto" => {
            if device.is_cuda() {
                Ok(DType::BF16)
            } else if device.is_metal() {
                Ok(DType::F16)
            } else {
                Ok(DType::F32)
            }
        }
        other => anyhow::bail!("Unsupported dtype '{other}'; expected auto|fp32|fp16|bf16"),
    }
}

pub fn select_device(spec: &str) -> anyhow::Result<Device> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::new_cuda(0)?),
        "metal" => Ok(Device::new_metal(0)?),
        "auto" => {
            #[cfg(feature = "cuda")]
            if let Ok(d) = Device::new_cuda(0) {
                return Ok(d);
            }
            #[cfg(any(feature = "metal", target_os = "macos"))]
            if let Ok(d) = Device::new_metal(0) {
                return Ok(d);
            }
            Ok(Device::Cpu)
        }
        other => anyhow::bail!("Unsupported device '{other}'; expected auto|cpu|cuda|metal"),
    }
}
