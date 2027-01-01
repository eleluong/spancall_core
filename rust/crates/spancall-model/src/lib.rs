pub mod config;
#[cfg(feature = "cuda")]
pub mod cuda_fused;
#[cfg(feature = "cuda")]
pub mod cuda_int8;
#[cfg(target_os = "macos")]
pub mod metal_fused;
pub mod engine;
pub mod heads;
pub mod hooks;
pub mod kv_cache;
pub mod modernbert;
pub mod quant;
pub mod t5gemma2;
pub mod ultrabert;

pub use config::{parse_compute_type, resolve_compute_type, BackboneKind, ComputeType, ResolveConfig};
pub use engine::{
    BackboneEncoder, SpanCallEncoder, SpanCallEngine, Step1Output, Step1Row, Step2Output, Step2Row,
};
pub use heads::{LeanPointerHead, ToolHead};
pub use hooks::{
    ChromeTraceCollector, LayerSummary, ModelHook, NoopHook, OpEvent, OpKind, OpSummary,
    ParityLayerDiff, ParityTapCollector, ProfileReport, SummaryCollector, TensorTapStats,
};
pub use kv_cache::{LayerKv, PrefixKvCache, PrefixKvPool};
pub use modernbert::ModernBertEncoder;
pub use quant::{EmbeddingLayer, Int8CpuLinear, Int8Embedding, Int8Weight, LinearLayer, QuantBundleContext};
pub use t5gemma2::{T5Gemma2Encoder, T5Gemma2TextConfig};
pub use ultrabert::{UltraBertConfig, UltraBertEncoder};
