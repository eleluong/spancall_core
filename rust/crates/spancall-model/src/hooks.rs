use std::collections::BTreeMap;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    Embed,
    EmbedNorm,
    MaskPrep,
    RopeSlice,
    AttnNorm,
    QkvProj,
    RopeApply,
    AttnCore,
    AttnProj,
    AttnResidual,
    MlpNorm,
    MlpWi,
    MlpAct,
    MlpWo,
    MlpResidual,
    FinalNorm,
    ToolHead,
    PointerHead,
}

impl OpKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::EmbedNorm => "embed_norm",
            Self::MaskPrep => "mask_prep",
            Self::RopeSlice => "rope_slice",
            Self::AttnNorm => "attn_norm",
            Self::QkvProj => "qkv_proj",
            Self::RopeApply => "rope_apply",
            Self::AttnCore => "attn_core",
            Self::AttnProj => "attn_proj",
            Self::AttnResidual => "attn_residual",
            Self::MlpNorm => "mlp_norm",
            Self::MlpWi => "mlp_wi",
            Self::MlpAct => "mlp_act",
            Self::MlpWo => "mlp_wo",
            Self::MlpResidual => "mlp_residual",
            Self::FinalNorm => "final_norm",
            Self::ToolHead => "tool_head",
            Self::PointerHead => "pointer_head",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OpEvent {
    pub pass: &'static str,
    pub layer_idx: Option<usize>,
    pub is_local_attn: Option<bool>,
    pub op: OpKind,
    pub start_us: u64,
    pub duration_us: u64,
    pub shape: Vec<usize>,
    pub dtype: &'static str,
    pub was_contiguous: bool,
    pub est_bytes: usize,
}

pub fn dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::U8 => "u8",
        DType::U32 => "u32",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::F64 => "f64",
        DType::F8E4M3 => "f8e4m3",
        DType::F6E2M3 => "f6e2m3",
        DType::F6E3M2 => "f6e3m2",
        DType::F4 => "f4",
        DType::F8E8M0 => "f8e8m0",
    }
}

pub trait ModelHook {
    /// Returns false only for `NoopHook` so LLVM eliminates all profiling overhead.
    fn is_enabled(&self) -> bool {
        true
    }

    /// If true, calls `device.synchronize()` around each op so async GPU/Metal
    /// kernels report true per-op wall-clock time (profiling mode only).
    fn sync_per_op(&self) -> bool {
        false
    }

    fn on_op(&mut self, _event: OpEvent) {}

    fn wants_tensor_tap(&self, _layer_idx: Option<usize>, _op: OpKind) -> bool {
        false
    }

    fn on_tensor_tap(&mut self, _layer_idx: Option<usize>, _op: OpKind, _tensor: &Tensor) {}
}

/// Zero-sized no-op hook: LLVM eliminates all hook branches in release builds.
#[derive(Default, Clone, Copy)]
pub struct NoopHook;

impl ModelHook for NoopHook {
    #[inline(always)]
    fn is_enabled(&self) -> bool {
        false
    }
}

/// Time a tensor-producing operation and emit `OpEvent` + optional tensor tap.
#[inline(always)]
pub fn trace_tensor_op<H: ModelHook, F>(
    hook: &mut H,
    dev: &Device,
    pass: &'static str,
    layer_idx: Option<usize>,
    is_local_attn: Option<bool>,
    op: OpKind,
    input_was_contiguous: bool,
    origin: Instant,
    f: F,
) -> Result<Tensor>
where
    F: FnOnce() -> Result<Tensor>,
{
    if !hook.is_enabled() {
        return f();
    }
    if hook.sync_per_op() {
        dev.synchronize()?;
    }
    let t0 = Instant::now();
    let out = f()?;
    if hook.sync_per_op() {
        dev.synchronize()?;
    }
    let duration_us = t0.elapsed().as_micros() as u64;
    let start_us = origin.elapsed().as_micros().saturating_sub(duration_us as u128) as u64;
    let elem_bytes = out.dtype().size_in_bytes();
    let est_bytes = out.elem_count().saturating_mul(elem_bytes);
    hook.on_op(OpEvent {
        pass,
        layer_idx,
        is_local_attn,
        op,
        start_us,
        duration_us,
        shape: out.dims().to_vec(),
        dtype: dtype_name(out.dtype()),
        was_contiguous: input_was_contiguous,
        est_bytes,
    });
    if hook.wants_tensor_tap(layer_idx, op) {
        hook.on_tensor_tap(layer_idx, op, &out);
    }
    Ok(out)
}

/// Time a non-tensor operation (e.g. head scoring) and emit an `OpEvent`.
#[inline(always)]
pub fn trace_op<H: ModelHook, R, F>(
    hook: &mut H,
    dev: &Device,
    pass: &'static str,
    layer_idx: Option<usize>,
    is_local_attn: Option<bool>,
    op: OpKind,
    shape: Vec<usize>,
    dtype: &'static str,
    est_bytes: usize,
    origin: Instant,
    f: F,
) -> Result<R>
where
    F: FnOnce() -> Result<R>,
{
    if !hook.is_enabled() {
        return f();
    }
    if hook.sync_per_op() {
        dev.synchronize()?;
    }
    let t0 = Instant::now();
    let out = f()?;
    if hook.sync_per_op() {
        dev.synchronize()?;
    }
    let duration_us = t0.elapsed().as_micros() as u64;
    let start_us = origin.elapsed().as_micros().saturating_sub(duration_us as u128) as u64;
    hook.on_op(OpEvent {
        pass,
        layer_idx,
        is_local_attn,
        op,
        start_us,
        duration_us,
        shape,
        dtype,
        was_contiguous: true,
        est_bytes,
    });
    Ok(out)
}

#[derive(Debug, Clone, Serialize)]
pub struct OpSummary {
    pub op: OpKind,
    pub calls: usize,
    pub total_us: u64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub pct_of_total: f64,
    pub non_contiguous_inputs: usize,
    pub total_bytes: usize,
    pub est_bandwidth_gbps: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerSummary {
    pub layer_idx: usize,
    pub is_local_attn: bool,
    pub total_us: u64,
    pub pct_of_total: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileReport {
    pub total_us: u64,
    pub total_events: usize,
    pub non_contiguous_count: usize,
    pub local_attn_us: u64,
    pub global_attn_us: u64,
    pub est_bandwidth_gbps: f64,
    pub ops: Vec<OpSummary>,
    pub layers: Vec<LayerSummary>,
}

impl ProfileReport {
    pub fn to_markdown_table(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "Total: {:.3} ms | Events: {} | Non-contiguous inputs: {} | Local attn: {:.3} ms | Global attn: {:.3} ms | Est BW: {:.2} GB/s\n\n",
            self.total_us as f64 / 1000.0,
            self.total_events,
            self.non_contiguous_count,
            self.local_attn_us as f64 / 1000.0,
            self.global_attn_us as f64 / 1000.0,
            self.est_bandwidth_gbps,
        ));
        s.push_str("| Op | Calls | Total (ms) | Share % | P50 (us) | P95 (us) | Non-Contig | BW (GB/s) |\n");
        s.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for row in &self.ops {
            s.push_str(&format!(
                "| `{}` | {} | {:.3} | {:.1}% | {} | {} | {} | {:.2} |\n",
                row.op.as_str(),
                row.calls,
                row.total_us as f64 / 1000.0,
                row.pct_of_total,
                row.p50_us,
                row.p95_us,
                row.non_contiguous_inputs,
                row.est_bandwidth_gbps,
            ));
        }
        s
    }
}

pub struct SummaryCollector {
    pub sync_per_op: bool,
    pub events: Vec<OpEvent>,
}

impl SummaryCollector {
    pub fn new(sync_per_op: bool) -> Self {
        Self {
            sync_per_op,
            events: Vec::new(),
        }
    }

    pub fn report(&self) -> ProfileReport {
        let mut total_us = 0u64;
        let mut total_bytes = 0usize;
        let mut non_contiguous_count = 0usize;
        let mut local_attn_us = 0u64;
        let mut global_attn_us = 0u64;

        let mut by_op: BTreeMap<OpKind, Vec<&OpEvent>> = BTreeMap::new();
        let mut by_layer: BTreeMap<usize, (bool, u64)> = BTreeMap::new();

        for ev in &self.events {
            total_us += ev.duration_us;
            total_bytes += ev.est_bytes;
            if !ev.was_contiguous {
                non_contiguous_count += 1;
            }
            if let Some(layer) = ev.layer_idx {
                let is_local = ev.is_local_attn.unwrap_or(false);
                let entry = by_layer.entry(layer).or_insert((is_local, 0));
                entry.1 += ev.duration_us;
                if ev.op == OpKind::AttnCore {
                    if is_local {
                        local_attn_us += ev.duration_us;
                    } else {
                        global_attn_us += ev.duration_us;
                    }
                }
            }
            by_op.entry(ev.op).or_default().push(ev);
        }

        let mut ops: Vec<OpSummary> = by_op
            .into_iter()
            .map(|(op, evs)| {
                let mut durs: Vec<u64> = evs.iter().map(|e| e.duration_us).collect();
                durs.sort_unstable();
                let op_total: u64 = durs.iter().sum();
                let op_bytes: usize = evs.iter().map(|e| e.est_bytes).sum();
                let nc = evs.iter().filter(|e| !e.was_contiguous).count();
                let p50 = durs[durs.len() / 2];
                let p95_idx = ((durs.len() as f64) * 0.95).floor() as usize;
                let p95 = durs[p95_idx.min(durs.len().saturating_sub(1))];
                let pct = if total_us > 0 {
                    (op_total as f64 / total_us as f64) * 100.0
                } else {
                    0.0
                };
                let bw = if op_total > 0 {
                    (op_bytes as f64) / ((op_total as f64) * 1e3)
                } else {
                    0.0
                };
                OpSummary {
                    op,
                    calls: evs.len(),
                    total_us: op_total,
                    p50_us: p50,
                    p95_us: p95,
                    pct_of_total: pct,
                    non_contiguous_inputs: nc,
                    total_bytes: op_bytes,
                    est_bandwidth_gbps: bw,
                }
            })
            .collect();
        ops.sort_by(|a, b| b.total_us.cmp(&a.total_us));

        let layers = by_layer
            .into_iter()
            .map(|(layer_idx, (is_local_attn, dur))| LayerSummary {
                layer_idx,
                is_local_attn,
                total_us: dur,
                pct_of_total: if total_us > 0 {
                    (dur as f64 / total_us as f64) * 100.0
                } else {
                    0.0
                },
            })
            .collect();

        let est_bandwidth_gbps = if total_us > 0 {
            (total_bytes as f64) / ((total_us as f64) * 1e3)
        } else {
            0.0
        };

        ProfileReport {
            total_us,
            total_events: self.events.len(),
            non_contiguous_count,
            local_attn_us,
            global_attn_us,
            est_bandwidth_gbps,
            ops,
            layers,
        }
    }
}

impl ModelHook for SummaryCollector {
    fn sync_per_op(&self) -> bool {
        self.sync_per_op
    }

    fn on_op(&mut self, event: OpEvent) {
        self.events.push(event);
    }
}

#[derive(Debug, Clone, Serialize)]
struct ChromeTraceEvent {
    name: String,
    cat: &'static str,
    ph: &'static str,
    ts: u64,
    dur: u64,
    pid: u32,
    tid: u32,
    args: serde_json::Value,
}

pub struct ChromeTraceCollector {
    pub sync_per_op: bool,
    events: Vec<ChromeTraceEvent>,
}

impl ChromeTraceCollector {
    pub fn new(sync_per_op: bool) -> Self {
        Self {
            sync_per_op,
            events: Vec::new(),
        }
    }

    pub fn push_span(
        &mut self,
        name: impl Into<String>,
        cat: &'static str,
        ts_us: u64,
        dur_us: u64,
        tid: u32,
        args: serde_json::Value,
    ) {
        self.events.push(ChromeTraceEvent {
            name: name.into(),
            cat,
            ph: "X",
            ts: ts_us,
            dur: dur_us.max(1),
            pid: 1,
            tid,
            args,
        });
    }

    pub fn to_json_string(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(&serde_json::json!({
            "traceEvents": self.events,
            "displayTimeUnit": "ms",
        }))
    }
}

impl ModelHook for ChromeTraceCollector {
    fn sync_per_op(&self) -> bool {
        self.sync_per_op
    }

    fn on_op(&mut self, event: OpEvent) {
        let name = match event.layer_idx {
            Some(l) => format!("L{l:02}.{}", event.op.as_str()),
            None => event.op.as_str().to_string(),
        };
        let tid = match event.pass {
            "step1" => 1,
            "step2" => 2,
            _ => 3,
        };
        self.push_span(
            name,
            event.pass,
            event.start_us,
            event.duration_us,
            tid,
            serde_json::json!({
                "layer": event.layer_idx,
                "local_attn": event.is_local_attn,
                "shape": event.shape,
                "dtype": event.dtype,
                "was_contiguous": event.was_contiguous,
                "est_bytes": event.est_bytes,
            }),
        );
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorTapStats {
    pub layer_idx: Option<usize>,
    pub op: OpKind,
    pub min: f32,
    pub max: f32,
    pub l2_norm: f64,
    pub nan_count: usize,
    pub sample_f32: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityLayerDiff {
    pub layer_idx: Option<usize>,
    pub op: OpKind,
    pub max_abs_diff: f32,
    pub mean_abs_diff: f32,
    pub cosine_sim: f64,
    pub ref_nan_count: usize,
    pub cand_nan_count: usize,
}

pub struct ParityTapCollector {
    pub taps: Vec<TensorTapStats>,
    tap_ops: Vec<OpKind>,
}

impl ParityTapCollector {
    pub fn layers_and_final() -> Self {
        Self {
            taps: Vec::new(),
            tap_ops: vec![OpKind::MlpResidual, OpKind::FinalNorm],
        }
    }

    pub fn compare(&self, other: &ParityTapCollector) -> Vec<ParityLayerDiff> {
        let mut diffs = Vec::new();
        for (a, b) in self.taps.iter().zip(other.taps.iter()) {
            let n = a.sample_f32.len().min(b.sample_f32.len());
            let mut max_abs = 0.0_f32;
            let mut sum_abs = 0.0_f64;
            let mut dot = 0.0_f64;
            let mut norm_a = 0.0_f64;
            let mut norm_b = 0.0_f64;
            for i in 0..n {
                let va = a.sample_f32[i];
                let vb = b.sample_f32[i];
                let d = (va - vb).abs();
                if d > max_abs {
                    max_abs = d;
                }
                sum_abs += d as f64;
                dot += (va as f64) * (vb as f64);
                norm_a += (va as f64) * (va as f64);
                norm_b += (vb as f64) * (vb as f64);
            }
            let denom = norm_a.sqrt() * norm_b.sqrt();
            let cosine = if denom > 1e-12 { dot / denom } else { 1.0 };
            diffs.push(ParityLayerDiff {
                layer_idx: a.layer_idx,
                op: a.op,
                max_abs_diff: max_abs,
                mean_abs_diff: if n > 0 { (sum_abs / n as f64) as f32 } else { 0.0 },
                cosine_sim: cosine,
                ref_nan_count: a.nan_count,
                cand_nan_count: b.nan_count,
            });
        }
        diffs
    }
}

impl ModelHook for ParityTapCollector {
    fn wants_tensor_tap(&self, _layer_idx: Option<usize>, op: OpKind) -> bool {
        self.tap_ops.contains(&op)
    }

    fn on_tensor_tap(&mut self, layer_idx: Option<usize>, op: OpKind, tensor: &Tensor) {
        let Ok(flat) = tensor
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
        else {
            return;
        };
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sq_sum = 0.0_f64;
        let mut nan_count = 0usize;
        for &v in &flat {
            if v.is_nan() {
                nan_count += 1;
                continue;
            }
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
            sq_sum += (v as f64) * (v as f64);
        }
        self.taps.push(TensorTapStats {
            layer_idx,
            op,
            min: if min.is_finite() { min } else { 0.0 },
            max: if max.is_finite() { max } else { 0.0 },
            l2_norm: sq_sum.sqrt(),
            nan_count,
            sample_f32: flat,
        });
    }
}
