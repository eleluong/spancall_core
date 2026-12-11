use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Raised by [`validate_shapes`] for structurally malformed input. The HTTP
/// layer maps this to a 400 so callers get a clear rejection instead of an
/// opaque tensor reshape failure deep inside the encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeError(pub String);

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ShapeError {}

fn default_true() -> bool {
    true
}
fn default_param_type() -> String {
    "string".to_string()
}
fn default_risk_tier() -> String {
    "read_only".to_string()
}
fn default_recent_source() -> String {
    "recent".to_string()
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
fn default_pack_fill() -> String {
    "stratified".to_string()
}
fn default_decoder_top_k() -> usize {
    5
}
fn default_list_decode_max_items() -> usize {
    32
}
fn default_list_decode_rel_threshold() -> f64 {
    0.25
}
fn default_list_decode_step_ratio() -> f64 {
    0.35
}
fn default_joint_search_max_nodes() -> usize {
    50_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterSchema {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_param_type")]
    pub param_type: String,
    #[serde(default = "default_true")]
    pub required: bool,
    #[serde(default)]
    pub enum_vals: Option<Vec<Value>>,
    #[serde(default)]
    pub default: Option<Value>,
    #[serde(default)]
    pub items_type: Option<String>,
    #[serde(default)]
    pub entity_class: Option<String>,
}

// Custom alias for JSON field `"enum"` which is a Rust keyword.
impl ParameterSchema {
    pub fn enum_strings(&self) -> Option<Vec<String>> {
        self.enum_vals.as_ref().map(|vs| {
            vs.iter()
                .map(|v| match v {
                    Value::Null => "None".to_string(),
                    Value::Bool(true) => "True".to_string(),
                    Value::Bool(false) => "False".to_string(),
                    Value::Number(n) => n.to_string(),
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
    }
}

/// Wire format matching Python `ParameterSchema` (uses `"enum"` key).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterSchemaWire {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_param_type")]
    pub param_type: String,
    #[serde(default = "default_true")]
    pub required: bool,
    #[serde(rename = "enum", default)]
    pub enum_vals: Option<Vec<Value>>,
    #[serde(default)]
    pub default: Option<Value>,
    #[serde(default)]
    pub items_type: Option<Value>,
    #[serde(default)]
    pub entity_class: Option<String>,
}

impl From<ParameterSchemaWire> for ParameterSchema {
    fn from(w: ParameterSchemaWire) -> Self {
        let items_type = match w.items_type {
            Some(Value::String(s)) => Some(s),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_str())
                .find(|s| !s.eq_ignore_ascii_case("null"))
                .map(|s| s.to_string())
                .or_else(|| Some("string".to_string())),
            _ => None,
        };
        Self {
            name: w.name,
            description: w.description,
            param_type: w.param_type,
            required: w.required,
            enum_vals: w.enum_vals,
            default: w.default,
            items_type,
            entity_class: w.entity_class,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Vec<ParameterSchemaWire>,
    #[serde(default = "default_risk_tier")]
    pub risk_tier: String,
    #[serde(default)]
    pub object_paths: Option<HashMap<String, Vec<String>>>,
}

impl ToolDefinition {
    pub fn parsed_params(&self) -> Vec<ParameterSchema> {
        self.parameters.iter().cloned().map(Into::into).collect()
    }

    pub fn is_complex_schema(&self) -> bool {
        self.parameters.iter().any(|p| {
            let low = p.param_type.to_ascii_lowercase();
            low.contains("array") || low.contains("object")
        })
    }

    pub fn derived_object_paths(&self) -> Option<HashMap<String, Vec<String>>> {
        if let Some(ref paths) = self.object_paths {
            if !paths.is_empty() {
                return Some(paths.clone());
            }
        }
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        let names: std::collections::HashSet<&str> =
            self.parameters.iter().map(|p| p.name.as_str()).collect();
        for p in &self.parameters {
            if let Some((root, _)) = p.name.split_once('.') {
                if !root.is_empty() && !names.contains(root) {
                    out.entry(root.to_string()).or_default().push(p.name.clone());
                }
            }
        }
        if out.is_empty() {
            None
        } else {
            for v in out.values_mut() {
                v.sort();
            }
            Some(out)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentRow {
    pub key: String,
    pub value: String,
    #[serde(default = "default_recent_source")]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveOptions {
    #[serde(default = "default_max_calls")]
    pub max_calls: usize,
    #[serde(default = "default_call_min_prob")]
    pub call_min_prob: f64,
    #[serde(default = "default_call_min_prob_ratio")]
    pub call_min_prob_ratio: f64,
    #[serde(default)]
    pub min_joint_margin: Option<f64>,
    #[serde(default)]
    pub min_confidence: Option<f64>,
    #[serde(default)]
    pub min_posterior: Option<f64>,
    #[serde(default = "default_true")]
    pub collapse_guard: bool,
    #[serde(default = "default_true")]
    pub prevent_param_collapse: bool,
    #[serde(default = "default_true")]
    pub list_decode: bool,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default = "default_pack_fill")]
    pub candidate_pack_fill: String,
    /// Per-parameter candidate choices retained by the joint decoder.
    #[serde(default = "default_decoder_top_k")]
    pub decoder_top_k: usize,
    /// Max items produced by list (array) decoding.
    #[serde(default = "default_list_decode_max_items")]
    pub list_decode_max_items: usize,
    /// Relative-probability floor for including an extra list item.
    #[serde(default = "default_list_decode_rel_threshold")]
    pub list_decode_rel_threshold: f64,
    /// Per-step relative-probability ratio below which list decoding stops.
    #[serde(default = "default_list_decode_step_ratio")]
    pub list_decode_step_ratio: f64,
    /// Hard cap on joint-search expansions; hitting it marks the result's
    /// `joint_margin` as a lower bound (`joint_budget_exhausted` feature).
    #[serde(default = "default_joint_search_max_nodes")]
    pub joint_search_max_nodes: usize,
    /// Opt-in Router+Schema optimization (default false; excluded from parity mode).
    #[serde(default)]
    pub skip_step2_if_complex: bool,
    /// Optional resolution mode override: `"two_step"` or `"single_pass"`.
    #[serde(default)]
    pub resolve_mode: Option<String>,
    #[serde(default)]
    pub verbose: bool,
}

impl Default for ResolveOptions {
    fn default() -> Self {
        Self {
            max_calls: 1,
            call_min_prob: 0.25,
            call_min_prob_ratio: 0.5,
            min_joint_margin: None,
            min_confidence: None,
            min_posterior: None,
            collapse_guard: true,
            prevent_param_collapse: true,
            list_decode: true,
            temperature: None,
            candidate_pack_fill: "stratified".to_string(),
            decoder_top_k: default_decoder_top_k(),
            list_decode_max_items: default_list_decode_max_items(),
            list_decode_rel_threshold: default_list_decode_rel_threshold(),
            list_decode_step_ratio: default_list_decode_step_ratio(),
            joint_search_max_nodes: default_joint_search_max_nodes(),
            skip_step2_if_complex: false,
            resolve_mode: None,
            verbose: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveRequest {
    pub utterance: String,
    pub tools: Vec<ToolDefinition>,
    #[serde(default)]
    pub recent_context: Vec<RecentRow>,
    #[serde(default)]
    pub now: Option<String>,
    #[serde(default)]
    pub options: ResolveOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeanParameterResolution {
    pub name: String,
    pub value: Value,
    pub confidence: f64,
    pub margin: f64,
    pub source_type: String,
    pub char_span: Option<(usize, usize)>,
    pub p_abstain: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeanCallResult {
    pub call_index: usize,
    pub tool_name: Option<String>,
    pub payload: HashMap<String, Value>,
    pub status: String,
    pub hit: bool,
    pub confidence: f64,
    pub joint_margin: f64,
    pub tool_prob: f64,
    pub missing_required: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeanResolveResult {
    pub hit: bool,
    pub status: String,
    pub tool_name: Option<String>,
    pub payload: Option<HashMap<String, Value>>,
    pub payload_partial: HashMap<String, Value>,
    pub missing_required: Vec<String>,
    pub missing_optional: Vec<String>,
    pub joint_margin: f64,
    pub accept_score: f64,
    pub confidence: f64,
    pub latency_ms: f64,
    pub calls: Vec<LeanCallResult>,
    pub parameters: HashMap<String, LeanParameterResolution>,
    pub abstain_reason: Option<String>,
    pub error_reason: Option<String>,
    pub features: HashMap<String, Value>,
}

impl LeanResolveResult {
    pub fn abstain(reason: impl Into<String>, latency_ms: f64) -> Self {
        let r = reason.into();
        Self {
            hit: false,
            status: "abstain".to_string(),
            tool_name: None,
            payload: None,
            payload_partial: HashMap::new(),
            missing_required: Vec::new(),
            missing_optional: Vec::new(),
            joint_margin: 0.0,
            accept_score: 0.0,
            confidence: 0.0,
            latency_ms,
            calls: Vec::new(),
            parameters: HashMap::new(),
            abstain_reason: Some(r.clone()),
            error_reason: Some(r),
            features: HashMap::new(),
        }
    }

    /// Infrastructure/compute failure (encoder OOM, tensor error, backend
    /// crash) as opposed to a model decision to abstain. Kept distinct so the
    /// transport layer can map it to a 5xx while `abstain` stays a 200.
    pub fn error(reason: impl Into<String>, latency_ms: f64) -> Self {
        let r = reason.into();
        let mut res = Self::abstain(format!("engine_error: {r}"), latency_ms);
        res.status = "error".to_string();
        res.error_reason = Some(r);
        res
    }
}

/// Validate the tensor-shaped inputs of the raw `/v1/forward/*` endpoints.
///
/// These endpoints take pre-tokenized batches directly, so a malformed request
/// would otherwise surface as an opaque candle reshape error. Returning a
/// typed error lets the HTTP layer answer 400 instead of 500.
pub fn validate_shapes(
    input_ids: &[Vec<u32>],
    attention_mask: &[Vec<u32>],
    positions: &[Vec<i64>],
    position_label: &str,
) -> Result<usize, ShapeError> {
    if input_ids.is_empty() {
        return Err(ShapeError("input_ids must not be empty".into()));
    }
    if input_ids.len() != attention_mask.len() {
        return Err(ShapeError(format!(
            "batch size mismatch: input_ids={} attention_mask={}",
            input_ids.len(),
            attention_mask.len()
        )));
    }
    let seq_len = input_ids[0].len();
    if seq_len == 0 {
        return Err(ShapeError("sequences must not be empty".into()));
    }
    for (i, (ids, mask)) in input_ids.iter().zip(attention_mask.iter()).enumerate() {
        if ids.len() != seq_len || mask.len() != seq_len {
            return Err(ShapeError(format!(
                "ragged batch at row {i}: expected {seq_len} tokens, got ids={} mask={}",
                ids.len(),
                mask.len()
            )));
        }
    }
    if positions.len() != input_ids.len() {
        return Err(ShapeError(format!(
            "{position_label} batch size {} does not match input batch size {}",
            positions.len(),
            input_ids.len()
        )));
    }
    let per_row = positions.first().map(|r| r.len()).unwrap_or(0);
    for (i, row) in positions.iter().enumerate() {
        if row.len() != per_row {
            return Err(ShapeError(format!(
                "ragged {position_label} at row {i}: expected {per_row} positions, got {}",
                row.len()
            )));
        }
        for &p in row {
            if p < 0 || (p as usize) >= seq_len {
                return Err(ShapeError(format!(
                    "{position_label} row {i} contains out-of-range index {p} (seq_len={seq_len})"
                )));
            }
        }
    }
    Ok(seq_len)
}

/// Validate the nested candidate-span matrices of `/v1/forward/step2`.
pub fn validate_candidate_matrices(
    input_ids: &[Vec<u32>],
    cand_starts: &[Vec<Vec<i64>>],
    cand_ends: &[Vec<Vec<i64>>],
) -> Result<usize, ShapeError> {
    if input_ids.is_empty() {
        return Err(ShapeError("input_ids must not be empty".into()));
    }
    if cand_starts.len() != input_ids.len() || cand_ends.len() != input_ids.len() {
        return Err(ShapeError(format!(
            "candidate batch mismatch: input_ids={} cand_starts={} cand_ends={}",
            input_ids.len(),
            cand_starts.len(),
            cand_ends.len()
        )));
    }
    let k = cand_starts[0].len();
    let expected_c = if k > 0 { cand_starts[0][0].len() } else { 0 };
    for (i, (s_row, e_row)) in cand_starts.iter().zip(cand_ends.iter()).enumerate() {
        if s_row.len() != k || e_row.len() != k {
            return Err(ShapeError(format!(
                "candidate param-count mismatch at row {i}: expected {k}"
            )));
        }
        for (j, (s_cands, e_cands)) in s_row.iter().zip(e_row.iter()).enumerate() {
            if s_cands.len() != expected_c || e_cands.len() != expected_c {
                return Err(ShapeError(format!(
                    "candidate count mismatch at row {i} param {j}: expected {expected_c}, got starts={} ends={}",
                    s_cands.len(),
                    e_cands.len()
                )));
            }
        }
    }
    Ok(k)
}
