use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use spancall_pipeline::{ParameterSchemaWire, RecentRow, ToolDefinition};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyMode {
    RouterSchema,
    HybridFillSchema,
    Router,
    HybridFill,
    SpancallOnly,
    LlmOnly,
    Shadow,
}

impl Default for PolicyMode {
    fn default() -> Self {
        Self::RouterSchema
    }
}

impl PolicyMode {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "router_schema" => Ok(Self::RouterSchema),
            "hybrid_fill_schema" => Ok(Self::HybridFillSchema),
            "router" => Ok(Self::Router),
            "hybrid_fill" => Ok(Self::HybridFill),
            "spancall_only" => Ok(Self::SpancallOnly),
            "llm_only" => Ok(Self::LlmOnly),
            "shadow" => Ok(Self::Shadow),
            other => anyhow::bail!(
                "Unsupported policy '{other}'; expected router_schema|hybrid_fill_schema|router|hybrid_fill|spancall_only|llm_only|shadow"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RouterSchema => "router_schema",
            Self::HybridFillSchema => "hybrid_fill_schema",
            Self::Router => "router",
            Self::HybridFill => "hybrid_fill",
            Self::SpancallOnly => "spancall_only",
            Self::LlmOnly => "llm_only",
            Self::Shadow => "shadow",
        }
    }

    pub fn uses_schema_gate(self) -> bool {
        matches!(self, Self::RouterSchema | Self::HybridFillSchema)
    }

    pub fn uses_hybrid_fill(self) -> bool {
        matches!(self, Self::HybridFill | Self::HybridFillSchema)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolRule {
    pub pattern: String,
    #[serde(default)]
    pub risk_tier: Option<String>,
    #[serde(default)]
    pub mode: Option<PolicyMode>,
}

impl ToolRule {
    pub fn matches(&self, name: &str) -> bool {
        glob_match(&self.pattern, name)
    }
}

pub fn glob_match(pattern: &str, text: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            if !rest.starts_with(part) {
                return false;
            }
            rest = &rest[part.len()..];
        } else if idx == parts.len() - 1 {
            return rest.ends_with(part);
        } else if let Some(pos) = rest.find(part) {
            rest = &rest[pos + part.len()..];
        } else {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyConfig {
    #[serde(default)]
    pub mode: PolicyMode,
    #[serde(default = "default_resolve_mode")]
    pub resolve_mode: String,
    #[serde(default = "default_skip_risk_tiers")]
    pub skip_risk_tiers: Vec<String>,
    #[serde(default = "default_true")]
    pub pre_h1_mask: bool,
    #[serde(default = "default_timeout_ms")]
    pub spancall_timeout_ms: u64,
    #[serde(default = "default_true")]
    pub fail_open: bool,
    #[serde(default = "default_true")]
    pub prevent_duplicate_calls: bool,
    #[serde(default = "default_true")]
    pub circuit_break_on_tool_error: bool,
    #[serde(default)]
    pub tool_rules: Vec<ToolRule>,
}

fn default_resolve_mode() -> String {
    "single_pass".to_string()
}
fn default_skip_risk_tiers() -> Vec<String> {
    vec!["high".to_string()]
}
fn default_true() -> bool {
    true
}
fn default_timeout_ms() -> u64 {
    250
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            mode: PolicyMode::RouterSchema,
            resolve_mode: default_resolve_mode(),
            skip_risk_tiers: default_skip_risk_tiers(),
            pre_h1_mask: true,
            spancall_timeout_ms: default_timeout_ms(),
            fail_open: true,
            prevent_duplicate_calls: true,
            circuit_break_on_tool_error: true,
            tool_rules: Vec::new(),
        }
    }
}

fn json_type(spec: &Value) -> String {
    let raw_t = match spec.get("type") {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .find(|&s| s != "null")
            .unwrap_or("string"),
        _ => "string",
    };
    let mapped = match raw_t {
        "float" => "number",
        "int" => "integer",
        "bool" => "boolean",
        "str" => "string",
        other => other,
    };
    if mapped == "string" {
        if let Some(fmt) = spec.get("format").and_then(|v| v.as_str()) {
            if fmt == "date" || fmt == "date-time" {
                return "date".to_string();
            }
        }
    }
    mapped.to_string()
}

/// Coerce OpenAI-style `tools` JSON (plus MCP `annotations` & `x-spancall` metadata)
/// into SpanCall `ToolDefinition`s.
pub fn coerce_openai_tools(raw_tools: &[Value], policy: &PolicyConfig) -> Vec<ToolDefinition> {
    let mut out = Vec::with_capacity(raw_tools.len());
    for raw in raw_tools {
        let fn_obj = raw.get("function").unwrap_or(raw);
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let description = fn_obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        // Risk tier priority: PolicyConfig.tool_rules > x-spancall > MCP annotations > "low"
        let mut risk_tier = "low".to_string();
        let ann = fn_obj
            .get("annotations")
            .or_else(|| raw.get("annotations"));
        if let Some(a) = ann {
            if a.get("destructiveHint").and_then(|v| v.as_bool()) == Some(true) {
                risk_tier = "high".to_string();
            } else if a.get("readOnlyHint").and_then(|v| v.as_bool()) == Some(true) {
                risk_tier = "read_only".to_string();
            }
        }
        let x_sc = fn_obj
            .get("x-spancall")
            .or_else(|| raw.get("x-spancall"));
        if let Some(xs) = x_sc {
            if let Some(rt) = xs.get("risk_tier").and_then(|v| v.as_str()) {
                risk_tier = rt.to_ascii_lowercase();
            }
        }
        for rule in &policy.tool_rules {
            if rule.matches(name) {
                if let Some(ref rt) = rule.risk_tier {
                    risk_tier = rt.to_ascii_lowercase();
                }
            }
        }

        let mut parameters = Vec::new();
        if let Some(params_val) = fn_obj.get("parameters") {
            if let Some(props) = params_val.get("properties").and_then(|v| v.as_object()) {
                let required: HashSet<&str> = params_val
                    .get("required")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                    .unwrap_or_default();
                for (pname, spec) in props {
                    let items_type = spec
                        .get("items")
                        .filter(|v| v.is_object() && v.get("type").is_some())
                        .map(|it| Value::String(json_type(it)));
                    let enum_vals = spec
                        .get("enum")
                        .and_then(|v| v.as_array())
                        .cloned();
                    parameters.push(ParameterSchemaWire {
                        name: pname.clone(),
                        description: spec
                            .get("description")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        param_type: json_type(spec),
                        required: required.contains(pname.as_str()),
                        enum_vals,
                        default: spec.get("default").cloned(),
                        items_type,
                        entity_class: None,
                    });
                }
            } else if let Some(arr) = params_val.as_array() {
                for item in arr {
                    if let Ok(ps) = serde_json::from_value::<ParameterSchemaWire>(item.clone()) {
                        parameters.push(ps);
                    }
                }
            }
        }

        out.push(ToolDefinition {
            name: name.to_string(),
            description,
            parameters,
            risk_tier,
            object_paths: None,
        });
    }
    out
}

pub fn pre_h1_filter_tools(
    tools: &[ToolDefinition],
    policy: &PolicyConfig,
    mode: PolicyMode,
) -> Vec<ToolDefinition> {
    if !policy.pre_h1_mask || mode == PolicyMode::SpancallOnly || mode == PolicyMode::Shadow {
        return tools.to_vec();
    }
    let skip_tiers: HashSet<String> = policy
        .skip_risk_tiers
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    // Only RouterSchema drops complex tools pre-H1 (it delegates the whole call).
    // HybridFillSchema keeps them so H1 selects the tool & Step 2 grounds scalar params.
    let schema_gate = mode == PolicyMode::RouterSchema;
    tools
        .iter()
        .filter(|t| {
            let tier = t.risk_tier.to_ascii_lowercase();
            if skip_tiers.contains(&tier) {
                return false;
            }
            if schema_gate && t.is_complex_schema() {
                return false;
            }
            for rule in &policy.tool_rules {
                if rule.matches(&t.name) && rule.mode == Some(PolicyMode::LlmOnly) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect()
}

pub fn extract_text_content(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                    p.get("text").and_then(|v| v.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string(),
        _ => String::new(),
    }
}

pub fn latest_user_utterance(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(|v| v.as_str()) == Some("user") {
            let txt = extract_text_content(msg);
            if !txt.is_empty() {
                return txt;
            }
        }
    }
    String::new()
}

fn flatten_json_into_rows(prefix: &str, val: &Value, source: &str, out: &mut Vec<RecentRow>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let next = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten_json_into_rows(&next, v, source, out);
            }
        }
        Value::Array(arr) => {
            for (idx, v) in arr.iter().take(16).enumerate() {
                let next = format!("{prefix}.{idx}");
                flatten_json_into_rows(&next, v, source, out);
            }
        }
        Value::Null => {}
        Value::String(s) => {
            if !s.is_empty() {
                out.push(RecentRow {
                    key: prefix.to_string(),
                    value: s.replace(['\r', '\n', '\t'], " "),
                    source: source.to_string(),
                });
            }
        }
        other => {
            out.push(RecentRow {
                key: prefix.to_string(),
                value: other.to_string(),
                source: source.to_string(),
            });
        }
    }
}

/// Extract flattened `RecentRow`s from OpenAI `messages` (excluding the latest user turn).
pub fn rows_from_messages(messages: &[Value]) -> Vec<RecentRow> {
    let last_user_idx = messages
        .iter()
        .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"));
    let mut rows = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        if Some(idx) == last_user_idx {
            continue;
        }
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "tool" {
            let tname = msg
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("tool");
            let content = extract_text_content(msg);
            if let Ok(parsed) = serde_json::from_str::<Value>(&content) {
                flatten_json_into_rows(&format!("t{idx}_{tname}"), &parsed, "tool_output", &mut rows);
            } else if !content.is_empty() {
                rows.push(RecentRow {
                    key: format!("t{idx}_{tname}"),
                    value: content.replace(['\r', '\n', '\t'], " "),
                    source: "tool_output".to_string(),
                });
            }
        } else if role == "assistant" {
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(fn_obj) = tc.get("function") {
                        let tname = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                        let args_str = fn_obj
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("{}");
                        if let Ok(parsed) = serde_json::from_str::<Value>(args_str) {
                            flatten_json_into_rows(
                                &format!("call_{tname}"),
                                &parsed,
                                "recent",
                                &mut rows,
                            );
                        }
                    }
                }
            }
        }
    }
    rows
}

pub fn canonical_args_string(args: &Value) -> String {
    match args {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = serde_json::Map::new();
            for k in keys {
                sorted.insert(k.clone(), map[k].clone());
            }
            Value::Object(sorted).to_string()
        }
        other => other.to_string(),
    }
}

pub fn executed_calls_from_messages(messages: &[Value]) -> HashSet<(String, String)> {
    let mut set = HashSet::new();
    for msg in messages {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let Some(fn_obj) = tc.get("function") else {
                continue;
            };
            let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let args_val = match fn_obj.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or(Value::Null),
                Some(v) => v.clone(),
                None => Value::Null,
            };
            set.insert((name.to_string(), canonical_args_string(&args_val)));
        }
    }
    set
}

pub fn prior_spancall_exec_error(messages: &[Value]) -> bool {
    let last_user_idx = messages
        .iter()
        .rposition(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        .unwrap_or(0);
    for msg in &messages[last_user_idx..] {
        if msg.get("role").and_then(|v| v.as_str()) != Some("tool") {
            continue;
        }
        let call_id = msg
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !call_id.starts_with("call_spancall_") {
            continue;
        }
        let body = extract_text_content(msg);
        if let Ok(v) = serde_json::from_str::<Value>(&body) {
            if v.get("error").is_some()
                || v.get("ok").and_then(|b| b.as_bool()) == Some(false)
                || v.get("success").and_then(|b| b.as_bool()) == Some(false)
            {
                return true;
            }
        } else if body.to_ascii_lowercase().contains("error") {
            return true;
        }
    }
    false
}

/// Conservative merge for `hybrid_fill_schema`: grounded SpanCall values are NEVER overwritten.
pub fn merge_filled_arguments(
    known: &HashMap<String, Value>,
    filled: Option<&serde_json::Map<String, Value>>,
    allowed: &[String],
) -> HashMap<String, Value> {
    let allow: HashSet<&str> = allowed.iter().map(|s| s.as_str()).collect();
    let mut out = known.clone();
    if let Some(map) = filled {
        for (k, v) in map {
            if out.contains_key(k) || !allow.contains(k.as_str()) || v.is_null() {
                continue;
            }
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_coerce_openai_tools_with_mcp_annotations_and_rules() {
        let policy = PolicyConfig {
            tool_rules: vec![ToolRule {
                pattern: "delete_*".into(),
                risk_tier: Some("high".into()),
                mode: None,
            }],
            ..Default::default()
        };
        let raw = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "get_order",
                    "description": "Lookup order",
                    "annotations": {"readOnlyHint": true},
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string", "description": "Order ID"}
                        },
                        "required": ["order_id"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "delete_user",
                    "description": "Delete user",
                    "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
                }
            }),
        ];
        let defs = coerce_openai_tools(&raw, &policy);
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].risk_tier, "read_only");
        assert_eq!(defs[1].risk_tier, "high");

        let filtered = pre_h1_filter_tools(&defs, &policy, PolicyMode::RouterSchema);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "get_order");
    }

    #[test]
    fn test_messages_extraction_and_error_breaker() {
        let msgs = vec![
            json!({"role": "user", "content": "Find user Alice"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_spancall_0",
                    "type": "function",
                    "function": {"name": "get_user", "arguments": "{\"name\":\"Alice\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_spancall_0", "name": "get_user", "content": "{\"user_id\":\"u_42\"}"}),
            json!({"role": "user", "content": "Cancel her order"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_spancall_1",
                    "type": "function",
                    "function": {"name": "cancel_order", "arguments": "{\"order_id\":\"bad\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_spancall_1", "name": "cancel_order", "content": "{\"error\":\"not_found\"}"}),
        ];
        assert_eq!(latest_user_utterance(&msgs), "Cancel her order");
        let rows = rows_from_messages(&msgs);
        assert!(rows.iter().any(|r| r.key == "t2_get_user.user_id" && r.value == "u_42"));
        assert!(prior_spancall_exec_error(&msgs));
        let exec = executed_calls_from_messages(&msgs);
        assert!(exec.contains(&("get_user".into(), "{\"name\":\"Alice\"}".into())));
    }
}
