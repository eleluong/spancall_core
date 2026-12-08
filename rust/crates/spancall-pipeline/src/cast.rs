use chrono::NaiveDate;
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::decode::LeanValueChoice;
use crate::masks::normalize_param_type;
use crate::schema::{ParameterSchema, ToolDefinition};
use crate::template::SpanTemplateOutput;

fn int_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[-+]?\d+(?:,\d{3})*[kKmMbB]?$").expect("int re"))
}

fn num_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)[kKmMbB]?$").expect("num re"))
}

fn conj_comma_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i),\s*(?:and|or)\s+").expect("conj comma re"))
}

fn conj_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\s+(?:and|or)\s+").expect("conj word re"))
}

fn multiplier(ch: char) -> Option<f64> {
    match ch.to_ascii_lowercase() {
        'k' => Some(1_000.0),
        'm' => Some(1_000_000.0),
        'b' => Some(1_000_000_000.0),
        _ => None,
    }
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn trim_boundary_punct(text: &str) -> String {
    let is_trim = |c: char| {
        c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | ')' | '(' | '"' | '\'')
    };
    let mut out = text.to_string();
    for _ in 0..4 {
        let nxt = out
            .trim_start_matches(is_trim)
            .trim_end_matches(is_trim)
            .to_string();
        if nxt == out {
            break;
        }
        out = nxt;
    }
    out
}

pub struct StrictTypeCaster;

impl StrictTypeCaster {
    pub fn extract_original(
        &self,
        char_start: usize,
        char_end: usize,
        output: &SpanTemplateOutput,
    ) -> Result<String, &'static str> {
        let utt_start = output
            .entries
            .iter()
            .filter(|e| e.segment == "utterance")
            .map(|e| e.char_start)
            .min()
            .ok_or("bad_offsets")?;

        if char_end <= char_start || char_start < utt_start {
            return Err("bad_offsets");
        }
        let rel_s = char_start - utt_start;
        let rel_e = char_end - utt_start;
        let norm_ci = &output.norm_char_index;
        if rel_e > norm_ci.char_len() || rel_e <= rel_s {
            return Err("bad_offsets");
        }
        let orig_s = output.norm.norm2orig[rel_s];
        let orig_e = output.norm.norm2orig[rel_e - 1] + 1;
        let snapped = snap_word_boundaries(&output.norm.orig, orig_s, orig_e)?;
        Ok(trim_boundary_punct(&snapped))
    }

    pub fn cast_choice(
        &self,
        choice: &LeanValueChoice,
        param: &ParameterSchema,
        output: Option<&SpanTemplateOutput>,
    ) -> Result<Value, String> {
        if choice.region == "utterance" {
            if let (Some(out), Some((cs, ce))) = (output, choice.span) {
                let raw = self
                    .extract_original(cs, ce, out)
                    .map_err(|r| r.to_string())?;
                return self
                    .cast_text(&raw, param)
                    .ok_or_else(|| "cast_fail".to_string());
            }
        }
        if let Some(v) = self.cast_canonical(&choice.value, param) {
            return Ok(v);
        }
        if let Value::String(ref s) = choice.value {
            if let Some(v) = self.cast_text(s, param) {
                return Ok(v);
            }
        }
        Err("cast_fail".to_string())
    }

    pub fn cast_canonical(&self, value: &Value, param: &ParameterSchema) -> Option<Value> {
        if value.is_null() {
            return Some(Value::Null);
        }
        let (ptype, _) = normalize_param_type(&param.param_type);
        if let (Some(_), Value::String(s)) = (&param.enum_vals, value) {
            return cast_enum(s, param);
        }
        match ptype.as_str() {
            "boolean" => value.as_bool().map(Value::Bool),
            "integer" => value.as_i64().map(|n| Value::Number(n.into())),
            "number" => value
                .as_f64()
                .and_then(|f| serde_json::Number::from_f64(f).map(Value::Number)),
            "date" => {
                if let Value::String(s) = value {
                    cast_date(s).map(Value::String)
                } else {
                    None
                }
            }
            "array" => value.is_array().then(|| value.clone()),
            "object" => value.is_object().then(|| value.clone()),
            "string" => {
                let s = match value {
                    Value::String(s) => collapse_ws(s),
                    other => collapse_ws(&other.to_string()),
                };
                Some(Value::String(s))
            }
            _ => None,
        }
    }

    pub fn cast_text(&self, raw_text: &str, param: &ParameterSchema) -> Option<Value> {
        let (ptype, _) = normalize_param_type(&param.param_type);
        if ptype == "enum" || param.enum_vals.is_some() {
            return cast_enum(&collapse_ws(raw_text), param);
        }
        let text = collapse_ws(raw_text);
        match ptype.as_str() {
            "boolean" => match text.to_ascii_lowercase().as_str() {
                "true" => Some(Value::Bool(true)),
                "false" => Some(Value::Bool(false)),
                _ => None,
            },
            "integer" => cast_integer(&text).map(|n| Value::Number(n.into())),
            "number" => cast_number(&text)
                .and_then(|f| serde_json::Number::from_f64(f).map(Value::Number)),
            "date" => cast_date(&text).map(Value::String),
            "array" => self.cast_array(raw_text, param),
            "object" => serde_json::from_str::<Value>(raw_text.trim())
                .ok()
                .filter(|v| v.is_object()),
            "string" => {
                if text.is_empty() {
                    None
                } else {
                    Some(Value::String(text))
                }
            }
            _ => None,
        }
    }

    fn cast_array(&self, raw_text: &str, param: &ParameterSchema) -> Option<Value> {
        let mut t = raw_text.trim().to_string();
        let (items_type, _) =
            normalize_param_type(param.items_type.as_deref().unwrap_or("string"));
        let item_schema = ParameterSchema {
            name: param.name.clone(),
            description: param.description.clone(),
            param_type: items_type,
            required: param.required,
            enum_vals: param.enum_vals.clone(),
            default: None,
            items_type: None,
            entity_class: None,
        };

        if t.starts_with('[') && t.ends_with(']') {
            if let Ok(Value::Array(parsed)) = serde_json::from_str::<Value>(&t) {
                if parsed.iter().any(|el| el.is_array() || el.is_object()) {
                    return Some(Value::Array(parsed));
                }
                let mut out_lit = Vec::with_capacity(parsed.len());
                let mut ok_all = true;
                for el in &parsed {
                    let casted = self.cast_canonical(el, &item_schema).or_else(|| {
                        el.as_str().and_then(|s| self.cast_text(s, &item_schema))
                    });
                    if let Some(v) = casted {
                        out_lit.push(v);
                    } else {
                        ok_all = false;
                        break;
                    }
                }
                if ok_all {
                    return Some(Value::Array(out_lit));
                }
            }
            t = t[1..t.len() - 1].trim().to_string();
        }

        let t = conj_comma_re().replace_all(&t, ",");
        let t = conj_word_re().replace_all(&t, ",");
        let parts: Vec<String> = t
            .split(',')
            .map(|p| {
                p.trim()
                    .trim_matches(|c| matches!(c, '\'' | '"' | ' ' | '\t' | '\r' | '\n'))
                    .to_string()
            })
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            let v = self.cast_text(&part, &item_schema)?;
            out.push(v);
        }
        Some(Value::Array(out))
    }
}

fn snap_word_boundaries(orig: &str, mut s: usize, mut e: usize) -> Result<String, &'static str> {
    let chars: Vec<char> = orig.chars().collect();
    if chars.is_empty() {
        return Ok(String::new());
    }
    s = s.min(chars.len());
    e = e.max(s).min(chars.len());
    while s < e && chars[s].is_whitespace() {
        s += 1;
    }
    while e > s && chars[e - 1].is_whitespace() {
        e -= 1;
    }
    if s >= e {
        return Ok(String::new());
    }
    let is_word = |ch: char| ch.is_alphanumeric() || ch == '_';

    let mut lead = 0usize;
    if s > 0 && is_word(chars[s]) && is_word(chars[s - 1]) {
        let mut i = s as isize - 1;
        while i >= 0 && is_word(chars[i as usize]) {
            lead += 1;
            i -= 1;
        }
        if lead > 1 {
            return Err("bad_boundary");
        }
    }

    let mut trail = 0usize;
    if e < chars.len() && is_word(chars[e - 1]) && is_word(chars[e]) {
        let mut j = e;
        while j < chars.len() && is_word(chars[j]) {
            trail += 1;
            j += 1;
        }
        if trail > 1 {
            return Err("bad_boundary");
        }
    }

    Ok(chars[s - lead..e + trail].iter().collect())
}

fn cast_enum(text: &str, param: &ParameterSchema) -> Option<Value> {
    let evs = param.enum_vals.as_ref()?;
    let low = text.to_ascii_lowercase();
    for canonical in evs {
        let cs = match canonical {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        if cs.to_ascii_lowercase() == low {
            return Some(canonical.clone());
        }
    }
    None
}

fn cast_integer(text: &str) -> Option<i64> {
    let t = text.trim();
    if !int_re().is_match(t) {
        return None;
    }
    let last = t.chars().last()?;
    // `k` = thousands, `m` = millions, `b` = billions (magnitude, not time).
    let (digits, mult) = if let Some(m) = multiplier(last) {
        (&t[..t.len() - last.len_utf8()], Some(m))
    } else {
        (t, None)
    };
    let clean = digits.replace(',', "");
    let base: i64 = clean.parse().ok()?;
    match mult {
        // f64 multiply then truncate can silently wrap near i64::MAX; do the
        // scaling in i64 with an explicit overflow check instead.
        Some(m) => base.checked_mul(m as i64),
        None => Some(base),
    }
}

fn cast_number(text: &str) -> Option<f64> {
    let t = text.trim();
    if !num_re().is_match(t) {
        return None;
    }
    let last = t.chars().last()?;
    let (body, mult) = if let Some(m) = multiplier(last) {
        (&t[..t.len() - last.len_utf8()], Some(m))
    } else {
        (t, None)
    };
    let base: f64 = body.parse().ok()?;
    match mult {
        Some(m) => Some(base * m),
        None => Some(base),
    }
}

fn cast_date(text: &str) -> Option<String> {
    let t = text.trim();
    for fmt in ["%Y-%m-%d", "%d %b %Y", "%b %d, %Y"] {
        if let Ok(d) = NaiveDate::parse_from_str(t, fmt) {
            return Some(d.format("%Y-%m-%d").to_string());
        }
    }
    None
}

pub fn unflatten_args(
    flat: &HashMap<String, Value>,
    object_paths: Option<&HashMap<String, Vec<String>>>,
) -> HashMap<String, Value> {
    let (out, dropped) = unflatten_args_checked(flat, object_paths);
    if !dropped.is_empty() {
        tracing::warn!(dropped = ?dropped, "unflatten_args dropped nested values");
    }
    out
}

/// Same as [`unflatten_args`] but also returns the keys that could not be
/// placed (a scalar sibling already occupies the parent path), instead of
/// silently discarding them.
pub fn unflatten_args_checked(
    flat: &HashMap<String, Value>,
    object_paths: Option<&HashMap<String, Vec<String>>>,
) -> (HashMap<String, Value>, Vec<String>) {
    let roots: HashSet<&str> = object_paths
        .map(|m| m.keys().map(|k| k.as_str()).collect())
        .unwrap_or_default();
    let mut out: HashMap<String, Value> = HashMap::new();
    let mut nested: Vec<(&str, &Value)> = Vec::new();

    for (k, v) in flat {
        let root = k.split('.').next();
        if !k.contains('.') || (!roots.is_empty() && !root.map(|r| roots.contains(r)).unwrap_or(false))
        {
            out.insert(k.clone(), v.clone());
        } else {
            nested.push((k.as_str(), v));
        }
    }

    let mut dropped: Vec<String> = Vec::new();
    for (name, value) in nested {
        let segs: Vec<&str> = name.split('.').collect();
        if segs.len() < 2 {
            out.insert(name.to_string(), value.clone());
            continue;
        }
        if !insert_nested(&mut out, &segs, value.clone()) {
            dropped.push(name.to_string());
        }
    }
    dropped.sort();
    (out, dropped)
}

/// Returns `false` if the value could not be placed because an ancestor path
/// already holds a non-object value.
fn insert_nested(out: &mut HashMap<String, Value>, segs: &[&str], value: Value) -> bool {
    if segs.is_empty() {
        return false;
    }
    if segs.len() == 1 {
        out.insert(segs[0].to_string(), value);
        return true;
    }
    let root_entry = out
        .entry(segs[0].to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let mut cur = match root_entry {
        Value::Object(m) => m,
        _ => return false,
    };
    for &seg in &segs[1..segs.len() - 1] {
        let next = cur
            .entry(seg.to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        cur = match next {
            Value::Object(m) => m,
            _ => return false,
        };
    }
    cur.insert(segs[segs.len() - 1].to_string(), value);
    true
}

pub struct SchemaValidator;

impl SchemaValidator {
    pub fn apply_defaults(
        &self,
        payload: &HashMap<String, Value>,
        tool: &ToolDefinition,
    ) -> HashMap<String, Value> {
        let mut out = payload.clone();
        for p in tool.parsed_params() {
            if !out.contains_key(&p.name) && !p.required {
                if let Some(def) = p.default {
                    out.insert(p.name, def);
                }
            }
        }
        out
    }

    pub fn validate(
        &self,
        payload: &HashMap<String, Value>,
        tool: &ToolDefinition,
    ) -> (bool, Option<String>) {
        let applied = self.apply_defaults(payload, tool);
        let params = tool.parsed_params();
        let missing: Vec<String> = params
            .iter()
            .filter(|p| p.required && !applied.contains_key(&p.name))
            .map(|p| p.name.clone())
            .collect();
        if !missing.is_empty() {
            return (false, Some(format!("missing_required:{}", missing.join(","))));
        }
        for p in &params {
            let Some(val) = applied.get(&p.name) else {
                continue;
            };
            if !type_ok(p, val) {
                return (false, Some(format!("type_mismatch:{}", p.name)));
            }
            if let Some(ref evs) = p.enum_vals {
                if !enum_ok(evs, val) {
                    return (false, Some(format!("enum_mismatch:{}", p.name)));
                }
            }
        }
        (true, None)
    }
}

fn enum_ok(evs: &[Value], value: &Value) -> bool {
    let val_str = match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    evs.iter().any(|e| {
        let es = match e {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        es == val_str || e == value
    })
}

fn type_ok(p: &ParameterSchema, value: &Value) -> bool {
    let (ptype, is_nullable) = normalize_param_type(&p.param_type);
    if is_nullable && value.is_null() {
        return true;
    }
    match ptype.as_str() {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "string" | "date" => value.is_string(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => true,
    }
}
