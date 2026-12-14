use chrono::{Datelike, Duration, NaiveDate};
use regex::Regex;
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::sanitize::{sanitize_utterance, CharIndex, SanitizeError, SanitizeResult};
use crate::schema::{RecentRow, ToolDefinition};

fn ws_ctrl_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\r\n\t]+").expect("ws ctrl regex"))
}

fn enum_ws_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s").expect("enum ws regex"))
}

pub fn quote_value(v: &str) -> String {
    let collapsed = ws_ctrl_re().replace_all(v, " ");
    let escaped = collapsed.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

fn enum_token(v: &str) -> String {
    if enum_ws_re().is_match(v) {
        quote_value(v)
    } else {
        v.to_string()
    }
}

pub fn unescape_quoted(quoted: &str) -> String {
    let inner = if quoted.len() >= 2 {
        &quoted[1..quoted.len() - 1]
    } else {
        quoted
    };
    inner.replace("\\\"", "\"").replace("\\\\", "\\")
}

/// Reference date used when the caller supplies no (or an unparseable) `now`.
pub const FALLBACK_DATE: (i32, u32, u32) = (2026, 1, 1);

/// Parses `now` into a reference date.
///
/// Returns `(date, fell_back)` where `fell_back` is `true` when a value was
/// supplied but could not be parsed. Callers surface that flag as a feature so
/// relative-date resolution never silently shifts to the fallback epoch.
pub fn parse_date(now: Option<&str>) -> (NaiveDate, bool) {
    let fallback = NaiveDate::from_ymd_opt(FALLBACK_DATE.0, FALLBACK_DATE.1, FALLBACK_DATE.2)
        .expect("valid fallback date");
    match now {
        None => (fallback, false),
        Some(s) => {
            let prefix: String = s.chars().take(10).collect();
            match NaiveDate::parse_from_str(&prefix, "%Y-%m-%d") {
                Ok(d) => (d, false),
                Err(_) => (fallback, true),
            }
        }
    }
}

pub fn parse_date_or_default(now: Option<&str>) -> NaiveDate {
    parse_date(now).0
}

#[derive(Debug, Clone)]
pub struct TimeEntry {
    pub key: String,
    pub iso: String,
}

pub fn build_time_window(base: NaiveDate) -> Vec<TimeEntry> {
    let fmt = "%Y-%m-%d";
    let mut out = vec![TimeEntry {
        key: "today".to_string(),
        iso: base.format(fmt).to_string(),
    }];
    for off in [1i64, 2, 3, 7] {
        out.push(TimeEntry {
            key: format!("+{off}d"),
            iso: (base + Duration::days(off)).format(fmt).to_string(),
        });
    }
    out.push(TimeEntry {
        key: "next_mon".to_string(),
        iso: weekday_date(base, "next_mon").format(fmt).to_string(),
    });
    out.push(TimeEntry {
        key: "this_fri".to_string(),
        iso: weekday_date(base, "this_fri").format(fmt).to_string(),
    });
    out.push(TimeEntry {
        key: "tomorrow".to_string(),
        iso: (base + Duration::days(1)).format(fmt).to_string(),
    });
    out.push(TimeEntry {
        key: "day_after_tomorrow".to_string(),
        iso: (base + Duration::days(2)).format(fmt).to_string(),
    });
    out.push(TimeEntry {
        key: "tonight".to_string(),
        iso: base.format(fmt).to_string(),
    });
    out
}

fn weekday_date(base: NaiveDate, token: &str) -> NaiveDate {
    let (prefix, name) = token.rsplit_once('_').unwrap_or(("", token));
    let target: i64 = match name {
        "mon" => 1,
        "tue" => 2,
        "wed" => 3,
        "thu" => 4,
        "fri" => 5,
        "sat" => 6,
        "sun" => 7,
        _ => return base,
    };
    let cur = base.weekday().number_from_monday() as i64;
    let mut delta = (target - cur).rem_euclid(7);
    if prefix == "next" && delta == 0 {
        delta = 7;
    }
    base + Duration::days(delta)
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub kind: String,
    pub segment: String,
    pub value: Value,
    /// Unicode character start offset in `SpanTemplateOutput.text`.
    pub char_start: usize,
    /// Unicode character end offset in `SpanTemplateOutput.text`.
    pub char_end: usize,
    pub selectable: bool,
    pub key: Option<String>,
    pub text: String,
    pub tool: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SpanTemplateOutput {
    pub text: String,
    pub char_index: CharIndex,
    /// `CharIndex` over `norm.norm`, built once here so downstream casting does
    /// not re-scan the normalized utterance for every parameter.
    pub norm_char_index: CharIndex,
    pub entries: Vec<Entry>,
    pub tools: Vec<ToolDefinition>,
    pub utterance: String,
    pub norm: SanitizeResult,
}

fn enum_value_to_str(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn validate_enums(tools: &[ToolDefinition]) -> Result<(), SanitizeError> {
    for t in tools {
        for p in &t.parameters {
            if let Some(ref evs) = p.enum_vals {
                for v in evs {
                    let s = enum_value_to_str(v);
                    if s.trim().is_empty() || s != s.trim() || s.contains('|') {
                        return Err(SanitizeError::new(format!(
                            "invalid enum value '{}' in {}.{}",
                            s, t.name, p.name
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Deterministic render + legend parse matching `span_template/template_multi.jinja` & `parser.py`.
pub fn build_input_multi(
    tools: &[ToolDefinition],
    utterance: &str,
    recent_context: &[RecentRow],
    now: NaiveDate,
) -> Result<SpanTemplateOutput, SanitizeError> {
    if tools.is_empty() {
        return Err(SanitizeError::new("no_candidates"));
    }

    let norm = sanitize_utterance(utterance)?;
    validate_enums(tools)?;

    let time_window = build_time_window(now);
    let mut enum_set: BTreeSet<String> = BTreeSet::new();
    for t in tools {
        for p in &t.parameters {
            if let Some(ref evs) = p.enum_vals {
                for v in evs {
                    enum_set.insert(enum_value_to_str(v));
                }
            }
        }
    }
    let enums: Vec<String> = enum_set.into_iter().collect();

    let mut lines: Vec<String> = Vec::new();
    lines.push("<|cls|>".to_string());
    for t in tools {
        if t.description.is_empty() {
            lines.push(format!("<|tool|> {}", t.name));
        } else {
            lines.push(format!("<|tool|> {} ({})", t.name, t.description));
        }
        for p in &t.parameters {
            if p.description.is_empty() {
                lines.push(format!("<|param|> {}", p.name));
            } else {
                lines.push(format!("<|param|> {} ({})", p.name, p.description));
            }
        }
    }
    lines.push("<|none|>".to_string());
    lines.push("<|sep|>".to_string());
    lines.push("<|ctx_meta|> <|null|> | true | false | <|unresolved|>".to_string());

    if !time_window.is_empty() {
        let joined = time_window
            .iter()
            .map(|e| format!("{}={}", e.key, e.iso))
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(format!("<|ctx_time|> {joined}"));
    }
    if !enums.is_empty() {
        let joined = enums
            .iter()
            .map(|e| enum_token(e))
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(format!("<|ctx_enum|> {joined}"));
    }
    lines.push("<|sep|>".to_string());
    lines.push(norm.norm.clone());

    if !recent_context.is_empty() {
        lines.push("<|sep|>".to_string());
        let joined = recent_context
            .iter()
            .map(|r| format!("{}={}", r.key, quote_value(&r.value)))
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(format!("<|ctx_recent|> {joined}"));
    }
    lines.push("<|eos|>".to_string());

    let text = lines.join("\n");
    let char_index = CharIndex::new(&text);
    let norm_char_index = CharIndex::new(&norm.norm);
    let entries = parse_rendered(&text);

    Ok(SpanTemplateOutput {
        text,
        char_index,
        norm_char_index,
        entries,
        tools: tools.to_vec(),
        utterance: norm.norm.clone(),
        norm,
    })
}

/// Rendered v4.1 Prefix-Causal template + split `(prefix_text, suffix_text)`.
pub struct PrefixCausalTemplateOutput {
    pub prefix_text: String,
    pub suffix_text: String,
    pub prefix_char_end: usize,
    pub full: SpanTemplateOutput,
}

/// Deterministic v4.1 Prefix-Causal render matching `spancall/v4_1/template_prefix_causal.py`.
pub fn build_input_prefix_causal(
    tools: &[ToolDefinition],
    utterance: &str,
    recent_context: &[RecentRow],
    now: NaiveDate,
) -> Result<PrefixCausalTemplateOutput, SanitizeError> {
    if tools.is_empty() {
        return Err(SanitizeError::new("no_candidates"));
    }

    let norm = sanitize_utterance(utterance)?;
    validate_enums(tools)?;

    let time_window = build_time_window(now);
    let mut enum_set: BTreeSet<String> = BTreeSet::new();
    for t in tools {
        for p in &t.parameters {
            if let Some(ref evs) = p.enum_vals {
                for v in evs {
                    enum_set.insert(enum_value_to_str(v));
                }
            }
        }
    }
    let enums: Vec<String> = enum_set.into_iter().collect();

    let mut prefix_lines: Vec<String> = Vec::new();
    prefix_lines.push("<|cls|>".to_string());
    for t in tools {
        if t.description.is_empty() {
            prefix_lines.push(format!("schema_tool: {}", t.name));
        } else {
            prefix_lines.push(format!("schema_tool: {} ({})", t.name, t.description));
        }
        for p in &t.parameters {
            if p.description.is_empty() {
                prefix_lines.push(format!("schema_param: {}", p.name));
            } else {
                prefix_lines.push(format!("schema_param: {} ({})", p.name, p.description));
            }
        }
    }
    prefix_lines.push("<|ctx_meta|> <|null|> | true | false | <|unresolved|>".to_string());
    if !enums.is_empty() {
        let joined = enums
            .iter()
            .map(|e| enum_token(e))
            .collect::<Vec<_>>()
            .join(" | ");
        prefix_lines.push(format!("<|ctx_enum|> {joined}"));
    }
    prefix_lines.push("<|sep|>".to_string());
    let prefix_text = format!("{}\n", prefix_lines.join("\n"));
    let prefix_char_end = prefix_text.chars().count();

    let mut suffix_lines: Vec<String> = Vec::new();
    if !time_window.is_empty() {
        let joined = time_window
            .iter()
            .map(|e| format!("{}={}", e.key, e.iso))
            .collect::<Vec<_>>()
            .join(" | ");
        suffix_lines.push(format!("<|ctx_time|> {joined}"));
        suffix_lines.push("<|sep|>".to_string());
    }
    suffix_lines.push(norm.norm.clone());
    if !recent_context.is_empty() {
        suffix_lines.push("<|sep|>".to_string());
        let joined = recent_context
            .iter()
            .map(|r| format!("{}={}", r.key, quote_value(&r.value)))
            .collect::<Vec<_>>()
            .join(" | ");
        suffix_lines.push(format!("<|ctx_recent|> {joined}"));
    }
    suffix_lines.push("<|sep|>".to_string());
    for t in tools {
        suffix_lines.push(format!("<|tool|> {}", t.name));
        for p in &t.parameters {
            suffix_lines.push(format!("<|param|> {}", p.name));
        }
    }
    suffix_lines.push("<|none|>".to_string());
    suffix_lines.push("<|eos|>".to_string());
    let suffix_text = suffix_lines.join("\n");

    let text = format!("{prefix_text}{suffix_text}");
    let char_index = CharIndex::new(&text);
    let norm_char_index = CharIndex::new(&norm.norm);
    let entries = parse_rendered(&text);

    Ok(PrefixCausalTemplateOutput {
        prefix_text,
        suffix_text,
        prefix_char_end,
        full: SpanTemplateOutput {
            text,
            char_index,
            norm_char_index,
            entries,
            tools: tools.to_vec(),
            utterance: norm.norm.clone(),
            norm,
        },
    })
}

fn tool_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<\|tool\|>\s+([^\s(]+)").expect("tool re"))
}
fn param_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<\|param\|>\s+([^\s(]+)").expect("param re"))
}
fn time_entry_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?P<key>\+?[A-Za-z0-9_.-]+)=(?P<value>\d{4}-\d{2}-\d{2})").expect("time re")
    })
}
fn enum_quoted_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"^"(?:[^"\\]|\\.)*""#).expect("enum quoted re"))
}
fn recent_entry_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)=(?P<value>"(?:[^"\\]|\\.)*")"#)
            .expect("recent re")
    })
}

/// Parses a rendered template using exact Unicode character offsets (`span_template/parser.py`).
pub fn parse_rendered(text: &str) -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut line_char_offset: usize = 0;
    let mut current_tool: Option<String> = None;

    for line in text.split('\n') {
        let line_ci = CharIndex::new(line);
        let line_char_len = line_ci.char_len();
        let stripped = line.trim();
        if stripped.is_empty() {
            line_char_offset += line_char_len + 1;
            continue;
        }

        if let Some(cap) = tool_re().captures(line) {
            if let Some(m1) = cap.get(1) {
                current_tool = Some(m1.as_str().to_string());
                let (cs, ce) = line_ci.byte_span_to_char(m1.start(), m1.end());
                entries.push(Entry {
                    kind: "bridge_text".into(),
                    segment: "schema".into(),
                    value: Value::String(m1.as_str().to_string()),
                    char_start: line_char_offset + cs,
                    char_end: line_char_offset + ce,
                    selectable: false,
                    key: None,
                    text: m1.as_str().to_string(),
                    tool: current_tool.clone(),
                });
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        if let Some(none_idx) = line.find("<|none|>") {
            current_tool = None;
            let (cs, ce) = line_ci.byte_span_to_char(none_idx, none_idx + "<|none|>".len());
            entries.push(Entry {
                kind: "param_anchor".into(),
                segment: "schema".into(),
                value: Value::String("<|none|>".into()),
                char_start: line_char_offset + cs,
                char_end: line_char_offset + ce,
                selectable: false,
                key: None,
                text: "<|none|>".into(),
                tool: None,
            });
            line_char_offset += line_char_len + 1;
            continue;
        }

        if stripped.starts_with("<|cls|>")
            || stripped.starts_with("<|sep|>")
            || stripped.starts_with("<|eos|>")
            || stripped.starts_with("schema_tool:")
            || stripped.starts_with("schema_param:")
        {
            if stripped.starts_with("<|sep|>") {
                current_tool = None;
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        if param_re().is_match(line) {
            for cap in param_re().captures_iter(line) {
                if let Some(m1) = cap.get(1) {
                    let (cs, ce) = line_ci.byte_span_to_char(m1.start(), m1.end());
                    entries.push(Entry {
                        kind: "param_anchor".into(),
                        segment: "schema".into(),
                        value: Value::String(m1.as_str().to_string()),
                        char_start: line_char_offset + cs,
                        char_end: line_char_offset + ce,
                        selectable: false,
                        key: None,
                        text: m1.as_str().to_string(),
                        tool: current_tool.clone(),
                    });
                }
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        if stripped.starts_with("<|ctx_meta|>") {
            let prefix_len = "<|ctx_meta|>".len();
            if let Some(pos) = line.find("<|ctx_meta|>") {
                // Walk the ` | `-separated body tracking a running byte cursor
                // instead of `str::find`-ing each token again: substring matches
                // can otherwise anchor at a stale (earlier) occurrence.
                let body_start = pos + prefix_len;
                let mut cursor = body_start;
                for raw_tok in line[body_start..].split(" | ") {
                    let lead = raw_tok.len() - raw_tok.trim_start().len();
                    let tok = raw_tok.trim();
                    let tok_start = cursor + lead;
                    let tok_end = tok_start + tok.len();
                    cursor += raw_tok.len() + " | ".len();
                    if tok.is_empty() {
                        continue;
                    }
                    let kind = if tok == "<|null|>" {
                        "null"
                    } else if tok == "<|unresolved|>" {
                        "unresolved"
                    } else if tok == "true" || tok == "false" {
                        "bool"
                    } else {
                        continue;
                    };
                    let (cs, ce) = line_ci.byte_span_to_char(tok_start, tok_end);
                    entries.push(Entry {
                        kind: kind.into(),
                        segment: "ctx_meta".into(),
                        value: Value::String(tok.to_string()),
                        char_start: line_char_offset + cs,
                        char_end: line_char_offset + ce,
                        selectable: true,
                        key: None,
                        text: tok.to_string(),
                        tool: None,
                    });
                }
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        if stripped.starts_with("<|ctx_time|>") {
            if let Some(pos) = line.find("<|ctx_time|>") {
                let base = pos + "<|ctx_time|>".len();
                let body = &line[base..];
                for cap in time_entry_re().captures_iter(body) {
                    let m_all = cap.get(0).unwrap();
                    let mk = cap.name("key").unwrap();
                    let mv = cap.name("value").unwrap();
                    let k_bs = base + m_all.start();
                    let k_be = k_bs + mk.as_str().len();
                    let v_bs = k_be + 1;
                    let v_be = v_bs + mv.as_str().len();
                    let (k_cs, k_ce) = line_ci.byte_span_to_char(k_bs, k_be);
                    let (v_cs, v_ce) = line_ci.byte_span_to_char(v_bs, v_be);
                    entries.push(Entry {
                        kind: "key".into(),
                        segment: "ctx_time".into(),
                        value: Value::String(mk.as_str().to_string()),
                        char_start: line_char_offset + k_cs,
                        char_end: line_char_offset + k_ce,
                        selectable: false,
                        key: Some(mk.as_str().to_string()),
                        text: mk.as_str().to_string(),
                        tool: None,
                    });
                    entries.push(Entry {
                        kind: "date".into(),
                        segment: "ctx_time".into(),
                        value: Value::String(mv.as_str().to_string()),
                        char_start: line_char_offset + v_cs,
                        char_end: line_char_offset + v_ce,
                        selectable: true,
                        key: Some(mk.as_str().to_string()),
                        text: mv.as_str().to_string(),
                        tool: None,
                    });
                }
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        if stripped.starts_with("<|ctx_enum|>") {
            if let Some(pos) = line.find("<|ctx_enum|>") {
                let mut body_start = pos + "<|ctx_enum|>".len();
                while body_start < line.len() && line.as_bytes()[body_start] == b' ' {
                    body_start += 1;
                }
                let body = &line[body_start..];
                let mut idx = 0usize;
                let n = body.len();
                while idx < n {
                    while idx < n && body.as_bytes()[idx] == b' ' {
                        idx += 1;
                    }
                    if idx < n && body.as_bytes()[idx] == b'|' {
                        idx += 1;
                        while idx < n && body.as_bytes()[idx] == b' ' {
                            idx += 1;
                        }
                    }
                    if idx >= n {
                        break;
                    }
                    if let Some(m) = enum_quoted_re().find(&body[idx..]) {
                        let raw = m.as_str();
                        let bs = body_start + idx;
                        let be = bs + raw.len();
                        let (cs, ce) = line_ci.byte_span_to_char(bs, be);
                        entries.push(Entry {
                            kind: "enum".into(),
                            segment: "ctx_enum".into(),
                            value: Value::String(unescape_quoted(raw)),
                            char_start: line_char_offset + cs,
                            char_end: line_char_offset + ce,
                            selectable: true,
                            key: None,
                            text: raw.to_string(),
                            tool: None,
                        });
                        idx += raw.len();
                        continue;
                    }
                    let end = body[idx..]
                        .find(" | ")
                        .map(|p| idx + p)
                        .unwrap_or(n);
                    let raw = body[idx..end].trim();
                    if !raw.is_empty() {
                        if let Some(rel) = body[idx..end].find(raw) {
                            let bs = body_start + idx + rel;
                            let be = bs + raw.len();
                            let (cs, ce) = line_ci.byte_span_to_char(bs, be);
                            entries.push(Entry {
                                kind: "enum".into(),
                                segment: "ctx_enum".into(),
                                value: Value::String(raw.to_string()),
                                char_start: line_char_offset + cs,
                                char_end: line_char_offset + ce,
                                selectable: true,
                                key: None,
                                text: raw.to_string(),
                                tool: None,
                            });
                        }
                    }
                    idx = end;
                }
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        if stripped.starts_with("<|ctx_recent|>") {
            if let Some(pos) = line.find("<|ctx_recent|>") {
                let base = pos + "<|ctx_recent|>".len();
                let body = &line[base..];
                for cap in recent_entry_re().captures_iter(body) {
                    let m_all = cap.get(0).unwrap();
                    let mk = cap.name("key").unwrap();
                    let mv = cap.name("value").unwrap();
                    let k_bs = base + m_all.start();
                    let k_be = k_bs + mk.as_str().len();
                    // Value interior (skip '=' and surrounding quotes)
                    let val_raw = &mv.as_str()[1..mv.as_str().len() - 1];
                    let v_bs = k_be + 2;
                    let v_be = v_bs + val_raw.len();
                    let (k_cs, k_ce) = line_ci.byte_span_to_char(k_bs, k_be);
                    let (v_cs, v_ce) = line_ci.byte_span_to_char(v_bs, v_be);
                    entries.push(Entry {
                        kind: "key".into(),
                        segment: "recent".into(),
                        value: Value::String(mk.as_str().to_string()),
                        char_start: line_char_offset + k_cs,
                        char_end: line_char_offset + k_ce,
                        selectable: false,
                        key: Some(mk.as_str().to_string()),
                        text: mk.as_str().to_string(),
                        tool: None,
                    });
                    entries.push(Entry {
                        kind: "string".into(),
                        segment: "recent".into(),
                        value: Value::String(unescape_quoted(mv.as_str())),
                        char_start: line_char_offset + v_cs,
                        char_end: line_char_offset + v_ce,
                        selectable: true,
                        key: Some(mk.as_str().to_string()),
                        text: val_raw.to_string(),
                        tool: None,
                    });
                }
            }
            line_char_offset += line_char_len + 1;
            continue;
        }

        // Skip continuation lines of multi-line tool/param descriptions while
        // still inside a <|tool|> schema block (before <|none|> / <|sep|>).
        if current_tool.is_some() {
            line_char_offset += line_char_len + 1;
            continue;
        }

        // User utterance line
        let lead_bytes = line.len() - line.trim_start().len();
        let trail_bytes = line.len() - line.trim_end().len();
        let bs = lead_bytes;
        let be = line.len() - trail_bytes;
        let (cs, ce) = line_ci.byte_span_to_char(bs, be);
        entries.push(Entry {
            kind: "string".into(),
            segment: "utterance".into(),
            value: Value::String(stripped.to_string()),
            char_start: line_char_offset + cs,
            char_end: line_char_offset + ce,
            selectable: true,
            key: None,
            text: stripped.to_string(),
            tool: None,
        });

        line_char_offset += line_char_len + 1;
    }

    entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ParameterSchemaWire, ToolDefinition};
    use serde_json::json;

    #[test]
    fn test_non_string_enum_values_match_python_str() {
        let tools = vec![ToolDefinition {
            name: "download_file".into(),
            description: "Download a file".into(),
            parameters: vec![ParameterSchemaWire {
                name: "url".into(),
                description: "The URL".into(),
                param_type: "string".into(),
                required: true,
                enum_vals: Some(vec![Value::Null, json!(1), json!(true), json!(false)]),
                default: None,
                items_type: None,
                entity_class: None,
            }],
            risk_tier: "read_only".into(),
            object_paths: None,
        }];
        let out = build_input_multi(
            &tools,
            "download example.com",
            &[],
            NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
        )
        .expect("non-string enum values should stringify cleanly");
        assert!(out.text.contains("<|ctx_enum|> 1 | False | None | True"));
    }

    #[test]
    fn test_multiline_tool_desc_not_tagged_as_utterance() {
        let tools = vec![ToolDefinition {
            name: "patch".into(),
            description: "Apply diff:\n@@ hint @@\n context line\n-old\n+new".into(),
            parameters: vec![ParameterSchemaWire {
                name: "diff".into(),
                description: "Unified diff".into(),
                param_type: "string".into(),
                required: true,
                enum_vals: None,
                default: None,
                items_type: None,
                entity_class: None,
            }],
            risk_tier: "read_only".into(),
            object_paths: None,
        }];
        let out = build_input_multi(
            &tools,
            "apply this patch",
            &[],
            NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
        )
        .expect("multiline tool desc should render cleanly");
        let utt: Vec<&str> = out
            .entries
            .iter()
            .filter(|e| e.segment == "utterance")
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(utt, vec!["apply this patch"]);
    }
}
