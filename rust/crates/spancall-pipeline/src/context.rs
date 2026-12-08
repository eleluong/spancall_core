use regex::Regex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::sanitize::check_recent_value;
use crate::schema::{RecentRow, ToolDefinition};
use crate::template::{build_input_multi, parse_date_or_default};
use crate::tokenizer::SpanTokenizer;

fn word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_]+").expect("word regex"))
}

fn ctrl_ws_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\r\n\t\x00-\x1f\x7f]+").expect("ctrl regex"))
}

fn multi_space_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r" {2,}").expect("space regex"))
}

fn tool_group_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(t\d+)_").expect("tool group regex"))
}

pub fn sanitize_key(key: &str) -> String {
    let mut cleaned: String = key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        return "key".to_string();
    }
    let first = cleaned.chars().next().unwrap_or('_');
    if !(first.is_ascii_alphabetic() || first == '_') {
        cleaned.insert(0, '_');
    }
    cleaned
}

fn normalize_recent_value(val: &str) -> String {
    let s = ctrl_ws_re().replace_all(val, " ");
    multi_space_re().replace_all(&s, " ").trim().to_string()
}

fn extract_tool_keywords(tools: &[ToolDefinition]) -> HashSet<String> {
    let mut keywords = HashSet::new();
    for t in tools {
        for text in [&t.name, &t.description] {
            for m in word_re().find_iter(&text.to_ascii_lowercase()) {
                if m.as_str().len() >= 3 {
                    keywords.insert(m.as_str().to_string());
                }
            }
        }
        for p in &t.parameters {
            for text in [&p.name, &p.description] {
                for m in word_re().find_iter(&text.to_ascii_lowercase()) {
                    if m.as_str().len() >= 3 {
                        keywords.insert(m.as_str().to_string());
                    }
                }
            }
            if let Some(ref evs) = p.enum_vals {
                for ev in evs {
                    let s = match ev {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    for m in word_re().find_iter(&s.to_ascii_lowercase()) {
                        if m.as_str().len() >= 3 {
                            keywords.insert(m.as_str().to_string());
                        }
                    }
                }
            }
        }
    }
    keywords
}

fn estimate_tokens_rows(rows: &[RecentRow], tokenizer: Option<&SpanTokenizer>) -> usize {
    if rows.is_empty() {
        return 0;
    }
    if let Some(tok) = tokenizer {
        let rendered = rows
            .iter()
            .map(|r| format!("{} {}", r.key, r.value))
            .collect::<Vec<_>>()
            .join(" ");
        if let Ok(ids) = tok.encode_raw(&rendered) {
            return ids.len();
        }
    }
    let total_chars: usize = rows
        .iter()
        .map(|r| r.key.chars().count() + r.value.chars().count() + 8)
        .sum();
    (total_chars / 4).max(1)
}

fn estimate_tokens_str(s: &str, tokenizer: Option<&SpanTokenizer>) -> usize {
    if let Some(tok) = tokenizer {
        if let Ok(ids) = tok.encode_raw(s) {
            return ids.len();
        }
    }
    (s.chars().count() / 4).max(1)
}

/// Ports `LeanResolver._residual_context_budget`.
pub fn residual_context_budget(
    schemas: &[ToolDefinition],
    utterance: &str,
    now: Option<&str>,
    max_seq_len: usize,
    context_budget_tokens: usize,
    tokenizer: Option<&SpanTokenizer>,
) -> usize {
    let half_cap = (max_seq_len / 2).max(64);
    if max_seq_len <= 4096 || context_budget_tokens <= half_cap {
        return context_budget_tokens.min(half_cap);
    }
    let base_tokens = match build_input_multi(schemas, utterance, &[], parse_date_or_default(now)) {
        Ok(base_out) => {
            if let Some(tok) = tokenizer {
                tok.encode_raw(&base_out.text)
                    .map(|ids| ids.len())
                    .unwrap_or_else(|_| (base_out.text.chars().count() / 4).max(1))
            } else {
                (base_out.text.chars().count() / 4).max(1)
            }
        }
        Err(_) => (max_seq_len / 4).max(64),
    };
    let residual = max_seq_len
        .saturating_sub(base_tokens)
        .saturating_sub(128)
        .max(half_cap);
    context_budget_tokens.min(residual)
}

/// Ports `spancall/agent/context.py::select_recent_context`.
pub fn select_recent_context(
    rows: &[RecentRow],
    tools: &[ToolDefinition],
    k_recent: usize,
    context_budget_tokens: usize,
    tokenizer: Option<&SpanTokenizer>,
    max_rows_per_tool: usize,
) -> (Vec<RecentRow>, HashMap<String, Value>) {
    let mut valid_rows: Vec<RecentRow> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    for r in rows {
        if check_recent_value(&r.key).is_some() || check_recent_value(&r.value).is_some() {
            continue;
        }
        let key = sanitize_key(&r.key);
        let val = normalize_recent_value(&r.value);
        if val.is_empty() {
            continue;
        }
        if check_recent_value(&key).is_some() || check_recent_value(&val).is_some() {
            continue;
        }
        let pair = (key.clone(), val.clone());
        if seen.contains(&pair) {
            continue;
        }
        seen.insert(pair);
        valid_rows.push(RecentRow {
            key,
            value: val,
            source: r.source.clone(),
        });
    }

    if valid_rows.is_empty() {
        let mut feats = HashMap::new();
        feats.insert("n_recent_rows".into(), json!(0));
        feats.insert("recent_tokens".into(), json!(0));
        feats.insert("truncated".into(), json!(false));
        return (Vec::new(), feats);
    }

    let keywords = extract_tool_keywords(tools);
    let is_relevant = |r: &RecentRow| -> bool {
        let combined = format!("{} {}", r.key, r.value).to_ascii_lowercase();
        word_re()
            .find_iter(&combined)
            .any(|m| keywords.contains(m.as_str()))
    };

    if max_rows_per_tool > 0 {
        let mut grouped: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, r) in valid_rows.iter().enumerate() {
            if r.source == "tool_output" {
                if let Some(cap) = tool_group_re().captures(&r.key) {
                    grouped
                        .entry(cap[1].to_string())
                        .or_default()
                        .push(idx);
                }
            }
        }
        let mut dropped: HashSet<usize> = HashSet::new();
        for (_grp, idxs) in grouped {
            if idxs.len() <= max_rows_per_tool {
                continue;
            }
            let mut ranked = idxs.clone();
            ranked.sort_by_key(|&i| {
                (
                    if is_relevant(&valid_rows[i]) { 0 } else { 1 },
                    valid_rows[i].value.chars().count(),
                    i,
                )
            });
            let kept: HashSet<usize> = ranked.into_iter().take(max_rows_per_tool).collect();
            for i in idxs {
                if !kept.contains(&i) {
                    dropped.insert(i);
                }
            }
        }
        if !dropped.is_empty() {
            valid_rows = valid_rows
                .into_iter()
                .enumerate()
                .filter_map(|(i, r)| if dropped.contains(&i) { None } else { Some(r) })
                .collect();
        }
    }

    let n_valid = valid_rows.len();
    let recent_start = n_valid.saturating_sub(k_recent);
    let mut candidate_rows: Vec<RecentRow> = valid_rows
        .into_iter()
        .enumerate()
        .filter(|(i, r)| *i >= recent_start || is_relevant(r))
        .map(|(_, r)| r)
        .collect();

    // Drop a prefix, never re-encode the whole block after each removal.
    // Per-row token counts are summed once; the reported total is a single
    // joined estimate at the end (matching the original API semantics).
    fn drop_prefix_to_budget(
        rows: &mut Vec<RecentRow>,
        budget: usize,
        tokenizer: Option<&SpanTokenizer>,
        truncated: &mut bool,
    ) {
        if rows.is_empty() {
            return;
        }
        let row_toks: Vec<usize> = rows
            .iter()
            .map(|r| estimate_tokens_str(&format!("{} {}", r.key, r.value), tokenizer))
            .collect();
        let mut running: usize = row_toks.iter().sum();
        let mut start_idx = 0usize;
        while start_idx < rows.len() && running > budget {
            running = running.saturating_sub(row_toks[start_idx]);
            start_idx += 1;
            *truncated = true;
        }
        if start_idx > 0 {
            *rows = rows.split_off(start_idx);
        }
    }

    let mut truncated = false;
    let mut final_tokens = 0usize;
    if !candidate_rows.is_empty() {
        let total_chars: usize = candidate_rows
            .iter()
            .map(|r| r.key.chars().count() + r.value.chars().count() + 2)
            .sum();
        if tokenizer.is_none() {
            drop_prefix_to_budget(&mut candidate_rows, context_budget_tokens, None, &mut truncated);
            final_tokens = estimate_tokens_rows(&candidate_rows, None);
        } else if total_chars <= context_budget_tokens {
            final_tokens = (total_chars / 4).max(1);
        } else {
            if estimate_tokens_rows(&candidate_rows, tokenizer) > context_budget_tokens {
                drop_prefix_to_budget(
                    &mut candidate_rows,
                    context_budget_tokens,
                    tokenizer,
                    &mut truncated,
                );
            }
            final_tokens = estimate_tokens_rows(&candidate_rows, tokenizer);
        }
    }

    let mut feats = HashMap::new();
    feats.insert("n_recent_rows".into(), json!(candidate_rows.len()));
    feats.insert("recent_tokens".into(), json!(final_tokens));
    feats.insert("truncated".into(), json!(truncated));
    (candidate_rows, feats)
}
