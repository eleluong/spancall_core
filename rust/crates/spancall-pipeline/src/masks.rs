use regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::sanitize::CharIndex;
use crate::schema::ParameterSchema;
use crate::template::Entry;

#[derive(Debug, Clone)]
pub struct Candidate {
    pub tok_start: usize,
    pub tok_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub region: String,
    pub canon_value: Value,
    pub entry_index: isize,
}

#[derive(Debug, Clone)]
pub struct TokenIndex {
    pub starts: Vec<usize>,
    pub ends: Vec<usize>,
    pub max_seq_len: usize,
}

impl TokenIndex {
    pub fn new(token_offsets: &[(usize, usize)], max_seq_len: Option<usize>) -> Self {
        let n = token_offsets.len();
        let cap = max_seq_len.map(|m| m.min(n)).unwrap_or(n);
        Self {
            starts: token_offsets.iter().map(|&(s, _)| s).collect(),
            ends: token_offsets.iter().map(|&(_, e)| e).collect(),
            max_seq_len: cap,
        }
    }

    pub fn snap_char_range(&self, cs: usize, ce: usize) -> Option<(usize, usize)> {
        if self.starts.is_empty() || self.max_seq_len == 0 {
            return None;
        }
        // Smallest i with ends[i] > cs
        let first = self.ends.partition_point(|&e| e <= cs);
        // Largest j with starts[j] < ce
        let last_plus_1 = self.starts.partition_point(|&s| s < ce);
        if last_plus_1 == 0 {
            return None;
        }
        let mut last = last_plus_1 - 1;
        let hi = self.max_seq_len - 1;
        if first > hi {
            return None;
        }
        if last > hi {
            last = hi;
        }
        if first > last {
            return None;
        }
        Some((first, last))
    }

    pub fn window(&self, cs: usize, ce: usize, max_tok: Option<usize>) -> (usize, usize) {
        if self.starts.is_empty() {
            return (0, 0);
        }
        let hi_cap = max_tok
            .map(|m| m.min(self.max_seq_len))
            .unwrap_or(self.max_seq_len);
        let lo = self.ends.partition_point(|&e| e <= cs).min(hi_cap);
        let hi = self.starts.partition_point(|&s| s < ce).min(hi_cap);
        (lo, hi.max(lo))
    }
}

fn numeric_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[-+]?\d[\d,]*(?:\.\d+)?[kKmMbB]?").expect("numeric re"))
}

fn date_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:(?:19|20)\d{2}[-/](?:1[0-2]|0?[1-9])[-/](?:3[01]|[12]\d|0?[1-9])|(?:1[0-2]|0?[1-9])[-/](?:3[01]|[12]\d|0?[1-9])[-/](?:19|20)\d{2}|(?:3[01]|[12]\d|0?[1-9])\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(?:19|20)\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(?:3[01]|[12]\d|0?[1-9]),?\s+(?:19|20)\d{2})",
        )
        .expect("date re")
    })
}

fn email_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+").expect("email re"))
}

fn url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"https?://[^\s|]+").expect("url re"))
}

fn phone_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\+?\d[\d\s().-]{7,}\d").expect("phone re"))
}

fn non_word_run_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\W+").expect("non-word re"))
}

fn recent_bad_chars_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"["{}\[\]\\]"#).expect("recent bad re"))
}

pub fn normalize_param_type(raw_type: &str) -> (String, bool) {
    let raw = raw_type.trim().to_ascii_lowercase();
    let is_nullable = raw.contains("null");
    if raw.starts_with('[') {
        for cand in [
            "boolean", "integer", "number", "date", "datetime", "time", "array", "object", "string",
        ] {
            if raw.contains(cand) {
                return (cand.to_string(), is_nullable);
            }
        }
    }
    if raw.is_empty() {
        ("string".to_string(), is_nullable)
    } else {
        (raw, is_nullable)
    }
}

fn word_boundaries(text: &str) -> HashSet<usize> {
    let ci = CharIndex::new(text);
    let mut bounds = HashSet::new();
    bounds.insert(0);
    bounds.insert(ci.char_len());
    for m in non_word_run_re().find_iter(text) {
        let (cs, ce) = ci.byte_span_to_char(m.start(), m.end());
        for p in cs..=ce {
            bounds.insert(p);
        }
    }
    bounds
}

/// Balanced `{...}` or `[...]` spans in char coordinates (`spancall/data/flatten.py::iter_balanced_spans`).
pub fn iter_balanced_spans(text: &str, open_ch: char, close_ch: char) -> Vec<(usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < n {
        if chars[i] != open_ch {
            i += 1;
            continue;
        }
        let start = i;
        let mut depth = 1usize;
        let mut in_str: Option<char> = None;
        let mut j = i + 1;
        while j < n && depth > 0 {
            let c = chars[j];
            if let Some(q) = in_str {
                if c == '\\' {
                    j += 2;
                    continue;
                }
                if c == q {
                    in_str = None;
                }
            } else if c == '"' || c == '\'' {
                in_str = Some(c);
            } else if c == open_ch {
                depth += 1;
            } else if c == close_ch {
                depth -= 1;
                if depth == 0 {
                    spans.push((start, j + 1));
                    break;
                }
            }
            j += 1;
        }
        if depth == 0 {
            i = j + 1;
        } else {
            i = start + 1;
        }
    }
    spans
}

pub struct CandidateMaskBuilder {
    pub max_seq_len: Option<usize>,
    pub max_span_width: usize,
    pub pack_fill: String,
}

impl CandidateMaskBuilder {
    pub fn new(max_seq_len: Option<usize>, max_span_width: usize, pack_fill: &str) -> Self {
        Self {
            max_seq_len,
            max_span_width,
            pack_fill: pack_fill.to_ascii_lowercase(),
        }
    }

    pub fn build_param_masks(
        &self,
        param: &ParameterSchema,
        entries: &[Entry],
        token_offsets: &[(usize, usize)],
        rendered_text: &str,
        ci: &CharIndex,
        max_cands: Option<usize>,
    ) -> Vec<Candidate> {
        let max_tok = self
            .max_seq_len
            .unwrap_or(token_offsets.len())
            .min(token_offsets.len());
        let tindex = TokenIndex::new(token_offsets, Some(max_tok));

        let mut ctx_time: Vec<(usize, &Entry)> = Vec::new();
        let mut ctx_enum: Vec<(usize, &Entry)> = Vec::new();
        let mut ctx_bool: Vec<(usize, &Entry)> = Vec::new();
        let mut ctx_null: Vec<(usize, &Entry)> = Vec::new();
        let mut recent_vals: Vec<(usize, &Entry)> = Vec::new();
        let mut utterance_entries: Vec<(usize, &Entry)> = Vec::new();
        let mut tok_by_entry: HashMap<usize, (usize, usize)> = HashMap::new();

        for (idx, e) in entries.iter().enumerate() {
            if !e.selectable {
                continue;
            }
            if let Some(r) = tindex.snap_char_range(e.char_start, e.char_end) {
                tok_by_entry.insert(idx, r);
            }
            match e.segment.as_str() {
                "ctx_time" => ctx_time.push((idx, e)),
                "ctx_enum" => ctx_enum.push((idx, e)),
                "ctx_meta" => {
                    let k = e.kind.to_ascii_lowercase();
                    if k == "bool" {
                        ctx_bool.push((idx, e));
                    } else if k == "null" || k == "unresolved" {
                        ctx_null.push((idx, e));
                    }
                }
                "recent" => recent_vals.push((idx, e)),
                "utterance" => utterance_entries.push((idx, e)),
                _ => {}
            }
        }

        let u_bounds = if utterance_entries.is_empty() {
            None
        } else {
            let lo = utterance_entries.iter().map(|(_, e)| e.char_start).min().unwrap();
            let hi = utterance_entries.iter().map(|(_, e)| e.char_end).max().unwrap();
            Some((lo, hi))
        };

        let (ptype, is_nullable) = normalize_param_type(&param.param_type);
        let enum_set: Option<HashSet<String>> = param
            .enum_strings()
            .map(|v| v.into_iter().collect());

        let mut cands: Vec<Candidate> = Vec::new();

        if ptype == "boolean" {
            for (idx, e) in &ctx_bool {
                if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                    let v = e.value.as_str().unwrap_or("").to_ascii_lowercase();
                    cands.push(Candidate {
                        tok_start: ts,
                        tok_end: te,
                        char_start: e.char_start,
                        char_end: e.char_end,
                        region: "bool".into(),
                        canon_value: Value::String(v),
                        entry_index: *idx as isize,
                    });
                }
            }
            self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut cands);
            return self.pack(cands, max_cands);
        }

        if let Some(ref evs) = enum_set {
            if matches!(ptype.as_str(), "string" | "integer" | "number") {
                for (idx, e) in &ctx_enum {
                    if let Some(s) = e.value.as_str() {
                        if evs.contains(s) {
                            if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                                cands.push(Candidate {
                                    tok_start: ts,
                                    tok_end: te,
                                    char_start: e.char_start,
                                    char_end: e.char_end,
                                    region: "enum".into(),
                                    canon_value: e.value.clone(),
                                    entry_index: *idx as isize,
                                });
                            }
                        }
                    }
                }
                self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut cands);
                return self.pack(cands, max_cands);
            }
        }

        if matches!(ptype.as_str(), "date" | "datetime" | "time") {
            for (idx, e) in &ctx_time {
                if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                    cands.push(Candidate {
                        tok_start: ts,
                        tok_end: te,
                        char_start: e.char_start,
                        char_end: e.char_end,
                        region: "time".into(),
                        canon_value: e.value.clone(),
                        entry_index: *idx as isize,
                    });
                }
            }
            self.regex_candidates(
                date_re(),
                true,
                rendered_text,
                ci,
                "utterance",
                u_bounds,
                &tindex,
                &mut cands,
            );
            for (idx, e) in &recent_vals {
                if let Some(s) = e.value.as_str() {
                    let trimmed = s.trim();
                    if is_full_date_match(trimmed) {
                        if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                            cands.push(Candidate {
                                tok_start: ts,
                                tok_end: te,
                                char_start: e.char_start,
                                char_end: e.char_end,
                                region: "recent".into(),
                                canon_value: Value::String(trimmed.to_string()),
                                entry_index: *idx as isize,
                            });
                        }
                    }
                }
            }
            self.recent_regex_candidates(
                date_re(),
                true,
                &recent_vals,
                rendered_text,
                ci,
                &tindex,
                &mut cands,
            );
            self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut cands);
            return self.pack(cands, max_cands);
        }

        if matches!(ptype.as_str(), "integer" | "number") {
            self.regex_candidates(
                numeric_re(),
                false,
                rendered_text,
                ci,
                "utterance",
                u_bounds,
                &tindex,
                &mut cands,
            );
            for (idx, e) in &recent_vals {
                let s = value_as_string(&e.value);
                if looks_numeric(&s) {
                    if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                        cands.push(Candidate {
                            tok_start: ts,
                            tok_end: te,
                            char_start: e.char_start,
                            char_end: e.char_end,
                            region: "recent".into(),
                            canon_value: e.value.clone(),
                            entry_index: *idx as isize,
                        });
                    }
                }
            }
            self.recent_regex_candidates(
                numeric_re(),
                false,
                &recent_vals,
                rendered_text,
                ci,
                &tindex,
                &mut cands,
            );
            self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut cands);
            return self.pack(cands, max_cands);
        }

        if matches!(
            ptype.as_str(),
            "email" | "url" | "phone" | "id" | "identifier" | "uuid"
        ) {
            let re = match ptype.as_str() {
                "url" => url_re(),
                "phone" => phone_re(),
                _ => email_re(),
            };
            self.regex_candidates(
                re,
                false,
                rendered_text,
                ci,
                "utterance",
                u_bounds,
                &tindex,
                &mut cands,
            );
            for (idx, e) in &recent_vals {
                if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                    cands.push(Candidate {
                        tok_start: ts,
                        tok_end: te,
                        char_start: e.char_start,
                        char_end: e.char_end,
                        region: "recent".into(),
                        canon_value: e.value.clone(),
                        entry_index: *idx as isize,
                    });
                }
            }
            self.recent_regex_candidates(re, false, &recent_vals, rendered_text, ci, &tindex, &mut cands);
            self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut cands);
            return self.pack(cands, max_cands);
        }

        if ptype == "object" {
            self.balanced_block_candidates(
                '{',
                '}',
                rendered_text,
                ci,
                entries,
                &recent_vals,
                u_bounds,
                &tindex,
                &mut cands,
            );
            self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut cands);
            return self.pack(cands, max_cands);
        }

        if ptype == "array" {
            let mut bracket_cands = Vec::new();
            self.balanced_block_candidates(
                '[',
                ']',
                rendered_text,
                ci,
                entries,
                &recent_vals,
                u_bounds,
                &tindex,
                &mut bracket_cands,
            );
            let n_brackets = bracket_cands.len();
            cands.extend(bracket_cands);
            let (items_type, _) = normalize_param_type(param.items_type.as_deref().unwrap_or("string"));
            let mut null_cands = Vec::new();
            self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut null_cands);

            if let Some(ref evs) = enum_set {
                for (idx, e) in &ctx_enum {
                    if let Some(s) = e.value.as_str() {
                        if evs.contains(s) {
                            if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                                cands.push(Candidate {
                                    tok_start: ts,
                                    tok_end: te,
                                    char_start: e.char_start,
                                    char_end: e.char_end,
                                    region: "enum".into(),
                                    canon_value: e.value.clone(),
                                    entry_index: *idx as isize,
                                });
                            }
                        }
                    }
                }
            }
            if items_type == "boolean" {
                for (idx, e) in &ctx_bool {
                    if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                        let v = e.value.as_str().unwrap_or("").to_ascii_lowercase();
                        cands.push(Candidate {
                            tok_start: ts,
                            tok_end: te,
                            char_start: e.char_start,
                            char_end: e.char_end,
                            region: "bool".into(),
                            canon_value: Value::String(v),
                            entry_index: *idx as isize,
                        });
                    }
                }
            } else if matches!(items_type.as_str(), "integer" | "number") {
                self.regex_candidates(
                    numeric_re(),
                    false,
                    rendered_text,
                    ci,
                    "utterance",
                    u_bounds,
                    &tindex,
                    &mut cands,
                );
                for (idx, e) in &recent_vals {
                    if looks_numeric(&value_as_string(&e.value)) {
                        if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                            cands.push(Candidate {
                                tok_start: ts,
                                tok_end: te,
                                char_start: e.char_start,
                                char_end: e.char_end,
                                region: "recent".into(),
                                canon_value: e.value.clone(),
                                entry_index: *idx as isize,
                            });
                        }
                    }
                }
                self.recent_regex_candidates(
                    numeric_re(),
                    false,
                    &recent_vals,
                    rendered_text,
                    ci,
                    &tindex,
                    &mut cands,
                );
            } else if matches!(items_type.as_str(), "date" | "datetime" | "time") {
                for (idx, e) in &ctx_time {
                    if let Some(&(ts, te)) = tok_by_entry.get(idx) {
                        cands.push(Candidate {
                            tok_start: ts,
                            tok_end: te,
                            char_start: e.char_start,
                            char_end: e.char_end,
                            region: "time".into(),
                            canon_value: e.value.clone(),
                            entry_index: *idx as isize,
                        });
                    }
                }
                self.regex_candidates(
                    date_re(),
                    true,
                    rendered_text,
                    ci,
                    "utterance",
                    u_bounds,
                    &tindex,
                    &mut cands,
                );
                self.recent_regex_candidates(
                    date_re(),
                    true,
                    &recent_vals,
                    rendered_text,
                    ci,
                    &tindex,
                    &mut cands,
                );
            } else {
                let rec_cap = max_cands.map(|c| (c / 4).max(32));
                let mut recent_cands = Vec::new();
                for &(idx, e) in recent_vals.iter().rev() {
                    if let Some(&(ts, te)) = tok_by_entry.get(&idx) {
                        recent_cands.push(Candidate {
                            tok_start: ts,
                            tok_end: te,
                            char_start: e.char_start,
                            char_end: e.char_end,
                            region: "recent".into(),
                            canon_value: e.value.clone(),
                            entry_index: idx as isize,
                        });
                    }
                }
                let free_recent = self.free_recent_spans(
                    &recent_vals,
                    token_offsets,
                    rendered_text,
                    ci,
                    &recent_cands,
                    max_tok,
                    &tindex,
                    rec_cap,
                );
                let remain = max_cands.map(|cap_int| {
                    let recent_budget = (recent_cands.len() + free_recent.len()).min((cap_int / 4).max(32));
                    let reserved_tail = null_cands.len() + recent_budget + n_brackets;
                    cap_int.saturating_sub(cands.len() + reserved_tail)
                });
                let free_utt = self.free_utterance_spans(
                    &utterance_entries,
                    token_offsets,
                    entries,
                    rendered_text,
                    ci,
                    max_tok,
                    remain,
                    &tindex,
                );
                cands.extend(free_utt);
                cands.extend(recent_cands);
                cands.extend(free_recent);
            }
            cands.extend(null_cands);
            return self.pack(cands, max_cands);
        }

        // Default: free string
        let rec_cap = max_cands.map(|c| (c / 4).max(32));
        let mut recent_cands = Vec::new();
        for &(idx, e) in recent_vals.iter().rev() {
            if let Some(&(ts, te)) = tok_by_entry.get(&idx) {
                recent_cands.push(Candidate {
                    tok_start: ts,
                    tok_end: te,
                    char_start: e.char_start,
                    char_end: e.char_end,
                    region: "recent".into(),
                    canon_value: e.value.clone(),
                    entry_index: idx as isize,
                });
            }
        }
        let free_recent = self.free_recent_spans(
            &recent_vals,
            token_offsets,
            rendered_text,
            ci,
            &recent_cands,
            max_tok,
            &tindex,
            rec_cap,
        );
        let mut null_cands = Vec::new();
        self.append_null_cands(&ctx_null, &tok_by_entry, param, is_nullable, &mut null_cands);

        let remain = max_cands.map(|cap_int| {
            let recent_budget = (recent_cands.len() + free_recent.len()).min((cap_int / 4).max(32));
            let reserved_tail = null_cands.len() + recent_budget;
            cap_int.saturating_sub(cands.len() + reserved_tail)
        });
        let free_utt = self.free_utterance_spans(
            &utterance_entries,
            token_offsets,
            entries,
            rendered_text,
            ci,
            max_tok,
            remain,
            &tindex,
        );
        cands.extend(free_utt);
        cands.extend(recent_cands);
        cands.extend(free_recent);
        cands.extend(null_cands);
        self.pack(cands, max_cands)
    }

    fn append_null_cands(
        &self,
        ctx_null: &[(usize, &Entry)],
        tok_by_entry: &HashMap<usize, (usize, usize)>,
        param: &ParameterSchema,
        is_nullable: bool,
        out: &mut Vec<Candidate>,
    ) {
        if param.required && !is_nullable {
            return;
        }
        for &(idx, e) in ctx_null {
            if let Some(&(ts, te)) = tok_by_entry.get(&idx) {
                out.push(Candidate {
                    tok_start: ts,
                    tok_end: te,
                    char_start: e.char_start,
                    char_end: e.char_end,
                    region: "null".into(),
                    canon_value: Value::Null,
                    entry_index: idx as isize,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn regex_candidates(
        &self,
        re: &Regex,
        date_boundary_check: bool,
        text: &str,
        ci: &CharIndex,
        region: &str,
        char_bounds: Option<(usize, usize)>,
        tindex: &TokenIndex,
        out: &mut Vec<Candidate>,
    ) {
        let s_lo = char_bounds.map(|b| b.0).unwrap_or(0);
        let s_hi = char_bounds
            .map(|b| b.1.min(ci.char_len()))
            .unwrap_or_else(|| ci.char_len());
        if s_hi <= s_lo {
            return;
        }
        let bs_lo = ci.char_to_byte[s_lo];
        let bs_hi = ci.char_to_byte[s_hi];
        let sub = &text[bs_lo..bs_hi];
        for m in re.find_iter(sub) {
            let abs_bs = bs_lo + m.start();
            let abs_be = bs_lo + m.end();
            if date_boundary_check && !valid_date_digit_boundaries(text, abs_bs, abs_be) {
                continue;
            }
            let (cs, ce) = ci.byte_span_to_char(abs_bs, abs_be);
            if let Some((ts, te)) = tindex.snap_char_range(cs, ce) {
                out.push(Candidate {
                    tok_start: ts,
                    tok_end: te,
                    char_start: cs,
                    char_end: ce,
                    region: region.into(),
                    canon_value: Value::String(text[abs_bs..abs_be].to_string()),
                    entry_index: -1,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn recent_regex_candidates(
        &self,
        re: &Regex,
        date_boundary_check: bool,
        recent_vals: &[(usize, &Entry)],
        text: &str,
        ci: &CharIndex,
        tindex: &TokenIndex,
        out: &mut Vec<Candidate>,
    ) {
        let mut seen: HashSet<(usize, usize)> = out
            .iter()
            .filter(|c| c.region == "recent")
            .map(|c| (c.tok_start, c.tok_end))
            .collect();
        for &(idx, e) in recent_vals {
            if e.char_end <= e.char_start {
                continue;
            }
            let Some(slice) = ci.slice_chars(text, e.char_start, e.char_end) else {
                continue;
            };
            let base_byte = ci.char_to_byte[e.char_start];
            for m in re.find_iter(slice) {
                let abs_bs = base_byte + m.start();
                let abs_be = base_byte + m.end();
                if date_boundary_check && !valid_date_digit_boundaries(text, abs_bs, abs_be) {
                    continue;
                }
                let (cs, ce) = ci.byte_span_to_char(abs_bs, abs_be);
                if let Some((ts, te)) = tindex.snap_char_range(cs, ce) {
                    if seen.insert((ts, te)) {
                        out.push(Candidate {
                            tok_start: ts,
                            tok_end: te,
                            char_start: cs,
                            char_end: ce,
                            region: "recent".into(),
                            canon_value: Value::String(m.as_str().to_string()),
                            entry_index: idx as isize,
                        });
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn balanced_block_candidates(
        &self,
        open_ch: char,
        close_ch: char,
        text: &str,
        ci: &CharIndex,
        entries: &[Entry],
        recent_vals: &[(usize, &Entry)],
        char_bounds: Option<(usize, usize)>,
        tindex: &TokenIndex,
        out: &mut Vec<Candidate>,
    ) {
        let s_lo = char_bounds.map(|b| b.0).unwrap_or(0);
        let s_hi = char_bounds
            .map(|b| b.1.min(ci.char_len()))
            .unwrap_or_else(|| ci.char_len());
        let mut seen: HashSet<(usize, usize, &'static str)> = HashSet::new();
        if s_hi > s_lo {
            if let Some(sub) = ci.slice_chars(text, s_lo, s_hi) {
                for (rs, re_) in iter_balanced_spans(sub, open_ch, close_ch) {
                    let cs = s_lo + rs;
                    let ce = s_lo + re_;
                    if let Some((ts, te)) = tindex.snap_char_range(cs, ce) {
                        if seen.insert((ts, te, "utterance")) {
                            let val = ci.slice_chars(text, cs, ce).unwrap_or("").to_string();
                            let eidx = entry_for_char(entries, cs);
                            out.push(Candidate {
                                tok_start: ts,
                                tok_end: te,
                                char_start: cs,
                                char_end: ce,
                                region: "utterance".into(),
                                canon_value: Value::String(val),
                                entry_index: eidx,
                            });
                        }
                    }
                }
            }
        }
        for &(idx, e) in recent_vals {
            if e.char_end <= e.char_start {
                continue;
            }
            let Some(slice) = ci.slice_chars(text, e.char_start, e.char_end) else {
                continue;
            };
            for (rs, re_) in iter_balanced_spans(slice, open_ch, close_ch) {
                let cs = e.char_start + rs;
                let ce = e.char_start + re_;
                if let Some((ts, te)) = tindex.snap_char_range(cs, ce) {
                    if seen.insert((ts, te, "recent")) {
                        let val = ci.slice_chars(text, cs, ce).unwrap_or("").to_string();
                        out.push(Candidate {
                            tok_start: ts,
                            tok_end: te,
                            char_start: cs,
                            char_end: ce,
                            region: "recent".into(),
                            canon_value: Value::String(val),
                            entry_index: idx as isize,
                        });
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn free_utterance_spans(
        &self,
        utterance_entries: &[(usize, &Entry)],
        token_offsets: &[(usize, usize)],
        entries: &[Entry],
        rendered_text: &str,
        ci: &CharIndex,
        max_tok: usize,
        cap: Option<usize>,
        tindex: &TokenIndex,
    ) -> Vec<Candidate> {
        if utterance_entries.is_empty() || cap == Some(0) {
            return Vec::new();
        }
        let u_start = utterance_entries.iter().map(|(_, e)| e.char_start).min().unwrap();
        let u_end = utterance_entries.iter().map(|(_, e)| e.char_end).max().unwrap();
        let joined = utterance_entries
            .iter()
            .map(|(_, e)| e.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let word_bounds: HashSet<usize> = word_boundaries(&joined)
            .into_iter()
            .map(|b| u_start + b)
            .collect();

        let (lo, hi) = tindex.window(u_start, u_end, Some(max_tok));
        let mut in_toks: Vec<(usize, (usize, usize))> = Vec::new();
        let mut tok_map: HashMap<usize, (usize, usize)> = HashMap::new();
        for i in lo..hi {
            let cs = token_offsets[i].0.max(u_start);
            let ce = token_offsets[i].1.min(u_end);
            if cs < ce {
                in_toks.push((i, (cs, ce)));
                tok_map.insert(i, (cs, ce));
            }
        }
        let starts: Vec<usize> = in_toks
            .iter()
            .filter(|(_, (tcs, _))| word_bounds.contains(tcs) || *tcs == 0)
            .map(|(i, _)| *i)
            .collect();
        let valid_ends: HashSet<usize> = in_toks
            .iter()
            .filter(|(_, (_, tce))| word_bounds.contains(tce) || *tce == u_end)
            .map(|(i, _)| *i)
            .collect();

        let enum_starts: Vec<usize> = if let Some(c) = cap {
            if self.pack_fill == "stratified" && starts.len() > c {
                let stride = starts.len() as f64 / c as f64;
                (0..c)
                    .map(|k| starts[((k as f64 * stride) as usize).min(starts.len() - 1)])
                    .collect()
            } else {
                starts
            }
        } else {
            starts
        };

        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut emitted_single: HashSet<usize> = HashSet::new();
        for i in enum_starts {
            let j_hi = (i + self.max_span_width).min(max_tok);
            for j in i..j_hi {
                if valid_ends.contains(&j) {
                    pairs.push((i, j));
                    if j == i {
                        emitted_single.insert(i);
                    }
                }
            }
        }

        if let Some(c) = cap {
            if self.pack_fill == "stratified" && in_toks.len() > c {
                let n_t = in_toks.len();
                let stride_t = n_t as f64 / c as f64;
                for k in 0..c {
                    let i = in_toks[((k as f64 * stride_t) as usize).min(n_t - 1)].0;
                    if !emitted_single.contains(&i) {
                        pairs.push((i, i));
                    }
                }
            } else {
                for &(i, _) in &in_toks {
                    if !emitted_single.contains(&i) {
                        pairs.push((i, i));
                    }
                }
            }
        } else {
            for &(i, _) in &in_toks {
                if !emitted_single.contains(&i) {
                    pairs.push((i, i));
                }
            }
        }

        let selected = self.retain_pairs(&pairs, cap);
        let utt_len = ci.char_len();
        let mut out = Vec::with_capacity(selected.len());
        for (i, j) in selected {
            let tcs_i = tok_map[&i].0;
            let tce_j = tok_map[&j].1;
            let mut cs_i = tcs_i;
            let mut ce_j = tce_j;
            let mut cval = Value::Null;
            if utt_len >= ce_j {
                if let Some(raw_sub) = ci.slice_chars(rendered_text, tcs_i, tce_j) {
                    let trimmed = raw_sub.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let lead_chars = raw_sub.chars().count() - raw_sub.trim_start().chars().count();
                    cs_i = tcs_i + lead_chars;
                    ce_j = cs_i + trimmed.chars().count();
                    cval = Value::String(trimmed.to_string());
                }
            }
            out.push(Candidate {
                tok_start: i,
                tok_end: j,
                char_start: cs_i,
                char_end: ce_j,
                region: "utterance".into(),
                canon_value: cval,
                entry_index: entry_for_char(entries, cs_i),
            });
        }
        out.sort_by_key(|c| (c.tok_start, c.tok_end));
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn free_recent_spans(
        &self,
        recent_vals: &[(usize, &Entry)],
        token_offsets: &[(usize, usize)],
        rendered_text: &str,
        ci: &CharIndex,
        existing: &[Candidate],
        max_tok: usize,
        tindex: &TokenIndex,
        cap: Option<usize>,
    ) -> Vec<Candidate> {
        if recent_vals.is_empty() || cap == Some(0) {
            return Vec::new();
        }
        let mut seen: HashSet<(usize, usize)> = existing
            .iter()
            .filter(|c| c.region == "recent")
            .map(|c| (c.tok_start, c.tok_end))
            .collect();
        let mut tuples: Vec<(usize, usize, isize, usize, usize)> = Vec::new();
        let bad_re = recent_bad_chars_re();

        for &(e_idx, e) in recent_vals.iter().rev() {
            if e.char_end <= e.char_start {
                continue;
            }
            let Some(entry_slice) = ci.slice_chars(rendered_text, e.char_start, e.char_end) else {
                continue;
            };
            if !entry_slice.trim().contains(' ') {
                continue;
            }
            let word_bounds: HashSet<usize> = word_boundaries(entry_slice)
                .into_iter()
                .map(|b| e.char_start + b)
                .collect();
            let (lo, hi) = tindex.window(e.char_start, e.char_end, Some(max_tok));
            let mut in_toks: Vec<(usize, (usize, usize))> = Vec::new();
            let mut tok_map: HashMap<usize, (usize, usize)> = HashMap::new();
            for i in lo..hi {
                let cs = token_offsets[i].0.max(e.char_start);
                let ce = token_offsets[i].1.min(e.char_end);
                if cs < ce {
                    in_toks.push((i, (cs, ce)));
                    tok_map.insert(i, (cs, ce));
                }
            }
            if in_toks.is_empty() {
                continue;
            }
            let mut bad_tok: HashSet<usize> = HashSet::new();
            for &(idx_t, (tcs_t, tce_t)) in &in_toks {
                if let Some(seg) = ci.slice_chars(rendered_text, tcs_t, tce_t) {
                    if bad_re.is_match(seg) {
                        bad_tok.insert(idx_t);
                    }
                }
            }
            let starts: Vec<usize> = in_toks
                .iter()
                .filter(|(i, (tcs, _))| {
                    !bad_tok.contains(i) && (word_bounds.contains(tcs) || *tcs == e.char_start)
                })
                .map(|(i, _)| *i)
                .collect();
            for i in starts {
                let tcs_i = tok_map[&i].0;
                let j_hi = (i + self.max_span_width).min(max_tok);
                for j in i..j_hi {
                    if bad_tok.contains(&j) {
                        break;
                    }
                    let Some(&(_, tce_j)) = tok_map.get(&j) else {
                        continue;
                    };
                    if (word_bounds.contains(&tce_j) || tce_j == e.char_end) && seen.insert((i, j)) {
                        tuples.push((i, j, e_idx as isize, tcs_i, tce_j));
                    }
                }
            }
        }

        let selected = match cap {
            Some(c) if tuples.len() > c => {
                if self.pack_fill != "stratified" {
                    tuples.into_iter().take(c).collect()
                } else {
                    let n = tuples.len();
                    let stride = n as f64 / c as f64;
                    (0..c)
                        .map(|k| tuples[((k as f64 * stride) as usize).min(n - 1)])
                        .collect()
                }
            }
            _ => tuples,
        };

        let mut out = Vec::with_capacity(selected.len());
        for (i, j, e_idx, tcs_i, tce_j) in selected {
            if let Some(raw_sub) = ci.slice_chars(rendered_text, tcs_i, tce_j) {
                let sub_val = raw_sub.trim();
                if sub_val.is_empty() {
                    continue;
                }
                let lead_chars = raw_sub.chars().count() - raw_sub.trim_start().chars().count();
                let cs_i = tcs_i + lead_chars;
                let ce_j = cs_i + sub_val.chars().count();
                out.push(Candidate {
                    tok_start: i,
                    tok_end: j,
                    char_start: cs_i,
                    char_end: ce_j,
                    region: "recent".into(),
                    canon_value: Value::String(sub_val.to_string()),
                    entry_index: e_idx,
                });
            }
        }
        out
    }

    fn retain_pairs(&self, pairs: &[(usize, usize)], cap: Option<usize>) -> Vec<(usize, usize)> {
        let Some(c) = cap else {
            return pairs.to_vec();
        };
        if pairs.len() <= c {
            return pairs.to_vec();
        }
        if self.pack_fill != "stratified" {
            return pairs[..c].to_vec();
        }
        let n = pairs.len();
        let stride = n as f64 / c as f64;
        (0..c)
            .map(|i| pairs[((i as f64 * stride) as usize).min(n - 1)])
            .collect()
    }

    fn pack(&self, mut cands: Vec<Candidate>, max_cands: Option<usize>) -> Vec<Candidate> {
        if let Some(cap) = max_cands {
            if cands.len() > cap {
                let has_utt = cands.iter().any(|c| c.region == "utterance");
                let recent_cap = if has_utt { (cap / 4).max(32) } else { cap };
                let mut recent_taken = 0usize;
                let mut ordered: Vec<usize> = Vec::with_capacity(cap);
                let mut seen: HashSet<usize> = HashSet::new();

                for (idx, c) in cands.iter().enumerate() {
                    if ordered.len() >= cap {
                        break;
                    }
                    if c.region != "utterance" {
                        if c.region == "recent" {
                            if recent_taken < recent_cap {
                                seen.insert(idx);
                                ordered.push(idx);
                                recent_taken += 1;
                            }
                        } else {
                            seen.insert(idx);
                            ordered.push(idx);
                        }
                    }
                }

                let utt_pool: Vec<usize> = (0..cands.len())
                    .filter(|i| !seen.contains(i) && cands[*i].region == "utterance")
                    .collect();
                let other_pool: Vec<usize> = (0..cands.len())
                    .filter(|i| !seen.contains(i) && cands[*i].region != "utterance")
                    .collect();

                for pool in [utt_pool, other_pool] {
                    let rem = cap.saturating_sub(ordered.len());
                    if rem == 0 {
                        break;
                    }
                    if pool.is_empty() {
                        continue;
                    }
                    if self.pack_fill == "head" || pool.len() <= rem {
                        for &idx in pool.iter().take(rem) {
                            if seen.insert(idx) {
                                ordered.push(idx);
                            }
                        }
                    } else {
                        let n = pool.len();
                        let stride = n as f64 / rem as f64;
                        for i in 0..rem {
                            let idx = pool[((i as f64 * stride) as usize).min(n - 1)];
                            if seen.insert(idx) {
                                ordered.push(idx);
                            }
                        }
                    }
                }

                let mut retained: Vec<Candidate> = ordered
                    .into_iter()
                    .map(|i| cands[i].clone())
                    .collect();
                retained.sort_by_key(|c| (c.tok_start, c.tok_end));
                cands = retained;
            }
        }
        cands
    }
}

fn entry_for_char(entries: &[Entry], cs: usize) -> isize {
    let idx = entries.partition_point(|e| e.char_start <= cs);
    let mut i = idx as isize - 1;
    while i >= 0 {
        let e = &entries[i as usize];
        if e.char_start <= cs && cs < e.char_end {
            return i;
        }
        if i > 0 && entries[(i - 1) as usize].char_start == e.char_start {
            i -= 1;
            continue;
        }
        return -1;
    }
    -1
}

fn valid_date_digit_boundaries(text: &str, bs: usize, be: usize) -> bool {
    let before_ok = bs == 0
        || text[..bs]
            .chars()
            .next_back()
            .map(|c| !c.is_ascii_digit())
            .unwrap_or(true);
    let after_ok = be >= text.len()
        || text[be..]
            .chars()
            .next()
            .map(|c| !c.is_ascii_digit())
            .unwrap_or(true);
    before_ok && after_ok
}

fn is_full_date_match(s: &str) -> bool {
    date_re()
        .find(s)
        .map(|m| m.start() == 0 && m.end() == s.len())
        .unwrap_or(false)
}

fn looks_numeric(s: &str) -> bool {
    let t = s.trim();
    numeric_re()
        .find(t)
        .map(|m| m.start() == 0 && m.end() == t.len())
        .unwrap_or(false)
}

fn value_as_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::is_full_date_match;

    #[test]
    fn date_regex_matches_all_days_and_months() {
        for m in 1..=12 {
            for d in 1..=31 {
                let iso = format!("2026-{m:02}-{d:02}");
                assert!(is_full_date_match(&iso), "failed on {iso}");
                let us = format!("{m:02}/{d:02}/2026");
                assert!(is_full_date_match(&us), "failed on {us}");
            }
        }
        assert!(is_full_date_match("25 Dec 2026"));
        assert!(is_full_date_match("Dec 25, 2026"));
    }
}
