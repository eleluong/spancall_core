//! Unit tests for the pipeline primitives that back the review fixes:
//! template date handling, strict casting, joint search budgeting,
//! request-shape validation and recent-context truncation.

use std::collections::HashMap;

use serde_json::{json, Value};

use spancall_pipeline::cast::StrictTypeCaster;
use spancall_pipeline::context::select_recent_context;
use spancall_pipeline::decode::{softmax, LeanJointDecoder};
use spancall_pipeline::masks::Candidate;
use spancall_pipeline::sanitize::CharIndex;
use spancall_pipeline::schema::{
    validate_candidate_matrices, validate_shapes, ParameterSchema, RecentRow, ToolDefinition,
};
use spancall_pipeline::template::{parse_date, Entry, FALLBACK_DATE};
use spancall_pipeline::tokenizer::align_legend_offsets;

fn param(name: &str, ptype: &str) -> ParameterSchema {
    ParameterSchema {
        name: name.to_string(),
        description: String::new(),
        param_type: ptype.to_string(),
        required: true,
        enum_vals: None,
        default: None,
        items_type: None,
        entity_class: None,
    }
}

fn cand(ch: (usize, usize), region: &str, value: Value) -> Candidate {
    Candidate {
        tok_start: ch.0,
        tok_end: ch.1,
        char_start: ch.0,
        char_end: ch.1,
        region: region.to_string(),
        canon_value: value,
        entry_index: -1,
    }
}

// ---------------------------------------------------------------- template

#[test]
fn parse_date_parses_iso_prefix() {
    let (d, fell_back) = parse_date(Some("2025-03-09T10:11:12Z"));
    assert!(!fell_back);
    assert_eq!(d.to_string(), "2025-03-09");
}

#[test]
fn parse_date_flags_unparseable_now() {
    let (d, fell_back) = parse_date(Some("not-a-date"));
    assert!(fell_back, "unparseable `now` must be signalled");
    let expected =
        chrono::NaiveDate::from_ymd_opt(FALLBACK_DATE.0, FALLBACK_DATE.1, FALLBACK_DATE.2).unwrap();
    assert_eq!(d, expected);
}

#[test]
fn parse_date_absent_now_is_not_a_fallback_signal() {
    let (_d, fell_back) = parse_date(None);
    assert!(!fell_back, "absence of `now` is expected, not an error");
}

// -------------------------------------------------------------------- cast

#[test]
fn cast_integer_applies_magnitude_multiplier() {
    let c = StrictTypeCaster;
    let p = param("amount", "integer");
    assert_eq!(c.cast_text("1,500", &p), Some(json!(1500)));
    assert_eq!(c.cast_text("2k", &p), Some(json!(2000)));
    assert_eq!(c.cast_text("-3", &p), Some(json!(-3)));
}

#[test]
fn cast_integer_rejects_overflow_instead_of_wrapping() {
    let c = StrictTypeCaster;
    let p = param("amount", "integer");
    // i64::MAX is fine; scaling it would overflow, so the cast must fail
    // rather than silently wrap to a negative value.
    assert_eq!(c.cast_text("9223372036854775807", &p), Some(json!(i64::MAX)));
    assert_eq!(c.cast_text("9223372036854775807k", &p), None);
}

#[test]
fn cast_text_rejects_non_numeric_integer() {
    let c = StrictTypeCaster;
    let p = param("amount", "integer");
    assert_eq!(c.cast_text("many", &p), None);
    assert_eq!(c.cast_text("1.5", &p), None);
}

#[test]
fn cast_date_normalises_formats() {
    let c = StrictTypeCaster;
    let p = param("when", "date");
    assert_eq!(c.cast_text("2025-12-01", &p), Some(json!("2025-12-01")));
    assert_eq!(c.cast_text("01 Dec 2025", &p), Some(json!("2025-12-01")));
    assert_eq!(c.cast_text("Dec 01, 2025", &p), Some(json!("2025-12-01")));
    assert_eq!(c.cast_text("soon", &p), None);
}

// ------------------------------------------------------------------ decode

#[test]
fn softmax_handles_empty_and_degenerate_inputs() {
    assert!(softmax(&[]).is_empty());
    let flat = softmax(&[1.0, 1.0, 1.0]);
    for p in flat {
        assert!((p - 1.0 / 3.0).abs() < 1e-9);
    }
    let sum: f64 = softmax(&[0.5, -2.0, 7.25]).iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
}

#[test]
fn collapse_groups_duplicate_values_and_sums_probability() {
    let decoder = LeanJointDecoder::new(5, false, None, None);
    let entries = vec![
        (cand((0, 3), "utterance", json!("Paris")), 0.6),
        (cand((10, 13), "recent", json!("Paris")), 0.3),
        (cand((20, 25), "utterance", json!("London")), 0.1),
    ];
    let out = decoder.collapse(&entries, 5);
    assert_eq!(out.len(), 2, "duplicate canonical values must merge");
    assert_eq!(out[0].value, json!("Paris"));
    assert!((out[0].prob - 0.9).abs() < 1e-9);
    // The surviving span is the highest-scoring occurrence.
    assert_eq!(out[0].span, Some((0, 3)));
}

#[test]
fn decoder_flags_budget_exhaustion() {
    // max_nodes = 1 forces the search to cut off before exploring the space.
    let mut decoder = LeanJointDecoder::new(5, false, None, None);
    decoder.max_nodes = 1;

    let names: Vec<String> = (0..4).map(|i| format!("p{i}")).collect();
    let mut entries: HashMap<String, Vec<(Candidate, f64)>> = HashMap::new();
    for (i, n) in names.iter().enumerate() {
        entries.insert(
            n.clone(),
            vec![
                (cand((i, i + 1), "utterance", json!("a")), 0.6),
                (cand((i + 10, i + 11), "utterance", json!("b")), 0.4),
            ],
        );
    }

    let (_assign, _delta, _chosen, _n) =
        decoder.decode_detailed(&names, &entries, &HashMap::new());
    assert!(
        decoder.last_budget_exhausted,
        "hitting max_nodes must be observable by the caller"
    );
}

// ---------------------------------------------------------------- schema

#[test]
fn validate_shapes_rejects_empty_batch() {
    assert!(validate_shapes(&[], &[], &[], "cls").is_err());
}

#[test]
fn validate_shapes_rejects_ragged_batch() {
    let ids = vec![vec![1u32, 2, 3], vec![4u32, 5]];
    let mask = vec![vec![1u32, 1, 1], vec![1u32, 1]];
    assert!(validate_shapes(&ids, &mask, &[vec![0], vec![0]], "cls").is_err());
}

#[test]
fn validate_shapes_rejects_out_of_range_positions() {
    let ids = vec![vec![1u32, 2, 3]];
    let mask = vec![vec![1u32, 1, 1]];
    assert!(validate_shapes(&ids, &mask, &[vec![0, 3]], "tool").is_err());
    assert!(validate_shapes(&ids, &mask, &[vec![0, 2]], "tool").is_ok());
}

#[test]
fn validate_candidate_matrices_rejects_mismatched_counts() {
    let ids = vec![vec![1u32, 2, 3]];
    let ok_starts = vec![vec![vec![0i64, 1]]];
    let ok_ends = vec![vec![vec![1i64, 2]]];
    assert!(validate_candidate_matrices(&ids, &ok_starts, &ok_ends).is_ok());

    let bad_ends = vec![vec![vec![1i64]]];
    assert!(validate_candidate_matrices(&ids, &ok_starts, &bad_ends).is_err());

    // Ragged candidate width across params in one row.
    let ragged_params_s = vec![vec![vec![0i64, 1], vec![0]]];
    let ragged_params_e = vec![vec![vec![1i64, 2], vec![1]]];
    assert!(validate_candidate_matrices(&ids, &ragged_params_s, &ragged_params_e).is_err());

    // Ragged candidate width across batch rows.
    let ids2 = vec![vec![1u32, 2, 3], vec![4u32, 5, 6]];
    let ragged_rows_s = vec![vec![vec![0i64, 1]], vec![vec![0]]];
    let ragged_rows_e = vec![vec![vec![1i64, 2]], vec![vec![1]]];
    assert!(validate_candidate_matrices(&ids2, &ragged_rows_s, &ragged_rows_e).is_err());
}

// --------------------------------------------------------------- tokenizer

fn legend_entry(kind: &str, cs: usize, ce: usize) -> Entry {
    Entry {
        kind: kind.to_string(),
        segment: "ctx_time".to_string(),
        value: json!(kind),
        char_start: cs,
        char_end: ce,
        selectable: true,
        key: None,
        text: kind.to_string(),
        tool: None,
    }
}

#[test]
fn align_legend_offsets_handles_exact_end_and_zero_len_tokens() {
    // Text: "today=2026-01-01 \"x\""
    // Offsets include a zero-length (0, 0) special token at index 0.
    // "today" -> [0, 5), "=" -> [5, 6), "2026-01-01" -> [6, 16), " \"x\"" -> [16, 20)
    let text = "today=2026-01-01 \"x\"";
    let ci = CharIndex::new(text);
    let offsets = vec![(0, 0), (0, 5), (5, 6), (6, 16), (16, 20)];
    let entries_ok = vec![
        legend_entry("key", 0, 5),       // immediately followed by '='
        legend_entry("date", 6, 16),     // followed by whitespace
    ];
    let aligned = align_legend_offsets(text, &ci, &entries_ok, &offsets).unwrap();
    assert_eq!(aligned[0].map(|e| e.kind.as_str()), None);
    assert_eq!(aligned[1].map(|e| e.kind.as_str()), Some("key"));
    assert_eq!(aligned[3].map(|e| e.kind.as_str()), Some("date"));

    // Entry ending at the final token of the sequence + leading ws + trailing quote tolerance.
    let text2 = " \"val\"";
    let ci2 = CharIndex::new(text2);
    let offsets2 = vec![(0, 0), (0, 2), (2, 6)]; // " \"" [0,2), "val\"" [2,6)
    let entries2 = vec![legend_entry("enum", 2, 5)];
    let aligned2 = align_legend_offsets(text2, &ci2, &entries2, &offsets2).unwrap();
    assert_eq!(aligned2[2].map(|e| e.kind.as_str()), Some("enum"));
}

#[test]
fn align_legend_offsets_rejects_straddling_token() {
    let text = "foobar";
    let ci = CharIndex::new(text);
    let offsets = vec![(0, 3), (3, 6)]; // "foo", "bar"
    let entries = vec![legend_entry("word", 1, 5)];
    let err = align_legend_offsets(text, &ci, &entries, &offsets).unwrap_err();
    assert!(err.reason.starts_with("bad_boundary"));
}

#[test]
fn align_legend_offsets_allows_leading_quote_or_equals_merged_by_bpe() {
    // Regression (UltraBERT-380M on Hermes recent_context): BPE tokenizers may
    // merge the template delimiter `="` with the opening `<` of `<tool_call>`.
    let text = r#"reply_0="<tool_call> hi </tool_call>""#;
    let ci = CharIndex::new(text);
    // Tokens: "reply_0" [0,7), "=\"<" [7,10), "tool_call> hi </tool_call" [10,35), ">\"" [35,37)
    let offsets = vec![(0, 7), (7, 10), (10, 35), (35, 37)];
    let entries = vec![legend_entry("string", 9, 36)];
    let aligned = align_legend_offsets(text, &ci, &entries, &offsets).unwrap();
    assert_eq!(aligned[1].map(|e| e.kind.as_str()), Some("string"));
}

// ------------------------------------------------------- decode tiebreak

#[test]
fn decoder_drains_all_ties_for_sortkey_tiebreak() {
    let mut decoder = LeanJointDecoder::new(5, false, None, None);
    let names = vec!["p0".to_string(), "p1".to_string()];
    let mut entries: HashMap<String, Vec<(Candidate, f64)>> = HashMap::new();
    // Reverse alphabetical insertion order, equal probability 0.5 each.
    // Joint assignments all tie at 0.5 * 0.5; ("alpha", "alpha") must win by sortkey.
    entries.insert(
        "p0".to_string(),
        vec![
            (cand((0, 1), "utterance", json!("zeta")), 0.5),
            (cand((2, 3), "utterance", json!("alpha")), 0.5),
        ],
    );
    entries.insert(
        "p1".to_string(),
        vec![
            (cand((4, 5), "utterance", json!("zeta")), 0.5),
            (cand((6, 7), "utterance", json!("alpha")), 0.5),
        ],
    );

    let (assign, delta, _chosen, n_found) =
        decoder.decode_detailed(&names, &entries, &HashMap::new());
    assert_eq!(assign.get("p0"), Some(&json!("alpha")));
    assert_eq!(assign.get("p1"), Some(&json!("alpha")));
    assert!(delta.abs() < 1e-12);
    assert!(n_found >= 2);
}

// ---------------------------------------------------------------- context

fn tool(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: name.to_string(),
        description: String::new(),
        parameters: Vec::new(),
        risk_tier: "low".to_string(),
        object_paths: None,
    }
}

#[test]
fn select_recent_context_truncates_to_budget() {
    let rows: Vec<RecentRow> = (0..40)
        .map(|i| RecentRow {
            key: format!("k{i}"),
            value: format!("value number {i} with padding words"),
            source: "test".to_string(),
        })
        .collect();
    let tools = vec![tool("book_flight")];

    let (kept, feats) = select_recent_context(&rows, &tools, 8, 24, None, 12);
    assert!(kept.len() < rows.len(), "budget should drop rows");
    assert_eq!(feats.get("truncated"), Some(&json!(true)));
}

#[test]
fn select_recent_context_dedupes_rows() {
    let rows = vec![
        RecentRow {
            key: "city".to_string(),
            value: "Paris".to_string(),
            source: "a".to_string(),
        },
        RecentRow {
            key: "city".to_string(),
            value: "Paris".to_string(),
            source: "b".to_string(),
        },
    ];
    let tools = vec![tool("book_flight")];
    let (kept, _feats) = select_recent_context(&rows, &tools, 8, 4096, None, 12);
    assert_eq!(kept.len(), 1);
}