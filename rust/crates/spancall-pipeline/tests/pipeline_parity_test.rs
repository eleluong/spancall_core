use candle_core::{DType, Device};
use serde::Deserialize;
use spancall_model::SpanCallEngine;
use spancall_pipeline::context::select_recent_context;
use spancall_pipeline::masks::CandidateMaskBuilder;
use spancall_pipeline::template::{build_input_multi, parse_date_or_default};
use spancall_pipeline::{ResolveRequest, RustResolver};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
struct FixturesDoc {
    template_stamp: String,
    fixtures: Vec<FixtureItem>,
}

#[derive(Debug, Deserialize)]
struct FixtureItem {
    sample_id: String,
    template_stamp: String,
    request: ResolveRequest,
    neural: NeuralTrace,
    result: ExpectedResult,
}

#[derive(Debug, Deserialize)]
struct NeuralTrace {
    step1: Option<Step1Trace>,
    step2: Step2Trace,
}

#[derive(Debug, Deserialize)]
struct Step1Trace {
    text: String,
    input_ids: Vec<u32>,
    offset_mapping: Vec<(usize, usize)>,
}

#[derive(Debug, Deserialize)]
struct Step2Trace {
    focus_tool: String,
    text: String,
    input_ids: Vec<u32>,
    offset_mapping: Vec<(usize, usize)>,
    candidates: HashMap<String, Vec<ExpectedCandidate>>,
}

#[derive(Debug, Deserialize)]
struct ExpectedCandidate {
    tok_start: usize,
    tok_end: usize,
    char_start: usize,
    char_end: usize,
    region: String,
}

#[derive(Debug, Deserialize)]
struct ExpectedResult {
    hit: bool,
    status: String,
    tool_name: Option<String>,
    payload: Option<serde_json::Value>,
    joint_margin: f64,
    confidence: f64,
}

#[test]
fn test_pipeline_end_to_end_parity_if_present() -> anyhow::Result<()> {
    let Ok(dir) = std::env::var("SPANCALL_PARITY_DIR") else {
        // A silently-passing parity test hides drift, so make the skip loud.
        println!(
            "[skipped] SPANCALL_PARITY_DIR unset; end-to-end pipeline parity was NOT verified"
        );
        return Ok(());
    };
    let root = PathBuf::from(dir);
    let engine = SpanCallEngine::load(root.join("bundle"), Device::Cpu, DType::F32)?;
    let rc = engine.resolve_config.clone();
    let resolver = RustResolver::from_engine(root.join("bundle"), engine)?;

    let doc: FixturesDoc =
        serde_json::from_str(&std::fs::read_to_string(root.join("fixtures.json"))?)?;
    if let Some(ref expected_stamp) = rc.template_stamp {
        assert_eq!(&doc.template_stamp, expected_stamp);
    }

    for f in &doc.fixtures {
        assert_eq!(&f.template_stamp, &doc.template_stamp);
        // 1. Step-1 render & tokenization byte/token parity
        if let Some(ref s1) = f.neural.step1 {
            let (sel_recent, _) = select_recent_context(
                &f.request.recent_context,
                &f.request.tools,
                rc.k_recent,
                rc.context_budget_tokens,
                Some(&resolver.tokenizer),
                12,
            );
            let out1 = build_input_multi(
                &f.request.tools,
                &f.request.utterance,
                &sel_recent,
                parse_date_or_default(f.request.now.as_deref()),
            )?;
            assert_eq!(out1.text, s1.text, "[{}] step1 render mismatch", f.sample_id);
            let (ids1, _pt1, off1) = resolver
                .tokenizer
                .tokenize_legend(&out1, Some(rc.max_seq_len))?;
            assert_eq!(ids1, s1.input_ids, "[{}] step1 ids mismatch", f.sample_id);
            assert_eq!(off1, s1.offset_mapping, "[{}] step1 offsets mismatch", f.sample_id);
        }

        // 2. Step-2 render, tokenization, and candidate-set parity
        let s2 = &f.neural.step2;
        let focus_tool = f
            .request
            .tools
            .iter()
            .find(|t| t.name == s2.focus_tool)
            .expect("focus tool exists");
        let (sel_recent2, _) = select_recent_context(
            &f.request.recent_context,
            std::slice::from_ref(focus_tool),
            rc.k_recent,
            rc.context_budget_tokens,
            Some(&resolver.tokenizer),
            12,
        );
        let out2 = build_input_multi(
            std::slice::from_ref(focus_tool),
            &f.request.utterance,
            &sel_recent2,
            parse_date_or_default(f.request.now.as_deref()),
        )?;
        assert_eq!(out2.text, s2.text, "[{}] step2 render mismatch", f.sample_id);
        let (ids2, _pt2, off2) = resolver
            .tokenizer
            .tokenize_legend(&out2, Some(rc.max_seq_len))?;
        assert_eq!(ids2, s2.input_ids, "[{}] step2 ids mismatch", f.sample_id);
        assert_eq!(off2, s2.offset_mapping, "[{}] step2 offsets mismatch", f.sample_id);

        let builder = CandidateMaskBuilder::new(
            Some(rc.max_seq_len),
            rc.max_span_width,
            &f.request.options.candidate_pack_fill,
        );
        for p in focus_tool.parsed_params() {
            let rust_cands = builder.build_param_masks(
                &p,
                &out2.entries,
                &off2,
                &out2.text,
                &out2.char_index,
                rc.max_cands,
            );
            let py_cands = s2.candidates.get(&p.name).expect("param in fixtures");
            let r_tuples: Vec<(usize, usize, usize, usize, &str)> = rust_cands
                .iter()
                .map(|c| (c.tok_start, c.tok_end, c.char_start, c.char_end, c.region.as_str()))
                .collect();
            let p_tuples: Vec<(usize, usize, usize, usize, &str)> = py_cands
                .iter()
                .map(|c| (c.tok_start, c.tok_end, c.char_start, c.char_end, c.region.as_str()))
                .collect();
            assert_eq!(
                r_tuples, p_tuples,
                "[{}] candidate mismatch for param {}",
                f.sample_id, p.name
            );
        }

        // 3. Full end-to-end RustResolver parity
        let mut req = f.request.clone();
        req.options.min_joint_margin = rc.min_joint_margin;
        req.options.collapse_guard = rc.collapse_guard;
        req.options.prevent_param_collapse = rc.prevent_param_collapse;
        let rust_res = resolver.resolve(&req);

        assert_eq!(rust_res.hit, f.result.hit, "[{}] hit mismatch", f.sample_id);
        assert_eq!(rust_res.status, f.result.status, "[{}] status mismatch", f.sample_id);
        assert_eq!(rust_res.tool_name, f.result.tool_name, "[{}] tool_name mismatch", f.sample_id);
        assert!(
            (rust_res.joint_margin - f.result.joint_margin).abs() < 1e-3,
            "[{}] joint_margin mismatch: {} vs {}",
            f.sample_id,
            rust_res.joint_margin,
            f.result.joint_margin
        );
        assert!(
            (rust_res.confidence - f.result.confidence).abs() < 1e-3,
            "[{}] confidence mismatch: {} vs {}",
            f.sample_id,
            rust_res.confidence,
            f.result.confidence
        );
        if let Some(ref exp_payload) = f.result.payload {
            let rust_payload_val = serde_json::to_value(rust_res.payload.as_ref())?;
            assert_eq!(
                &rust_payload_val, exp_payload,
                "[{}] payload mismatch",
                f.sample_id
            );
        }
    }

    // 4. Batched resolve_batch parity vs individual resolve() + stage-sum invariant
    let mut batch_reqs: Vec<ResolveRequest> = doc
        .fixtures
        .iter()
        .map(|f| {
            let mut req = f.request.clone();
            req.options.min_joint_margin = rc.min_joint_margin;
            req.options.collapse_guard = rc.collapse_guard;
            req.options.prevent_param_collapse = rc.prevent_param_collapse;
            req
        })
        .collect();
    // Append an empty-tools request to exercise Phase-0 short-circuit in a mixed batch.
    if let Some(first) = batch_reqs.first().cloned() {
        let mut empty_req = first;
        empty_req.tools.clear();
        batch_reqs.push(empty_req);
    }

    let singles: Vec<_> = batch_reqs.iter().map(|r| resolver.resolve(r)).collect();
    let batched = resolver.resolve_batch(&batch_reqs);
    assert_eq!(batched.len(), singles.len());

    let stage_keys = ["pre_ms", "mask_ms", "enc_ms", "heads_ms", "decode_ms", "post_ms"];
    for (i, (s, b)) in singles.iter().zip(batched.iter()).enumerate() {
        assert_eq!(b.hit, s.hit, "[batch idx {i}] hit mismatch");
        assert_eq!(b.status, s.status, "[batch idx {i}] status mismatch");
        assert_eq!(b.tool_name, s.tool_name, "[batch idx {i}] tool_name mismatch");
        assert_eq!(
            serde_json::to_value(&b.payload)?,
            serde_json::to_value(&s.payload)?,
            "[batch idx {i}] payload mismatch"
        );
        assert!(
            (b.joint_margin - s.joint_margin).abs() < 1e-4,
            "[batch idx {i}] joint_margin mismatch: {} vs {}",
            b.joint_margin,
            s.joint_margin
        );
        // Verify stage timers sum to latency_ms on both single and batched results.
        for (label, res) in [("single", s), ("batch", b)] {
            if res.features.contains_key("enc_ms") {
                let stage_sum: f64 = stage_keys
                    .iter()
                    .map(|k| {
                        res.features
                            .get(*k)
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0)
                    })
                    .sum();
                assert!(
                    (stage_sum - res.latency_ms).abs() < 1e-4,
                    "[{label} idx {i}] stage_sum ({stage_sum}) != latency_ms ({})",
                    res.latency_ms
                );
            }
        }
    }
    Ok(())
}
