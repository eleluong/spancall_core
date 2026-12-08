use candle_core::{DType, Device};
use serde::Deserialize;
use spancall_model::SpanCallEngine;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
struct FixturesDoc {
    fixtures: Vec<FixtureItem>,
}

#[derive(Debug, Deserialize)]
struct FixtureItem {
    sample_id: String,
    neural: NeuralTrace,
}

#[derive(Debug, Deserialize)]
struct NeuralTrace {
    step1: Option<Step1Trace>,
    step2: Step2Trace,
}

#[derive(Debug, Deserialize)]
struct Step1Trace {
    input_ids: Vec<u32>,
    attention_mask: Vec<u32>,
    tool_positions: Vec<i64>,
    cls_position: i64,
    tool_logits: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct Step2Trace {
    input_ids: Vec<u32>,
    attention_mask: Vec<u32>,
    param_positions: Vec<i64>,
    cand_starts: Vec<Vec<i64>>,
    cand_ends: Vec<Vec<i64>>,
    span_logits: Vec<Vec<f32>>,
}

#[test]
fn test_candle_matches_pytorch_fixtures_if_present() -> anyhow::Result<()> {
    let Ok(dir) = std::env::var("SPANCALL_PARITY_DIR") else {
        // A silently-passing parity test hides broken fixtures, so make the
        // skip loud. Set `SPANCALL_PARITY_DIR` and run
        // `scripts/export_parity_fixtures.py` to enable it.
        println!(
            "[skipped] SPANCALL_PARITY_DIR unset; candle-vs-pytorch parity was NOT verified"
        );
        return Ok(());
    };
    let root = PathBuf::from(dir);
    let engine = SpanCallEngine::load(root.join("bundle"), Device::Cpu, DType::F32)?;
    let doc: FixturesDoc = serde_json::from_str(&std::fs::read_to_string(root.join("fixtures.json"))?)?;

    for f in &doc.fixtures {
        if let Some(ref s1) = f.neural.step1 {
            let out1 = engine.forward_step1(
                &[s1.input_ids.clone()],
                &[s1.attention_mask.clone()],
                &[s1.tool_positions.clone()],
                Some(&[s1.cls_position]),
            )?;
            for (a, b) in out1.tool_logits[0].iter().zip(s1.tool_logits.iter()) {
                let diff = (a - b).abs();
                let tol = 1e-3_f32 + 1e-3_f32 * b.abs();
                assert!(
                    diff <= tol,
                    "[{}] step1 logit mismatch: candle={a} vs pytorch={b} (diff={diff}, tol={tol})",
                    f.sample_id
                );
            }
        }
        let s2 = &f.neural.step2;
        if !s2.param_positions.is_empty() && !s2.cand_starts.is_empty() {
            let out2 = engine.forward_step2(
                &[s2.input_ids.clone()],
                &[s2.attention_mask.clone()],
                &[s2.param_positions.clone()],
                &[s2.cand_starts.clone()],
                &[s2.cand_ends.clone()],
            )?;
            for (row_c, row_p) in out2.span_logits[0].iter().zip(s2.span_logits.iter()) {
                for (a, b) in row_c.iter().zip(row_p.iter()) {
                    let diff = (a - b).abs();
                    let tol = 1e-3_f32 + 1e-3_f32 * b.abs();
                    assert!(
                        diff <= tol,
                        "[{}] step2 logit mismatch: candle={a} vs pytorch={b} (diff={diff}, tol={tol})",
                        f.sample_id
                    );
                }
            }
        }
    }
    Ok(())
}
