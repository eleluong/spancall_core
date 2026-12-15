"""Tests for scripts/eval/run_spancall_llm_suite.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts.eval.run_spancall_llm_suite import format_macro_summary_markdown, main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_single_model_with_tau(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "--model",
            "Qwen/Qwen3-32B",
            "--base-url",
            "https://example.invalid/v1",
            "--api-key-env",
            "API_KEY",
            "--reasoning-effort",
            "none",
            "--with-tau-bench",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Stage 1/3 — Full LLM (qwen-qwen3-32b)" in out
    assert "Stage 2/3 — SpanCall+LLM Combine (qwen-qwen3-32b)" in out
    assert "Stage 4 — Agentic τ-bench (qwen-qwen3-32b)" in out
    assert "Stage 3/3 — Unified Audit Export" in out
    assert "--reasoning-effort none" in out


def test_format_macro_summary_markdown() -> None:
    fake_report = {
        "slug": "test-llm",
        "model": "org/test-llm",
        "splits": {
            "fair_hermes_eval": {
                "SpanCall": {
                    "n": 100,
                    "exact_F": 0.75,
                    "param_F1": 0.80,
                    "false_hit_on_A": 0.60,
                    "by_complexity": {"normal": {"exact_F": 0.80}, "complex": {"exact_F": 0.40}},
                    "latency_ms": {"mean": 70.0},
                    "tokens": {
                        "prompt_tokens_mean": 0.0,
                        "completion_tokens_mean": 0.0,
                        "n_llm_calls": 0,
                    },
                },
                "LLM-only": {
                    "n": 100,
                    "exact_F": 0.70,
                    "param_F1": 0.75,
                    "false_hit_on_A": 0.90,
                    "by_complexity": {"normal": {"exact_F": 0.65}, "complex": {"exact_F": 0.90}},
                    "latency_ms": {"mean": 1000.0},
                    "tokens": {
                        "prompt_tokens_mean": 400.0,
                        "completion_tokens_mean": 100.0,
                        "n_llm_calls": 100,
                    },
                },
                "Router+Schema": {
                    "n": 100,
                    "exact_F": 0.85,
                    "param_F1": 0.88,
                    "false_hit_on_A": 0.85,
                    "by_complexity": {"normal": {"exact_F": 0.83}, "complex": {"exact_F": 0.90}},
                    "latency_ms": {"mean": 300.0},
                    "tokens": {
                        "prompt_tokens_mean": 160.0,
                        "completion_tokens_mean": 40.0,
                        "n_llm_calls": 40,
                    },
                },
            }
        },
    }
    md = format_macro_summary_markdown(fake_report)
    assert "## Macro-Average Summary — `test-llm` (`org/test-llm`)" in md
    assert "| SpanCall |" in md
    assert "| LLM-only |" in md
    assert "| Router+Schema |" in md
    assert "+60.0%" in md


def test_offline_e2e_smoke(tmp_path: Path) -> None:
    eval_dir = REPO_ROOT / "data" / "eval_v3_3"
    real_results = REPO_ROOT / "results" / "v3_3"
    hermes_preds = real_results / "preds_fair_hermes_eval_twostep.jsonl"
    xlam_preds = real_results / "preds_fair_xlam_eval_twostep.jsonl"
    if not (eval_dir.is_dir() and hermes_preds.is_file() and xlam_preds.is_file()):
        pytest.skip("Frozen v3.3 eval splits or SpanCall predictions not present locally")

    # Isolated results_dir with symlinks to frozen SpanCall predictions
    res_dir = tmp_path / "results_v3_3"
    res_dir.mkdir()
    os.symlink(hermes_preds, res_dir / hermes_preds.name)
    os.symlink(xlam_preds, res_dir / xlam_preds.name)

    fake_path = tmp_path / "fake_responses.jsonl"
    fake_path.write_text(
        json.dumps({"sample_id": "dummy", "tool_calls": [], "text": "{}"}) + "\n", encoding="utf-8"
    )

    rc = main(
        [
            "--model",
            "smoke/test-llm",
            "--slug",
            "smoke-test-llm",
            "--eval-dir",
            str(eval_dir),
            "--results-dir",
            str(res_dir),
            "--fake-responses",
            str(fake_path),
            "--limit",
            "10",
            "--force-export",
            "--bootstrap-n",
            "0",
            "--quiet",
        ]
    )
    assert rc == 0

    llm_dir = res_dir / "llm" / "smoke-test-llm"
    assert (llm_dir / "fair_hermes_eval_preds.jsonl").is_file()
    assert (llm_dir / "fair_xlam_eval_preds.jsonl").is_file()
    assert (llm_dir / "summary.json").is_file()

    hf_dir = res_dir / "hybrid_fill" / "smoke-test-llm"
    assert (hf_dir / "summary.json").is_file()
    macro_md = (hf_dir / "macro_summary.md").read_text(encoding="utf-8")
    for sys_name in (
        "SpanCall",
        "LLM-only",
        "Router",
        "Router+Schema",
        "HYBRID_FILL",
        "HYBRID_FILL+Schema",
    ):
        assert f"| {sys_name} |" in macro_md

    export_dir = res_dir / "export"
    assert (export_dir / "final_report.json").is_file()
