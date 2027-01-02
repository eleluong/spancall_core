"""Small, offline regression cases. No experiment files or model weights needed."""

import hashlib
import json

import pytest

from scripts.eval import audit_v5_results as audit
from scripts.eval import audit_v5_rows as rows
from scripts.eval import audit_v5_tables as tables
from scripts.eval.export_v5_results import evaluate_system
from spancall.eval.toolcall import evaluator


def test_holm_uses_running_maximum_and_caps_at_one():
    p = {"last": 0.91, "first": 0.01, "second": 0.011, "third": 0.51}
    assert audit.holm(p) == {"first": 0.04, "second": 0.04, "third": 1, "last": 1}
    with pytest.raises(ValueError, match="invalid p"):
        audit.holm({"bad": float("nan")})


def jsonl(records, ascii_only=False):
    return "".join(json.dumps(r, ensure_ascii=ascii_only) + "\n" for r in records)


@pytest.fixture
def example(tmp_path):
    def call(value):
        return [{"tool_name": "search", "arguments": {"q": value}}]

    records = [
        {
            "sample_id": "f",
            "stratum": "F",
            "utterance": "café",
            "ground_truth_calls": call(["abcdefghij suffix"]),
        },
        {"sample_id": "date", "stratum": "F", "ground_truth_calls": call("2026-12-01")},
        {"sample_id": "neg", "stratum": "A", "ground_truth_calls": []},
        {"sample_id": "pos", "stratum": "A", "ground_truth_calls": call("city")},
    ]
    predictions = [
        {"sample_id": "pos", "hit": False},
        {"sample_id": "neg", "hit": False, "payload": None},
        {
            "sample_id": "date",
            "hit": True,
            "tool_name": "search",
            "payload": {"q": "2026-12-01T00:00:00"},
        },
        {
            "sample_id": "f",
            "hit": True,
            "tool_name": "search",
            "payload": {"q": ["abcdefghij suffix"]},
        },
    ]
    path = tmp_path / "hermes_eval.jsonl"
    path.write_text(jsonl(records), encoding="utf-8")
    digest = hashlib.sha256(jsonl(records, ascii_only=True).encode()).hexdigest()
    gold = rows.load_gold(path, digest)
    pred_map = {p["sample_id"]: p for p in predictions}
    system = evaluate_system(gold.samples, pred_map, evaluator.ToolCallEvaluator())
    system.pop("_f_scores")
    return gold, predictions, system


def test_gold_rejects_changed_input(example, tmp_path):
    path = tmp_path / "hermes_eval.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text(path.read_text().replace("café", "tea"), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        rows.load_gold(path, digest)


def test_replay_aligns_ids_checks_every_metric_and_isolates_diagnostics(example, tmp_path, capsys):
    gold, preds, system = example
    path = tmp_path / "pred.jsonl"
    path.write_text(jsonl(preds))
    bundle = {"base": {"hermes_eval": {"systems": {"test": system}}}}
    args = (f"base/hermes_eval/test={path}", {"hermes_eval": gold}, bundle)
    original = evaluator._deep_equal
    rows.check_predictions(*args)
    assert evaluator._deep_equal is original
    output = capsys.readouterr().out
    assert "no-calls credited 1/1" in output
    assert "non-date prefixes 0/2" in output
    system["by_arg_count"]["1_arg"][audit.EM] = 0.1
    with pytest.raises(ValueError, match="by_arg_count.1_arg.exact_payload_match"):
        rows.check_predictions(*args)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra", "hit"])
def test_replay_refuses_incomplete_or_ambiguous_predictions(example, tmp_path, problem):
    gold, preds, system = example
    if problem == "duplicate":
        preds.append(preds[0])
    elif problem == "missing":
        preds.pop()
    elif problem == "extra":
        preds.append({"sample_id": "unknown", "hit": False})
    else:
        preds[0]["hit"] = "false"
    path = tmp_path / "pred.jsonl"
    path.write_text(jsonl(preds))
    bundle = {"base": {"hermes_eval": {"systems": {"test": system}}}}
    with pytest.raises(ValueError, match=problem):
        rows.check_predictions(f"base/hermes_eval/test={path}", {"hermes_eval": gold}, bundle)


def test_detects_prefix_credit_in_historical_scores(example):
    gold, predictions, _ = example
    by_id = {p["sample_id"]: p for p in predictions}
    by_id["f"]["payload"] = {"q": ["abcdefghij"]}
    # The original export credited both the truncated argument and the ISO date.
    assert rows.prefix_sensitive(gold.samples, by_id, [1, 1]) == 1
    assert rows.prefix_sensitive(gold.samples, by_id, [0, 1]) == 0


def test_no_call_bounds_exclude_abstentions_on_positive_rows(example):
    gold, _, system = example
    a = system["metrics_by_stratum"]["A"]
    assert rows.missed_credit_bounds(a, gold.a_negatives) == (0, 0)
    # Historical exports could deny the one true negative its credit.
    historical = dict(a, exact_payload_match=0.0)
    assert rows.missed_credit_bounds(historical, gold.a_negatives) == (1, 1)
    # Four abstentions, six gold positives, three correct tool decisions.
    # At least one abstention must be on a true negative, at most two.
    a = {
        "n": 8,
        "tool_accuracy": 3 / 8,
        "stratum_a_correct_call_rate": 1 / 8,
        "stratum_a_no_call_rate": 4 / 8,
        "exact_payload_match": 1 / 8,
    }
    assert rows.missed_credit_bounds(a, 2) == (1, 2)
    a["exact_payload_match"] = 2 / 8
    assert rows.missed_credit_bounds(a, 2) == (0, 1)


def test_summary_checks_related_exports_and_primary_denominator(example):
    gold, _, system = example
    routers = {
        f"{mode}:encoder+{llm}": {
            "calib_tau": 0.9,
            "local_coverage_all": 0.25,
            "exact_F": 1,
            audit.WRONG: 0,
            "exact_all_mixed": 0.75,
        }
        for mode in ("router", "router_schema")
        for llm in audit.LLMS
    }
    names = [*routers, *audit.LLMS, "encoder"]
    comps = {
        f"{name}_minus_{audit.GEMMA}": {
            "diff": 0,
            "ci_lo": 0,
            "ci_hi": 0,
            "p_two_sided": 1,
            "n_clusters": 2,
            "n_rows": 2,
        }
        for name in names
        if name != audit.GEMMA
    }
    summary = {
        "spec_version": "v5",
        "gold": "/data/hermes_eval.jsonl",
        "n_samples": 4,
        "systems": dict.fromkeys(names, system),
        "comparisons": comps,
    }
    args = (
        summary,
        routers,
        {"encoder": 0.9},
        {"splits": {"test_id": 4}},
        "hermes_eval",
        "test",
        gold,
    )
    audit.check_split(*args)
    router = routers[f"router_schema:encoder+{audit.GEMMA}"]
    for field in ("calib_tau", "exact_F", "exact_all_mixed", audit.WRONG):
        previous = router[field]
        router[field] = 0.2
        with pytest.raises(ValueError, match=field):
            audit.check_split(*args)
        router[field] = previous
    comp = comps[f"router_schema:encoder+{audit.GEMMA}_minus_{audit.GEMMA}"]
    for field in ("diff", "n_clusters", "n_rows"):
        previous = comp[field]
        comp[field] = 1
        with pytest.raises(ValueError, match=field):
            audit.check_split(*args)
        comp[field] = previous
    del comps[f"encoder_minus_{audit.GEMMA}"]
    with pytest.raises(ValueError, match="comparison set"):
        audit.check_split(*args)


def test_paper_compares_displayed_precision_and_selects_run(example, tmp_path, monkeypatch):
    _, _, system = example
    monkeypatch.setattr(tables, "GROUPS", {"Hermes ID": ("hermes_eval", 1)})
    name = tables.system_name("rs:MB+gemma4", "rust")
    bundles = {
        "base": {"hermes_eval": {"n_samples": 4}},
        "rust": {"hermes_eval": {"systems": {name: system}}},
    }
    path = tmp_path / "paper.tex"
    text = r"""\begin{tabular}{lccc}
\multicolumn{4}{l}{\textit{Hermes ID (4)}} \\
cont.\ \texttt{rs:MB+gemma4} (Rust) & \textbf{100.0} & 0.0 & 75.0* \\
\end{tabular}
\label{tab:headline}"""
    path.write_text(text)
    assert tables.compare_table(path, "tab:headline", bundles) == []
    path.write_text(text.replace("75.0", "74.9"))
    (diff,) = tables.compare_table(path, "tab:headline", bundles)
    assert "paper.tex:3" in diff and "All EM" in diff
    path.write_text(text.replace(" & ", " "))
    with pytest.raises(ValueError, match="incomplete"):
        tables.compare_table(path, "tab:headline", bundles)


def test_cli_fails_when_exports_are_missing(tmp_path, capsys):
    assert audit.main(["--results-dir", str(tmp_path)]) == 1
    assert "v5_manifest.json" in capsys.readouterr().err


def test_summary_rejects_inconsistent_weighting_and_a_outcomes(example):
    gold, _, system = example
    m = system["metrics_by_stratum"]
    m["all"][audit.EM] = 0.5
    with pytest.raises(ValueError, match="weighted"):
        audit.check_system(system, 4, gold.counts, "test")
    m["all"][audit.EM] = 0.75
    m["A"]["stratum_a_no_call_rate"] = 0.5
    with pytest.raises(ValueError, match="A no calls"):
        audit.check_system(system, 4, gold.counts, "test")


def test_appendix_checks_both_sides_and_ignores_latex_comments(example, tmp_path, monkeypatch):
    _, _, system = example
    monkeypatch.setattr(tables, "GROUPS", {"Hermes ID": ("hermes_eval", 4)})
    labels = ["rs:MB+gemma4", "rs:UB+gemma4", "rs:MB+gptoss", "rs:UB+gptoss"]
    bundles = {}
    for run in ("base", "rust"):
        systems = {tables.system_name(label, run): system for label in labels}
        bundles[run] = {"hermes_eval": {"n_samples": 4, "systems": systems}}
    path = tmp_path / "appendix.tex"
    text = r"""\begin{tabular}{lcccrr}
\multicolumn{6}{l}{\textit{Hermes ID (4)}} \\
"""
    for label in labels:
        text += (
            label
            + r" & 100.0 $\to$ 100.0 & 0.0 $\to$ 0.0 & 75.0 $\to$ 75.0 & 20.0\% & 1 / 2 \\"
            + "\n"
        )
    text += r"\end{tabular}\label{tab:app_router_v5}"
    path.write_text(text.replace("75.0", "74.9", 2))
    base, rust = tables.compare_table(path, "tab:app_router_v5", bundles)
    assert "base/rs:MB+gemma4" in base and "rust/rs:MB+gemma4" in rust
    path.write_text(text.replace("rs:MB+gemma4", "% rs:MB+gemma4"))
    with pytest.raises(ValueError, match="incomplete"):
        tables.compare_table(path, "tab:app_router_v5", bundles)
