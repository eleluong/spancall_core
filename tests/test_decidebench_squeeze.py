#!/usr/bin/env python3
"""Unit tests for DecideBench squeeze harness helpers (Phase D)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from decidebench_lib import (  # noqa: E402
    aggregate_scores,
    apply_pmi,
    build_request,
    compute_loo_schema_priors,
    evaluate_predictions,
    generate_option_orders,
    mask_state_for_prior,
    split_state_windows,
)


def _sample_item(with_none: bool = False) -> dict:
    opts = [
        {"key": "opt_a", "description": "Choose A when alpha."},
        {"key": "opt_b", "description": "Choose B when beta."},
        {"key": "none" if with_none else "opt_c", "description": "Fallback option."},
    ]
    return {
        "id": "ex-1",
        "pair_id": "pair-1",
        "category": "test_cat",
        "question": "Pick one option.",
        "state": '{"message": "hello world", "ts": "2026-11-05T09:12:44Z", "run_id": "r1"}',
        "options": opts,
        "gold": "opt_b",
    }


def test_option_permutation_mapping_and_key_aliasing():
    item = _sample_item(with_none=True)
    # Deterministic fake scorer that scores by tool description regardless of position
    fake_table = {
        "Choose if: Choose A when alpha.": 0.2,
        "Choose if: Choose B when beta.": 0.7,
        "Choose if: Fallback option.": 0.1,
    }
    orders = generate_option_orders(len(item["options"]), n_perms=4, seed=42)
    assert orders[0] == [0, 1, 2]
    assert len(orders) == 4

    mapped_probs = []
    for order in orders:
        req, n2k = build_request(item, layout="D_split_body_meta_q_rec", option_order=order)
        # Verify 'none' was aliased to 'other_intent'
        tool_names = [t["name"] for t in req["tools"]]
        assert "none" not in tool_names
        assert "other_intent" in tool_names
        assert n2k["other_intent"] == "none"

        probs = {n2k[t["name"]]: fake_table[t["description"]] for t in req["tools"]}
        mapped_probs.append(probs)

    for p in mapped_probs:
        assert p == {"opt_a": 0.2, "opt_b": 0.7, "none": 0.1}


def test_window_splitting_coverage_and_utf8():
    # Include multi-byte UTF-8 characters (em-dash, accented, emoji)
    text = " ".join([f"token_{i}—café" for i in range(120)])
    windows = split_state_windows(text, window_chars=120, overlap_chars=40)
    assert len(windows) > 3
    # Every token in original text must appear in at least one window
    for i in range(120):
        tok = f"token_{i}—café"
        assert any(tok in w for w in windows), f"Missing {tok}"
    # No broken UTF-8 surrogates / valid encode round-trip
    for w in windows:
        assert w.encode("utf-8").decode("utf-8") == w


def test_aggregation_methods():
    p1 = {"a": 0.5, "b": 0.25}
    p2 = {"a": 0.2, "b": 0.8}
    keys = ["a", "b"]

    mean_lp = aggregate_scores([p1, p2], keys, method="mean_logprob")
    assert math.isclose(mean_lp["a"], 0.5 * (math.log(0.5) + math.log(0.2)), rel_tol=1e-9)
    assert math.isclose(mean_lp["b"], 0.5 * (math.log(0.25) + math.log(0.8)), rel_tol=1e-9)

    max_lp = aggregate_scores([p1, p2], keys, method="max_logprob")
    assert math.isclose(max_lp["a"], math.log(0.5), rel_tol=1e-9)
    assert math.isclose(max_lp["b"], math.log(0.8), rel_tol=1e-9)

    lse = aggregate_scores([p1, p2], keys, method="logsumexp")
    assert math.isclose(lse["a"], math.log(0.5 + 0.2), rel_tol=1e-9)
    assert math.isclose(lse["b"], math.log(0.25 + 0.8), rel_tol=1e-9)

    mean_p = aggregate_scores([p1, p2], keys, method="mean_prob")
    assert math.isclose(mean_p["a"], math.log(0.35), rel_tol=1e-9)
    assert math.isclose(mean_p["b"], math.log(0.525), rel_tol=1e-9)


def test_loo_prior_and_pmi_determinism():
    it1 = _sample_item()
    it2 = dict(it1, id="ex-2", gold="opt_a")
    probs = [{"opt_a": 0.8, "opt_b": 0.1, "opt_c": 0.1}, {"opt_a": 0.2, "opt_b": 0.6, "opt_c": 0.2}]
    priors = compute_loo_schema_priors([it1, it2], probs)
    # LOO prior for item 0 must equal item 1's probs
    assert math.isclose(priors[0]["opt_a"], 0.2, rel_tol=1e-9)
    assert math.isclose(priors[1]["opt_a"], 0.8, rel_tol=1e-9)

    s1 = apply_pmi({"opt_a": math.log(0.8), "opt_b": math.log(0.1), "opt_c": math.log(0.1)}, priors[0], alpha=0.5)
    s2 = apply_pmi({"opt_a": math.log(0.8), "opt_b": math.log(0.1), "opt_c": math.log(0.1)}, priors[0], alpha=0.5)
    assert s1 == s2

    res = evaluate_predictions([it1, it2], [s1, s1])
    assert res["n"] == 2
    assert res["pair_accuracy"] == 0.0
    assert res["same_pred_rate"] == 1.0


def test_mask_state_for_prior():
    s = "Order 58213 on 2026-03-02T15:20:00Z cost 79.00"
    m = mask_state_for_prior(s)
    assert "58213" not in m
    assert "2026-03-02" not in m
    assert "79.00" not in m
    assert "<VAL>" in m
