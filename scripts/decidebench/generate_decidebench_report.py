#!/usr/bin/env python3
"""Aggregate all DecideBench v2 runs (ModernBERT-8K & UltraBERT-32K) into a single verified report."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from squeeze_decidebench import DEFAULT_CONFIG, run_config

from scripts.decidebench.decidebench_lib import (
    apply_pmi,
    compute_loo_schema_priors,
    compute_schema_priors_from_examples,
    load_jsonl,
    schema_key,
)

ROOT = Path(__file__).resolve().parents[2]
SQUEEZE_DIR = ROOT / "results/decidebench_eval/squeeze"
DEV_PATH = ROOT / "data/decidebench/data/v2/examples.jsonl"
TEST_PATH = ROOT / "data/decidebench/data/v2/test.jsonl"

# Reference models from data/decidebench/README.md (DecideBench v2)
FALLBACK_MODELS = {
    "opus_4_8": {"name": "Claude Opus 4.8", "acc": 0.9933, "cost_1m": 26542.70, "p50_ms": 1336.0},
    "drex_max": {"name": "Drex Max", "acc": 0.9444, "cost_1m": 91.00, "p50_ms": 258.0},
    "d12_ultra": {"name": "d1.2-ultra", "acc": 0.9289, "cost_1m": 57.41, "p50_ms": 135.0},
}
SPANCALL_EST_COST_1M = 12.0  # Estimated self-hosted 1-pass GPU cost per 1M tasks


def _softmax_from_log(scores: dict[str, float]) -> dict[str, float]:
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


def _entropy(probs: dict[str, float]) -> float:
    return -sum(p * math.log(max(1e-12, p)) for p in probs.values())


def _margin(scores: dict[str, float]) -> tuple[str, float]:
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top1 = ranked[0][0]
    m = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    return top1, m


def _blend(cov: float, fast_acc: float, n_passes: int, fb_key: str) -> dict[str, float]:
    fb = FALLBACK_MODELS[fb_key]
    blended_acc = cov * fast_acc + (1.0 - cov) * fb["acc"]
    blended_cost = SPANCALL_EST_COST_1M * n_passes + (1.0 - cov) * fb["cost_1m"]
    return {"acc": blended_acc, "cost_1m": blended_cost}


def compute_router_sweeps(
    backbone_name: str,
    examples: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute zero-example and with-example confidence-gated router sweeps from cached p0 scores."""
    cdir = SQUEEZE_DIR / backbone_name
    dev_cf = sorted(
        cdir.glob("dev__D_split_body_meta_q_rec__choose_if__single_pass__p0_w0_*.jsonl")
    )
    test_cf = sorted(
        cdir.glob("test__D_split_body_meta_q_rec__choose_if__single_pass__p0_w0_*.jsonl")
    )
    if not dev_cf or not test_cf:
        return {}

    dev_rows = load_jsonl(dev_cf[-1])
    test_rows = load_jsonl(test_cf[-1])
    dev_probs = [r["probs"] for r in dev_rows]
    test_probs = [r["probs"] for r in test_rows]

    # Zero-leakage schema_self_acc on examples.jsonl (LOO PMI alpha=1.0)
    loo_priors = compute_loo_schema_priors(examples, dev_probs)
    schema_hits: dict[tuple[str, tuple[str, ...]], list[bool]] = defaultdict(list)
    for ex, probs, pri in zip(examples, dev_probs, loo_priors):
        opt_keys = [o["key"] for o in ex["options"]]
        lp = {k: math.log(max(1e-9, probs[k])) for k in opt_keys}
        adj = apply_pmi(lp, pri, alpha=1.0)
        pred, _ = _margin(adj)
        schema_hits[schema_key(ex)].append(pred == ex["gold"])
    schema_self_acc = {sk: sum(v) / len(v) for sk, v in schema_hits.items()}

    # Test priors from full examples.jsonl
    pri_map = compute_schema_priors_from_examples(examples, dev_probs)

    # Zero-examples sweep (norm prob margin & entropy on D_split raw)
    zero_ex_rows = []
    for it, probs in zip(test_items, test_probs):
        opt_keys = [o["key"] for o in it["options"]]
        z = sum(probs[k] for k in opt_keys)
        norm_p = {k: probs[k] / z for k in opt_keys}
        pred, m = _margin(norm_p)
        ent = _entropy(norm_p)
        zero_ex_rows.append({"ok": pred == it["gold"], "margin": m, "entropy": ent})

    zero_ex_sweep = []
    for label, fn in [
        ("margin >= 0.50", lambda r: r["margin"] >= 0.50),
        ("margin >= 0.75", lambda r: r["margin"] >= 0.75),
        ("margin >= 0.90", lambda r: r["margin"] >= 0.90),
        ("margin >= 0.95", lambda r: r["margin"] >= 0.95),
        ("margin >= 0.98", lambda r: r["margin"] >= 0.98),
        ("entropy <= 0.05", lambda r: r["entropy"] <= 0.05),
    ]:
        sel = [r for r in zero_ex_rows if fn(r)]
        cov = len(sel) / len(zero_ex_rows)
        fast_acc = (sum(r["ok"] for r in sel) / len(sel)) if sel else 0.0
        zero_ex_sweep.append(
            {
                "gate": label,
                "n_fast": len(sel),
                "coverage": cov,
                "fast_acc": fast_acc,
                "plus_opus": _blend(cov, fast_acc, 1, "opus_4_8"),
                "plus_drex": _blend(cov, fast_acc, 1, "drex_max"),
                "plus_d12u": _blend(cov, fast_acc, 1, "d12_ultra"),
            }
        )

    # With-examples sweep (schema_self_acc >= 0.5 & agree_raw_pmi & pmi_margin >= t)
    with_ex_rows = []
    for it, probs in zip(test_items, test_probs):
        opt_keys = [o["key"] for o in it["options"]]
        lp = {k: math.log(max(1e-9, probs[k])) for k in opt_keys}
        raw_pred, _ = _margin(lp)
        adj = apply_pmi(lp, pri_map.get(schema_key(it)), alpha=1.0)
        pmi_pred, pmi_m = _margin(adj)
        with_ex_rows.append(
            {
                "ok": pmi_pred == it["gold"],
                "agree": raw_pred == pmi_pred,
                "self_acc": schema_self_acc.get(schema_key(it), 0.0),
                "pmi_margin": pmi_m,
            }
        )

    with_ex_sweep = []
    for label, fn in [
        (
            "self>=0.5 & agree & pmi>=1.0",
            lambda r: r["self_acc"] >= 0.5 and r["agree"] and r["pmi_margin"] >= 1.0,
        ),
        (
            "self>=0.5 & agree & pmi>=2.0",
            lambda r: r["self_acc"] >= 0.5 and r["agree"] and r["pmi_margin"] >= 2.0,
        ),
        (
            "self>=0.5 & agree & pmi>=3.0",
            lambda r: r["self_acc"] >= 0.5 and r["agree"] and r["pmi_margin"] >= 3.0,
        ),
        ("agree & pmi>=5.0", lambda r: r["agree"] and r["pmi_margin"] >= 5.0),
        ("agree & pmi>=6.0", lambda r: r["agree"] and r["pmi_margin"] >= 6.0),
    ]:
        sel = [r for r in with_ex_rows if fn(r)]
        cov = len(sel) / len(with_ex_rows)
        fast_acc = (sum(r["ok"] for r in sel) / len(sel)) if sel else 0.0
        with_ex_sweep.append(
            {
                "gate": label,
                "n_fast": len(sel),
                "coverage": cov,
                "fast_acc": fast_acc,
                "plus_opus": _blend(cov, fast_acc, 1, "opus_4_8"),
                "plus_drex": _blend(cov, fast_acc, 1, "drex_max"),
                "plus_d12u": _blend(cov, fast_acc, 1, "d12_ultra"),
            }
        )

    return {"zero_ex": zero_ex_sweep, "with_ex": with_ex_sweep}


def main() -> None:
    examples = load_jsonl(DEV_PATH)
    test_items = load_jsonl(TEST_PATH)

    setups = [
        ("D_raw_a0.0_1p", dict(n_perms=1, pmi_mode="none", pmi_alpha=0.0)),
        ("D_ex0.5_1p", dict(n_perms=1, pmi_mode="ex_pmi", pmi_alpha=0.5)),
        ("D_ex1.0_1p", dict(n_perms=1, pmi_mode="ex_pmi", pmi_alpha=1.0)),
        (
            "D_tta4_raw_a0.0",
            dict(n_perms=4, perm_agg="mean_logprob", pmi_mode="none", pmi_alpha=0.0),
        ),
        (
            "D_tta4_ex0.5",
            dict(n_perms=4, perm_agg="mean_logprob", pmi_mode="ex_pmi", pmi_alpha=0.5),
        ),
        (
            "D_tta4_ex1.0",
            dict(n_perms=4, perm_agg="mean_logprob", pmi_mode="ex_pmi", pmi_alpha=1.0),
        ),
    ]

    backbones = [
        "modernbert_8k_fp16",
        "ultrabert_32k_fp32",
        "ultrabert_32k_fp16",
        "ultrabert_32k_int8",
    ]
    report: dict[str, Any] = {"standalone": {}, "routers": {}}

    for bb in backbones:
        cdir = SQUEEZE_DIR / bb
        if not cdir.exists():
            continue
        report["standalone"][bb] = {}
        for sname, ov in setups:
            cfg = dict(DEFAULT_CONFIG)
            cfg.update(ov)
            try:
                res = run_config(None, test_items, examples, "test", cdir, cfg)
                report["standalone"][bb][sname] = {k: v for k, v in res.items() if k != "preds"}
            except Exception as e:
                report["standalone"][bb][sname] = {"error": str(e)}
        report["routers"][bb] = compute_router_sweeps(bb, examples, test_items)

    out_json = ROOT / "results/decidebench_eval/full_report_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}\n")

    print(
        f"{'Backbone':<20} | {'Setup':<16} | {'Acc':>6} | {'PairAcc':>7} | {'SamePred':>8} | {'p50 ms':>7}"
    )
    print("-" * 78)
    for bb, sdict in report["standalone"].items():
        for sname, m in sdict.items():
            if "error" in m:
                print(f"{bb:<20} | {sname:<16} | ERROR: {m['error'][:35]}")
            else:
                print(
                    f"{bb:<20} | {sname:<16} | {m['accuracy'] * 100:5.2f}% | "
                    f"{m['pair_accuracy'] * 100:6.2f}% | {m['same_pred_rate'] * 100:7.2f}% | {m.get('p50_ms', 0.0):7.1f}"
                )


if __name__ == "__main__":
    main()
