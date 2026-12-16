#!/usr/bin/env python3
"""Evaluate zero-training confidence-gated SpanCall routing on DecideBench v2 (450 items).

Pipeline:
1. Scores all 450 test items + official worked examples (1 per option per unique schema from
   examples.jsonl) using clean signal extraction + 1-example-per-option tool descriptions.
2. Computes zero-training calibration (raw, ex_pmi, ex_zscore) and zero-leakage schema
   self-check accuracy on each schema's own worked examples.
3. Sweeps confidence gates (raw margin, pmi margin, zscore margin, agreement+margin,
   schema-gated agreement+margin) and computes coverage, fast-path accuracy, and simulated
   Cost/Latency vs Accuracy Pareto frontiers when escalating to DecideBench reference LLMs.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from ablate_decidebench_prompts import (
    META_KEYS,
    UnixHTTPClient,
    reorder_dict_signal_first,
    to_yaml_if_json,
)

PRIMARY_TEXT_KEYS = (
    "message",
    "tool_call",
    "claim",
    "post",
    "body",
    "text",
    "content",
    "statement",
    "alerts",
    "metrics",
    "change",
)

# Published DecideBench v2 reference models (from data/decidebench/README.md)
# Format: name -> (overall_acc, cost_per_1m_usd, p50_ms, by_category_acc)
REFERENCE_LLMS: dict[str, dict[str, Any]] = {
    "Claude Opus 4.8": {
        "acc": 0.993,
        "cost_1m": 26542.70,
        "p50_ms": 1336.0,
        "by_cat": {
            "action_review": 1.00,
            "agent_routing": 0.98,
            "claim_support": 0.98,
            "content_moderation": 1.00,
            "email_triage": 0.98,
            "returns_policy": 1.00,
            "rollout_gate": 1.00,
            "support_intent": 1.00,
            "ticket_triage": 1.00,
        },
    },
    "Drex Max": {
        "acc": 0.944,
        "cost_1m": 91.00,
        "p50_ms": 258.0,
        "by_cat": {
            "action_review": 1.00,
            "agent_routing": 0.96,
            "claim_support": 0.98,
            "content_moderation": 1.00,
            "email_triage": 0.98,
            "returns_policy": 0.90,
            "rollout_gate": 0.74,
            "support_intent": 1.00,
            "ticket_triage": 0.94,
        },
    },
    "d1.2-ultra": {
        "acc": 0.929,
        "cost_1m": 57.41,
        "p50_ms": 135.0,
        "by_cat": {
            "action_review": 0.98,
            "agent_routing": 0.98,
            "claim_support": 0.98,
            "content_moderation": 1.00,
            "email_triage": 0.96,
            "returns_policy": 0.92,
            "rollout_gate": 0.64,
            "support_intent": 0.98,
            "ticket_triage": 0.92,
        },
    },
    "d1.2": {
        "acc": 0.880,
        "cost_1m": 27.34,
        "p50_ms": 243.0,
        "by_cat": {
            "action_review": 0.96,
            "agent_routing": 0.98,
            "claim_support": 0.96,
            "content_moderation": 0.96,
            "email_triage": 0.94,
            "returns_policy": 0.76,
            "rollout_gate": 0.60,
            "support_intent": 0.98,
            "ticket_triage": 0.78,
        },
    },
}


def extract_clean_signal(state: str, max_chars: int = 1200) -> tuple[str, list[dict[str, str]]]:
    """Domain-agnostic formatter: lifts primary content/action fields to utterance, metadata to recent_context."""
    s = state.strip()
    try:
        parsed = json.loads(s)
    except Exception:
        parts = s.split("\n\n", 1)
        if len(parts) == 2:
            hdr, body = parts[0].strip(), parts[1].strip()
            hdr_lines = [ln.strip() for ln in hdr.splitlines() if ln.strip()]
            if hdr_lines and sum(1 for ln in hdr_lines if ":" in ln or "|" in ln) >= max(
                1, len(hdr_lines) // 2
            ):
                subj_lines = []
                meta_rows = []
                for i, ln in enumerate(hdr_lines):
                    low = ln.lower()
                    if low.startswith(("subject:", "title:")):
                        subj_lines.append(ln)
                    elif ":" in ln:
                        k, v = ln.split(":", 1)
                        if len(k) <= 32 and v.strip():
                            meta_rows.append({"key": k.strip(), "value": v.strip()[:250]})
                        else:
                            meta_rows.append({"key": f"h{i}", "value": ln[:250]})
                    else:
                        meta_rows.append({"key": f"h{i}", "value": ln[:250]})
                utt = ("\n".join(subj_lines) + "\n" + body).strip() if subj_lines else body
                return utt[:max_chars], meta_rows
        return s[:max_chars], []

    if not isinstance(parsed, dict):
        return to_yaml_if_json(s, signal_first=True)[:max_chars], []

    primary: dict[str, Any] = {}
    secondary: dict[str, Any] = {}
    meta_rows: list[dict[str, str]] = []

    for k, v in parsed.items():
        if k in META_KEYS:
            val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            meta_rows.append({"key": k, "value": val_str[:250]})
        elif k in PRIMARY_TEXT_KEYS:
            primary[k] = reorder_dict_signal_first(v)
        else:
            secondary[k] = reorder_dict_signal_first(v)

    if len(primary) == 1 and isinstance(next(iter(primary.values())), str):
        utt = next(iter(primary.values())).strip()
        for sk, sv in secondary.items():
            if sv not in (None, "", [], {}):
                val_str = sv if isinstance(sv, str) else json.dumps(sv, ensure_ascii=False)
                meta_rows.append({"key": sk, "value": val_str[:300]})
        return utt[:max_chars], meta_rows

    merged: dict[str, Any] = {}
    for k in PRIMARY_TEXT_KEYS:
        if k in primary:
            merged[k] = primary[k]
    for k, v in secondary.items():
        if v not in (None, "", [], {}):
            merged[k] = v
    if not merged:
        merged = reorder_dict_signal_first(parsed)
    utt = yaml.safe_dump(
        merged, sort_keys=False, allow_unicode=True, width=1000, default_flow_style=False
    ).strip()
    return utt[:max_chars], meta_rows


def short_snippet(state: str, max_chars: int = 120) -> str:
    utt, _ = extract_clean_signal(state, max_chars=max_chars)
    return " ".join(utt.split())[:max_chars]


def build_example_index(
    examples: list[dict[str, Any]],
) -> dict[tuple[str, tuple[str, ...]], dict[str, list[dict[str, Any]]]]:
    idx: dict[tuple[str, tuple[str, ...]], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for ex in examples:
        skey = (ex["question"], tuple(o["key"] for o in ex["options"]))
        idx[skey][ex["gold"]].append(ex)
    return idx


def make_request(
    item: dict[str, Any],
    ex_for_schema: dict[str, list[dict[str, Any]]],
    use_ex_desc: bool = True,
) -> dict[str, Any]:
    utt, meta = extract_clean_signal(item["state"])
    recent = meta + [{"key": "policy", "value": item["question"]}]
    tools = []
    for o in item["options"]:
        desc = o["description"]
        if use_ex_desc and o["key"] in ex_for_schema:
            ex0 = ex_for_schema[o["key"]][0]
            desc = f"{desc} Example: {short_snippet(ex0['state'], 120)}"
        tools.append({"name": o["key"], "description": desc, "parameters": []})
    return {
        "utterance": utt,
        "recent_context": recent,
        "tools": tools,
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


def score_probs(
    client: UnixHTTPClient, req: dict[str, Any], opt_keys: list[str]
) -> tuple[dict[str, float], float, float]:
    t0 = time.perf_counter()
    res = client.post_json("/v1/resolve", req)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    srv_ms = float(res.get("latency_ms", wall_ms))
    ts = res.get("features", {}).get("tool_scores", {})
    probs = {k: max(1e-9, float(ts.get(k, 1e-9))) for k in opt_keys}
    return probs, wall_ms, srv_ms


def top2_from_scores(scores: dict[str, float]) -> tuple[str, float, float]:
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top1_k, top1_v = ranked[0]
    top2_v = ranked[1][1] if len(ranked) > 1 else 0.0
    return top1_k, top1_v, top1_v - top2_v


def compute_record_features(
    item: dict[str, Any],
    probs: dict[str, float],
    ex_probs_list: list[tuple[str, dict[str, float]]],
    schema_self_acc: float,
    wall_ms: float,
    srv_ms: float,
) -> dict[str, Any]:
    opt_keys = [o["key"] for o in item["options"]]

    # Normalize raw probs across options for clean margin & entropy
    s_raw = sum(probs[k] for k in opt_keys)
    p_norm = {k: probs[k] / s_raw for k in opt_keys}
    raw_pred, raw_top1, raw_margin = top2_from_scores(p_norm)
    raw_entropy = -sum(p * math.log(max(p, 1e-12)) for p in p_norm.values()) / math.log(
        max(len(opt_keys), 2)
    )

    # Calibrated PMI & Z-score using the schema's official worked examples
    if ex_probs_list:
        means = {}
        sds = {}
        for k in opt_keys:
            lps = [math.log(ep[k]) for _, ep in ex_probs_list]
            mu = sum(lps) / len(lps)
            var = sum((x - mu) ** 2 for x in lps) / len(lps)
            means[k] = mu
            sds[k] = math.sqrt(var) + 0.15
        pmi_scores = {k: math.log(probs[k]) - means[k] for k in opt_keys}
        z_scores = {k: (math.log(probs[k]) - means[k]) / sds[k] for k in opt_keys}
    else:
        pmi_scores = {k: math.log(probs[k]) for k in opt_keys}
        z_scores = dict(pmi_scores)

    pmi_pred, pmi_top1, pmi_margin = top2_from_scores(pmi_scores)
    z_pred, z_top1, z_margin = top2_from_scores(z_scores)

    # Softmax posterior of PMI scores for probability-scale margin
    max_pmi = max(pmi_scores.values())
    exp_pmi = {k: math.exp(v - max_pmi) for k, v in pmi_scores.items()}
    sum_exp = sum(exp_pmi.values())
    pmi_post = {k: v / sum_exp for k, v in exp_pmi.items()}
    _, pmi_post_top1, pmi_post_margin = top2_from_scores(pmi_post)

    return {
        "id": item["id"],
        "pair_id": item["pair_id"],
        "category": item["category"],
        "difficulty": item.get("difficulty", ""),
        "n_options": len(opt_keys),
        "gold": item["gold"],
        "schema_self_acc": schema_self_acc,
        "raw_pred": raw_pred,
        "raw_correct": raw_pred == item["gold"],
        "raw_top1": raw_top1,
        "raw_margin": raw_margin,
        "raw_entropy": raw_entropy,
        "pmi_pred": pmi_pred,
        "pmi_correct": pmi_pred == item["gold"],
        "pmi_margin": pmi_margin,
        "pmi_post_margin": pmi_post_margin,
        "z_pred": z_pred,
        "z_correct": z_pred == item["gold"],
        "z_margin": z_margin,
        "agree_raw_pmi": raw_pred == pmi_pred,
        "agree_raw_z": raw_pred == z_pred,
        "wall_ms": wall_ms,
        "server_ms": srv_ms,
    }


def analyze_gates(
    records: list[dict[str, Any]],
    spancall_cost_1m: float = 0.0,
    spancall_p50_ms: float | None = None,
) -> dict[str, Any]:
    """Sweep zero-training confidence gates and compute simulated Pareto frontiers."""
    n = len(records)
    if spancall_p50_ms is None:
        wall_times = [float(r["wall_ms"]) for r in records if "wall_ms" in r]
        spancall_p50_ms = statistics.median(wall_times) if wall_times else 0.0

    def summarize_standalone(pred_key: str, corr_key: str) -> dict[str, Any]:
        acc = sum(1 for r in records if r[corr_key]) / n
        pairs: dict[str, list[bool]] = defaultdict(list)
        pair_preds: dict[str, list[str]] = defaultdict(list)
        by_cat: dict[str, list[bool]] = defaultdict(list)
        for r in records:
            pairs[r["pair_id"]].append(r[corr_key])
            pair_preds[r["pair_id"]].append(r[pred_key])
            by_cat[r["category"]].append(r[corr_key])
        return {
            "accuracy": acc,
            "pair_accuracy": sum(1 for vs in pairs.values() if all(vs)) / len(pairs),
            "same_pred_rate": sum(
                1 for ps in pair_preds.values() if len(ps) == 2 and ps[0] == ps[1]
            )
            / len(pairs),
            "by_cat": {c: sum(vs) / len(vs) for c, vs in sorted(by_cat.items())},
        }

    standalone = {
        "raw": summarize_standalone("raw_pred", "raw_correct"),
        "pmi": summarize_standalone("pmi_pred", "pmi_correct"),
        "zscore": summarize_standalone("z_pred", "z_correct"),
    }

    # Define zero-training gates (each returns (use_spancall: bool, pred_correct: bool))
    gate_specs: list[tuple[str, list[float], Any]] = [
        (
            "raw_margin",
            [0.0, 0.25, 0.5, 0.75, 0.9, 0.95],
            lambda r, t: (r["raw_margin"] >= t, r["raw_correct"]),
        ),
        (
            "pmi_margin",
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
            lambda r, t: (r["pmi_margin"] >= t, r["pmi_correct"]),
        ),
        (
            "z_margin",
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            lambda r, t: (r["z_margin"] >= t, r["z_correct"]),
        ),
        (
            "agree_raw_z_and_z_margin",
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            lambda r, t: (r["agree_raw_z"] and r["z_margin"] >= t, r["z_correct"]),
        ),
        (
            "schema_self>=0.5_and_pmi_margin",
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
            lambda r, t: (r["schema_self_acc"] >= 0.5 and r["pmi_margin"] >= t, r["pmi_correct"]),
        ),
        (
            "schema_self>=0.5_and_agree_z_margin",
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            lambda r, t: (
                r["schema_self_acc"] >= 0.5 and r["agree_raw_z"] and r["z_margin"] >= t,
                r["z_correct"],
            ),
        ),
        (
            "schema_self>=0.6_and_agree_z_margin",
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            lambda r, t: (
                r["schema_self_acc"] >= 0.6 and r["agree_raw_z"] and r["z_margin"] >= t,
                r["z_correct"],
            ),
        ),
    ]

    sweeps: dict[str, list[dict[str, Any]]] = {}
    for gname, thresholds, fn in gate_specs:
        rows = []
        for t in thresholds:
            fast_recs = []
            esc_recs = []
            for r in records:
                keep, ok = fn(r, t)
                if keep:
                    fast_recs.append((r, ok))
                else:
                    esc_recs.append(r)
            cov = len(fast_recs) / n
            fast_acc = (sum(1 for _, ok in fast_recs if ok) / len(fast_recs)) if fast_recs else 0.0
            row: dict[str, Any] = {
                "threshold": t,
                "coverage": cov,
                "n_fast": len(fast_recs),
                "fast_acc": fast_acc,
                "by_llm": {},
            }
            # Simulate hybrid accuracy, cost, and expected latency with each reference LLM
            for llm_name, llm in REFERENCE_LLMS.items():
                exp_correct = sum(1.0 for _, ok in fast_recs if ok) + sum(
                    llm["by_cat"][r["category"]] for r in esc_recs
                )
                hyb_acc = exp_correct / n
                hyb_cost = spancall_cost_1m + (1.0 - cov) * llm["cost_1m"]
                # Expected mean latency (fast-path items pay SpanCall; escalated pay SpanCall + LLM)
                hyb_lat = spancall_p50_ms + (1.0 - cov) * llm["p50_ms"]
                row["by_llm"][llm_name] = {
                    "hybrid_acc": hyb_acc,
                    "cost_1m": hyb_cost,
                    "cost_savings_pct": (1.0 - hyb_cost / llm["cost_1m"]) * 100.0,
                    "mean_lat_ms": hyb_lat,
                }
            rows.append(row)
        sweeps[gname] = rows

    # Schema self-check breakdown by category
    cat_self: dict[str, list[float]] = defaultdict(list)
    for r in records:
        cat_self[r["category"]].append(r["schema_self_acc"])
    schema_self_by_cat = {c: statistics.mean(vs) for c, vs in sorted(cat_self.items())}

    return {
        "n_items": n,
        "llm_escalation_mode": "simulated_category_avg",
        "gate_selection": "diagnostic_sweep_only_tune_on_examples_jsonl",
        "measured_spancall_p50_ms": spancall_p50_ms,
        "standalone": standalone,
        "schema_self_acc_by_cat": schema_self_by_cat,
        "sweeps": sweeps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/decidebench/data/v2/test.jsonl"))
    ap.add_argument(
        "--examples", type=Path, default=Path("data/decidebench/data/v2/examples.jsonl")
    )
    ap.add_argument("--unix-socket", type=str, default="/tmp/spancall_decide.sock")
    ap.add_argument(
        "--out-dir", type=Path, default=Path("results/decidebench_eval/v2_router_modernbert_8k")
    )
    ap.add_argument(
        "--no-ex-desc",
        action="store_true",
        help="Disable 1-example-per-option in tool descriptions",
    )
    ap.add_argument(
        "--reuse-records",
        type=Path,
        default=None,
        help="Re-run gate analysis on existing records.jsonl",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_records and args.reuse_records.exists():
        records = [
            json.loads(line)
            for line in args.reuse_records.open("r", encoding="utf-8")
            if line.strip()
        ]
        print(f"Reusing {len(records)} records from {args.reuse_records}")
    else:
        items = [json.loads(line) for line in args.data.open("r", encoding="utf-8") if line.strip()]
        examples = [
            json.loads(line) for line in args.examples.open("r", encoding="utf-8") if line.strip()
        ]
        ex_index = build_example_index(examples)
        use_ex_desc = not args.no_ex_desc

        client = UnixHTTPClient(args.unix_socket)
        print("Health:", client.get_json("/health"), flush=True)

        # Warmup
        client.post_json(
            "/v1/resolve",
            {
                "utterance": "warmup",
                "tools": [{"name": "a", "description": "b", "parameters": []}],
                "options": {"resolve_mode": "single_pass", "max_calls": 1},
            },
        )

        # 1. Score 1 worked example per option per unique schema (57 schemas)
        unique_schemas: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
        for it in items:
            skey = (it["question"], tuple(o["key"] for o in it["options"]))
            if skey not in unique_schemas:
                unique_schemas[skey] = []

        print(f"Scoring worked examples across {len(unique_schemas)} unique schemas...", flush=True)
        t0 = time.perf_counter()
        ex_probs_by_schema: dict[
            tuple[str, tuple[str, ...]], list[tuple[str, dict[str, float]]]
        ] = {}
        schema_self_acc: dict[tuple[str, tuple[str, ...]], float] = {}

        for skey in unique_schemas:
            ex_map = ex_index.get(skey, {})
            opt_keys = list(skey[1])
            scored_exs: list[tuple[str, dict[str, float]]] = []
            # To avoid trivial leakage in self-check when use_ex_desc=True, if >1 example exists for an option,
            # score the 2nd example for self-check; otherwise score without self-example in its own description.
            for opt_k in opt_keys:
                exs_for_k = ex_map.get(opt_k, [])
                if not exs_for_k:
                    continue
                ex_to_score = exs_for_k[1] if len(exs_for_k) > 1 else exs_for_k[0]
                # Mask out ex_to_score from ex_desc when scoring itself
                masked_ex_map = {
                    k: [e for e in vs if e["id"] != ex_to_score["id"]] or vs
                    for k, vs in ex_map.items()
                }
                req = make_request(
                    ex_to_score,
                    masked_ex_map,
                    use_ex_desc=use_ex_desc and (len(exs_for_k) > 1),
                )
                ep, _, _ = score_probs(client, req, opt_keys)
                scored_exs.append((opt_k, ep))
            ex_probs_by_schema[skey] = scored_exs
            # Zero-leakage schema self-check: leave-one-out PMI accuracy on the schema's own worked examples
            if len(scored_exs) >= 2:
                hits = 0
                for idx_i, (gold_k, ep_i) in enumerate(scored_exs):
                    others = [ep for idx_j, (_, ep) in enumerate(scored_exs) if idx_j != idx_i]
                    means = {k: sum(math.log(o[k]) for o in others) / len(others) for k in opt_keys}
                    pred_k = max(opt_keys, key=lambda k: (math.log(ep_i[k]) - means[k], k))
                    hits += int(pred_k == gold_k)
                schema_self_acc[skey] = hits / len(scored_exs)
            else:
                schema_self_acc[skey] = 0.0
        print(f"Scored worked examples in {time.perf_counter() - t0:.1f}s", flush=True)

        # 2. Score all 450 test items
        print(f"Scoring all {len(items)} test items...", flush=True)
        t1 = time.perf_counter()
        records = []
        for idx, it in enumerate(items, 1):
            skey = (it["question"], tuple(o["key"] for o in it["options"]))
            opt_keys = [o["key"] for o in it["options"]]
            req = make_request(it, ex_index.get(skey, {}), use_ex_desc=use_ex_desc)
            probs, wall_ms, srv_ms = score_probs(client, req, opt_keys)
            rec = compute_record_features(
                it,
                probs,
                ex_probs_by_schema.get(skey, []),
                schema_self_acc.get(skey, 0.0),
                wall_ms,
                srv_ms,
            )
            records.append(rec)
            if idx % 100 == 0 or idx == len(items):
                print(f"  [{idx}/{len(items)}] elapsed={time.perf_counter() - t1:.1f}s", flush=True)

        (args.out_dir / "records.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n"
        )

    summary = analyze_gates(records)
    (args.out_dir / "router_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Standalone Zero-Training Summary (450 items) ===")
    for k, s in summary["standalone"].items():
        print(
            f"  {k:<8} | Acc={s['accuracy'] * 100:5.2f}% | Pair={s['pair_accuracy'] * 100:5.2f}% "
            f"| SamePred={s['same_pred_rate'] * 100:5.1f}%"
        )

    print("\n=== Zero-Leakage Schema Self-Check Accuracy (on examples.jsonl) vs Test PMI Acc ===")
    for cat in sorted(summary["schema_self_acc_by_cat"]):
        sa = summary["schema_self_acc_by_cat"][cat]
        ta = summary["standalone"]["pmi"]["by_cat"][cat]
        print(f"  {cat:<20} | schema_self_acc={sa * 100:5.1f}% | test_pmi_acc={ta * 100:5.1f}%")

    print(
        "\n=== Confidence Gate Sweeps (Fast-Path Coverage & Acc + Hybrid with Opus 4.8 / d1.2-ultra) ==="
    )
    for gname, rows in summary["sweeps"].items():
        print(f"\nGate: {gname}")
        print(
            f"  {'tau':>5} | {'Cov':>6} | {'N_fast':>6} | {'FastAcc':>7} | {'+Opus4.8 Acc / Cost':>24} | {'+d1.2-ultra Acc / Cost':>24}"
        )
        print("  " + "-" * 86)
        for r in rows:
            op = r["by_llm"]["Claude Opus 4.8"]
            du = r["by_llm"]["d1.2-ultra"]
            print(
                f"  {r['threshold']:5.2f} | {r['coverage'] * 100:5.1f}% | {r['n_fast']:6d} | {r['fast_acc'] * 100:6.1f}% "
                f"| {op['hybrid_acc'] * 100:5.1f}% / ${op['cost_1m']:8.0f} ({op['cost_savings_pct']:+4.0f}%) "
                f"| {du['hybrid_acc'] * 100:5.1f}% / ${du['cost_1m']:5.1f} ({du['cost_savings_pct']:+4.0f}%)"
            )

    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
