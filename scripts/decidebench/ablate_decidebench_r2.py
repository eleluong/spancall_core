#!/usr/bin/env python3
"""Round 2 prompt + zero-shot PMI / example-pool prior calibration ablation on DecideBench v2
(50 stratified items = 25 contrastive pairs) via Rust spancall-server.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import yaml
from ablate_decidebench_prompts import (
    META_KEYS,
    UnixHTTPClient,
    load_stratified_pairs,
    reorder_dict_signal_first,
    to_yaml_if_json,
)


def split_json_signal_and_meta(state: str) -> tuple[str, list[dict[str, str]]] | None:
    """For JSON states: put signal fields as clean YAML in utterance, and metadata in recent_context."""
    s = state.strip()
    try:
        parsed = json.loads(s)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return to_yaml_if_json(state, signal_first=True), []

    signal_obj: dict[str, Any] = {}
    meta_rows: list[dict[str, str]] = []
    for k, v in parsed.items():
        if k in META_KEYS:
            val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            meta_rows.append({"key": k, "value": val_str[:300]})
        else:
            signal_obj[k] = reorder_dict_signal_first(v)

    if not signal_obj:
        return to_yaml_if_json(state, signal_first=True), []

    signal_obj = reorder_dict_signal_first(signal_obj)
    # If there's a single string message/body, render it cleanly at the top
    utt = yaml.safe_dump(
        signal_obj,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
        default_flow_style=False,
    ).strip()
    return utt, meta_rows


def split_text_header_and_body(state: str) -> tuple[str, list[dict[str, str]]]:
    """For header+body text states (emails, tickets, billing): put body in utterance, headers in recent_context."""
    parts = state.strip().split("\n\n", 1)
    if len(parts) == 2:
        header_block, body = parts[0].strip(), parts[1].strip()
        header_lines = [ln.strip() for ln in header_block.splitlines() if ln.strip()]
        # Heuristic: treat first block as headers if most lines have ':' or '|'
        if header_lines and sum(1 for ln in header_lines if ":" in ln or "|" in ln) >= max(
            1, len(header_lines) // 2
        ):
            meta_rows = []
            for i, ln in enumerate(header_lines):
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    if len(k) <= 32 and v.strip():
                        meta_rows.append({"key": k.strip(), "value": v.strip()[:300]})
                        continue
                meta_rows.append({"key": f"header_{i}", "value": ln[:300]})
            return body, meta_rows
    return state.strip(), []


def make_tools(
    item: dict[str, Any],
    desc_prefix: str = "",
    rename_none: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    tools = []
    name_to_key = {}
    for opt in item["options"]:
        key = opt["key"]
        tname = "other_intent" if (rename_none and key == "none") else key
        name_to_key[tname] = key
        tools.append(
            {
                "name": tname,
                "description": f"{desc_prefix}{opt['description']}",
                "parameters": [],
            }
        )
    return tools, name_to_key


def build_v1_signal_yaml_no_q(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    tools, n2k = make_tools(item, desc_prefix="Choose if: ", rename_none=True)
    req = {
        "utterance": to_yaml_if_json(item["state"], signal_first=True),
        "tools": tools,
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }
    return req, n2k


def build_v2_signal_yaml_q_recent(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    tools, n2k = make_tools(item, desc_prefix="Choose if: ", rename_none=True)
    req = {
        "utterance": to_yaml_if_json(item["state"], signal_first=True),
        "recent_context": [{"key": "policy", "value": item["question"]}],
        "tools": tools,
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }
    return req, n2k


def build_v3_split_body_meta_no_q(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    tools, n2k = make_tools(item, desc_prefix="Choose if: ", rename_none=True)
    js = split_json_signal_and_meta(item["state"])
    if js is not None:
        utt, meta = js
    else:
        utt, meta = split_text_header_and_body(item["state"])
    req = {
        "utterance": utt,
        "recent_context": meta,
        "tools": tools,
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }
    return req, n2k


def build_v4_split_body_meta_with_q(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    tools, n2k = make_tools(item, desc_prefix="Choose if: ", rename_none=True)
    js = split_json_signal_and_meta(item["state"])
    if js is not None:
        utt, meta = js
    else:
        utt, meta = split_text_header_and_body(item["state"])
    meta = list(meta) + [{"key": "policy", "value": item["question"]}]
    req = {
        "utterance": utt,
        "recent_context": meta,
        "tools": tools,
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }
    return req, n2k


VARIANTS: list[tuple[str, Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, str]]]]] = [
    ("A_sig_yaml_no_q", build_v1_signal_yaml_no_q),
    ("B_sig_yaml_q_recent", build_v2_signal_yaml_q_recent),
    ("C_split_body_meta_no_q", build_v3_split_body_meta_no_q),
    ("D_split_body_meta_q_rec", build_v4_split_body_meta_with_q),
]


def score_probs(
    client: UnixHTTPClient, req: dict[str, Any], n2k: dict[str, str]
) -> tuple[dict[str, float], float]:
    t0 = time.perf_counter()
    data = client.post_json("/v1/resolve", req)
    ms = (time.perf_counter() - t0) * 1000.0
    ts = data.get("features", {}).get("tool_scores", {})
    probs = {}
    for tname, key in n2k.items():
        probs[key] = max(1e-9, float(ts.get(tname, 1e-9)))
    return probs, ms


def eval_with_priors(
    items: list[dict[str, Any]],
    item_probs: list[dict[str, float]],
    priors_by_schema: dict[tuple[str, ...], dict[str, float]],
    alpha: float,
) -> dict[str, Any]:
    correct = 0
    pairs: dict[str, list[bool]] = defaultdict(list)
    pair_preds: dict[str, list[str]] = defaultdict(list)
    by_cat: dict[str, list[bool]] = defaultdict(list)

    for item, probs in zip(items, item_probs):
        opt_keys = tuple(o["key"] for o in item["options"])
        prior = priors_by_schema.get(opt_keys, {})
        scored = []
        for k in opt_keys:
            lp = math.log(probs[k])
            if alpha > 0.0 and k in prior:
                lp -= alpha * math.log(max(1e-9, prior[k]))
            scored.append((k, lp))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        pred = scored[0][0]
        ok = pred == item["gold"]
        correct += int(ok)
        pairs[item["pair_id"]].append(ok)
        pair_preds[item["pair_id"]].append(pred)
        by_cat[item["category"]].append(ok)

    n = len(items)
    pair_acc = sum(1 for vs in pairs.values() if all(vs)) / len(pairs)
    same_pred = sum(1 for ps in pair_preds.values() if len(ps) == 2 and ps[0] == ps[1]) / len(pairs)
    return {
        "accuracy": correct / n,
        "pair_accuracy": pair_acc,
        "same_pred_rate": same_pred,
        "by_cat": {c: sum(vs) / len(vs) for c, vs in sorted(by_cat.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/decidebench/data/v2/test.jsonl"))
    ap.add_argument(
        "--examples", type=Path, default=Path("data/decidebench/data/v2/examples.jsonl")
    )
    ap.add_argument("--unix-socket", type=str, required=True)
    ap.add_argument("--n-pairs", type=int, default=25)
    ap.add_argument(
        "--variants",
        type=str,
        default="all",
        help="Comma-separated variant prefixes, e.g. B,D or all",
    )
    ap.add_argument(
        "--out", type=Path, default=Path("results/decidebench_eval/prompt_ablation_r2_50.json")
    )
    args = ap.parse_args()

    selected_variants = VARIANTS
    if args.variants.strip().lower() != "all":
        prefixes = tuple(p.strip() for p in args.variants.split(",") if p.strip())
        selected_variants = [(n, fn) for n, fn in VARIANTS if n.startswith(prefixes)]

    items = load_stratified_pairs(args.data, n_pairs=args.n_pairs)
    examples = [
        json.loads(line) for line in args.examples.open("r", encoding="utf-8") if line.strip()
    ]
    ex_by_schema: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        ex_by_schema[tuple(o["key"] for o in ex["options"])].append(ex)

    client = UnixHTTPClient(args.unix_socket)
    print("Health:", client.get_json("/health"))
    # Warmup
    w_req, _ = build_v1_signal_yaml_no_q(items[0])
    client.post_json("/v1/resolve", w_req)

    all_results: dict[str, Any] = {}
    print(
        f"\n{'Variant + Calibration':<42} | {'Acc':>6} | {'PairAcc':>7} | {'SamePred':>8} | {'p50 ms':>6}"
    )
    print("-" * 82)

    for vname, builder in selected_variants:
        item_probs: list[dict[str, float]] = []
        lats: list[float] = []
        schema_sample_item: dict[tuple[str, ...], dict[str, Any]] = {}

        for item in items:
            req, n2k = builder(item)
            probs, ms = score_probs(client, req, n2k)
            item_probs.append(probs)
            lats.append(ms)
            schema_sample_item[tuple(o["key"] for o in item["options"])] = item

        p50 = statistics.median(lats)

        # 1) Zero-shot neutral prior (1 forward pass per unique schema, empty utterance)
        zero_priors: dict[tuple[str, ...], dict[str, float]] = {}
        for skey, sitem in schema_sample_item.items():
            req, n2k = builder(sitem)
            req_neutral = {
                "utterance": "N/A",
                "tools": req["tools"],
                "options": req["options"],
            }
            p0, _ = score_probs(client, req_neutral, n2k)
            zero_priors[skey] = p0

        # 2) Empirical prior from official examples.jsonl (up to 10 examples per schema, balanced if possible)
        ex_priors: dict[tuple[str, ...], dict[str, float]] = {}
        for skey in schema_sample_item:
            pool = ex_by_schema.get(skey, [])[:10]
            if not pool:
                continue
            # Geometric mean (mean log-prob) across examples in the pool
            sum_lp: dict[str, float] = defaultdict(float)
            for ex in pool:
                req, n2k = builder(ex)
                pe, _ = score_probs(client, req, n2k)
                for k, v in pe.items():
                    sum_lp[k] += math.log(v)
            ex_priors[skey] = {k: math.exp(sum_lp[k] / len(pool)) for k in skey}

        v_summary: dict[str, Any] = {"p50_ms": p50, "configs": {}}
        for label, prior_map, alphas in [
            ("raw", {}, [0.0]),
            ("zs_pmi", zero_priors, [0.5, 1.0]),
            ("ex_pmi", ex_priors, [0.5, 1.0]),
        ]:
            for alpha in alphas:
                cfg_name = f"{vname}__{label}" if alpha == 0.0 else f"{vname}__{label}_a{alpha}"
                ev = eval_with_priors(items, item_probs, prior_map, alpha)
                v_summary["configs"][cfg_name] = ev
                print(
                    f"{cfg_name:<42} | {ev['accuracy'] * 100:5.1f}% | {ev['pair_accuracy'] * 100:6.1f}% "
                    f"| {ev['same_pred_rate'] * 100:7.1f}% | {p50:6.1f}"
                )
        all_results[vname] = v_summary

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
