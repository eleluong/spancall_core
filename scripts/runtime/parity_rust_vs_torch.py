#!/usr/bin/env python3
"""Parity gate: compare Rust spancall-server vs PyTorch LeanResolver on DecideBench dev items."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.decidebench.decidebench_lib import (
    PyTorchBackend,
    RustUnixBackend,
    build_request,
    load_jsonl,
)


def select_stratified_examples(
    path: Path, per_cat: int = 2, max_total: int = 20
) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    selected: list[dict[str, Any]] = []
    for i in range(per_cat + 2):
        for cat in sorted(by_cat):
            if len(selected) >= max_total:
                return selected
            if i < len(by_cat[cat]):
                selected.append(by_cat[cat][i])
    return selected[:max_total]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unix-socket", required=True)
    ap.add_argument("--torch-source", required=True, help="HF repo or local checkpoint dir")
    ap.add_argument("--torch-device", default="mps")
    ap.add_argument("--torch-dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument(
        "--examples", type=Path, default=Path("data/decidebench/data/v2/examples.jsonl")
    )
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    items = select_stratified_examples(args.examples, per_cat=2, max_total=args.n_items)
    rust = RustUnixBackend(args.unix_socket)
    pt = PyTorchBackend(
        args.torch_source,
        device=args.torch_device,
        dtype=args.torch_dtype,
        trust_remote_code=True if args.trust_remote_code else None,
    )

    print("Rust health:", rust.health())
    print("PyTorch health:", pt.health())

    max_prob_diff = 0.0
    max_log_odds_diff = 0.0
    argmax_matches = 0
    rows_out: list[dict[str, Any]] = []

    for it in items:
        req, n2k = build_request(it, layout="D_split_body_meta_q_rec", desc_mode="choose_if")
        r_probs, r_ms = rust.score(req, n2k)
        p_probs, p_ms = pt.score(req, n2k)

        keys = [o["key"] for o in it["options"]]
        r_top = max(keys, key=lambda k: (r_probs[k], k))
        p_top = max(keys, key=lambda k: (p_probs[k], k))
        match = r_top == p_top
        argmax_matches += int(match)

        prob_diffs = [abs(r_probs[k] - p_probs[k]) for k in keys]
        # Centered log-prob difference (invariant to additive logit shift, = logit diff)
        r_logs = [math.log(max(1e-12, r_probs[k])) for k in keys]
        p_logs = [math.log(max(1e-12, p_probs[k])) for k in keys]
        r_mean = sum(r_logs) / len(r_logs)
        p_mean = sum(p_logs) / len(p_logs)
        log_diffs = [abs((rl - r_mean) - (pl - p_mean)) for rl, pl in zip(r_logs, p_logs)]

        item_prob_diff = max(prob_diffs)
        item_log_diff = max(log_diffs)
        max_prob_diff = max(max_prob_diff, item_prob_diff)
        max_log_odds_diff = max(max_log_odds_diff, item_log_diff)
        rows_out.append(
            {
                "id": it["id"],
                "category": it["category"],
                "rust_top": r_top,
                "torch_top": p_top,
                "match": match,
                "max_prob_diff": item_prob_diff,
                "max_log_diff": item_log_diff,
                "rust_ms": r_ms,
                "torch_ms": p_ms,
            }
        )

    summary = {
        "n": len(items),
        "argmax_matches": argmax_matches,
        "argmax_match_rate": argmax_matches / len(items),
        "max_prob_diff": max_prob_diff,
        "max_centered_log_diff": max_log_odds_diff,
        "rows": rows_out,
    }
    print(
        f"Parity: argmax_match={argmax_matches}/{len(items)} ({summary['argmax_match_rate']:.1%}), "
        f"max_prob_diff={max_prob_diff:.6f}, max_centered_log_diff={max_log_odds_diff:.6f}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
