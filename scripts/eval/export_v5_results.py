#!/usr/bin/env python3
"""SpanCall v5 evaluation export script with unique-ID checks, Stratum A breakdown,
arg-count stratification, and cluster-resampled paired bootstrap 95% CIs + p-values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from spancall.data.schema import Stratum, UnifiedSample
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.eval.v5_stats import (
    assert_unique_sample_ids,
    cluster_id_for_sample,
    paired_cluster_bootstrap,
    stratify_by_arg_count,
)


def _load_samples(path: Path) -> List[UnifiedSample]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples = [UnifiedSample.from_dict(r) for r in rows]
    assert_unique_sample_ids(samples, label=str(path))
    return samples


def _load_preds(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert_unique_sample_ids(rows, label=str(path))
    return {str(r["sample_id"]): r for r in rows}


def evaluate_system(
    samples: Sequence[UnifiedSample],
    preds_by_id: Dict[str, Dict[str, Any]],
    evaluator: ToolCallEvaluator,
) -> Dict[str, Any]:
    ordered_preds = [
        preds_by_id.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None}
        for s in samples
    ]
    m = evaluator.evaluate(list(samples), ordered_preds)
    f_scores = [
        1 if evaluator._score_one(s, p, s.ground_truth_calls[0] if s.ground_truth_calls else None)["correct"] else 0
        for s, p in zip(samples, ordered_preds)
        if s.stratum == Stratum.F
    ]
    return {
        "metrics_by_stratum": m.metrics_by_stratum,
        "by_arg_count": stratify_by_arg_count(samples, preds_by_id, evaluator),
        "_f_scores": f_scores,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export SpanCall v5 evaluation results with bootstrap p-values.")
    ap.add_argument("--gold", type=Path, required=True, help="Gold split JSONL (e.g. test_id or test_ood_schema)")
    ap.add_argument(
        "--pred",
        action="append",
        required=True,
        help="System predictions in name=path.jsonl format (repeatable)",
    )
    ap.add_argument("--baseline", type=str, default=None, help="Baseline system name for paired bootstrap diffs")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    samples = _load_samples(args.gold)
    evaluator = ToolCallEvaluator()
    f_clusters = [cluster_id_for_sample(s) for s in samples if s.stratum == Stratum.F]

    systems: Dict[str, Dict[str, Any]] = {}
    f_score_map: Dict[str, List[int]] = {}
    for spec in args.pred:
        if "=" not in spec:
            raise ValueError(f"--pred must be name=path.jsonl, got {spec!r}")
        name, path_str = spec.split("=", 1)
        res = evaluate_system(samples, _load_preds(Path(path_str)), evaluator)
        f_score_map[name] = res.pop("_f_scores")
        systems[name] = res

    comparisons: Dict[str, Dict[str, float]] = {}
    if args.baseline:
        if args.baseline not in f_score_map:
            raise ValueError(f"--baseline {args.baseline!r} not in {list(f_score_map)}")
        base_scores = f_score_map[args.baseline]
        for name, scores in f_score_map.items():
            if name == args.baseline:
                continue
            comparisons[f"{name}_minus_{args.baseline}"] = paired_cluster_bootstrap(
                scores, base_scores, f_clusters, n_boot=args.n_boot, seed=args.seed
            )

    payload = {
        "spec_version": "v5",
        "gold": str(args.gold),
        "n_samples": len(samples),
        "systems": systems,
        "comparisons": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[export_v5_results] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
