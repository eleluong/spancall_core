#!/usr/bin/env python3
"""S0 Error-Taxonomy Analyzer for SpanCall v6.

Classifies per-sample prediction errors on dev / OOD JSONL dumps into the exact
S0 taxonomy from ``docs/spec/v6_plan.html`` §6 and outputs automatic kill/pivot
decisions:
- ``skip_L6`` if ``near_boundary_offset`` share < 5% of dev errors
- ``skip_A1`` if ``same_type_slot_collision`` share < 5% of dev errors
- ``L4_mode`` = ``oof_error_mining`` if train error >= 3% else ``perturbation_flip_mining``
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _is_near_boundary(pred_val: Any, gold_val: Any) -> bool:
    if not isinstance(pred_val, str) or not isinstance(gold_val, str):
        return False
    p = pred_val.strip().lower()
    g = gold_val.strip().lower()
    if not p or not g or p == g:
        return False
    # Substring / slight boundary expansion or truncation
    return (p in g or g in p) and abs(len(p) - len(g)) <= max(8, int(0.4 * max(len(p), len(g))))


def classify_error_row(row: Mapping[str, Any]) -> str:
    """Assign a single failed prediction record to an S0 error category."""
    stratum = str(row.get("stratum", "F")).upper()
    hit = bool(row.get("hit", False))
    gt_tool = str(row.get("gt_tool") or "")
    pred_tool = str(row.get("pred_tool") or "")
    gt_args: Dict[str, Any] = dict(row.get("gt_args") or {})
    pred_args: Dict[str, Any] = dict(row.get("pred_args") or {})
    has_complex = bool(row.get("has_complex_param", False)) or any(
        isinstance(v, (list, dict)) for v in gt_args.values()
    )

    if stratum == "A":
        return "stratum_a_false_hit" if hit else "stratum_a_other"

    if not hit:
        return "abstained_on_stratum_f"

    if gt_tool and pred_tool and pred_tool != gt_tool:
        return "wrong_tool"

    if has_complex:
        return "complex_type_array_object"

    # Check same-type slot collision: predicted values duplicate another slot's gold value
    gold_vals = [v for v in gt_args.values() if v is not None]
    pred_vals = [v for v in pred_args.values() if v is not None]
    if len(gt_args) >= 2:
        for k, gv in gt_args.items():
            pv = pred_args.get(k)
            if pv != gv and pv in gold_vals:
                return "same_type_slot_collision"
        if len(set(map(str, pred_vals))) < len(set(map(str, gold_vals))):
            return "same_type_slot_collision"

    # Check missing required argument value
    for k in gt_args:
        if k not in pred_args or pred_args[k] is None or pred_args[k] == "":
            return "missing_value_ungrounded"

    # Check near-boundary string mismatch
    for k, gv in gt_args.items():
        if _is_near_boundary(pred_args.get(k), gv):
            return "near_boundary_offset"

    return "other_span_error"


def analyze_error_taxonomy(
    rows: Sequence[Mapping[str, Any]],
    *,
    train_error_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute S0 error-class counts, shares, and automatic kill/pivot verdicts."""
    total = len(rows)
    errors = [r for r in rows if not bool(r.get("exact_payload_match", False))]
    counts = Counter(classify_error_row(r) for r in errors)
    n_err = max(len(errors), 1)
    shares = {k: round(v / n_err, 4) for k, v in sorted(counts.items())}

    boundary_share = counts.get("near_boundary_offset", 0) / n_err
    collision_share = counts.get("same_type_slot_collision", 0) / n_err

    l4_mode = (
        "unknown_measure_train_first"
        if train_error_rate is None
        else ("oof_error_mining" if train_error_rate >= 0.03 else "perturbation_flip_mining")
    )

    return {
        "n_total": total,
        "n_errors": len(errors),
        "error_rate": round(len(errors) / max(total, 1), 4),
        "counts": dict(sorted(counts.items())),
        "shares": shares,
        "s0_verdict": {
            "skip_L6_near_boundary": boundary_share < 0.05,
            "skip_A1_same_type_slot_span": collision_share < 0.05,
            "L4_mode": l4_mode,
        },
    }


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="SpanCall v6 S0 Error-Taxonomy Analyzer")
    parser.add_argument("--predictions", required=True, help="Path to dev/OOD predictions JSONL")
    parser.add_argument("--train-error-rate", type=float, default=None)
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args()

    rows = _load_jsonl(args.predictions)
    report = analyze_error_taxonomy(rows, train_error_rate=args.train_error_rate)
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
