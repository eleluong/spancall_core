"""Optional gold and saved-prediction checks for audit_v5_results."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from scripts.eval.export_v5_results import _load_preds, _load_samples, evaluate_system
from spancall.data.contamination import arg_count_breakdown
from spancall.data.schema import Stratum, UnifiedSample
from spancall.eval.toolcall import evaluator
from spancall.eval.v5_stats import cluster_id_for_sample


@dataclass
class Gold:
    samples: list[UnifiedSample]
    counts: dict[str, int]
    clusters: int
    a_negatives: int


def load_gold(path: Path, expected_hash: str) -> Gold:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        # The notebooks use ensure_ascii=False. Reproduce write_splits_jsonl's
        # escaping, preserving field order, row order and all values.
        digest = hashlib.sha256()
        for line in raw.splitlines():
            digest.update((json.dumps(json.loads(line)) + "\n").encode())
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"{path}: SHA-256 mismatch against v5 manifest")
    samples = _load_samples(path)
    clusters = {cluster_id_for_sample(s) for s in samples if s.stratum == Stratum.F}
    negatives = sum(s.stratum == Stratum.A and not s.ground_truth_calls for s in samples)
    print(f"{path.name}: verified {len(samples)} rows, {negatives} A rows without a gold call")
    return Gold(samples, arg_count_breakdown(samples), len(clusters), negatives)


def missed_credit_bounds(a: dict, negatives: int) -> tuple[int, int]:
    """Bound uncredited true no-calls from the evaluator's A metrics.

    Let x be the number of true no-calls. Tool accuracy credits x plus the
    right-tool hits, which cannot exceed positives - (abstentions - x).
    Thus 2*x >= tool_correct + abstentions - positives. Every exact call is
    also a right-tool hit, giving the upper bound x <= tool_correct - correct.
    """
    n = int(a["n"])
    positives = n - negatives
    tools = round(n * a["tool_accuracy"])
    correct = round(n * a["stratum_a_correct_call_rate"])
    abstentions = round(n * a["stratum_a_no_call_rate"])
    credited = round(n * a["exact_payload_match"]) - correct
    lower = max(credited, math.ceil((tools + abstentions - positives) / 2))
    upper = min(abstentions, negatives, tools - correct)
    if lower > upper:
        raise ValueError("Inconsistent Stratum A counts for the given gold labels")
    return lower - credited, upper - credited


def report_no_calls(gold: dict[str, Gold], bundles: dict) -> None:
    for run, splits in bundles.items():
        for split, summary in splits.items():
            for name, system in summary["systems"].items():
                a = system["metrics_by_stratum"]["A"]
                lower, upper = missed_credit_bounds(a, gold[split].a_negatives)
                if lower:
                    print(f"{run}/{split}/{name}: {lower} to {upper} uncredited correct no-calls")


def prefix_sensitive(samples: list[UnifiedSample], preds: dict, official: list[int]) -> int:
    """Count F matches lost if only ISO-looking strings can match by prefix."""
    original = evaluator._deep_equal

    def stricter(a, b):
        if (
            isinstance(a, str)
            and isinstance(b, str)
            and not re.match(r"^\d{4}-\d{2}-\d{2}", a.strip())
        ):
            return a.strip() == b.strip()
        return original(a, b)

    # CLI-only scoped substitution, including recursive list/dict leaves.
    # Reuse the evaluator's schema handling, dotted keys and numeric coercion.
    ev = evaluator.ToolCallEvaluator()
    f_samples = (s for s in samples if s.stratum == Stratum.F)
    with patch.object(evaluator, "_deep_equal", stricter):
        return sum(
            1
            for s, ok in zip(f_samples, official, strict=True)
            if ok and not ev._score_one(s, preds[s.sample_id], ev._first_gt(s))["correct"]
        )


def check_predictions(spec: str, gold: dict[str, Gold], bundles: dict) -> None:
    key, sep, path = spec.partition("=")
    if not sep or not path or key.count("/") != 2:
        raise ValueError("Expected --pred RUN/SPLIT/SYSTEM=JSONL")
    run, split, name = key.split("/")
    stored = bundles[run][split]["systems"][name]
    samples = gold[split].samples
    preds = _load_preds(Path(path))
    ids = {s.sample_id for s in samples}
    if ids != preds.keys():
        raise ValueError(
            f"{key}: {len(ids - preds.keys())} missing, {len(preds.keys() - ids)} extra IDs"
        )
    if any(not isinstance(p.get("hit"), bool) for p in preds.values()):
        raise ValueError(f"{key}: expected a boolean hit on every prediction")
    actual = evaluate_system(samples, preds, evaluator.ToolCallEvaluator())
    official = actual.pop("_f_scores")
    for group, rows in actual.items():
        for bucket, metrics in rows.items():
            for metric, value in metrics.items():
                expected = stored[group][bucket][metric]
                if not math.isclose(value, expected, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(
                        f"{key} {group}.{bucket}.{metric}: got {value}, expected {expected}"
                    )
    # Only abstentions on actual negatives are eligible for no-call credit.
    no_calls = sum(
        not s.ground_truth_calls and not preds[s.sample_id]["hit"]
        for s in samples
        if s.stratum == Stratum.A
    )
    a = actual["metrics_by_stratum"]["A"]
    credited = round(a["n"] * (a["exact_payload_match"] - a["stratum_a_correct_call_rate"]))
    lost = prefix_sensitive(samples, preds, official)
    print(
        f"{key}: replay matched. A correct no-calls credited {credited}/{no_calls}. "
        f"F matches lost without non-date prefixes {lost}/{len(official)}."
    )
