"""Statistical testing and v5 fairness helpers for SpanCall evaluation exports."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from spancall.data.schema import Stratum, UnifiedSample


def assert_unique_sample_ids(items: Iterable[Any], *, label: str = "dataset") -> None:
    """Fail loudly if any duplicate ``sample_id`` is present."""
    seen: set[str] = set()
    for item in items:
        sid = item.sample_id if hasattr(item, "sample_id") else item.get("sample_id")
        if sid is None:
            raise ValueError(f"[{label}] item missing sample_id")
        sid_str = str(sid)
        if sid_str in seen:
            raise ValueError(f"[{label}] duplicate sample_id {sid_str!r}")
        seen.add(sid_str)


def cluster_id_for_sample(sample: UnifiedSample) -> str:
    meta = sample.metadata or {}
    return str(
        meta.get("source_conversation_id")
        or meta.get("root_sample_id")
        or sample.sample_id
    )


def paired_cluster_bootstrap(
    scores_a: Sequence[int | float],
    scores_b: Sequence[int | float],
    cluster_ids: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired cluster-resampled bootstrap 95% CI and two-sided p-value for ``A - B``."""
    if not (len(scores_a) == len(scores_b) == len(cluster_ids)):
        raise ValueError("scores_a, scores_b, and cluster_ids must have the same length")
    n = len(scores_a)
    if n == 0 or n_boot <= 0:
        return {
            "n_rows": float(n),
            "n_clusters": 0.0,
            "diff": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "p_two_sided": 1.0,
        }

    clusters: Dict[str, List[float]] = {}
    for a, b, cid in zip(scores_a, scores_b, cluster_ids):
        clusters.setdefault(cid, []).append(float(a) - float(b))
    cluster_keys = list(clusters.keys())
    n_clusters = len(cluster_keys)
    cluster_sums = [sum(clusters[k]) for k in cluster_keys]
    cluster_lens = [len(clusters[k]) for k in cluster_keys]

    obs = sum(cluster_sums) / float(n)
    rng = random.Random(int(seed))
    boot_diffs: List[float] = []
    ge_zero = 0
    le_zero = 0
    for _ in range(int(n_boot)):
        tot_diff = 0.0
        tot_len = 0
        for _c in range(n_clusters):
            idx = rng.randrange(n_clusters)
            tot_diff += cluster_sums[idx]
            tot_len += cluster_lens[idx]
        d = tot_diff / float(tot_len) if tot_len else 0.0
        boot_diffs.append(d)
        # Centered around obs for null-shift p-value
        shifted = d - obs
        if shifted >= abs(obs):
            ge_zero += 1
        if shifted <= -abs(obs):
            le_zero += 1

    boot_diffs.sort()
    lo_val = boot_diffs[max(0, int(math.floor(0.025 * len(boot_diffs))))]
    hi_val = boot_diffs[min(len(boot_diffs) - 1, int(math.floor(0.975 * len(boot_diffs))))]
    p_two = min(1.0, (ge_zero + le_zero + 1.0) / (float(n_boot) + 1.0))
    return {
        "n_rows": float(n),
        "n_clusters": float(n_clusters),
        "diff": obs,
        "ci_lo": lo_val,
        "ci_hi": hi_val,
        "p_two_sided": p_two,
    }


def stratify_by_arg_count(
    samples: Sequence[UnifiedSample],
    preds: Mapping[str, Mapping[str, Any]],
    evaluator: Any,
) -> Dict[str, Dict[str, float]]:
    """Evaluate Stratum.F accuracy broken down by GT argument count (0, 1, 2, 3+)."""
    buckets: Dict[str, Tuple[List[UnifiedSample], List[Dict[str, Any]]]] = {
        "0_arg": ([], []),
        "1_arg": ([], []),
        "2_arg": ([], []),
        "3plus_arg": ([], []),
    }
    for s in samples:
        if s.stratum != Stratum.F or not s.ground_truth_calls:
            continue
        n_args = len(s.ground_truth_calls[0].arguments or {})
        key = "0_arg" if n_args == 0 else ("1_arg" if n_args == 1 else ("2_arg" if n_args == 2 else "3plus_arg"))
        p = dict(preds.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None})
        buckets[key][0].append(s)
        buckets[key][1].append(p)

    out: Dict[str, Dict[str, float]] = {}
    for key, (s_list, p_list) in buckets.items():
        if not s_list:
            out[key] = {"n": 0.0, "exact_payload_match": 0.0, "tool_accuracy": 0.0}
        else:
            m = evaluator.evaluate(s_list, p_list)
            out[key] = {
                "n": float(len(s_list)),
                "exact_payload_match": float(m.exact_payload_match),
                "tool_accuracy": float(m.tool_accuracy),
            }
    return out
