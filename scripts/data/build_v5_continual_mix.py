#!/usr/bin/env python3
"""Build the <=3,000-sample continual-training dataset for SpanCall v5.

Produces ``data/processed_v5_continual/`` with a strict ``<= 3,000``-row train
mix shared identically by both v5 backbones (``ModernBERT-8K`` and
``UltraBERT-32K``) to improve DecideBench v2 and multi-turn τ²-bench while
preserving v5 Hermes/xLAM performance:

1. **DecideBench Decisions (600 rows, 20%):**
   Schema-disjoint train split from ``examples.jsonl`` (56/70 schemas; 14/70
   schemas held out in ``dev_decide_unseen.jsonl``), formatted in ``D_split``
   (``Choose if:`` option descriptions, ``none -> other_intent``, 0-param
   tools, ``no_distractor_pack=True``), rebalanced across categories with at
   most ``4x`` distinct option-order permutations per item.
   ``test.jsonl`` is NEVER used for training and is leak-checked.

2. **Agent Traces (1,050 rows, 35%):**
   Trajectory-disjoint ``Stratum.F`` turns from
   ``lambda/hermes-agent-reasoning-traces`` (525 ``kimi`` + 525 ``glm-5.1``),
   capped at ``<= 3`` turns per trajectory, targeting 70% multi-hop turns
   (``recent_context`` populated from prior tool outputs) + 30% early turns.
   Also emits 200 trajectory-disjoint turns in ``dev_agent.jsonl``.

3. **v5 Replay Buffer (1,350 rows, 45%):**
   675 ``hermes_train`` + 675 ``xlam_train`` from clean v5 training splits
   (``convoicon/spancall``, ``config="v5_train"`` — strictly isolated from
   ``v5_eval``), plus 300 rows (150 Hermes + 150 xLAM) in ``dev_replay.jsonl``.

Usage::

    python scripts/data/build_v5_continual_mix.py --out-dir data/processed_v5_continual
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.decidebench.decidebench_lib import (
    build_request,
    generate_option_orders,
    schema_key,
)
from span_template.stamp import template_fingerprint
from spancall.data.align import ReverseAligner
from spancall.data.partition import _enum_aware_default, sample_to_dict
from spancall.data.schema import (
    GroundTruthCall,
    Split,
    Stratum,
    ToolDefinition,
    UnifiedSample,
    hf_row_to_sample_dict,
)
from spancall.data.sources.hermes_agent_traces import (
    HERMES_AGENT_TRACES_HUB_ID,
    HermesAgentTracesLoader,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_samples(path: Path, samples: Sequence[UnifiedSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(
                json.dumps(sample_to_dict(s), default=_enum_aware_default, ensure_ascii=False)
                + "\n"
            )


def _load_decidebench_jsonl(
    local_path: Optional[Path], filename: str, token: Optional[str] = None
) -> List[Dict[str, Any]]:
    if local_path is not None and local_path.is_file():
        with local_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="choyiny/decidebench",
        repo_type="dataset",
        filename=f"data/v2/{filename}",
        token=token,
    )
    with open(downloaded, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def decidebench_item_to_sample(
    item: Dict[str, Any],
    *,
    option_order: Optional[List[int]] = None,
    perm_idx: int = 0,
    split: Split = Split.TRAIN,
) -> UnifiedSample:
    """Convert a DecideBench v2 item into a 0-param ``D_split`` ``UnifiedSample``."""
    req, _n2k = build_request(
        item,
        layout="D_split_body_meta_q_rec",
        desc_mode="choose_if",
        option_order=option_order,
    )
    tools = [
        ToolDefinition(
            name=str(t["name"]),
            description=str(t["description"]),
            parameters=[],
        )
        for t in req["tools"]
    ]
    raw_gold = str(item["gold"])
    gold_tool_name = "other_intent" if raw_gold == "none" else raw_gold
    return UnifiedSample(
        sample_id=f"decide_{item['id']}_p{perm_idx}",
        source_dataset="decidebench_examples",
        utterance=str(req["utterance"]),
        tools=tools,
        ground_truth_calls=[GroundTruthCall(tool_name=gold_tool_name, arguments={})],
        recent_context=list(req.get("recent_context") or []),
        stratum=Stratum.F,
        target_spans={},
        split=split,
        metadata={
            "no_distractor_pack": True,
            "decidebench_category": str(item.get("category", "unknown")),
            "decidebench_id": str(item["id"]),
            "template_id": item.get("template_id"),
            "perm_idx": int(perm_idx),
        },
    )


def build_decidebench_splits(
    examples: Sequence[Dict[str, Any]],
    *,
    n_train_target: int = 600,
    dev_schema_ratio: float = 0.20,
    max_repeats_per_item: int = 4,
    seed: int = 42,
) -> Tuple[List[UnifiedSample], List[UnifiedSample], Dict[str, Any]]:
    """Split ``examples.jsonl`` schema-disjoint and build balanced train + unseen-schema dev."""
    rng = random.Random(seed)
    by_schema: Dict[Tuple[str, Tuple[str, ...]], List[Dict[str, Any]]] = defaultdict(list)
    for item in examples:
        by_schema[schema_key(item)].append(item)

    schemas_by_cat: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = defaultdict(list)
    for sk, rows in by_schema.items():
        cat = str(rows[0].get("category", "unknown"))
        schemas_by_cat[cat].append(sk)

    dev_schemas: set = set()
    train_schemas: set = set()
    for cat in sorted(schemas_by_cat):
        sks = sorted(schemas_by_cat[cat])
        rng.shuffle(sks)
        if len(sks) <= 1:
            train_schemas.update(sks)
            continue
        n_dev = max(1, int(round(len(sks) * dev_schema_ratio)))
        n_dev = min(n_dev, len(sks) - 1)
        dev_schemas.update(sks[:n_dev])
        train_schemas.update(sks[n_dev:])

    raw_train = [x for x in examples if schema_key(x) in train_schemas]
    raw_dev = [x for x in examples if schema_key(x) in dev_schemas]

    dev_samples = [
        decidebench_item_to_sample(item, option_order=None, perm_idx=0, split=Split.DEV)
        for item in raw_dev
    ]

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in raw_train:
        by_cat[str(item.get("category", "unknown"))].append(item)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    item_uses: Dict[str, int] = defaultdict(int)
    item_orders: Dict[str, List[List[int]]] = {}
    selected: List[Tuple[Dict[str, Any], int]] = []
    cats = sorted(by_cat.keys())
    cat_cursors = {c: 0 for c in cats}

    while len(selected) < n_train_target:
        progressed = False
        for cat in cats:
            if len(selected) >= n_train_target:
                break
            pool = by_cat[cat]
            picked = None
            for _ in range(len(pool)):
                idx = cat_cursors[cat] % len(pool)
                cat_cursors[cat] += 1
                cand = pool[idx]
                cid = str(cand["id"])
                n_opts = len(cand["options"])
                max_unique_perms = min(
                    max_repeats_per_item, 1 if n_opts <= 1 else max_repeats_per_item
                )
                if item_uses[cid] < max_unique_perms:
                    picked = cand
                    break
            if picked is not None:
                cid = str(picked["id"])
                p_idx = item_uses[cid]
                if cid not in item_orders:
                    item_orders[cid] = generate_option_orders(
                        len(picked["options"]),
                        max_repeats_per_item,
                        seed=seed + abs(hash(cid)) % 100000,
                    )
                if p_idx < len(item_orders[cid]):
                    item_uses[cid] += 1
                    selected.append((picked, p_idx))
                    progressed = True
        if not progressed:
            break

    train_samples = [
        decidebench_item_to_sample(
            item,
            option_order=item_orders[str(item["id"])][p_idx],
            perm_idx=p_idx,
            split=Split.TRAIN,
        )
        for item, p_idx in selected
    ]

    stats = {
        "n_raw_examples": len(examples),
        "n_train_schemas": len(train_schemas),
        "n_dev_schemas": len(dev_schemas),
        "n_raw_train": len(raw_train),
        "n_train": len(train_samples),
        "n_dev_unseen": len(dev_samples),
        "max_repeats_observed": max(item_uses.values()) if item_uses else 0,
        "train_by_category": dict(
            Counter(s.metadata["decidebench_category"] for s in train_samples)
        ),
        "dev_by_category": dict(Counter(s.metadata["decidebench_category"] for s in dev_samples)),
    }
    return train_samples, dev_samples, stats


def _is_multihop_agent_sample(s: UnifiedSample) -> bool:
    """True when the sample has prior tool-output rows in ``recent_context``."""
    for row in s.recent_context or []:
        k = str(row.get("key", ""))
        if k.startswith("t") and "_" in k:
            return True
    return False


def _trajectory_id(s: UnifiedSample) -> str:
    meta = s.metadata or {}
    if meta.get("trajectory_id"):
        return str(meta["trajectory_id"])
    sid = str(s.sample_id)
    return sid.rsplit("_t", 1)[0] if "_t" in sid else sid


def _primary_tool_name(s: UnifiedSample) -> str:
    if s.ground_truth_calls:
        return str(s.ground_truth_calls[0].tool_name or "unknown")
    return "no_call"


def _primary_arg_count(s: UnifiedSample) -> str:
    if not s.ground_truth_calls:
        return "0_arg"
    n = len(s.ground_truth_calls[0].arguments or {})
    return "3plus_arg" if n >= 3 else f"{n}_arg"


def _stratified_select(
    pool: Sequence[UnifiedSample],
    target: int,
    *,
    max_per_tool: Optional[int],
    tool_counts: Counter,
    rng: random.Random,
) -> List[UnifiedSample]:
    """Round-robin select across ``(category, tool_name)`` buckets with per-tool cap."""
    if target <= 0 or not pool:
        return []

    by_bucket: Dict[Tuple[str, str], List[UnifiedSample]] = defaultdict(list)
    for s in pool:
        cat = str((s.metadata or {}).get("category") or "unknown")
        by_bucket[(cat, _primary_tool_name(s))].append(s)

    for rows in by_bucket.values():
        rng.shuffle(rows)

    buckets = sorted(by_bucket.keys())
    rng.shuffle(buckets)
    cursors = {b: 0 for b in buckets}
    chosen: List[UnifiedSample] = []
    overflow: List[UnifiedSample] = []

    # Pass 1: round-robin respecting max_per_tool
    while len(chosen) < target:
        progressed = False
        for b in buckets:
            if len(chosen) >= target:
                break
            rows = by_bucket[b]
            if cursors[b] >= len(rows):
                continue
            tname = b[1]
            if max_per_tool is not None and max_per_tool > 0 and tool_counts[tname] >= max_per_tool:
                continue
            s = rows[cursors[b]]
            cursors[b] += 1
            chosen.append(s)
            tool_counts[tname] += 1
            progressed = True
        if not progressed:
            break

    # Pass 2 (fallback only if unique tools < target / max_per_tool): top up from remainder
    if len(chosen) < target:
        for b in buckets:
            rows = by_bucket[b]
            if cursors[b] < len(rows):
                overflow.extend(rows[cursors[b] :])
        rng.shuffle(overflow)
        for s in overflow[: target - len(chosen)]:
            chosen.append(s)
            tool_counts[_primary_tool_name(s)] += 1

    return chosen


def build_agent_trace_splits(
    *,
    n_train_target: int = 1050,
    n_dev_target: int = 200,
    max_turns_per_traj: int = 3,
    multihop_ratio: float = 0.70,
    max_per_tool: int = 80,
    max_chars_approx: int = 24000,
    local_jsonl: Optional[Path] = None,
    configs: Sequence[str] = ("kimi", "glm-5.1"),
    stream_limit_per_config: int = 2000,
    seed: int = 42,
) -> Tuple[List[UnifiedSample], List[UnifiedSample], Dict[str, Any]]:
    """Sample trajectory-disjoint ``Stratum.F`` agent trace turns stratified by
    ``(agent_config, category, tool_name)`` with a per-tool cap (70% multi-hop)."""
    rng = random.Random(seed)
    aligner = ReverseAligner()

    by_traj: Dict[str, List[UnifiedSample]] = defaultdict(list)

    if local_jsonl is not None and local_jsonl.is_file():
        with local_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                s = UnifiedSample.from_dict(json.loads(line))
                if s.stratum != Stratum.F or not s.ground_truth_calls:
                    continue
                if len(s.utterance) + sum(len(str(r)) for r in s.recent_context) > max_chars_approx:
                    continue
                by_traj[_trajectory_id(s)].append(s)
    else:
        for cfg in configs:
            loader = HermesAgentTracesLoader(
                data_path_or_hub_id=HERMES_AGENT_TRACES_HUB_ID,
                config_name=str(cfg),
                limit=int(stream_limit_per_config),
                single_call_only=True,
                unroll_turns=True,
                include_stop_turns=False,
                max_recent_rows=64,
                shuffle_seed=seed,
            )
            for raw_s in loader.load():
                if not raw_s.ground_truth_calls:
                    continue
                if (
                    len(raw_s.utterance) + sum(len(str(r)) for r in raw_s.recent_context)
                    > max_chars_approx
                ):
                    continue
                aligned = aligner.align(raw_s)
                if aligned.stratum != Stratum.F:
                    continue
                aligned.metadata = dict(aligned.metadata or {})
                aligned.metadata["agent_config"] = str(cfg)
                by_traj[f"{cfg}::{_trajectory_id(aligned)}"].append(aligned)

    traj_ids = sorted(by_traj.keys())
    rng.shuffle(traj_ids)

    n_dev_trajs = max(1, int(round(len(traj_ids) * 0.18)))
    dev_traj_ids = set(traj_ids[:n_dev_trajs])
    train_traj_ids = [t for t in traj_ids if t not in dev_traj_ids]

    def _sample_from_trajs(
        t_ids: Sequence[str],
        target: int,
        split_enum: Split,
        tool_cap: Optional[int],
    ) -> List[UnifiedSample]:
        # Group candidate turns by agent_config so configs (e.g. kimi / glm-5.1) stay balanced
        by_cfg_mh: Dict[str, List[UnifiedSample]] = defaultdict(list)
        by_cfg_early: Dict[str, List[UnifiedSample]] = defaultdict(list)
        for tid in t_ids:
            turns = list(by_traj[tid])
            rng.shuffle(turns)
            turns.sort(key=lambda x: 0 if _is_multihop_agent_sample(x) else 1)
            for t in turns[:max_turns_per_traj]:
                t.split = split_enum
                cfg_key = str((t.metadata or {}).get("agent_config", "local"))
                if _is_multihop_agent_sample(t):
                    by_cfg_mh[cfg_key].append(t)
                else:
                    by_cfg_early[cfg_key].append(t)

        cfg_keys = sorted(set(by_cfg_mh.keys()) | set(by_cfg_early.keys()))
        if not cfg_keys:
            return []

        tool_counts: Counter = Counter()
        chosen: List[UnifiedSample] = []
        per_cfg_base = target // len(cfg_keys)
        per_cfg_rem = target % len(cfg_keys)

        # First pass: give each config its balanced share, stratified by (category, tool_name)
        chosen_ids: set = set()
        for idx_c, ck in enumerate(cfg_keys):
            cfg_target = per_cfg_base + (1 if idx_c < per_cfg_rem else 0)
            want_mh = int(round(cfg_target * multihop_ratio))
            want_early = cfg_target - want_mh
            part_mh = _stratified_select(
                by_cfg_mh[ck], want_mh, max_per_tool=tool_cap, tool_counts=tool_counts, rng=rng
            )
            part_early = _stratified_select(
                by_cfg_early[ck], want_early, max_per_tool=tool_cap, tool_counts=tool_counts, rng=rng
            )
            for s in part_mh + part_early:
                chosen.append(s)
                chosen_ids.add(s.sample_id)

        # Second pass: top up from any remaining pool if a config came up short
        if len(chosen) < target:
            rem_pool = [
                s
                for ck in cfg_keys
                for s in (by_cfg_mh[ck] + by_cfg_early[ck])
                if s.sample_id not in chosen_ids
            ]
            chosen.extend(
                _stratified_select(
                    rem_pool,
                    target - len(chosen),
                    max_per_tool=tool_cap,
                    tool_counts=tool_counts,
                    rng=rng,
                )
            )

        rng.shuffle(chosen)
        return chosen[:target]

    train_samples = _sample_from_trajs(train_traj_ids, n_train_target, Split.TRAIN, max_per_tool)
    dev_tool_cap = max(1, int(round(max_per_tool * (n_dev_target / max(1, n_train_target))))) if max_per_tool else None
    dev_samples = _sample_from_trajs(sorted(dev_traj_ids), n_dev_target, Split.DEV, dev_tool_cap)

    train_tool_counts = Counter(_primary_tool_name(s) for s in train_samples)
    train_cat_counts = Counter(str((s.metadata or {}).get("category") or "unknown") for s in train_samples)
    train_arg_counts = Counter(_primary_arg_count(s) for s in train_samples)

    stats = {
        "n_trajectories_total": len(traj_ids),
        "n_train": len(train_samples),
        "n_dev": len(dev_samples),
        "train_multihop": sum(1 for s in train_samples if _is_multihop_agent_sample(s)),
        "dev_multihop": sum(1 for s in dev_samples if _is_multihop_agent_sample(s)),
        "unique_tools": len(train_tool_counts),
        "unique_categories": len(train_cat_counts),
        "max_per_tool_cap": max_per_tool,
        "max_tool_count_observed": max(train_tool_counts.values()) if train_tool_counts else 0,
        "top_10_tools": dict(train_tool_counts.most_common(10)),
        "train_by_category": dict(train_cat_counts.most_common(15)),
        "train_by_arg_count": dict(train_arg_counts),
        "train_by_config": dict(
            Counter(str((s.metadata or {}).get("agent_config", "local")) for s in train_samples)
        ),
    }
    return train_samples, dev_samples, stats


def _iter_v5_source_rows(
    source: str,
    split: str,
    local_dir: Optional[Path],
    hf_dataset_id: str = "convoicon/spancall",
    hf_config: str = "v5_train",
    token: Optional[str] = None,
) -> Iterable[Dict[str, Any]]:
    if local_dir is not None:
        cand = local_dir / f"{source}_{split}.jsonl"
        if cand.is_file():
            with cand.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)
            return
    from datasets import load_dataset

    ds = load_dataset(hf_dataset_id, name=hf_config, split=f"{source}_{split}", token=token)
    for row in ds:
        if "json" in row and isinstance(row["json"], str):
            yield json.loads(row["json"])
        else:
            yield hf_row_to_sample_dict(dict(row))


def build_replay_splits(
    *,
    n_train_per_source: int = 675,
    n_dev_per_source: int = 150,
    local_v5_dir: Optional[Path] = None,
    hf_dataset_id: str = "convoicon/spancall",
    hf_config: str = "v5_train",
    include_true_negatives: bool = False,
    token: Optional[str] = None,
    seed: int = 42,
) -> Tuple[List[UnifiedSample], List[UnifiedSample], Dict[str, Any]]:
    """Sample balanced Hermes + xLAM replay buffer strictly from ``v5_train``."""
    rng = random.Random(seed)
    train_out: List[UnifiedSample] = []
    dev_out: List[UnifiedSample] = []
    counts: Dict[str, int] = {}

    for src in ("hermes", "xlam"):
        for split_name, target, bucket, split_enum in (
            ("train", n_train_per_source, train_out, Split.TRAIN),
            ("dev", n_dev_per_source, dev_out, Split.DEV),
        ):
            pool: List[UnifiedSample] = []
            for raw in _iter_v5_source_rows(
                src, split_name, local_v5_dir, hf_dataset_id, hf_config, token=token
            ):
                s = UnifiedSample.from_dict(raw)
                is_pos_f = s.stratum == Stratum.F and len(s.ground_truth_calls) == 1
                is_neg_0 = include_true_negatives and len(s.ground_truth_calls) == 0
                if not (is_pos_f or is_neg_0):
                    continue
                s.split = split_enum
                pool.append(s)
            rng.shuffle(pool)
            chosen = pool[:target]
            bucket.extend(chosen)
            counts[f"{src}_{split_name}"] = len(chosen)

    rng.shuffle(train_out)
    rng.shuffle(dev_out)
    return train_out, dev_out, counts


def build_continual_mix(
    *,
    out_dir: Path,
    decidebench_examples_path: Optional[Path] = None,
    decidebench_test_path: Optional[Path] = None,
    local_v5_dir: Optional[Path] = None,
    agent_traces_local: Optional[Path] = None,
    hf_dataset_id: str = "convoicon/spancall",
    hf_config: str = "v5_train",
    n_decide: int = 600,
    n_agent: int = 1050,
    n_replay_per_source: int = 675,
    n_dev_agent: int = 200,
    n_dev_replay_per_source: int = 150,
    max_per_tool: int = 80,
    stream_limit_per_config: int = 2000,
    include_true_negatives: bool = False,
    token: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build the full <= 3,000-sample v5 continual-training dataset and manifest."""
    total_cap = n_decide + n_agent + 2 * n_replay_per_source
    if total_cap > 3000:
        raise ValueError(f"Requested train budget {total_cap} exceeds hard cap of 3,000 samples.")

    examples = _load_decidebench_jsonl(decidebench_examples_path, "examples.jsonl", token=token)
    decide_train, decide_dev, decide_stats = build_decidebench_splits(
        examples,
        n_train_target=n_decide,
        seed=seed,
    )

    agent_train, agent_dev, agent_stats = build_agent_trace_splits(
        n_train_target=n_agent,
        n_dev_target=n_dev_agent,
        max_per_tool=max_per_tool,
        local_jsonl=agent_traces_local,
        stream_limit_per_config=stream_limit_per_config,
        seed=seed,
    )

    replay_train, replay_dev, replay_stats = build_replay_splits(
        n_train_per_source=n_replay_per_source,
        n_dev_per_source=n_dev_replay_per_source,
        local_v5_dir=local_v5_dir,
        hf_dataset_id=hf_dataset_id,
        hf_config=hf_config,
        include_true_negatives=include_true_negatives,
        token=token,
        seed=seed,
    )

    # Leak audit against DecideBench test.jsonl (when available locally)
    leak_checked = False
    if decidebench_test_path is not None and decidebench_test_path.is_file():
        test_items = _load_decidebench_jsonl(decidebench_test_path, "test.jsonl", token=token)
        test_ids = {str(x["id"]) for x in test_items}
        test_states = {str(x["state"]).strip() for x in test_items}
        for s in decide_train + decide_dev:
            orig_id = str((s.metadata or {}).get("decidebench_id", ""))
            if orig_id in test_ids or s.utterance.strip() in test_states:
                raise RuntimeError(f"DecideBench test.jsonl leakage detected on {orig_id}!")
        leak_checked = True

    rng = random.Random(seed)
    all_train = list(decide_train) + list(agent_train) + list(replay_train)
    rng.shuffle(all_train)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "train": (out_dir / "train.jsonl", all_train),
        "dev_decide_unseen": (out_dir / "dev_decide_unseen.jsonl", decide_dev),
        "dev_agent": (out_dir / "dev_agent.jsonl", agent_dev),
        "dev_replay": (out_dir / "dev_replay.jsonl", replay_dev),
    }
    sha_map: Dict[str, str] = {}
    for name, (fpath, rows) in files.items():
        _write_samples(fpath, rows)
        sha_map[name] = _sha256_file(fpath)

    manifest = {
        "version": "v5_continual_3k",
        "replay_hf_dataset": f"{hf_dataset_id}/{hf_config}",
        "include_true_negatives": bool(include_true_negatives),
        "seed": seed,
        "template_stamp": template_fingerprint(),
        "train_total": len(all_train),
        "train_cap": 3000,
        "decidebench_test_leak_checked": leak_checked,
        "slices": {
            "decidebench": decide_stats,
            "agent_traces": agent_stats,
            "replay": replay_stats,
        },
        "sha256": sha_map,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build <=3k continual-training mix for SpanCall v5")
    p.add_argument("--out-dir", type=Path, default=Path("data/processed_v5_continual"))
    p.add_argument(
        "--decidebench-examples",
        type=Path,
        default=Path("data/decidebench/data/v2/examples.jsonl"),
    )
    p.add_argument(
        "--decidebench-test",
        type=Path,
        default=Path("data/decidebench/data/v2/test.jsonl"),
    )
    p.add_argument("--local-v5-dir", type=Path, default=Path("data/processed_v5"))
    p.add_argument("--agent-traces-local", type=Path, default=None)
    p.add_argument("--hf-dataset-id", type=str, default="convoicon/spancall")
    p.add_argument("--hf-config", type=str, default="v5_train")
    p.add_argument("--n-decide", type=int, default=600)
    p.add_argument("--n-agent", type=int, default=1050)
    p.add_argument("--n-replay-per-source", type=int, default=675)
    p.add_argument("--n-dev-agent", type=int, default=200)
    p.add_argument("--n-dev-replay-per-source", type=int, default=150)
    p.add_argument("--max-per-tool", type=int, default=80)
    p.add_argument("--stream-limit-per-config", type=int, default=2000)
    p.add_argument("--include-true-negatives", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    manifest = build_continual_mix(
        out_dir=args.out_dir,
        decidebench_examples_path=args.decidebench_examples,
        decidebench_test_path=args.decidebench_test,
        local_v5_dir=args.local_v5_dir,
        agent_traces_local=args.agent_traces_local,
        hf_dataset_id=args.hf_dataset_id,
        hf_config=args.hf_config,
        n_decide=args.n_decide,
        n_agent=args.n_agent,
        n_replay_per_source=args.n_replay_per_source,
        n_dev_agent=args.n_dev_agent,
        n_dev_replay_per_source=args.n_dev_replay_per_source,
        max_per_tool=args.max_per_tool,
        stream_limit_per_config=args.stream_limit_per_config,
        include_true_negatives=args.include_true_negatives,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
