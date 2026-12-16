#!/usr/bin/env python3
"""CLI entrypoint for dataset ingestion, alignment, augmentation, mixing, and
JSONL emission into the 7 canonical SpanCall splits.

Pipeline (docs/architecture.md §4):

1. Read ``data.sources`` from the YAML config — one entry per data source.
2. For each ``hermes`` source entry, instantiate :class:`HermesLoader` per
   configured dataset config ("setup") and ingest into ``UnifiedSample``.
3. Reverse-align every GT argument -> ``target_spans`` + stratum F/A + H4
   reasons (:class:`ReverseAligner`).
4. Augment (deterministic, seed-fixed): shuffling, paraphrase, swaps +
   distractors, R7 adversarial rows (:class:`DataAugmenter`).
5. Partition **schema-disjoint** into train/dev/calib/test_ood_schema (docs
   require zero-shot OOD-schema eval — mechanism §8.4, plan §2.3).
6. Finalize into the 7 canonical splits (:class:`DatasetMixer.finalize_splits`):
   train (55/20/10/15 mix) / dev / calib / test_id / test_ood_schema /
   test_ood_para / test_adversarial.
7. Write ``hermes_{train,dev,calib,eval,test_ood_schema,test_ood_para,
   test_adversarial}.jsonl`` + ``prepare_report.json`` under ``--output_dir``.

Example::

    python scripts/data/prepare_data.py --sources hermes --output_dir data/processed
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover

    def tqdm(it, **kwargs):  # type: ignore[misc]
        return it


# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from span_template.stamp import write_stamp
from spancall.data.align import ReverseAligner
from spancall.data.augment import DataAugmenter
from spancall.data.contamination import verify_no_contamination, write_v5_manifest
from spancall.data.mix import DatasetMixer
from spancall.data.partition import write_splits_jsonl
from spancall.data.schema import Split, Stratum, UnifiedSample
from spancall.data.sources import (
    HERMES_AGENT_TRACES_CONFIGS,
    HERMES_AGENT_TRACES_HUB_ID,
    HERMES_CONFIGS,
    HermesAgentTracesLoader,
    HermesLoader,
    XLAMLoader,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpanCall Data Preparation Pipeline")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config YAML"
    )
    parser.add_argument(
        "--sources", nargs="+", default=["hermes"], help="Data source names to ingest"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed",
        help="Output directory for unified JSONL",
    )
    parser.add_argument(
        "--skip_augment", action="store_true", help="Disable augmentation (natural-only pipeline)"
    )
    parser.add_argument(
        "--skip_mix", action="store_true", help="Disable the 55/20/10/15 stratified train mix"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the pipeline seed (default: config data.schema_split.seed)",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Optional deterministic fraction (0 < f <= 1.0) of ingested samples to keep BEFORE align/augment",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(8, min(12, os.cpu_count() or 8)),
        help="Parallel worker processes for reverse-alignment and augmentation (min 8 by default; pass 1 for sequential)",
    )
    return parser.parse_args(argv)


_WORKER_ALIGNER: Any = None


def _init_align_worker() -> None:
    global _WORKER_ALIGNER
    _WORKER_ALIGNER = ReverseAligner(
        fuzzy_matching=False,
        max_date_drift_days=14,
        align_json_mode_keys=True,
    )


def _align_chunk(chunk: List[UnifiedSample]) -> List[UnifiedSample]:
    return [_WORKER_ALIGNER.align(s) for s in chunk]


def _augment_chunk(
    task: Tuple[int, int, List[UnifiedSample]],
) -> Tuple[List[UnifiedSample], Dict[str, int]]:
    chunk_idx, base_seed, chunk = task
    augmenter = DataAugmenter(
        enable_shuffling=True,
        enable_paraphrase=True,
        enable_swaps=True,
        enable_distractors=True,
        enable_adversarial_markers=True,
        seed=base_seed + chunk_idx * 1009,
    )
    out: List[UnifiedSample] = []
    counts: Counter = Counter()
    for s in chunk:
        variants = augmenter.augment(s)
        counts.update(v.metadata.get("aug_type") for v in variants)
        out.extend(variants)
    return out, dict(counts)


def _pool_kwargs(workers: int) -> Dict[str, Any]:
    kw: Dict[str, Any] = {"max_workers": workers}
    if "fork" in multiprocessing.get_all_start_methods():
        kw["mp_context"] = multiprocessing.get_context("fork")
    return kw


def _chunks(items: List[Any], size: int) -> List[List[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _load_sources_from_yaml(config_path: str) -> List[Dict[str, object]]:
    with open(config_path, "r") as fh:
        data = yaml.safe_load(fh) or {}
    return (data.get("data") or {}).get("sources") or []


def ingest_hermes(source_cfg: Dict[str, object]) -> List[UnifiedSample]:
    """Ingest all configured hermes configs into UnifiedSample records."""
    hub_id = str(source_cfg.get("hub_id") or "NousResearch/hermes-function-calling-v1")
    local_path = source_cfg.get("local_path")
    limit = source_cfg.get("limit")
    configs = source_cfg.get("configs") or HERMES_CONFIGS
    if not isinstance(configs, list):
        raise TypeError(
            f"data.sources[hermes].configs must be a list, got {type(configs).__name__}"
        )

    out: List[UnifiedSample] = []
    for cfg_name in configs:
        loader = HermesLoader(
            data_path_or_hub_id=hub_id,
            config_name=str(cfg_name),
            local_path=str(local_path) if local_path else None,
            limit=int(limit) if limit else None,
        )
        samples = list(loader.load())
        out.extend(samples)
        print(
            f"[SpanCall Data] hermes/{cfg_name}: seen={loader.stats['rows_seen']} "
            f"yielded={loader.stats['rows_yielded']} "
            f"gt_calls={loader.stats['parsed_gt_calls']} "
            f"json_rows={loader.stats['json_mode_rows']} "
            f"dropped={loader.stats['dropped_no_gt'] + loader.stats['dropped_no_conversation'] + loader.stats['dropped_no_human_turn']}"
        )
    return out


def ingest_xlam(source_cfg: Dict[str, object]) -> List[UnifiedSample]:
    """Ingest Salesforce/xlam-function-calling-60k into UnifiedSample records."""
    hub_id = str(source_cfg.get("hub_id") or "Salesforce/xlam-function-calling-60k")
    local_path = source_cfg.get("local_path") or source_cfg.get("path")
    limit = source_cfg.get("limit")
    single_call_only = bool(source_cfg.get("single_call_only", True))
    loader = XLAMLoader(
        data_path_or_hub_id=hub_id,
        local_path=str(local_path) if local_path else None,
        limit=int(limit) if limit else None,
        single_call_only=single_call_only,
    )
    samples = list(loader.load())
    dropped = (
        loader.stats["dropped_multi_call"]
        + loader.stats["dropped_parse_error"]
        + loader.stats["dropped_empty_gt"]
        + loader.stats["dropped_empty_query"]
    )
    print(
        f"[SpanCall Data] xlam (single_call_only={single_call_only}): "
        f"seen={loader.stats['rows_seen']} yielded={loader.stats['rows_yielded']} "
        f"gt_calls={loader.stats['parsed_gt_calls']} "
        f"dropped_multi_call={loader.stats['dropped_multi_call']} total_dropped={dropped}"
    )
    return samples


def ingest_hermes_agent_traces(source_cfg: Dict[str, object]) -> List[UnifiedSample]:
    """Ingest lambda/hermes-agent-reasoning-traces (kimi / glm-5.1) into UnifiedSample records."""
    hub_id = str(source_cfg.get("hub_id") or HERMES_AGENT_TRACES_HUB_ID)
    local_path = source_cfg.get("local_path") or source_cfg.get("path")
    limit = source_cfg.get("limit")
    configs = source_cfg.get("configs") or HERMES_AGENT_TRACES_CONFIGS
    if isinstance(configs, str):
        configs = [configs]
    single_call_only = bool(source_cfg.get("single_call_only", True))
    unroll_turns = bool(source_cfg.get("unroll_turns", True))
    include_stop_turns = bool(source_cfg.get("include_stop_turns", True))
    max_rows_per_tool_output = int(source_cfg.get("max_rows_per_tool_output", 24))

    out: List[UnifiedSample] = []
    for cfg_name in configs:
        loader = HermesAgentTracesLoader(
            data_path_or_hub_id=hub_id,
            config_name=str(cfg_name),
            local_path=str(local_path) if local_path else None,
            limit=int(limit) if limit else None,
            single_call_only=single_call_only,
            unroll_turns=unroll_turns,
            include_stop_turns=include_stop_turns,
            max_rows_per_tool_output=max_rows_per_tool_output,
        )
        samples = list(loader.load())
        out.extend(samples)
        print(
            f"[SpanCall Data] hermes_agent_traces/{cfg_name}: seen={loader.stats['rows_seen']} "
            f"yielded={loader.stats['samples_yielded']} "
            f"tool_calls={loader.stats['tool_call_samples']} "
            f"stop_turns={loader.stats['stop_turn_samples']} "
            f"dropped_multi_call={loader.stats['dropped_multi_call']}"
        )
    return out


def _stratum_mix_from_yaml(cfg_yaml: Dict[str, Any]) -> Dict[str, float]:
    """Read v5 mix shares from ``data.stratum_mix`` (fold any legacy paraphrase_f into natural_f)."""
    mix = (cfg_yaml.get("data") or {}).get("stratum_mix") or {}
    nat = float(mix.get("natural_f", 0.55)) + float(mix.get("paraphrase_f", 0.20))
    return {
        "share_natural_f": nat,
        "share_paraphrase_f": 0.0,
        "share_swap_distractors": float(mix.get("swap_distractor_f", 0.10)),
        "share_abstention_a": float(mix.get("abstention_a", 0.15)),
    }


def build_report(
    splits: Dict[Split, List[UnifiedSample]],
    align_stats: Dict[str, int],
    aug_stats: Dict[str, int],
    pack_tools: int,
    seed: int,
) -> Dict[str, Any]:
    """Assemble a machine-readable prepare_report.json."""
    per_split: Dict[str, Any] = {}
    for sp, items in splits.items():
        n = len(items)
        per_split[sp.value] = {
            "count": n,
            "stratum_f": sum(1 for s in items if s.stratum == Stratum.F),
            "stratum_a": sum(1 for s in items if s.stratum == Stratum.A),
            "aug_types": dict(Counter(s.metadata.get("aug_type") for s in items)),
            "h4_reasons": dict(
                Counter(r for s in items for r in (s.metadata.get("h4_reasons") or {}).values())
            ),
        }
        # schema disjointness of the four schema-held-out splits (by schema key)
        if sp in (Split.TRAIN, Split.DEV, Split.CALIB, Split.TEST_OOD_SCHEMA):
            from spancall.data.partition import schema_key

            per_split[sp.value]["distinct_schemas"] = len({schema_key(s) for s in items})
    return {
        "pipeline": "load -> align -> augment -> schema_partition -> finalize",
        "pack_tools": pack_tools,
        "seed": seed,
        "align": align_stats,
        "augmentation": aug_stats,
        "splits": per_split,
    }


def _process_source(
    source_name: str,
    samples: List[UnifiedSample],
    *,
    cfg_yaml: Dict[str, Any],
    args: argparse.Namespace,
    group_by: str,
) -> Dict[str, Any]:
    """Run align -> augment -> partition -> finalize -> write for one source."""
    schema_split = (cfg_yaml.get("data") or {}).get("schema_split") or {}
    seed = args.seed if args.seed is not None else int(schema_split.get("seed", 42))
    pack_tools = int((cfg_yaml.get("data") or {}).get("pack_tools", 1))
    mix_kwargs = _stratum_mix_from_yaml(cfg_yaml)

    # ---- 1. reverse alignment ---------------------------------------------
    t_align = time.perf_counter()
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    print(
        f"[SpanCall Data] [{source_name}] Stage 1/5 align: {len(samples)} samples (workers={workers})...",
        flush=True,
    )
    if workers > 1 and len(samples) >= 256:
        chunk_size = max(64, min(256, len(samples) // (workers * 6) or 64))
        sample_chunks = _chunks(samples, chunk_size)
        aligned = []
        with ProcessPoolExecutor(initializer=_init_align_worker, **_pool_kwargs(workers)) as ex:
            for part in tqdm(
                ex.map(_align_chunk, sample_chunks),
                total=len(sample_chunks),
                desc=f"{source_name}:align ({workers}w)",
                unit="chunk",
            ):
                aligned.extend(part)
    else:
        aligner = ReverseAligner(
            fuzzy_matching=False,
            max_date_drift_days=14,
            align_json_mode_keys=True,
        )
        aligned = [aligner.align(s) for s in tqdm(samples, desc=f"{source_name}:align", unit="row")]
    print(
        f"[SpanCall Data] [{source_name}] Stage 1/5 align done in {time.perf_counter() - t_align:.1f}s",
        flush=True,
    )
    align_stats: Dict[str, Any] = {
        "total": len(aligned),
        "stratum_f": sum(1 for s in aligned if s.stratum == Stratum.F),
        "stratum_a": sum(1 for s in aligned if s.stratum == Stratum.A),
        "h4_ok": sum(
            1
            for s in aligned
            if all(r == "OK" for r in (s.metadata.get("h4_reasons") or {}).values())
        ),
        "h4_absent": sum(
            1 for s in aligned if "ABSENT" in (s.metadata.get("h4_reasons") or {}).values()
        ),
        "h4_off_window": sum(
            1 for s in aligned if "OFF_WINDOW" in (s.metadata.get("h4_reasons") or {}).values()
        ),
        "h4_ambiguous": sum(
            1 for s in aligned if "AMBIGUOUS" in (s.metadata.get("h4_reasons") or {}).values()
        ),
        "h4_needs_reasoning": sum(
            1 for s in aligned if "NEEDS_REASONING" in (s.metadata.get("h4_reasons") or {}).values()
        ),
    }
    f_share = align_stats["stratum_f"] / align_stats["total"] if align_stats["total"] else 0.0
    print(
        f"[SpanCall Data] [{source_name}] Aligned: F={align_stats['stratum_f']} "
        f"A={align_stats['stratum_a']} F_share={f_share:.3f} (E0 gate floor >= 0.50)"
    )

    per_config: Dict[str, Dict[str, int]] = {}
    for s in aligned:
        cfg = str(s.metadata.get("config") or "unknown")
        entry = per_config.setdefault(cfg, {"F": 0, "A": 0})
        entry[str(s.stratum.value)] = entry.get(str(s.stratum.value), 0) + 1
    align_stats["per_config"] = per_config
    print(f"[SpanCall Data] [{source_name}] Per-config F-share:")
    for cfg in sorted(per_config):
        f = per_config[cfg]["F"]
        a = per_config[cfg]["A"]
        share = f / (f + a) if (f + a) else 0.0
        flag = "PASS" if share >= 0.50 else "---"
        print(f"  {cfg:<28} F={f:>6} A={a:>6} F_share={share:.3f}  {flag}")

    # Stamp root_sample_id and deduplicate exact (normalized_utterance, gt_tools) pairs
    # (e.g. Hermes func_calling vs func_calling_singleturn duplicate conversations).
    deduped: List[UnifiedSample] = []
    seen_utt_tool: set[tuple[str, tuple[str, ...]]] = set()
    for s in aligned:
        s.metadata.setdefault("root_sample_id", s.sample_id)
        norm_u = (s.utterance or "").strip().lower()
        gt_t = tuple(sorted({c.tool_name for c in (s.ground_truth_calls or []) if c.tool_name}))
        key = (norm_u, gt_t)
        if norm_u and key in seen_utt_tool:
            continue
        if norm_u:
            seen_utt_tool.add(key)
        deduped.append(s)
    if len(deduped) < len(aligned):
        print(
            f"[SpanCall Data] [{source_name}] Deduplicated {len(aligned) - len(deduped)} "
            f"exact (utterance, gt_tool) duplicates ({len(aligned)} -> {len(deduped)})",
            flush=True,
        )
    aligned = deduped

    # ---- 2. schema-disjoint partition on unaugmented samples ----------------
    t_part = time.perf_counter()
    mixer = DatasetMixer(pack_tools=pack_tools, seed=seed, **mix_kwargs)
    schema_splits = mixer.partition_by_schema(
        aligned,
        test_schema_ratio=float(schema_split.get("test_ood_schema_ratio", 0.10)),
        calib_ratio=float(schema_split.get("calib_ratio", 0.05)),
        dev_ratio=float(schema_split.get("dev_ratio", 0.05)),
        seed=seed,
        group_by=group_by,
    )
    print(
        f"[SpanCall Data] [{source_name}] Stage 2/5 partition ({time.perf_counter() - t_part:.1f}s, group_by={group_by}): "
        + ", ".join(f"{k.value}={len(v)}" for k, v in schema_splits.items()),
        flush=True,
    )

    # ---- 3. finalize into 5 v5 splits (split BEFORE train-only augment) -----
    t_fin = time.perf_counter()
    augmenter_v5 = (
        DataAugmenter(
            enable_shuffling=True,
            enable_paraphrase=False,
            enable_swaps=True,
            enable_distractors=False,
            enable_adversarial_markers=False,
            seed=seed,
        )
        if not args.skip_augment
        else None
    )
    final = mixer.finalize_splits(
        schema_splits,
        train_mix=not args.skip_mix,
        augmenter=augmenter_v5,
        seed=seed,
        v5_mode=True,
    )
    # Remove any residual exact normalized utterance overlap between train and held-out splits
    # (e.g. generic conversational turns like "Thank you!" appearing across different conversations).
    train_utts = {
        (s.utterance or "").strip().lower()
        for s in final.get(Split.TRAIN, [])
        if (s.utterance or "").strip()
    }
    for sp in (Split.DEV, Split.CALIB, Split.TEST_ID, Split.TEST_OOD_SCHEMA):
        before = len(final.get(sp, []))
        final[sp] = [
            s for s in final.get(sp, [])
            if (s.utterance or "").strip().lower() not in train_utts
        ]
        dropped = before - len(final[sp])
        if dropped:
            print(
                f"[SpanCall Data] [{source_name}] Removed {dropped} train-overlapping utterance(s) from {sp.value}",
                flush=True,
            )
    aug_by_type = Counter(
        s.metadata.get("aug_type") for s in final.get(Split.TRAIN, []) if s.metadata.get("aug_type")
    )
    aug_stats: Dict[str, Any] = {
        "total_augmented": sum(aug_by_type.values()),
        "by_type": dict(aug_by_type),
    }
    print(
        f"[SpanCall Data] [{source_name}] Stage 3/5 finalize + train-only augment done in {time.perf_counter() - t_fin:.1f}s "
        f"(train_aug={aug_stats['by_type']}):",
        flush=True,
    )
    for sp in (Split.TRAIN, Split.DEV, Split.CALIB, Split.TEST_ID, Split.TEST_OOD_SCHEMA):
        n = len(final.get(sp, []))
        f_n = sum(1 for s in final.get(sp, []) if s.stratum == Stratum.F)
        print(f"  final/{sp.value:<18}: n={n:6d} F={f_n:6d} A={n - f_n:6d}", flush=True)

    # ---- 4. blocking contamination gate ------------------------------------
    gate_report = verify_no_contamination(final, source_name=source_name)
    print(
        f"[SpanCall Data] [{source_name}] Stage 4/5 contamination gate PASSED "
        f"(ood_args={gate_report['test_ood_schema_arg_breakdown']})",
        flush=True,
    )

    # ---- 5. write JSONL + report -------------------------------------------
    t_wr = time.perf_counter()
    paths = write_splits_jsonl(final, args.output_dir, prefix=source_name)
    report = build_report(final, align_stats, aug_stats, pack_tools, seed)
    report["source"] = source_name
    report["group_by"] = group_by
    report["contamination_gate"] = gate_report
    report["_written_paths"] = paths
    print(
        f"[SpanCall Data] [{source_name}] Stage 5/5 wrote {len(paths)} files in {time.perf_counter() - t_wr:.1f}s",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    source_cfgs = _load_sources_from_yaml(args.config)
    requested = [s.strip() for s in (args.sources or ["hermes"])]
    frac = float(getattr(args, "fraction", 1.0) or 1.0)

    with open(args.config, "r") as fh:
        cfg_yaml = yaml.safe_load(fh) or {}

    schema_split = (cfg_yaml.get("data") or {}).get("schema_split") or {}
    base_seed = args.seed if args.seed is not None else int(schema_split.get("seed", 42))

    ingestors = {
        "hermes": (ingest_hermes, "gt_tool"),
        "xlam": (ingest_xlam, "gt_tool"),
        "hermes_agent_traces": (ingest_hermes_agent_traces, "trajectory"),
    }

    reports: Dict[str, Any] = {}
    for src_name in requested:
        if src_name not in ingestors:
            print(f"[SpanCall Data] Unsupported source {src_name!r}; skipping.", file=sys.stderr)
            continue
        matched = [c for c in source_cfgs if isinstance(c, dict) and c.get("name") == src_name]
        if not matched:
            print(
                f"[SpanCall Data] No {src_name!r} source found in {args.config}; skipping.",
                file=sys.stderr,
            )
            continue
        ingest_fn, group_by = ingestors[src_name]
        t_ing = time.perf_counter()
        print(f"\n[SpanCall Data] === Source `{src_name}`: Stage 0/5 ingesting... ===", flush=True)
        samples: List[UnifiedSample] = []
        for cfg in matched:
            samples.extend(ingest_fn(cfg))
        raw_n = len(samples)
        if 0.0 < frac < 1.0 and samples:
            k = max(1, int(round(len(samples) * frac)))
            rng = random.Random(base_seed)
            indices = sorted(rng.sample(range(len(samples)), k))
            samples = [samples[i] for i in indices]
            print(
                f"[SpanCall Data] [{src_name}] Ingested {raw_n} -> subsampled to {len(samples)} "
                f"(fraction={frac}) in {time.perf_counter() - t_ing:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[SpanCall Data] [{src_name}] Ingested {len(samples)} UnifiedSample records "
                f"in {time.perf_counter() - t_ing:.1f}s",
                flush=True,
            )
        if not samples:
            continue
        reports[src_name] = _process_source(
            src_name,
            samples,
            cfg_yaml=cfg_yaml,
            args=args,
            group_by=group_by,
        )

    if not reports:
        print(
            f"[SpanCall Data] No configured sources produced data from {args.config}.",
            file=sys.stderr,
        )
        sys.exit(1)

    written_paths_by_source: Dict[str, Dict[str, str]] = {}
    gate_reports: Dict[str, Dict[str, Any]] = {}
    for src_name, rep in reports.items():
        if "_written_paths" in rep:
            written_paths_by_source[src_name] = rep.pop("_written_paths")
        if "contamination_gate" in rep:
            gate_reports[src_name] = rep["contamination_gate"]

    os.makedirs(args.output_dir, exist_ok=True)
    manifest_path = write_v5_manifest(
        args.output_dir,
        written_paths_by_source=written_paths_by_source,
        gate_reports=gate_reports,
        seed=base_seed,
    )
    print(f"[SpanCall Data] Manifest -> {manifest_path}")
    for src_name, rep in reports.items():
        if len(reports) == 1 and src_name == "hermes":
            continue
        src_report_path = os.path.join(args.output_dir, f"prepare_report_{src_name}.json")
        with open(src_report_path, "w") as fh:
            json.dump(rep, fh, indent=2, default=str)
        print(f"[SpanCall Data] Report -> {src_report_path}")

    if "hermes" in reports or len(reports) > 1:
        report_path = os.path.join(args.output_dir, "prepare_report.json")
        combined_report = (
            next(iter(reports.values())) if len(reports) == 1 else {"sources": reports}
        )
        with open(report_path, "w") as fh:
            json.dump(combined_report, fh, indent=2, default=str)
        print(f"[SpanCall Data] Report -> {report_path}")
    stamp_path = write_stamp(
        args.output_dir, extra={"pipeline": "prepare_data", "sources": list(reports)}
    )
    print(f"[SpanCall Data] Stamp -> {stamp_path}")
    print("[SpanCall Data] Done.")


if __name__ == "__main__":
    main()
