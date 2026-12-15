#!/usr/bin/env python3
"""Push locally prepared SpanCall v4 splits to Hugging Face as a transparent Parquet config.

Streams each ``{src}_{split}.jsonl`` from ``--data-dir`` (default: ``data/processed_v4``)
into Zstd-compressed Parquet files with explicit, Dataset Viewer–friendly columns
(``sample_id``, ``source_dataset``, ``split``, ``stratum``, ``n_calls``, ``n_tools``,
``tool_names``, ``gt_tool_names``, ``utterance``, ``current_time_iso``,
``recent_context``, ``tools_json``, ``ground_truth_calls_json``, ``target_spans_json``,
``metadata_json``), loads them as a memory-mapped Arrow ``DatasetDict``, and pushes
under ``--config-name v4`` of ``--repo-id convoicon/spancall`` so training notebooks can
pull natively via::

    from datasets import load_dataset
    from spancall.data.schema import UnifiedSample

    ds = load_dataset("convoicon/spancall", "v4", split="hermes_train")
    sample = UnifiedSample.from_hf_row(ds[0])

Usage::

    python scripts/data/push_v4_dataset_hf.py \
        --data-dir data/processed_v3_3 \
        --repo-id convoicon/spancall \
        --config-name v4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


DEFAULT_SOURCES = ("hermes", "xlam")
DEFAULT_SPLITS = (
    "train",
    "dev",
    "calib",
    "eval",
    "test_ood_schema",
    "test_ood_para",
    "test_adversarial",
)


def _load_dotenv_hf_token() -> Optional[str]:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val and val.strip():
            return val.strip()
    env_path = _ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                v = v.strip().strip('"').strip("'")
                if v:
                    return v
    return None


def _stream_jsonl_to_parquet(src_path: Path, dst_path: Path, batch_size: int = 5000) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    recent_row_type = pa.struct(
        [
            ("key", pa.string()),
            ("value", pa.large_string()),
            ("source", pa.string()),
        ]
    )
    schema = pa.schema(
        [
            ("sample_id", pa.string()),
            ("source_dataset", pa.string()),
            ("split", pa.string()),
            ("stratum", pa.string()),
            ("n_calls", pa.int32()),
            ("n_tools", pa.int32()),
            ("tool_names", pa.list_(pa.string())),
            ("gt_tool_names", pa.list_(pa.string())),
            ("utterance", pa.large_string()),
            ("current_time_iso", pa.string()),
            ("recent_context", pa.list_(recent_row_type)),
            ("tools_json", pa.large_string()),
            ("ground_truth_calls_json", pa.large_string()),
            ("target_spans_json", pa.large_string()),
            ("metadata_json", pa.large_string()),
        ]
    )

    sample_ids: List[str] = []
    source_datasets: List[str] = []
    splits: List[str] = []
    strata: List[str] = []
    n_calls_list: List[int] = []
    n_tools_list: List[int] = []
    tool_names_list: List[List[str]] = []
    gt_tool_names_list: List[List[str]] = []
    utterances: List[str] = []
    current_times: List[Optional[str]] = []
    recent_contexts: List[List[Dict[str, str]]] = []
    tools_jsons: List[str] = []
    gt_calls_jsons: List[str] = []
    target_spans_jsons: List[str] = []
    metadata_jsons: List[str] = []
    total = 0

    writer: Optional[pq.ParquetWriter] = None

    def _flush() -> None:
        nonlocal writer
        if not sample_ids:
            return
        if writer is None:
            writer = pq.ParquetWriter(str(dst_path), schema, compression="zstd")
        batch = pa.RecordBatch.from_arrays(
            [
                pa.array(sample_ids, type=pa.string()),
                pa.array(source_datasets, type=pa.string()),
                pa.array(splits, type=pa.string()),
                pa.array(strata, type=pa.string()),
                pa.array(n_calls_list, type=pa.int32()),
                pa.array(n_tools_list, type=pa.int32()),
                pa.array(tool_names_list, type=pa.list_(pa.string())),
                pa.array(gt_tool_names_list, type=pa.list_(pa.string())),
                pa.array(utterances, type=pa.large_string()),
                pa.array(current_times, type=pa.string()),
                pa.array(recent_contexts, type=pa.list_(recent_row_type)),
                pa.array(tools_jsons, type=pa.large_string()),
                pa.array(gt_calls_jsons, type=pa.large_string()),
                pa.array(target_spans_jsons, type=pa.large_string()),
                pa.array(metadata_jsons, type=pa.large_string()),
            ],
            schema=schema,
        )
        writer.write_batch(batch)
        sample_ids.clear()
        source_datasets.clear()
        splits.clear()
        strata.clear()
        n_calls_list.clear()
        n_tools_list.clear()
        tool_names_list.clear()
        gt_tool_names_list.clear()
        utterances.clear()
        current_times.clear()
        recent_contexts.clear()
        tools_jsons.clear()
        gt_calls_jsons.clear()
        target_spans_jsons.clear()
        metadata_jsons.clear()

    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            obj: Dict[str, Any] = json.loads(raw)
            tools = obj.get("tools") or []
            calls = obj.get("ground_truth_calls") or []
            rc_raw = obj.get("recent_context") or []
            rc_rows = [
                {
                    "key": str(r.get("key") or ""),
                    "value": str(r.get("value") if r.get("value") is not None else ""),
                    "source": str(r.get("source") or "recent"),
                }
                for r in rc_raw
                if isinstance(r, dict)
            ]
            cur_time = obj.get("current_time_iso")
            sample_ids.append(str(obj.get("sample_id") or ""))
            source_datasets.append(str(obj.get("source_dataset") or ""))
            splits.append(str(obj.get("split") or ""))
            strata.append(str(obj.get("stratum") or ""))
            n_calls_list.append(int(len(calls)))
            n_tools_list.append(int(len(tools)))
            tool_names_list.append([str(t.get("name") or "") for t in tools if isinstance(t, dict)])
            gt_tool_names_list.append(
                [str(c.get("tool_name") or "") for c in calls if isinstance(c, dict)]
            )
            utterances.append(str(obj.get("utterance") or ""))
            current_times.append(str(cur_time) if cur_time is not None else None)
            recent_contexts.append(rc_rows)
            tools_jsons.append(json.dumps(tools, ensure_ascii=False))
            gt_calls_jsons.append(json.dumps(calls, ensure_ascii=False))
            target_spans_jsons.append(json.dumps(obj.get("target_spans") or {}, ensure_ascii=False))
            metadata_jsons.append(json.dumps(obj.get("metadata") or {}, ensure_ascii=False))
            total += 1
            if len(sample_ids) >= batch_size:
                _flush()

    _flush()
    if writer is not None:
        writer.close()
    return total


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Push processed_v4 JSONLs to HF Hub as a native Parquet config."
    )
    ap.add_argument("--data-dir", default="data/processed_v4")
    ap.add_argument("--repo-id", default="convoicon/spancall")
    ap.add_argument("--config-name", default="v4")
    ap.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES))
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    ap.add_argument("--batch-size", type=int, default=5000)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow pushing even if one or more --sources have no local splits (otherwise aborts to avoid overwriting Hub splits).",
    )
    args = ap.parse_args(argv)

    from datasets import DatasetDict, load_dataset
    from huggingface_hub import HfApi

    data_root = Path(args.data_dir)
    if not data_root.is_dir():
        raise SystemExit(f"Data directory not found: {data_root}")

    with tempfile.TemporaryDirectory(prefix="spancall_v4_parquet_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        data_files: Dict[str, str] = {}
        total_rows = 0
        total_pq_mb = 0.0
        for src in args.sources:
            for sp in args.splits:
                p = data_root / f"{src}_{sp}.jsonl"
                if not p.is_file():
                    continue
                split_key = f"{src}_{sp}"
                pq_path = tmp_root / f"{split_key}.parquet"
                n = _stream_jsonl_to_parquet(p, pq_path, batch_size=args.batch_size)
                if n == 0 or not pq_path.is_file():
                    continue
                data_files[split_key] = str(pq_path)
                total_rows += n
                pq_mb = pq_path.stat().st_size / 1024**2
                total_pq_mb += pq_mb
                print(
                    f"  [{split_key:<38}] rows={n:>7d} | "
                    f"jsonl={p.stat().st_size / 1024**2:7.1f} MB -> parquet={pq_mb:6.1f} MB",
                    flush=True,
                )

        if not data_files:
            raise SystemExit(f"No non-empty JSONL splits found in {data_root}")

        missing_sources = [
            src for src in args.sources if not any(k.startswith(f"{src}_") for k in data_files)
        ]
        if missing_sources and not args.allow_partial:
            raise SystemExit(
                f"Refusing to overwrite HF config `{args.config_name}` with missing source(s): "
                f"{missing_sources}. Copy/link their JSONLs into {data_root} first, or pass --allow-partial."
            )

        print(
            f"\nConverted {len(data_files)} splits, {total_rows:,} rows "
            f"(total parquet={total_pq_mb:.1f} MB).",
            flush=True,
        )
        if args.dry_run:
            print("Dry run complete; skipping upload.")
            return 0

        ds_dict: DatasetDict = load_dataset("parquet", data_files=data_files)
        token = _load_dotenv_hf_token()
        ds_dict.push_to_hub(
            repo_id=args.repo_id,
            config_name=args.config_name,
            private=args.private,
            token=token,
        )

        # Also upload prepare_report.json & template_stamp.json under v4/ for provenance.
        api = HfApi(token=token)
        for meta_name in ("prepare_report.json", "template_stamp.json"):
            meta_path = data_root / meta_name
            if meta_path.is_file():
                api.upload_file(
                    path_or_fileobj=str(meta_path),
                    path_in_repo=f"{args.config_name}/{meta_name}",
                    repo_id=args.repo_id,
                    repo_type="dataset",
                )
                print(
                    f"Uploaded metadata -> {args.repo_id}/{args.config_name}/{meta_name}",
                    flush=True,
                )

    print(
        f"\nPushed native Parquet config `{args.config_name}` -> https://huggingface.co/datasets/{args.repo_id}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
