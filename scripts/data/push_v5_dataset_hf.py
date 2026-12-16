#!/usr/bin/env python3
"""Push SpanCall v5 splits to Hugging Face as separated ``v5_train`` and ``v5_eval`` Parquet configs.

Separating ``v5_train`` (``train``, ``dev``, ``calib``) and ``v5_eval`` (``eval``,
``test_ood_schema``) keeps held-out test splits physically isolated from training
runs while preserving ``v5_manifest.json`` provenance on the Hub.

Usage::

    python scripts/data/push_v5_dataset_hf.py \
        --data-dir data/processed_v5 \
        --repo-id convoicon/spancall
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.data.push_v4_dataset_hf import _load_dotenv_hf_token, _stream_jsonl_to_parquet
from scripts.eval.verify_paper_claims import verify_manifest_integrity

DEFAULT_SOURCES: Tuple[str, ...] = ("hermes", "xlam")
TRAIN_SPLITS: Tuple[str, ...] = ("train", "dev", "calib")
EVAL_SPLITS: Tuple[str, ...] = ("eval", "test_ood_schema")


def _push_config(
    *,
    data_root: Path,
    repo_id: str,
    config_name: str,
    sources: Sequence[str],
    splits: Sequence[str],
    batch_size: int,
    private: bool,
    dry_run: bool,
    token: Optional[str],
) -> None:
    from datasets import DatasetDict, load_dataset
    from huggingface_hub import HfApi

    print(f"\n=== Preparing HF config `{config_name}` ({list(splits)}) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"spancall_{config_name}_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        data_files: Dict[str, str] = {}
        total_rows = 0
        total_pq_mb = 0.0
        for src in sources:
            for sp in splits:
                p = data_root / f"{src}_{sp}.jsonl"
                if not p.is_file():
                    raise SystemExit(f"Expected split file missing: {p}")
                split_key = f"{src}_{sp}"
                pq_path = tmp_root / f"{split_key}.parquet"
                n = _stream_jsonl_to_parquet(p, pq_path, batch_size=batch_size)
                if n == 0 or not pq_path.is_file():
                    raise SystemExit(f"Split file is empty: {p}")
                data_files[split_key] = str(pq_path)
                total_rows += n
                pq_mb = pq_path.stat().st_size / 1024**2
                total_pq_mb += pq_mb
                print(
                    f"  [{split_key:<28}] rows={n:>7d} | "
                    f"jsonl={p.stat().st_size / 1024**2:6.1f} MB -> parquet={pq_mb:5.1f} MB",
                    flush=True,
                )

        print(
            f"Config `{config_name}`: {len(data_files)} splits, {total_rows:,} rows "
            f"(total parquet={total_pq_mb:.1f} MB).",
            flush=True,
        )
        if dry_run:
            print(f"[dry-run] Skipping upload of `{config_name}`.", flush=True)
            return

        ds_dict: DatasetDict = load_dataset("parquet", data_files=data_files)
        ds_dict.push_to_hub(
            repo_id=repo_id,
            config_name=config_name,
            private=private,
            token=token,
        )

        api = HfApi(token=token)
        for meta_name in ("v5_manifest.json", "prepare_report.json", "template_stamp.json"):
            meta_path = data_root / meta_name
            if meta_path.is_file():
                api.upload_file(
                    path_or_fileobj=str(meta_path),
                    path_in_repo=f"{config_name}/{meta_name}",
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"Upload {config_name}/{meta_name}",
                )
        print(f"Uploaded `{repo_id}` config `{config_name}`.", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Push SpanCall v5 splits to HF Hub as separate v5_train and v5_eval configs."
    )
    ap.add_argument("--data-dir", default="data/processed_v5")
    ap.add_argument("--repo-id", default="convoicon/spancall")
    ap.add_argument("--train-config-name", default="v5_train")
    ap.add_argument("--eval-config-name", default="v5_eval")
    ap.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES))
    ap.add_argument("--batch-size", type=int, default=5000)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    data_root = Path(args.data_dir)
    if not data_root.is_dir():
        raise SystemExit(f"Data directory not found: {data_root}")

    # Enforce v5 manifest & contamination gate integrity before uploading.
    manifest_errors = verify_manifest_integrity(data_root / "v5_manifest.json")
    if manifest_errors:
        raise SystemExit(f"Refusing to upload invalid v5 dataset: {manifest_errors}")

    token = _load_dotenv_hf_token()
    if not args.dry_run and not token:
        print(
            "[push_v5_dataset_hf] No HF_TOKEN in env/.env; relying on cached HF login.",
            flush=True,
        )

    _push_config(
        data_root=data_root,
        repo_id=args.repo_id,
        config_name=args.train_config_name,
        sources=args.sources,
        splits=TRAIN_SPLITS,
        batch_size=args.batch_size,
        private=args.private,
        dry_run=args.dry_run,
        token=token,
    )
    _push_config(
        data_root=data_root,
        repo_id=args.repo_id,
        config_name=args.eval_config_name,
        sources=args.sources,
        splits=EVAL_SPLITS,
        batch_size=args.batch_size,
        private=args.private,
        dry_run=args.dry_run,
        token=token,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
