#!/usr/bin/env python3
"""Collect lightweight training & evaluation artifacts into one folder (no model weights).

Gathers JSONL predictions, training logs, markdown/JSON/CSV/LaTeX reports, and
run configs from ``--results-dir`` into a single clean directory (and optional
``.tar.gz`` archive) while skipping all model weights and large binaries
(``.pt``, ``.pth``, ``.bin``, ``.safetensors``, ``.ckpt``, ``.onnx``, archives).

Usage::

    python scripts/eval/collect_run_artifacts.py \\
        --results-dir results/v4_modernbert_8k \\
        --out-dir results/v4_modernbert_8k_pull \\
        --config configs/colab_v4_modernbert_8k.yaml \\
        --archive
"""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

_DUP_DOWNLOAD_RE = re.compile(r" \(\d+\)\.")

# Lightweight extensions worth pulling to local for analysis & reporting.
INCLUDE_EXTS = {
    ".jsonl",
    ".json",
    ".md",
    ".csv",
    ".tsv",
    ".tex",
    ".yaml",
    ".yml",
    ".txt",
    ".log",
}

# Explicit weight / binary extensions that must NEVER be copied.
EXCLUDE_EXTS = {
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".ckpt",
    ".onnx",
    ".h5",
    ".msgpack",
    ".tar",
    ".gz",
    ".zip",
    ".npy",
    ".npz",
}

# Tokenizer/vocab JSON blobs inside checkpoints are not needed for local eval analysis.
EXCLUDE_FILENAMES = {
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "optimizer.pt",
    "scheduler.pt",
}


def _should_copy(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.name.startswith(".") or path.name in EXCLUDE_FILENAMES:
        return False
    if _DUP_DOWNLOAD_RE.search(path.name):
        return False
    suffixes = {s.lower() for s in path.suffixes}
    if suffixes & EXCLUDE_EXTS:
        return False
    return path.suffix.lower() in INCLUDE_EXTS


def collect_artifacts(
    results_dir: Path,
    out_dir: Path,
    extra_files: Iterable[Path] = (),
    *,
    clean: bool = True,
    make_archive: bool = True,
) -> Tuple[List[Path], Optional[Path]]:
    """Copy all lightweight artifacts from ``results_dir`` into ``out_dir``."""
    results_dir = results_dir.resolve()
    out_dir = out_dir.resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results_dir does not exist: {results_dir}")

    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied: List[Path] = []
    for src in sorted(results_dir.rglob("*")):
        # Avoid recursing into out_dir if it sits inside results_dir.
        try:
            src.resolve().relative_to(out_dir)
            continue
        except ValueError:
            pass
        if not _should_copy(src):
            continue
        rel = src.relative_to(results_dir)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(dst)

    for extra in extra_files:
        ep = Path(extra)
        if _should_copy(ep):
            dst = out_dir / ep.name
            shutil.copy2(ep, dst)
            copied.append(dst)

    archive_path: Optional[Path] = None
    if make_archive:
        archive_path = out_dir.with_suffix(".tar.gz")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(out_dir, arcname=out_dir.name)

    return copied, archive_path


def _fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Collect lightweight run artifacts (jsonl, md, json, csv, tex, yaml) without model weights."
    )
    ap.add_argument("--results-dir", required=True, help="Source training/eval results directory.")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Destination folder (default: <results-dir>_pull).",
    )
    ap.add_argument(
        "--config",
        action="append",
        default=[],
        help="Optional extra config/log file(s) to include (repeatable).",
    )
    ap.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip writing the <out-dir>.tar.gz archive.",
    )
    ap.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not wipe --out-dir before copying.",
    )
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir).resolve()
    out_dir = (Path(args.out_dir) if args.out_dir else Path(f"{results_dir}_pull")).resolve()
    extras = [Path(p) for p in args.config if p]

    copied, archive_path = collect_artifacts(
        results_dir=results_dir,
        out_dir=out_dir,
        extra_files=extras,
        clean=not args.keep_existing,
        make_archive=not args.no_archive,
    )

    total_bytes = sum(p.stat().st_size for p in copied)
    print(f"[collect] Copied {len(copied)} files ({_fmt_mb(total_bytes)}) -> {out_dir}")
    for p in copied:
        rel = p.relative_to(out_dir)
        print(f"  - {rel} ({p.stat().st_size / 1024:.1f} KB)")
    if archive_path is not None:
        print(f"[collect] Archive ({_fmt_mb(archive_path.stat().st_size)}) -> {archive_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
