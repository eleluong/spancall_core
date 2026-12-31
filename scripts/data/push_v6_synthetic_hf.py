#!/usr/bin/env python3
"""Upload verified SpanCall v6 offline synthetic pool to a dedicated HF dataset repo.

Leaves ``convoicon/spancall`` (``v5_train`` / ``v5_eval`` / ``v5_manifest.json``)
completely untouched by pushing strictly to ``convoicon/spancall-v6-synthetic``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spancall.v6.synthetic import load_dotenv_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Push SpanCall v6 offline synthetic data to HF Hub")
    parser.add_argument("--data-dir", default="data/v6_synthetic_30pct")
    parser.add_argument("--repo-id", default="convoicon/spancall-v6-synthetic")
    parser.add_argument("--subdir", default="v6_synthetic_30pct")
    parser.add_argument("--private", action="store_true", help="Create private dataset repo")
    args = parser.parse_args()

    load_dotenv_file(".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_TOKEN")
    if not token:
        raise RuntimeError("Missing HF_TOKEN / HUGGING_FACE_TOKEN in environment or .env")

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "v6_synthetic_manifest.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["spec_version"] == "v6_synthetic"
    assert manifest["contamination_gate"]["status"] == "PASS"

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=bool(args.private),
        exist_ok=True,
    )

    files_to_upload = [
        "v6_synthetic_manifest.json",
        "v6_synth_train.jsonl",
        "v6_synth_dev_audit.jsonl",
    ]
    for fname in files_to_upload:
        local_p = data_dir / fname
        assert local_p.is_file(), f"Missing {local_p}"
        remote_p = f"{args.subdir}/{fname}" if args.subdir else fname
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_p,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=f"Upload SpanCall v6 offline synthetic ({args.subdir}/{fname})",
        )
        print(f"Uploaded {local_p} -> {args.repo_id}/{remote_p}")


if __name__ == "__main__":
    main()
