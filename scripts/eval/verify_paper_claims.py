#!/usr/bin/env python3
"""Verify that exported v5 results and v5_manifest.json are consistent and free of unbacked claims."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_integrity(manifest_path: Path) -> List[str]:
    errors: List[str] = []
    if not manifest_path.is_file():
        return [f"Missing manifest: {manifest_path}"]
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("spec_version") != "v5":
        errors.append(f"Expected spec_version='v5', got {data.get('spec_version')!r}")
    for src, gate in (data.get("contamination_gate") or {}).items():
        if gate.get("status") != "PASS":
            errors.append(f"Contamination gate failed for source={src!r}: {gate}")
    base_dir = manifest_path.parent
    for key, info in (data.get("files") or {}).items():
        fpath = base_dir / str(info.get("path", ""))
        if not fpath.is_file():
            errors.append(f"Missing split file for {key}: {fpath}")
            continue
        actual = _sha256(fpath)
        if actual != info.get("sha256"):
            errors.append(f"SHA-256 mismatch for {key}: expected {info.get('sha256')}, got {actual}")
    return errors


def verify_results_export(results_path: Path) -> List[str]:
    errors: List[str] = []
    if not results_path.is_file():
        return [f"Missing results export: {results_path}"]
    data: Dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    for comp_name, comp in (data.get("comparisons") or {}).items():
        for req_field in ("diff", "ci_lo", "ci_hi", "p_two_sided"):
            if req_field not in comp:
                errors.append(f"Comparison {comp_name!r} missing required stat field {req_field!r}")
    return errors


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify SpanCall v5 manifest & paper result exports.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=None)
    args = ap.parse_args(argv)

    errors = verify_manifest_integrity(args.manifest)
    if args.results is not None:
        errors.extend(verify_results_export(args.results))

    if errors:
        for e in errors:
            print(f"[verify_paper_claims] ERROR: {e}", file=sys.stderr)
        return 1
    print("[verify_paper_claims] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
