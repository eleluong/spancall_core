#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_continual_external_eval.ipynb``.

Dedicated fair external-benchmark notebook for **SpanCall v5 Continual**
checkpoints (``convoicon/spancall-lean-v5-continual-modernbert-8k`` &
``convoicon/spancall-lean-v5-continual-ultrabert-32k``) across DecideBench v2,
BFCL v3 (standalone + LLM baselines + combined ``router`` / ``router_schema``),
and τ²-bench (multi-seed), writing to isolated
``results/v5_continual_external_eval/`` outputs.

Usage::

    python scripts/notebooks/build_v5_continual_external_eval_notebook.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.notebooks._notebook_guard import guard_code_cells
from scripts.notebooks.build_v5_external_eval_notebook import CELLS as BASE_CELLS


_REPLACEMENTS = [
    (
        "# SpanCall **v5** — External Benchmarks Suite (`DecideBench v2` · `BFCL v3` · `τ²-bench`)",
        "# SpanCall **v5 Continual** — External Benchmarks Suite (`DecideBench v2` · `BFCL v3` · `τ²-bench`)",
    ),
    (
        "Canonical **SpanCall v5** external evaluation notebook",
        "Dedicated **SpanCall v5 Continual** fair external evaluation notebook (identical protocol to `spancall_v5_external_eval.ipynb`)",
    ),
    (
        'GIT_BRANCH   = "main"',
        'GIT_BRANCH   = "feat/v5_continual_decide_agent"',
    ),
    (
        "## 1. Configure v5 Checkpoints & External Benchmark Toggles",
        "## 1. Configure v5 Continual Checkpoints & External Benchmark Toggles",
    ),
    (
        '"slug": "v5_modernbert_8k"',
        '"slug": "v5_continual_modernbert_8k"',
    ),
    (
        '"source": "convoicon/spancall-lean-v5-modernbert-8k"',
        '"source": "convoicon/spancall-lean-v5-continual-modernbert-8k"',
    ),
    (
        '"slug": "v5_ultrabert_32k"',
        '"slug": "v5_continual_ultrabert_32k"',
    ),
    (
        '"source": "convoicon/spancall-lean-v5-ultrabert-32k"',
        '"source": "convoicon/spancall-lean-v5-continual-ultrabert-32k"',
    ),
    (
        'RESULTS_DIR = Path(PROJECT_ROOT) / "results" / "v5_external_eval"',
        'RESULTS_DIR = Path(PROJECT_ROOT) / "results" / "v5_continual_external_eval"',
    ),
    (
        'RUN_BFCL_LLMS = True',
        'RUN_BFCL_LLMS = False  # Reuses cached base v5 LLM preds if present; flip True to run fresh LLM calls',
    ),
    (
        '            p = bfcl_out / f"preds_{lslug}_{cat}.jsonl"\n            if p.is_file():',
        '            _shared_bfcl = Path(PROJECT_ROOT) / "results" / "v5_external_eval" / "bfcl_v3"\n            p = bfcl_out / f"preds_{lslug}_{cat}.jsonl"\n            if not p.is_file():\n                p = _shared_bfcl / f"preds_{lslug}_{cat}.jsonl"\n            if p.is_file():',
    ),
    (
        'bundle_path = RESULTS_DIR / "v5_external_eval_pull.tar.gz"',
        'bundle_path = RESULTS_DIR / "v5_continual_external_eval_pull.tar.gz"',
    ),
]


def build_cells() -> List[Dict[str, Any]]:
    cells = copy.deepcopy(BASE_CELLS)
    for cell in cells:
        joined = "".join(cell["source"])
        for old, new in _REPLACEMENTS:
            joined = joined.replace(old, new)
        cell["source"] = [line + "\n" for line in joined.rstrip("\n").splitlines()]
    return cells


def main() -> int:
    cells = build_cells()
    guard_code_cells(cells)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_continual_external_eval.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
