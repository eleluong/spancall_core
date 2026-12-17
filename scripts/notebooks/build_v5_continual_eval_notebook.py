#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_continual_eval.ipynb``.

Dedicated fair evaluation notebook for **SpanCall v5 Continual** checkpoints
(``convoicon/spancall-lean-v5-continual-modernbert-8k`` &
``convoicon/spancall-lean-v5-continual-ultrabert-32k``), mirroring the exact
``v5_eval`` protocol of ``spancall_v5_eval.ipynb`` while writing to isolated
``results/v5_continual_eval/`` outputs.

Usage::

    python scripts/notebooks/build_v5_continual_eval_notebook.py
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
from scripts.notebooks.build_v5_eval_notebook import CELLS as BASE_CELLS


_REPLACEMENTS = [
    (
        "# SpanCall **v5** — Fair Evaluation & LLM Comparison Suite",
        "# SpanCall **v5 Continual** — Fair Evaluation & LLM Comparison Suite",
    ),
    (
        "Canonical **SpanCall v5** evaluation notebook",
        "Dedicated **SpanCall v5 Continual** fair evaluation notebook (identical `v5_eval` protocol to `spancall_v5_eval.ipynb`)",
    ),
    (
        "Evaluates `convoicon/spancall-lean-v5-modernbert-8k` and `convoicon/spancall-lean-v5-ultrabert-32k`",
        "Evaluates `convoicon/spancall-lean-v5-continual-modernbert-8k` and `convoicon/spancall-lean-v5-continual-ultrabert-32k`",
    ),
    (
        'GIT_BRANCH   = "main"',
        'GIT_BRANCH   = "feat/v5_continual_decide_agent"',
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
        'RESULTS_DIR       = Path(PROJECT_ROOT) / "results" / "v5_eval"',
        'RESULTS_DIR       = Path(PROJECT_ROOT) / "results" / "v5_continual_eval"',
    ),
    (
        'bundle_path = RESULTS_DIR / "v5_eval_pull.tar.gz"',
        'bundle_path = RESULTS_DIR / "v5_continual_eval_pull.tar.gz"',
    ),
    (
        '    for sp, p in SUMMARY_FILES.items():\n        tar.add(p, arcname=p.name)',
        '    for sp, p in SUMMARY_FILES.items():\n        tar.add(p, arcname=p.name)\n    router_json = RESULTS_DIR / "router_v5_summary.json"\n    if router_json.is_file():\n        tar.add(router_json, arcname=router_json.name)',
    ),
    (
        'else:\n    print("RUN_LLMS=False; skipping live LLM API calls (set RUN_LLMS=True to run matched LLM baselines).")',
        'else:\n    # Reuse cached base v5 LLM predictions if present on disk (0 API calls)\n    _shared_llm_dirs = [RESULTS_DIR, Path(PROJECT_ROOT) / "results" / "v5_eval"]\n    _reused = 0\n    for lcfg in LLM_MODELS:\n        if not lcfg["enabled"]:\n            continue\n        lslug = lcfg["slug"]\n        for sp in EVAL_SPLITS:\n            cands = [\n                d / p\n                for d in _shared_llm_dirs\n                for p in (f"llm/{lslug}/{sp}_preds.jsonl", f"llm_{lslug}/{sp}.jsonl", f"{lslug}/{sp}.jsonl")\n            ]\n            hit = next((p for p in cands if p.is_file()), None)\n            if hit is not None:\n                LLM_PREDS[sp][lslug] = hit\n                _reused += 1\n    if _reused:\n        print(f"RUN_LLMS=False; reused {_reused} cached LLM prediction file(s) for Router / Router+Schema (0 API calls).")\n    else:\n        print("RUN_LLMS=False; no cached LLM predictions found (set RUN_LLMS=True to run matched LLM baselines).")',
    ),
    (
        "## 1. Configure v5 Checkpoints, LLM Baselines & Splits",
        "## 1. Configure v5 Continual Checkpoints, LLM Baselines & Splits",
    ),
    (
        "## 3. Evaluate Both SpanCall v5 Checkpoints (`B=1` Measured Wall-Clock Latency)",
        "## 3. Evaluate Both SpanCall v5 Continual Checkpoints (`B=1` Measured Wall-Clock Latency)",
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
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_continual_eval.ipynb"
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
