#!/usr/bin/env python3
"""Build ``notebooks/train/spancall_v4_continual_modernbert_8k_train.ipynb``."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.notebooks._continual_nb_template import (
    ContinualNotebookSpec,
    build_continual_notebook,
)

SPEC = ContinualNotebookSpec(
    title="ModernBERT-8K (`answerdotai/ModernBERT-large`)",
    slug="spancall_v4_continual_modernbert_8k",
    backbone="answerdotai/ModernBERT-large",
    init_from="convoicon/spancall-lean-v4-modernbert-8k",
    trust_remote_code=False,
    config_relpath="configs/v4_continual_modernbert_8k.yaml",
    default_hf_repo="convoicon/spancall-lean-v4-continual-modernbert-8k",
    max_seq_len=8192,
    context_budget_tokens=5120,
    out_relpath="notebooks/train/spancall_v4_continual_modernbert_8k_train.ipynb",
    gpu_hint="A100",
)

if __name__ == "__main__":
    build_continual_notebook(SPEC, _ROOT)
