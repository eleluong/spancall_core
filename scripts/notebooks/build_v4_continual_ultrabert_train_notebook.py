#!/usr/bin/env python3
"""Build ``notebooks/train/spancall_v4_continual_ultrabert_32k_train.ipynb``."""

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
    title="UltraBERT-32K (`dmis-lab/UltraBERT-380M`)",
    slug="spancall_v4_continual_ultrabert_32k",
    backbone="dmis-lab/UltraBERT-380M",
    init_from="convoicon/spancall-lean-v4-ultrabert",
    trust_remote_code=True,
    config_relpath="configs/v4_continual_ultrabert_32k.yaml",
    default_hf_repo="convoicon/spancall-lean-v4-continual-ultrabert",
    max_seq_len=16384,
    context_budget_tokens=6144,
    out_relpath="notebooks/train/spancall_v4_continual_ultrabert_32k_train.ipynb",
    gpu_hint="A100",
)

if __name__ == "__main__":
    build_continual_notebook(SPEC, _ROOT)
