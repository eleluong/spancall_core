"""Lean Tensorization and Batch Collator subpackage."""

from __future__ import annotations

from spancall.lean.tensorize.abstain import _tensorize_abstain_sample
from spancall.lean.tensorize.collate import LeanBatchCollate
from spancall.lean.tensorize.core import tensorize_sample_lean
from spancall.lean.tensorize.tool_pool import (
    PAD_INDEX,
    PAD_INDEX_KEYS,
    ToolPool,
    _recent_rows,
    _snap_token_range,
    has_positive_targets,
    jitter_pack_tools,
)

__all__ = [
    "PAD_INDEX",
    "PAD_INDEX_KEYS",
    "ToolPool",
    "LeanBatchCollate",
    "has_positive_targets",
    "jitter_pack_tools",
    "tensorize_sample_lean",
]
