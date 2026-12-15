"""Reusable high-level training & data-preparation workflows for notebooks and CLIs."""

from __future__ import annotations

from spancall.workflows.tensorize import tensorize_jsonl_split

__all__ = ["tensorize_jsonl_split"]
