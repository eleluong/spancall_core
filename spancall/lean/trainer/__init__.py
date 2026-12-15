"""Lean SpanCall Trainer subpackage.

Re-exports the public ``spancall.lean.trainer`` API from focused submodules:
- ``core``: :class:`LeanTrainer`
- ``optim``: :func:`apply_lora`, :func:`build_lean_optimizer_groups`, loss helpers
- ``eval``: :func:`evaluate_trainer`
"""

from __future__ import annotations

from spancall.lean.trainer.core import LeanTrainer
from spancall.lean.trainer.eval import evaluate_trainer
from spancall.lean.trainer.optim import (
    _log_loss,
    _MicroLossAccumulator,
    apply_lora,
    build_lean_optimizer_groups,
)

__all__ = [
    "LeanTrainer",
    "apply_lora",
    "build_lean_optimizer_groups",
    "evaluate_trainer",
    "_log_loss",
    "_MicroLossAccumulator",
]
