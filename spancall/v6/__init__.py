"""SpanCall v6 package: contrastive losses, paired sampler, offline synthetic engine, and accept gate.

All v6 training-only modules live under ``spancall.v6`` so v5 checkpoints,
``v5_manifest.json``, and Rust/CTranslate2 inference parity remain untouched.
"""

from spancall.v6.losses import (
    LambdaRampSchedule,
    ModelEMA,
    V6ContrastiveLossConfig,
    V6ContrastiveLossContainer,
    compute_gate_margin_loss,
    compute_minimal_pair_loss,
    compute_same_type_slot_span_loss,
    compute_shuffle_invariance_kl,
    compute_swap_equivariance_loss,
)
from spancall.v6.sampler import PairedMicroBatchSampler

__all__ = [
    "LambdaRampSchedule",
    "ModelEMA",
    "PairedMicroBatchSampler",
    "V6ContrastiveLossConfig",
    "V6ContrastiveLossContainer",
    "compute_gate_margin_loss",
    "compute_minimal_pair_loss",
    "compute_same_type_slot_span_loss",
    "compute_shuffle_invariance_kl",
    "compute_swap_equivariance_loss",
]
