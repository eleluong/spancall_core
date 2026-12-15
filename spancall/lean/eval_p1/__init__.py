"""Lean P1 Evaluation subpackage."""

from __future__ import annotations

from spancall.lean.eval_p1.core import eval_param_extraction_lean
from spancall.lean.eval_p1.metrics import (
    COMPLEX_PARAM_TYPES,
    EXTRACTABLE_TARGET_TYPES,
    NON_EXTRACTABLE_TARGET_TYPES,
    _call_identity,
    _f1,
    _fmt,
    _gt_params,
    _is_adversarial_r7_dict,
    _norm,
    _parity_spans_for_call,
    _predicted_calls,
    _print_report,
    _ratio,
    _round,
    build_stratified_eval_subset,
    classify_eval_cohort,
    classify_param,
    classify_sample_complexity,
    e3_aligner_violation,
    is_complex_param,
    norm_value,
    param_is_groundable,
    param_targets,
    predicted_call_count,
)
