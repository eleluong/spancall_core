"""Candidate mask builder subpackage."""

from __future__ import annotations

from spancall.model.masks.builder import CandidateMaskBuilder
from spancall.model.masks.index import (
    Candidate,
    EntryIndex,
    TokenIndex,
    _char_range_to_tokens,
    _entry_tok_range,
    _normalize_param_type,
    _RowCtx,
    _word_boundaries,
    classify_parity_miss,
)

__all__ = [
    "Candidate",
    "TokenIndex",
    "EntryIndex",
    "CandidateMaskBuilder",
    "classify_parity_miss",
]
