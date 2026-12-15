"""Layer-2 SDK Router subpackage."""

from __future__ import annotations

from spancall.sdk.router.core import SpanCallRouter
from spancall.sdk.router.helpers import (
    RouteOutcome,
    SpanCallMeta,
    _canon_args,
    _content_looks_like_error,
    _estimate_schema_tokens_saved,
    _extract_llm_response_info,
    _message_tool_calls,
    _openai_tool_call_dict,
    _parse_json_object,
    _tool_calls_match,
    extract_executed_calls,
    has_prior_spancall_error,
    make_spancall_id,
)

__all__ = [
    "SpanCallMeta",
    "RouteOutcome",
    "SpanCallRouter",
    "make_spancall_id",
    "extract_executed_calls",
    "has_prior_spancall_error",
]
