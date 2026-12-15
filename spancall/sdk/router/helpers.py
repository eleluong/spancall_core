"""Metadata dataclasses and OpenAI tool-call helpers for SpanCallRouter."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from spancall.policy import ClassifiedTool, ToolLike
from spancall.telemetry import SpanCallEvent

__all__ = [
    "SpanCallMeta",
    "RouteOutcome",
    "extract_executed_calls",
    "has_prior_spancall_error",
    "make_spancall_id",
]

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def make_spancall_id() -> str:
    return f"call_spancall_{uuid.uuid4().hex[:12]}"


@dataclass
class SpanCallMeta:
    """Provenance metadata attached to routed responses (``resp.spancall``)."""

    source: str
    decision: str
    policy: str
    resolve_mode: str = "single_pass"
    tool_name: Optional[str] = None
    joint_margin: Optional[float] = None
    abstain_reason: Optional[str] = None
    spancall_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    estimated_tokens_saved: int = 0
    shadow_matched: Optional[bool] = None
    shadow_false_hit_on_prose: Optional[bool] = None


@dataclass
class RouteOutcome:
    """Normalized routing output consumed by ``wrap_openai`` and integrations."""

    meta: SpanCallMeta
    event: SpanCallEvent
    hit: bool
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    upstream_response: Any = None
    content: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _canon_args(args: Any) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return args.strip()
    if isinstance(args, Mapping):
        return json.dumps(dict(args), sort_keys=True, ensure_ascii=False)
    return json.dumps(args, sort_keys=True, ensure_ascii=False)


def _message_tool_calls(msg: Mapping[str, Any]) -> List[Tuple[str, str, Any]]:
    """Return list of ``(id, name, parsed_args)`` from an assistant message."""
    out: List[Tuple[str, str, Any]] = []
    for tc in msg.get("tool_calls") or ():
        if not isinstance(tc, Mapping):
            continue
        tc_id = str(tc.get("id") or "")
        fn = tc.get("function") or {}
        if isinstance(fn, Mapping):
            name = str(fn.get("name") or tc.get("name") or "")
            raw_args = fn.get("arguments", {})
        else:
            name = str(tc.get("name") or "")
            raw_args = tc.get("arguments", {})
        parsed = raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                parsed = raw_args
        if name:
            out.append((tc_id, name, parsed))
    return out


def extract_executed_calls(
    messages: Sequence[Mapping[str, Any]],
    classified_by_name: Optional[Mapping[str, ClassifiedTool]] = None,
) -> Set[Tuple[str, str]]:
    """Scan ``assistant.tool_calls`` since the last state-mutating call."""
    seen: Set[Tuple[str, str]] = set()
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for _tc_id, name, args in _message_tool_calls(msg):
            if classified_by_name and name in classified_by_name:
                if classified_by_name[name].risk_tier != "read_only":
                    seen.clear()
            seen.add((name, _canon_args(args)))
    return seen


def _content_looks_like_error(content: Any) -> bool:
    if content is None:
        return False
    s = str(content).strip()
    if not s:
        return False
    low = s.lower()
    if low.startswith(("error:", "error ", "exception:", "traceback ")):
        return True
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and (obj.get("error") or obj.get("ok") is False):
                return True
        except Exception:
            pass
    return False


def has_prior_spancall_error(messages: Sequence[Mapping[str, Any]]) -> bool:
    """True if a ``call_spancall_*`` tool call returned an error on the current user turn."""
    last_user_idx = -1
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = i
    for msg in messages[last_user_idx + 1 :]:
        if msg.get("role") != "tool":
            continue
        tc_id = str(msg.get("tool_call_id") or "")
        if tc_id.startswith("call_spancall_") and _content_looks_like_error(msg.get("content")):
            return True
    return False


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = _JSON_BLOCK_RE.search(raw)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _extract_llm_response_info(resp: Any) -> Tuple[List[Dict[str, Any]], Optional[str], int, int]:
    """Extract ``(tool_calls, content, prompt_tokens, completion_tokens)`` from OpenAI or dict."""
    if isinstance(resp, Mapping):
        choices = resp.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        tcs = list(msg.get("tool_calls") or ())
        content = msg.get("content")
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        return tcs, content, pt, ct

    choices = getattr(resp, "choices", None) or []
    tcs_out: List[Dict[str, Any]] = []
    content = None
    if choices:
        msg = getattr(choices[0], "message", None)
        if msg is not None:
            content = getattr(msg, "content", None)
            for tc in getattr(msg, "tool_calls", None) or ():
                fn = getattr(tc, "function", None)
                tcs_out.append(
                    {
                        "id": getattr(tc, "id", ""),
                        "type": getattr(tc, "type", "function"),
                        "function": {
                            "name": getattr(fn, "name", "") if fn is not None else "",
                            "arguments": getattr(fn, "arguments", "{}") if fn is not None else "{}",
                        },
                    }
                )
    usage = getattr(resp, "usage", None)
    pt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
    ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    return tcs_out, content, pt, ct


def _estimate_schema_tokens_saved(
    messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolLike]
) -> int:
    msg_chars = sum(len(json.dumps(m, default=str)) for m in messages)
    tool_chars = sum(len(json.dumps(t, default=str)) for t in tools)
    return max(50, (msg_chars + tool_chars) // 4 + 32)


def _tool_calls_match(
    sc_name: Optional[str],
    sc_args: Optional[Dict[str, Any]],
    llm_tool_calls: Sequence[Mapping[str, Any]],
) -> bool:
    if not llm_tool_calls:
        return sc_name is None
    tc0 = llm_tool_calls[0]
    fn = tc0.get("function") or {}
    llm_name = fn.get("name") or tc0.get("name")
    if sc_name != llm_name:
        return False
    raw_args = fn.get("arguments", "{}")
    try:
        llm_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
    except Exception:
        return False
    return _canon_args(sc_args or {}) == _canon_args(llm_args)


def _openai_tool_call_dict(tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "id": make_spancall_id(),
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(dict(args), ensure_ascii=False),
        },
    }
