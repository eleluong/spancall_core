"""Speculative read-only prefetch middleware & event-driven chaining (Layer 2B)."""

from __future__ import annotations

import inspect
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from spancall.agent.context import (
    extract_output_keys,
    latest_user_utterance,
    rows_from_messages,
)
from spancall.policy import ClassifiedTool, PolicyConfig, ToolLike, classify_tools
from spancall.runtime import SpanCallEngine
from spancall.sdk.router import (
    _canon_args,
    _content_looks_like_error,
    _openai_tool_call_dict,
    extract_executed_calls,
)
from spancall.telemetry import EventSink, SpanCallEvent

__all__ = ["PrefetchMiddleware", "PrefetchResult"]


@dataclass
class PrefetchResult:
    """Result of speculative prefetch injection prior to the main LLM call."""

    messages: List[Dict[str, Any]]
    injected_messages: List[Dict[str, Any]] = field(default_factory=list)
    executed: List[Dict[str, Any]] = field(default_factory=list)
    hops: int = 0
    abstain_reason: Optional[str] = None
    latency_ms: float = 0.0


def _unwrap_exec_output(raw: Any) -> Tuple[bool, str]:
    """Return ``(ok, content_str)``; failed speculative calls are discarded."""
    if raw is None:
        return False, ""
    if hasattr(raw, "ok"):
        if not bool(getattr(raw, "ok")):
            return False, ""
        val = getattr(raw, "output", getattr(raw, "content", raw))
    else:
        val = raw
    if isinstance(val, Mapping) and (val.get("error") or val.get("ok") is False):
        return False, ""
    if isinstance(val, str):
        if _content_looks_like_error(val):
            return False, ""
        return True, val
    return True, json.dumps(val, ensure_ascii=False, default=str)


def _extract_calls_from_result(res: Any) -> List[Tuple[str, Dict[str, Any], float]]:
    out: List[Tuple[str, Dict[str, Any], float]] = []
    calls = getattr(res, "calls", None) or ()
    if calls:
        for c in calls:
            if bool(getattr(c, "hit", False)) and getattr(c, "tool_name", None):
                out.append(
                    (
                        str(c.tool_name),
                        dict(getattr(c, "payload", None) or {}),
                        float(getattr(c, "joint_margin", 0.0) or 0.0),
                    )
                )
        return out
    if bool(getattr(res, "hit", False)) and getattr(res, "tool_name", None):
        out.append(
            (
                str(res.tool_name),
                dict(getattr(res, "payload", None) or {}),
                float(getattr(res, "joint_margin", 0.0) or 0.0),
            )
        )
    return out


class PrefetchMiddleware:
    """Framework-agnostic read-only speculative pre-execution middleware."""

    def __init__(
        self,
        engine: SpanCallEngine,
        *,
        policy: Optional[PolicyConfig] = None,
        on_event: Optional[Callable[[SpanCallEvent], Any]] = None,
        sinks: Optional[Sequence[EventSink]] = None,
    ) -> None:
        self.engine = engine
        self.policy = policy or PolicyConfig(mode="prefetch_router")
        self.on_event = on_event
        self.sinks = list(sinks or ())

    def _emit(self, event: SpanCallEvent) -> None:
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                pass
        for sink in self.sinks:
            try:
                sink.emit(event)
            except Exception:
                pass

    def _eligible_prefetch_tools(
        self, tools: Sequence[ToolLike]
    ) -> Tuple[List[ClassifiedTool], Dict[str, ClassifiedTool]]:
        classified = classify_tools(tools, self.policy)
        by_name = {c.name: c for c in classified}
        eligible = [
            c
            for c in classified
            if c.risk_tier == "read_only"
            and c.allow_prefetch
            and not c.is_complex
            and c.mode_override != "llm_only"
        ]
        return eligible, by_name

    def _emit_telemetry(self, result: PrefetchResult) -> None:
        decision = "prefetch_hit" if result.executed else "prefetch_abstain"
        event = SpanCallEvent(
            request_id=uuid.uuid4().hex[:16],
            policy=self.policy.mode,
            decision=decision,
            source="spancall" if result.executed else "none",
            spancall_ms=result.latency_ms,
            llm_ms=0.0,
            total_ms=result.latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_tokens_saved=len(result.executed) * 180,
            tool_name=result.executed[0]["tool_name"] if result.executed else None,
            abstain_or_gate_reason=result.abstain_reason,
            resolve_mode=self.policy.resolve_mode,
        )
        self._emit(event)

    def run(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolLike],
        executor: Callable[[str, Dict[str, Any]], Any],
        now: Optional[str] = None,
    ) -> PrefetchResult:
        """Synchronously prefetch up to ``max_prefetch`` grounded read-only calls."""
        t0 = time.perf_counter()
        cur_messages = [dict(m) for m in messages]
        injected: List[Dict[str, Any]] = []
        executed_records: List[Dict[str, Any]] = []

        if not tools or self.policy.max_prefetch <= 0:
            res = PrefetchResult(messages=cur_messages, abstain_reason="no_tools")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res

        eligible, by_name = self._eligible_prefetch_tools(tools)
        if not eligible:
            res = PrefetchResult(messages=cur_messages, abstain_reason="no_prefetch_tools")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._emit_telemetry(res)
            return res

        utterance = latest_user_utterance(cur_messages)
        if not utterance.strip():
            res = PrefetchResult(messages=cur_messages, abstain_reason="empty_utterance")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._emit_telemetry(res)
            return res

        eligible_schemas = [c.schema for c in eligible]
        eligible_names: Set[str] = {c.name for c in eligible}
        max_hops = max(0, int(self.policy.max_chain_hops))
        hops_run = 0
        stop_reason: Optional[str] = None

        for hop in range(max_hops + 1):
            remaining = self.policy.max_prefetch - len(executed_records)
            if remaining <= 0:
                break
            hops_run = hop + 1
            recent = rows_from_messages(cur_messages, exclude_last_user=True)
            seen_calls = extract_executed_calls(cur_messages, by_name)

            opts: Dict[str, Any] = {"max_calls": remaining}
            if self.policy.min_joint_margin is not None:
                opts["min_joint_margin"] = self.policy.min_joint_margin

            res_model = self.engine.resolve(
                utterance,
                eligible_schemas,
                recent_context=recent,
                now=now,
                resolve_mode=self.policy.resolve_mode,
                options=opts,
            )
            candidates = _extract_calls_from_result(res_model)
            if not candidates:
                stop_reason = getattr(res_model, "abstain_reason", None) or "abstain"
                break

            hop_injected_any = False
            hop_new_keys: Set[str] = set()
            errored = False
            for tname, args, _margin in candidates:
                if len(executed_records) >= self.policy.max_prefetch:
                    break
                if tname not in eligible_names:
                    continue
                sig = (tname, _canon_args(args))
                if sig in seen_calls:
                    continue
                try:
                    raw_out = executor(tname, dict(args))
                    ok, content_str = _unwrap_exec_output(raw_out)
                except Exception:
                    ok, content_str = False, ""
                if not ok:
                    # Failed speculative call: discard silently and halt prefetch for turn.
                    errored = True
                    stop_reason = "speculative_exec_error"
                    break

                seen_calls.add(sig)
                tc = _openai_tool_call_dict(tname, args)
                a_msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
                t_msg = {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tname,
                    "content": content_str,
                }
                cur_messages.extend((a_msg, t_msg))
                injected.extend((a_msg, t_msg))
                executed_records.append(
                    {
                        "id": tc["id"],
                        "tool_name": tname,
                        "arguments": dict(args),
                        "output": content_str,
                    }
                )
                hop_injected_any = True
                hop_new_keys |= extract_output_keys(content_str)

            if errored or not hop_injected_any or not hop_new_keys:
                break

        out = PrefetchResult(
            messages=cur_messages,
            injected_messages=injected,
            executed=executed_records,
            hops=hops_run,
            abstain_reason=None if executed_records else stop_reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self._emit_telemetry(out)
        return out

    async def arun(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolLike],
        executor: Callable[[str, Dict[str, Any]], Any | Awaitable[Any]],
        now: Optional[str] = None,
    ) -> PrefetchResult:
        """Asynchronously prefetch up to ``max_prefetch`` grounded read-only calls."""
        t0 = time.perf_counter()
        cur_messages = [dict(m) for m in messages]
        injected: List[Dict[str, Any]] = []
        executed_records: List[Dict[str, Any]] = []

        if not tools or self.policy.max_prefetch <= 0:
            res = PrefetchResult(messages=cur_messages, abstain_reason="no_tools")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res

        eligible, by_name = self._eligible_prefetch_tools(tools)
        if not eligible:
            res = PrefetchResult(messages=cur_messages, abstain_reason="no_prefetch_tools")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._emit_telemetry(res)
            return res

        utterance = latest_user_utterance(cur_messages)
        if not utterance.strip():
            res = PrefetchResult(messages=cur_messages, abstain_reason="empty_utterance")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            self._emit_telemetry(res)
            return res

        eligible_schemas = [c.schema for c in eligible]
        eligible_names: Set[str] = {c.name for c in eligible}
        max_hops = max(0, int(self.policy.max_chain_hops))
        hops_run = 0
        stop_reason: Optional[str] = None

        for hop in range(max_hops + 1):
            remaining = self.policy.max_prefetch - len(executed_records)
            if remaining <= 0:
                break
            hops_run = hop + 1
            recent = rows_from_messages(cur_messages, exclude_last_user=True)
            seen_calls = extract_executed_calls(cur_messages, by_name)

            opts: Dict[str, Any] = {"max_calls": remaining}
            if self.policy.min_joint_margin is not None:
                opts["min_joint_margin"] = self.policy.min_joint_margin

            res_model = await self.engine.aresolve(
                utterance,
                eligible_schemas,
                recent_context=recent,
                now=now,
                resolve_mode=self.policy.resolve_mode,
                options=opts,
            )
            candidates = _extract_calls_from_result(res_model)
            if not candidates:
                stop_reason = getattr(res_model, "abstain_reason", None) or "abstain"
                break

            hop_injected_any = False
            hop_new_keys: Set[str] = set()
            errored = False
            for tname, args, _margin in candidates:
                if len(executed_records) >= self.policy.max_prefetch:
                    break
                if tname not in eligible_names:
                    continue
                sig = (tname, _canon_args(args))
                if sig in seen_calls:
                    continue
                try:
                    raw_out = executor(tname, dict(args))
                    if inspect.isawaitable(raw_out):
                        raw_out = await raw_out
                    ok, content_str = _unwrap_exec_output(raw_out)
                except Exception:
                    ok, content_str = False, ""
                if not ok:
                    errored = True
                    stop_reason = "speculative_exec_error"
                    break

                seen_calls.add(sig)
                tc = _openai_tool_call_dict(tname, args)
                a_msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
                t_msg = {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tname,
                    "content": content_str,
                }
                cur_messages.extend((a_msg, t_msg))
                injected.extend((a_msg, t_msg))
                executed_records.append(
                    {
                        "id": tc["id"],
                        "tool_name": tname,
                        "arguments": dict(args),
                        "output": content_str,
                    }
                )
                hop_injected_any = True
                hop_new_keys |= extract_output_keys(content_str)

            if errored or not hop_injected_any or not hop_new_keys:
                break

        out = PrefetchResult(
            messages=cur_messages,
            injected_messages=injected,
            executed=executed_records,
            hops=hops_run,
            abstain_reason=None if executed_records else stop_reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self._emit_telemetry(out)
        return out
