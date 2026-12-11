"""Message-native stateless SpanCall router (Layer 2).

Derives utterance, structured recent context, duplicate-call history, and
execution-error circuit breakers directly from OpenAI ``messages`` and routes
calls across ``router_schema``, ``hybrid_fill_schema``, ``spancall_only``,
``llm_only``, and ``shadow`` policies.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from spancall.agent.context import latest_user_utterance, rows_from_messages
from spancall.agent.fill import merge_filled_arguments, unresolved_param_names
from spancall.data.schema import ToolDefinition
from spancall.infer.cast import SchemaValidator
from spancall.policy import ClassifiedTool, PolicyConfig, ToolLike, classify_tools
from spancall.runtime import SpanCallEngine
from spancall.telemetry import EventSink, SpanCallEvent

__all__ = [
    "SpanCallMeta",
    "RouteOutcome",
    "SpanCallRouter",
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


class SpanCallRouter:
    """Message-native stateless SpanCall router (sync + async)."""

    def __init__(
        self,
        engine: SpanCallEngine,
        *,
        policy: Optional[PolicyConfig] = None,
        on_event: Optional[Callable[[SpanCallEvent], Any]] = None,
        sinks: Optional[Sequence[EventSink]] = None,
    ) -> None:
        self.engine = engine
        self.policy = policy or PolicyConfig()
        self.on_event = on_event
        self.sinks = list(sinks or ())
        self._validator = SchemaValidator()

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

    def _effective_policy(self, override: Optional[Mapping[str, Any]]) -> PolicyConfig:
        if not override:
            return self.policy
        return PolicyConfig(
            mode=str(override.get("mode", override.get("policy", self.policy.mode))),
            resolve_mode=str(override.get("resolve_mode", self.policy.resolve_mode)),
            skip_risk_tiers=tuple(override.get("skip_risk_tiers", self.policy.skip_risk_tiers)),
            pre_h1_mask=bool(override.get("pre_h1_mask", self.policy.pre_h1_mask)),
            min_joint_margin=override.get("min_joint_margin", self.policy.min_joint_margin),
            prevent_duplicate_calls=bool(
                override.get("prevent_duplicate_calls", self.policy.prevent_duplicate_calls)
            ),
            circuit_break_on_tool_error=bool(
                override.get("circuit_break_on_tool_error", self.policy.circuit_break_on_tool_error)
            ),
            fail_open=bool(override.get("fail_open", self.policy.fail_open)),
            spancall_timeout_ms=float(
                override.get("timeout_ms", override.get("spancall_timeout_ms", self.policy.spancall_timeout_ms))
            ),
            max_prefetch=int(override.get("max_prefetch", self.policy.max_prefetch)),
            max_chain_hops=int(override.get("max_chain_hops", self.policy.max_chain_hops)),
            tool_rules=list(self.policy.tool_rules),
        )

    def _filter_candidates(
        self,
        classified: Sequence[ClassifiedTool],
        policy: PolicyConfig,
        tool_choice: Any,
    ) -> Tuple[List[ClassifiedTool], Optional[str]]:
        forced_name: Optional[str] = None
        if isinstance(tool_choice, Mapping):
            fn = tool_choice.get("function") or {}
            if isinstance(fn, Mapping) and fn.get("name"):
                forced_name = str(fn["name"])

        pool = list(classified)
        if forced_name is not None:
            pool = [c for c in pool if c.name == forced_name]
            if not pool:
                return [], "forced_tool_missing"

        eligible: List[ClassifiedTool] = []
        for c in pool:
            if c.mode_override == "llm_only":
                continue
            if c.risk_tier in policy.skip_risk_tiers:
                continue
            if policy.pre_h1_mask and policy.mode in ("router_schema", "prefetch_router") and c.is_complex:
                continue
            eligible.append(c)
        if not eligible:
            return [], "all_tools_gated"
        return eligible, None

    def _run_engine_sync(
        self,
        utterance: str,
        eligible_schemas: Sequence[ToolDefinition],
        recent_context: List[Dict[str, Any]],
        now: Optional[str],
        policy: PolicyConfig,
    ) -> Tuple[Any, float, Optional[str]]:
        t0 = time.perf_counter()
        opts = {"min_joint_margin": policy.min_joint_margin} if policy.min_joint_margin is not None else None
        timeout_s = max(0.001, policy.spancall_timeout_ms / 1000.0) if policy.spancall_timeout_ms > 0 else None
        try:
            if timeout_s is not None and policy.fail_open:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(
                        self.engine.resolve,
                        utterance,
                        eligible_schemas,
                        recent_context=recent_context,
                        now=now,
                        resolve_mode=policy.resolve_mode,
                        options=opts,
                    )
                    res = fut.result(timeout=timeout_s)
            else:
                res = self.engine.resolve(
                    utterance,
                    eligible_schemas,
                    recent_context=recent_context,
                    now=now,
                    resolve_mode=policy.resolve_mode,
                    options=opts,
                )
            return res, (time.perf_counter() - t0) * 1000.0, None
        except concurrent.futures.TimeoutError:
            return None, (time.perf_counter() - t0) * 1000.0, "spancall_timeout"
        except Exception as exc:
            if policy.fail_open:
                return None, (time.perf_counter() - t0) * 1000.0, f"spancall_error:{type(exc).__name__}"
            raise

    async def _run_engine_async(
        self,
        utterance: str,
        eligible_schemas: Sequence[ToolDefinition],
        recent_context: List[Dict[str, Any]],
        now: Optional[str],
        policy: PolicyConfig,
    ) -> Tuple[Any, float, Optional[str]]:
        t0 = time.perf_counter()
        opts = {"min_joint_margin": policy.min_joint_margin} if policy.min_joint_margin is not None else None
        timeout_s = max(0.001, policy.spancall_timeout_ms / 1000.0) if policy.spancall_timeout_ms > 0 else None
        try:
            coro = self.engine.aresolve(
                utterance,
                eligible_schemas,
                recent_context=recent_context,
                now=now,
                resolve_mode=policy.resolve_mode,
                options=opts,
            )
            if timeout_s is not None and policy.fail_open:
                res = await asyncio.wait_for(coro, timeout=timeout_s)
            else:
                res = await coro
            return res, (time.perf_counter() - t0) * 1000.0, None
        except asyncio.TimeoutError:
            return None, (time.perf_counter() - t0) * 1000.0, "spancall_timeout"
        except Exception as exc:
            if policy.fail_open:
                return None, (time.perf_counter() - t0) * 1000.0, f"spancall_error:{type(exc).__name__}"
            raise

    def _build_hybrid_fill_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        schema: ToolDefinition,
        known: Mapping[str, Any],
        missing: Sequence[str],
    ) -> List[Dict[str, Any]]:
        specs = []
        param_map = {p.name: p for p in (schema.parameters or ())}
        for name in missing:
            p = param_map.get(name)
            if p is not None:
                specs.append(
                    {
                        "name": p.name,
                        "type": p.param_type,
                        "required": p.required,
                        "description": p.description,
                        **({"enum": p.enum} if p.enum else {}),
                    }
                )
            else:
                specs.append({"name": name, "type": "any"})
        instruction = (
            f"Fill ONLY the missing arguments for tool `{schema.name}`.\n"
            f"Already resolved scalars (immutable): {json.dumps(dict(known), ensure_ascii=False, sort_keys=True)}\n"
            f"Missing fields JSON spec: {json.dumps(specs, ensure_ascii=False)}\n"
            "Reply with ONLY a valid JSON object mapping missing field names to their values. "
            "Use null if a value is not specified in the conversation."
        )
        out = [dict(m) for m in messages]
        out.append({"role": "user", "content": instruction})
        return out

    def _prepare_hybrid_plan(
        self,
        res: Any,
        c_tool: ClassifiedTool,
        policy: PolicyConfig,
    ) -> Optional[Tuple[Dict[str, Any], List[str]]]:
        mode = policy.mode
        if mode not in ("hybrid_fill", "hybrid_fill_schema"):
            return None
        schema = c_tool.schema
        raw_known = dict(getattr(res, "payload_partial", None) or getattr(res, "payload", None) or {})
        c_set = set(c_tool.complex_params)
        if mode == "hybrid_fill_schema" and c_tool.is_complex:
            known = {k: v for k, v in raw_known.items() if k not in c_set and "." not in str(k) and v is not None}
            missing = list(c_tool.complex_params)
            for mr in getattr(res, "missing_required", ()) or ():
                if mr not in known and mr not in missing:
                    missing.append(mr)
            return (known, missing) if missing else None
        if not bool(getattr(res, "hit", False)):
            known = {k: v for k, v in raw_known.items() if v is not None}
            missing = unresolved_param_names(
                schema,
                known,
                getattr(res, "missing_required", ()),
                getattr(res, "missing_optional", ()),
            )
            return (known, missing) if missing else None
        return None

    def _finish_hybrid_merge(
        self,
        schema: ToolDefinition,
        known: Dict[str, Any],
        missing: List[str],
        llm_resp: Any,
    ) -> Optional[Dict[str, Any]]:
        _tcs, content, _pt, _ct = _extract_llm_response_info(llm_resp)
        parsed = _parse_json_object(content or "")
        if parsed is None:
            return None
        merged = merge_filled_arguments(known, parsed, missing)
        valid, _reason = self._validator.validate(merged, schema)
        if not valid:
            return None
        return self._validator.apply_defaults(merged, schema)

    def _finalize_outcome(
        self,
        *,
        req_id: str,
        policy: PolicyConfig,
        decision: str,
        source: str,
        spancall_ms: float,
        llm_ms: float,
        t_start: float,
        tool_name: Optional[str] = None,
        joint_margin: Optional[float] = None,
        abstain_reason: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        upstream_response: Any = None,
        content: Optional[str] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        est_saved: int = 0,
        shadow_matched: Optional[bool] = None,
        shadow_false_hit_on_prose: Optional[bool] = None,
        emit: bool = True,
    ) -> RouteOutcome:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        meta = SpanCallMeta(
            source=source,
            decision=decision,
            policy=policy.mode,
            resolve_mode=policy.resolve_mode,
            tool_name=tool_name,
            joint_margin=joint_margin,
            abstain_reason=abstain_reason,
            spancall_ms=spancall_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            estimated_tokens_saved=est_saved,
            shadow_matched=shadow_matched,
            shadow_false_hit_on_prose=shadow_false_hit_on_prose,
        )
        event = SpanCallEvent(
            request_id=req_id,
            policy=policy.mode,
            decision=decision,
            source=source,
            spancall_ms=spancall_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_tokens_saved=est_saved,
            tool_name=tool_name,
            joint_margin=joint_margin,
            abstain_or_gate_reason=abstain_reason,
            shadow_matched=shadow_matched,
            shadow_false_hit_on_prose=shadow_false_hit_on_prose,
            resolve_mode=policy.resolve_mode,
        )
        if emit:
            self._emit(event)
        return RouteOutcome(
            meta=meta,
            event=event,
            hit=bool(tool_calls),
            tool_calls=list(tool_calls or ()),
            upstream_response=upstream_response,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _compute_shadow_metrics(
        self,
        res: Any,
        err_reason: Optional[str],
        upstream_resp: Any,
    ) -> Tuple[Optional[bool], Optional[bool], Optional[str], Optional[float], Optional[str]]:
        if err_reason is not None or res is None:
            return None, None, None, None, err_reason
        sc_hit = bool(getattr(res, "hit", False))
        sc_tool = getattr(res, "tool_name", None)
        sc_payload = getattr(res, "payload", None)
        margin = getattr(res, "joint_margin", None)
        abstain_r = None if sc_hit else (getattr(res, "abstain_reason", None) or "abstain")
        llm_tcs, _c, _pt, _ct = _extract_llm_response_info(upstream_resp)
        false_hit_prose = bool(sc_hit and not llm_tcs)
        matched = _tool_calls_match(sc_tool if sc_hit else None, sc_payload if sc_hit else None, llm_tcs)
        return matched, false_hit_prose, sc_tool, (float(margin) if margin is not None else None), abstain_r

    def route_sync(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolLike],
        llm_caller: Callable[[Sequence[Mapping[str, Any]], Optional[Sequence[ToolLike]]], Any],
        policy_override: Optional[Mapping[str, Any]] = None,
        now: Optional[str] = None,
        tool_choice: Any = "auto",
        shadow_inline: bool = False,
    ) -> RouteOutcome:
        """Synchronously route one OpenAI chat turn."""
        t_start = time.perf_counter()
        req_id = uuid.uuid4().hex[:16]
        policy = self._effective_policy(policy_override)
        classified = classify_tools(tools, policy) if tools else []
        by_name = {c.name: c for c in classified}

        bypass_reason: Optional[str] = None
        if policy.mode == "llm_only":
            bypass_reason = "llm_only"
        elif not tools or tool_choice == "none":
            bypass_reason = "no_tools"
        elif policy.circuit_break_on_tool_error and has_prior_spancall_error(messages):
            bypass_reason = "prior_spancall_error"

        if bypass_reason is not None:
            t_llm = time.perf_counter()
            resp = llm_caller(messages, tools)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            tcs, content, pt, ct = _extract_llm_response_info(resp)
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="llm_fallback",
                source="llm",
                spancall_ms=0.0,
                llm_ms=llm_ms,
                t_start=t_start,
                abstain_reason=bypass_reason,
                tool_calls=tcs,
                upstream_response=resp,
                content=content,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        eligible, gate_reason = self._filter_candidates(classified, policy, tool_choice)
        utterance = latest_user_utterance(messages)
        recent = rows_from_messages(messages, exclude_last_user=True)

        # Shadow mode: run LLM untouched, evaluate SpanCall out-of-band (or inline for tests).
        if policy.mode == "shadow":
            t_llm = time.perf_counter()
            resp = llm_caller(messages, tools)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            tcs, content, pt, ct = _extract_llm_response_info(resp)
            saved_est = _estimate_schema_tokens_saved(messages, tools)

            def _shadow_check() -> RouteOutcome:
                if gate_reason is not None:
                    res, sc_ms, err = None, 0.0, gate_reason
                else:
                    res, sc_ms, err = self._run_engine_sync(
                        utterance, [c.schema for c in eligible], recent, now, policy
                    )
                matched, prose_fp, sc_tool, margin, abst = self._compute_shadow_metrics(res, err, resp)
                return self._finalize_outcome(
                    req_id=req_id,
                    policy=policy,
                    decision="shadow_comparison",
                    source="llm",
                    spancall_ms=sc_ms,
                    llm_ms=llm_ms,
                    t_start=t_start,
                    tool_name=sc_tool,
                    joint_margin=margin,
                    abstain_reason=abst,
                    tool_calls=tcs,
                    upstream_response=resp,
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    est_saved=saved_est if (res is not None and getattr(res, "hit", False)) else 0,
                    shadow_matched=matched,
                    shadow_false_hit_on_prose=prose_fp,
                    emit=True,
                )

            if shadow_inline:
                return _shadow_check()
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(_shadow_check)
            ex.shutdown(wait=False)
            _ = fut
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="shadow_comparison",
                source="llm",
                spancall_ms=0.0,
                llm_ms=llm_ms,
                t_start=t_start,
                tool_calls=tcs,
                upstream_response=resp,
                content=content,
                prompt_tokens=pt,
                completion_tokens=ct,
                emit=False,
            )

        if gate_reason is not None or not utterance.strip():
            reason = gate_reason or "empty_utterance"
            if policy.mode == "spancall_only":
                return self._finalize_outcome(
                    req_id=req_id,
                    policy=policy,
                    decision="abstain",
                    source="none",
                    spancall_ms=0.0,
                    llm_ms=0.0,
                    t_start=t_start,
                    abstain_reason=reason,
                )
            t_llm = time.perf_counter()
            resp = llm_caller(messages, tools)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            tcs, content, pt, ct = _extract_llm_response_info(resp)
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="llm_fallback",
                source="llm",
                spancall_ms=0.0,
                llm_ms=llm_ms,
                t_start=t_start,
                abstain_reason=reason,
                tool_calls=tcs,
                upstream_response=resp,
                content=content,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        res, sc_ms, err = self._run_engine_sync(
            utterance, [c.schema for c in eligible], recent, now, policy
        )
        abstain_reason = err
        selected_tool: Optional[ClassifiedTool] = None
        if res is not None:
            tname = getattr(res, "tool_name", None)
            selected_tool = by_name.get(tname) if tname else None

        # Post-H1 gates: duplicate call, risk tier, complex schema (router_schema)
        if res is not None and selected_tool is not None and bool(getattr(res, "hit", False)):
            payload = dict(getattr(res, "payload", None) or {})
            if selected_tool.risk_tier in policy.skip_risk_tiers or selected_tool.mode_override == "llm_only":
                abstain_reason = f"risk_tier:{selected_tool.risk_tier}"
            elif policy.mode in ("router_schema", "prefetch_router") and selected_tool.is_complex:
                abstain_reason = "complex_schema"
            elif policy.prevent_duplicate_calls:
                executed = extract_executed_calls(messages, by_name)
                if (selected_tool.name, _canon_args(payload)) in executed:
                    abstain_reason = "duplicate_call"

            if abstain_reason is None and not (
                policy.mode == "hybrid_fill_schema" and selected_tool.is_complex
            ):
                saved = _estimate_schema_tokens_saved(messages, tools)
                return self._finalize_outcome(
                    req_id=req_id,
                    policy=policy,
                    decision="spancall_hit",
                    source="spancall",
                    spancall_ms=sc_ms,
                    llm_ms=0.0,
                    t_start=t_start,
                    tool_name=selected_tool.name,
                    joint_margin=float(getattr(res, "joint_margin", 0.0) or 0.0),
                    tool_calls=[_openai_tool_call_dict(selected_tool.name, payload)],
                    est_saved=saved,
                )

        # Hybrid-fill path (plain JSON fill without tools=[...])
        if res is not None and selected_tool is not None and abstain_reason is None:
            plan = self._prepare_hybrid_plan(res, selected_tool, policy)
            if plan is not None:
                known, missing = plan
                fill_msgs = self._build_hybrid_fill_prompt(messages, selected_tool.schema, known, missing)
                t_llm = time.perf_counter()
                fill_resp = llm_caller(fill_msgs, None)
                llm_ms = (time.perf_counter() - t_llm) * 1000.0
                merged = self._finish_hybrid_merge(selected_tool.schema, known, missing, fill_resp)
                if merged is not None:
                    _ftcs, _fc, pt, ct = _extract_llm_response_info(fill_resp)
                    saved = max(0, sum(len(json.dumps(t, default=str)) for t in tools) // 4)
                    return self._finalize_outcome(
                        req_id=req_id,
                        policy=policy,
                        decision="hybrid_fill",
                        source="spancall+llm_fill",
                        spancall_ms=sc_ms,
                        llm_ms=llm_ms,
                        t_start=t_start,
                        tool_name=selected_tool.name,
                        joint_margin=float(getattr(res, "joint_margin", 0.0) or 0.0),
                        tool_calls=[_openai_tool_call_dict(selected_tool.name, merged)],
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        est_saved=saved,
                    )
                abstain_reason = "hybrid_fill_invalid"

        if abstain_reason is None:
            abstain_reason = (getattr(res, "abstain_reason", None) if res is not None else None) or "abstain"

        if policy.mode == "spancall_only":
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="abstain",
                source="none",
                spancall_ms=sc_ms,
                llm_ms=0.0,
                t_start=t_start,
                tool_name=selected_tool.name if selected_tool else None,
                joint_margin=(
                    float(getattr(res, "joint_margin", 0.0) or 0.0) if res is not None else None
                ),
                abstain_reason=abstain_reason,
            )

        t_llm = time.perf_counter()
        resp = llm_caller(messages, tools)
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        tcs, content, pt, ct = _extract_llm_response_info(resp)
        return self._finalize_outcome(
            req_id=req_id,
            policy=policy,
            decision="llm_fallback",
            source="llm",
            spancall_ms=sc_ms,
            llm_ms=llm_ms,
            t_start=t_start,
            tool_name=selected_tool.name if selected_tool else None,
            joint_margin=(
                float(getattr(res, "joint_margin", 0.0) or 0.0) if res is not None else None
            ),
            abstain_reason=abstain_reason,
            tool_calls=tcs,
            upstream_response=resp,
            content=content,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    async def aroute(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolLike],
        async_llm_caller: Callable[
            [Sequence[Mapping[str, Any]], Optional[Sequence[ToolLike]]], Awaitable[Any]
        ],
        policy_override: Optional[Mapping[str, Any]] = None,
        now: Optional[str] = None,
        tool_choice: Any = "auto",
        shadow_inline: bool = False,
    ) -> RouteOutcome:
        """Asynchronously route one OpenAI chat turn."""
        t_start = time.perf_counter()
        req_id = uuid.uuid4().hex[:16]
        policy = self._effective_policy(policy_override)
        classified = classify_tools(tools, policy) if tools else []
        by_name = {c.name: c for c in classified}

        bypass_reason: Optional[str] = None
        if policy.mode == "llm_only":
            bypass_reason = "llm_only"
        elif not tools or tool_choice == "none":
            bypass_reason = "no_tools"
        elif policy.circuit_break_on_tool_error and has_prior_spancall_error(messages):
            bypass_reason = "prior_spancall_error"

        if bypass_reason is not None:
            t_llm = time.perf_counter()
            resp = await async_llm_caller(messages, tools)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            tcs, content, pt, ct = _extract_llm_response_info(resp)
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="llm_fallback",
                source="llm",
                spancall_ms=0.0,
                llm_ms=llm_ms,
                t_start=t_start,
                abstain_reason=bypass_reason,
                tool_calls=tcs,
                upstream_response=resp,
                content=content,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        eligible, gate_reason = self._filter_candidates(classified, policy, tool_choice)
        utterance = latest_user_utterance(messages)
        recent = rows_from_messages(messages, exclude_last_user=True)

        if policy.mode == "shadow":
            t_llm = time.perf_counter()
            resp = await async_llm_caller(messages, tools)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            tcs, content, pt, ct = _extract_llm_response_info(resp)
            saved_est = _estimate_schema_tokens_saved(messages, tools)

            async def _shadow_check_async() -> RouteOutcome:
                if gate_reason is not None:
                    res, sc_ms, err = None, 0.0, gate_reason
                else:
                    res, sc_ms, err = await self._run_engine_async(
                        utterance, [c.schema for c in eligible], recent, now, policy
                    )
                matched, prose_fp, sc_tool, margin, abst = self._compute_shadow_metrics(res, err, resp)
                return self._finalize_outcome(
                    req_id=req_id,
                    policy=policy,
                    decision="shadow_comparison",
                    source="llm",
                    spancall_ms=sc_ms,
                    llm_ms=llm_ms,
                    t_start=t_start,
                    tool_name=sc_tool,
                    joint_margin=margin,
                    abstain_reason=abst,
                    tool_calls=tcs,
                    upstream_response=resp,
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    est_saved=saved_est if (res is not None and getattr(res, "hit", False)) else 0,
                    shadow_matched=matched,
                    shadow_false_hit_on_prose=prose_fp,
                    emit=True,
                )

            if shadow_inline:
                return await _shadow_check_async()
            asyncio.create_task(_shadow_check_async())
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="shadow_comparison",
                source="llm",
                spancall_ms=0.0,
                llm_ms=llm_ms,
                t_start=t_start,
                tool_calls=tcs,
                upstream_response=resp,
                content=content,
                prompt_tokens=pt,
                completion_tokens=ct,
                emit=False,
            )

        if gate_reason is not None or not utterance.strip():
            reason = gate_reason or "empty_utterance"
            if policy.mode == "spancall_only":
                return self._finalize_outcome(
                    req_id=req_id,
                    policy=policy,
                    decision="abstain",
                    source="none",
                    spancall_ms=0.0,
                    llm_ms=0.0,
                    t_start=t_start,
                    abstain_reason=reason,
                )
            t_llm = time.perf_counter()
            resp = await async_llm_caller(messages, tools)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            tcs, content, pt, ct = _extract_llm_response_info(resp)
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="llm_fallback",
                source="llm",
                spancall_ms=0.0,
                llm_ms=llm_ms,
                t_start=t_start,
                abstain_reason=reason,
                tool_calls=tcs,
                upstream_response=resp,
                content=content,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        res, sc_ms, err = await self._run_engine_async(
            utterance, [c.schema for c in eligible], recent, now, policy
        )
        abstain_reason = err
        selected_tool: Optional[ClassifiedTool] = None
        if res is not None:
            tname = getattr(res, "tool_name", None)
            selected_tool = by_name.get(tname) if tname else None

        if res is not None and selected_tool is not None and bool(getattr(res, "hit", False)):
            payload = dict(getattr(res, "payload", None) or {})
            if selected_tool.risk_tier in policy.skip_risk_tiers or selected_tool.mode_override == "llm_only":
                abstain_reason = f"risk_tier:{selected_tool.risk_tier}"
            elif policy.mode in ("router_schema", "prefetch_router") and selected_tool.is_complex:
                abstain_reason = "complex_schema"
            elif policy.prevent_duplicate_calls:
                executed = extract_executed_calls(messages, by_name)
                if (selected_tool.name, _canon_args(payload)) in executed:
                    abstain_reason = "duplicate_call"

            if abstain_reason is None and not (
                policy.mode == "hybrid_fill_schema" and selected_tool.is_complex
            ):
                saved = _estimate_schema_tokens_saved(messages, tools)
                return self._finalize_outcome(
                    req_id=req_id,
                    policy=policy,
                    decision="spancall_hit",
                    source="spancall",
                    spancall_ms=sc_ms,
                    llm_ms=0.0,
                    t_start=t_start,
                    tool_name=selected_tool.name,
                    joint_margin=float(getattr(res, "joint_margin", 0.0) or 0.0),
                    tool_calls=[_openai_tool_call_dict(selected_tool.name, payload)],
                    est_saved=saved,
                )

        if res is not None and selected_tool is not None and abstain_reason is None:
            plan = self._prepare_hybrid_plan(res, selected_tool, policy)
            if plan is not None:
                known, missing = plan
                fill_msgs = self._build_hybrid_fill_prompt(messages, selected_tool.schema, known, missing)
                t_llm = time.perf_counter()
                fill_resp = await async_llm_caller(fill_msgs, None)
                llm_ms = (time.perf_counter() - t_llm) * 1000.0
                merged = self._finish_hybrid_merge(selected_tool.schema, known, missing, fill_resp)
                if merged is not None:
                    _ftcs, _fc, pt, ct = _extract_llm_response_info(fill_resp)
                    saved = max(0, sum(len(json.dumps(t, default=str)) for t in tools) // 4)
                    return self._finalize_outcome(
                        req_id=req_id,
                        policy=policy,
                        decision="hybrid_fill",
                        source="spancall+llm_fill",
                        spancall_ms=sc_ms,
                        llm_ms=llm_ms,
                        t_start=t_start,
                        tool_name=selected_tool.name,
                        joint_margin=float(getattr(res, "joint_margin", 0.0) or 0.0),
                        tool_calls=[_openai_tool_call_dict(selected_tool.name, merged)],
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        est_saved=saved,
                    )
                abstain_reason = "hybrid_fill_invalid"

        if abstain_reason is None:
            abstain_reason = (getattr(res, "abstain_reason", None) if res is not None else None) or "abstain"

        if policy.mode == "spancall_only":
            return self._finalize_outcome(
                req_id=req_id,
                policy=policy,
                decision="abstain",
                source="none",
                spancall_ms=sc_ms,
                llm_ms=0.0,
                t_start=t_start,
                tool_name=selected_tool.name if selected_tool else None,
                joint_margin=(
                    float(getattr(res, "joint_margin", 0.0) or 0.0) if res is not None else None
                ),
                abstain_reason=abstain_reason,
            )

        t_llm = time.perf_counter()
        resp = await async_llm_caller(messages, tools)
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        tcs, content, pt, ct = _extract_llm_response_info(resp)
        return self._finalize_outcome(
            req_id=req_id,
            policy=policy,
            decision="llm_fallback",
            source="llm",
            spancall_ms=sc_ms,
            llm_ms=llm_ms,
            t_start=t_start,
            tool_name=selected_tool.name if selected_tool else None,
            joint_margin=(
                float(getattr(res, "joint_margin", 0.0) or 0.0) if res is not None else None
            ),
            abstain_reason=abstain_reason,
            tool_calls=tcs,
            upstream_response=resp,
            content=content,
            prompt_tokens=pt,
            completion_tokens=ct,
        )
