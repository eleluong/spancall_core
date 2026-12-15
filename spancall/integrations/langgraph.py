"""LangGraph / LangChain thin adapters (Layer 2C).

Zero hard imports of ``langgraph`` or ``langchain_core`` so the core SDK works
without optional framework extras installed.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

from spancall.policy import PolicyConfig, ToolLike
from spancall.runtime import SpanCallEngine
from spancall.sdk.prefetch import PrefetchMiddleware
from spancall.sdk.router import SpanCallRouter

__all__ = ["make_prefetch_node", "SpanCallChatModel"]


def _normalize_langchain_message(msg: Any) -> Dict[str, Any]:
    if isinstance(msg, Mapping):
        return dict(msg)
    role_raw = str(getattr(msg, "type", getattr(msg, "role", "user"))).lower()
    role_map = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
    role = role_map.get(role_raw, role_raw)
    out: Dict[str, Any] = {"role": role, "content": getattr(msg, "content", None)}
    tcs = getattr(msg, "tool_calls", None)
    if tcs:
        norm_tcs = []
        for tc in tcs:
            if isinstance(tc, Mapping):
                norm_tcs.append(
                    {
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("args") or {}),
                        },
                    }
                )
        if norm_tcs:
            out["tool_calls"] = norm_tcs
    if role == "tool" and getattr(msg, "tool_call_id", None):
        out["tool_call_id"] = getattr(msg, "tool_call_id")
    return out


def make_prefetch_node(
    prefetch: PrefetchMiddleware,
    executor: Callable[[str, Dict[str, Any]], Any | Awaitable[Any]],
    *,
    tools: Optional[Sequence[ToolLike]] = None,
    now_key: str = "now",
) -> Callable[[Mapping[str, Any]], Awaitable[Dict[str, Any]]]:
    """Build an async LangGraph node ``state -> {"messages": injected_messages}``."""

    async def _node(state: Mapping[str, Any]) -> Dict[str, Any]:
        raw_msgs = state.get("messages") or ()
        norm_msgs = [_normalize_langchain_message(m) for m in raw_msgs]
        eff_tools = tools if tools is not None else (state.get("tools") or ())
        now_val = state.get(now_key)
        res = await prefetch.arun(
            messages=norm_msgs,
            tools=eff_tools,
            executor=executor,
            now=str(now_val) if now_val is not None else None,
        )
        return {"messages": res.injected_messages, "spancall_prefetch": res.executed}

    return _node


class SpanCallChatModel:
    """Thin wrapper around a LangChain-style chat model (``invoke`` / ``ainvoke`` / ``bind_tools``)."""

    def __init__(
        self,
        model: Any,
        *,
        engine: SpanCallEngine,
        policy: Optional[PolicyConfig] = None,
        tools: Optional[Sequence[ToolLike]] = None,
    ) -> None:
        self._model = model
        self._router = SpanCallRouter(engine=engine, policy=policy)
        self._bound_tools: List[ToolLike] = list(tools or ())

    def bind_tools(self, tools: Sequence[ToolLike], **kwargs: Any) -> "SpanCallChatModel":
        bound = (
            self._model.bind_tools(tools, **kwargs)
            if hasattr(self._model, "bind_tools")
            else self._model
        )
        return SpanCallChatModel(
            bound,
            engine=self._router.engine,
            policy=self._router.policy,
            tools=tools,
        )

    def invoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        norm = [_normalize_langchain_message(m) for m in messages]

        def _llm(msgs: Sequence[Mapping[str, Any]], call_tools: Optional[Sequence[Any]]) -> Any:
            if call_tools is None and hasattr(self._model, "invoke"):
                return self._model.invoke(list(msgs), **kwargs)
            return self._model.invoke(list(msgs), **kwargs)

        outcome = self._router.route_sync(
            messages=norm,
            tools=self._bound_tools,
            llm_caller=_llm,
        )
        if outcome.upstream_response is not None:
            return outcome.upstream_response
        return {"role": "assistant", "content": outcome.content, "tool_calls": outcome.tool_calls}

    async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        norm = [_normalize_langchain_message(m) for m in messages]

        async def _llm_async(
            msgs: Sequence[Mapping[str, Any]], call_tools: Optional[Sequence[Any]]
        ) -> Any:
            del call_tools
            return await self._model.ainvoke(list(msgs), **kwargs)

        outcome = await self._router.aroute(
            messages=norm,
            tools=self._bound_tools,
            async_llm_caller=_llm_async,
        )
        if outcome.upstream_response is not None:
            return outcome.upstream_response
        return {"role": "assistant", "content": outcome.content, "tool_calls": outcome.tool_calls}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)
