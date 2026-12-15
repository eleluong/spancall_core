"""Tests for Layer 2B (PrefetchMiddleware) and Layer 2C (MCP, LangGraph, Agents SDK)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List

from spancall.infer.base import BaseResolver, BaseResolveResult
from spancall.integrations import (
    MCPToolAdapter,
    SpanCallChatModel,
    SpanCallMCPProxy,
    create_spancall_openai_client,
    make_prefetch_node,
)
from spancall.policy import PolicyConfig
from spancall.runtime import SpanCallEngine
from spancall.sdk.prefetch import PrefetchMiddleware


class _ChainResolver(BaseResolver):
    """Emits get_user on hop 0, then get_orders once user_id appears in recent_context."""

    def __init__(self, fail_on_second: bool = False) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.fail_on_second = fail_on_second

    def try_resolve(self, schema, utterance, recent_context=None, now=None, **kwargs):
        return self.try_resolve_candidates(
            [schema], utterance, recent_context=recent_context, now=now, **kwargs
        )

    def try_resolve_candidates(
        self, candidate_schemas, utterance, recent_context=None, now=None, **kwargs
    ):
        names = [t.name for t in candidate_schemas]
        ctx_map = {str(r.get("key")): str(r.get("value")) for r in (recent_context or ())}
        self.calls.append({"names": names, "ctx": ctx_map})
        uid_val = next((v for k, v in ctx_map.items() if k.endswith("user_id")), None)
        if uid_val is not None and "get_orders" in names:
            return BaseResolveResult(
                hit=True,
                tool_name="get_orders",
                payload={"user_id": uid_val},
                joint_margin=0.5,
            )
        if "get_user" in names and uid_val is None:
            return BaseResolveResult(
                hit=True,
                tool_name="get_user",
                payload={"email": "alice@example.com"},
                joint_margin=0.6,
            )
        return BaseResolveResult(hit=False, abstain_reason="done")


MCP_TOOLS = [
    {
        "name": "get_user",
        "description": "Lookup user by email",
        "inputSchema": {
            "type": "object",
            "properties": {"email": {"type": "string"}},
            "required": ["email"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "get_orders",
        "description": "List orders for user_id",
        "inputSchema": {
            "type": "object",
            "properties": {"user_id": {"type": "string"}},
            "required": ["user_id"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "delete_user",
        "description": "Delete user",
        "inputSchema": {
            "type": "object",
            "properties": {"user_id": {"type": "string"}},
            "required": ["user_id"],
        },
        "annotations": {"destructiveHint": True},
    },
]


def test_prefetch_middleware_chaining_and_error_discard() -> None:
    engine = SpanCallEngine(_ChainResolver())
    pf = PrefetchMiddleware(
        engine,
        policy=PolicyConfig(mode="prefetch_router", max_prefetch=3, max_chain_hops=2),
    )

    def _exec(name: str, args: Dict[str, Any]) -> Any:
        if name == "get_user":
            return {"user_id": "u_99"}
        if name == "get_orders":
            return [{"order_id": "o_1", "total": 42}]
        raise AssertionError(f"unexpected tool {name}")

    res = pf.run(
        messages=[{"role": "user", "content": "Check orders for alice@example.com"}],
        tools=MCP_TOOLS,
        executor=_exec,
    )
    # delete_user must never be eligible for prefetch
    for c in engine.resolver.calls:
        assert "delete_user" not in c["names"]

    assert [e["tool_name"] for e in res.executed] == ["get_user", "get_orders"]
    assert len(res.injected_messages) == 4  # 2 x (assistant + tool)
    assert res.messages[1]["tool_calls"][0]["id"].startswith("call_spancall_")

    # Error on speculative call discards the failed call silently
    def _failing_exec(name: str, args: Dict[str, Any]) -> Any:
        if name == "get_user":
            return {"user_id": "u_99"}
        return {"error": "db unavailable"}

    res_err = pf.run(
        messages=[{"role": "user", "content": "Check orders for alice@example.com"}],
        tools=MCP_TOOLS,
        executor=_failing_exec,
    )
    assert [e["tool_name"] for e in res_err.executed] == ["get_user"]
    assert len(res_err.injected_messages) == 2


def test_mcp_langgraph_and_agents_integrations() -> None:
    schemas, rules = MCPToolAdapter.from_mcp_tools(MCP_TOOLS)
    assert [s.name for s in schemas] == ["get_user", "get_orders", "delete_user"]
    assert schemas[0].risk_tier == "read_only"
    assert schemas[2].risk_tier == "high"
    assert any(r.pattern == "delete_user" and r.mode == "llm_only" for r in rules)

    engine = SpanCallEngine(_ChainResolver())
    proxy = SpanCallMCPProxy(engine, policy=PolicyConfig(max_prefetch=3, max_chain_hops=2))

    async def _async_exec(name: str, args: Dict[str, Any]) -> Any:
        if name == "get_user":
            return {"user_id": "u_7"}
        return {"orders": ["o_77"]}

    pf_res = asyncio.run(
        proxy.aprefetch(
            messages=[{"role": "user", "content": "Find orders for alice@example.com"}],
            mcp_tools=MCP_TOOLS,
            executor=_async_exec,
        )
    )
    assert [e["tool_name"] for e in pf_res.executed] == ["get_user", "get_orders"]

    # LangGraph prefetch node accepts LangChain-like messages and returns incremental injected messages
    pf = PrefetchMiddleware(engine, policy=PolicyConfig(max_prefetch=3, max_chain_hops=2))
    node = make_prefetch_node(pf, _async_exec, tools=MCP_TOOLS)
    state_out = asyncio.run(
        node({"messages": [SimpleNamespace(type="human", content="Orders for alice@example.com")]})
    )
    assert len(state_out["messages"]) == 4
    assert len(state_out["spancall_prefetch"]) == 2

    # SpanCallChatModel routes without calling base model on hit
    class _FakeBaseModel:
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, msgs, **kwargs):
            return {"role": "assistant", "content": "llm"}

        async def ainvoke(self, msgs, **kwargs):
            return {"role": "assistant", "content": "llm"}

    cm = SpanCallChatModel(_FakeBaseModel(), engine=engine).bind_tools(MCP_TOOLS)
    out = cm.invoke([{"role": "user", "content": "Lookup alice@example.com"}])
    assert out["tool_calls"][0]["function"]["name"] == "get_user"

    # OpenAI Agents SDK helper wraps client cleanly
    dummy_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: None))
    )
    wrapped = create_spancall_openai_client(engine, openai_client=dummy_client, is_async=False)
    assert hasattr(wrapped, "spancall_router")
