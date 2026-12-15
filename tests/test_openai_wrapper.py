"""Tests for Layer 2A: SpanCallRouter and wrap_openai (sync, async, stream, shadow, hybrid)."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from spancall.infer.base import BaseResolver, BaseResolveResult
from spancall.policy import PolicyConfig
from spancall.runtime import SpanCallEngine
from spancall.sdk.openai_wrapper import wrap_openai
from spancall.telemetry import ShadowAggregator


class _StubResolver(BaseResolver):
    def __init__(self, fn) -> None:
        self._fn = fn
        self.calls: List[Dict[str, Any]] = []

    def try_resolve(self, schema, utterance, recent_context=None, now=None, **kwargs):
        return self.try_resolve_candidates(
            [schema], utterance, recent_context=recent_context, now=now, **kwargs
        )

    def try_resolve_candidates(
        self, candidate_schemas, utterance, recent_context=None, now=None, **kwargs
    ):
        self.calls.append(
            {"tools": [t.name for t in candidate_schemas], "utterance": utterance, "kwargs": kwargs}
        )
        return self._fn(candidate_schemas, utterance, recent_context, now, kwargs)


def _mk_llm_completion(
    *,
    tool_name: Optional[str] = None,
    arguments: Optional[Dict[str, Any]] = None,
    content: Optional[str] = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 25,
) -> Any:
    tcs = None
    if tool_name is not None:
        tcs = [
            SimpleNamespace(
                id="call_llm_1",
                type="function",
                function=SimpleNamespace(name=tool_name, arguments=json.dumps(arguments or {})),
            )
        ]
    return SimpleNamespace(
        id="chatcmpl_llm_1",
        object="chat.completion",
        created=0,
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                index=0,
                finish_reason="tool_calls" if tcs else "stop",
                message=SimpleNamespace(role="assistant", content=content, tool_calls=tcs),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class _SyncOpenAIStub:
    def __init__(self, fn) -> None:
        self.calls: List[Dict[str, Any]] = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls.append(dict(kwargs))
                return fn(kwargs)

        self.chat = SimpleNamespace(completions=_Completions())
        self.models = "forwarded_attr"


class _AsyncOpenAIStub:
    def __init__(self, fn) -> None:
        self.calls: List[Dict[str, Any]] = []
        outer = self

        class _Completions:
            async def create(self, **kwargs):
                outer.calls.append(dict(kwargs))
                return fn(kwargs)

        self.chat = SimpleNamespace(completions=_Completions())


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "type": "function",
        "function": {
            "name": "plot_series",
            "description": "Plot values",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "values": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["title", "values"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_account",
            "description": "Delete account",
            "parameters": {
                "type": "object",
                "properties": {"account_id": {"type": "string"}},
                "required": ["account_id"],
            },
        },
        "annotations": {"destructiveHint": True},
    },
]


def test_wrap_openai_hit_stream_passthrough_and_extra_body() -> None:
    stub_resolver = _StubResolver(
        lambda schemas, utt, ctx, now, kw: BaseResolveResult(
            hit=True, tool_name="get_weather", payload={"location": "Hanoi"}, joint_margin=0.6
        )
    )
    engine = SpanCallEngine(stub_resolver)
    llm_stub = _SyncOpenAIStub(lambda kw: _mk_llm_completion(content="upstream"))
    client = wrap_openai(llm_stub, engine=engine, policy=PolicyConfig(mode="router_schema"))

    # Attribute forwarding preserved
    assert client.models == "forwarded_attr"

    # 1. Clean hit -> 0 LLM calls, synthetic call_spancall_* id, usage 0
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather in Hanoi"}],
        tools=TOOLS,
        extra_body={"spancall": {"now": "2026-12-11", "resolve_mode": "two_step"}},
    )
    assert len(llm_stub.calls) == 0
    tc = resp.choices[0].message.tool_calls[0]
    assert tc.id.startswith("call_spancall_")
    assert tc.function.name == "get_weather"
    assert json.loads(tc.function.arguments) == {"location": "Hanoi"}
    assert resp.usage.total_tokens == 0
    assert resp.spancall.source == "spancall"
    assert resp.spancall.resolve_mode == "two_step"

    # 2. Stream hit -> 2 synthetic chunks
    stream_it = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather in Hanoi"}],
        tools=TOOLS,
        stream=True,
    )
    chunks = list(stream_it)
    assert len(chunks) == 2
    assert chunks[0].choices[0].delta.tool_calls[0].function.name == "get_weather"
    assert chunks[1].choices[0].finish_reason == "tool_calls"

    # 3. tool_choice="none" bypasses SpanCall and strips extra_body.spancall
    resp_bypass = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather in Hanoi"}],
        tools=TOOLS,
        tool_choice="none",
        extra_body={"spancall": {"now": "2026-12-11"}},
    )
    assert len(llm_stub.calls) == 1
    assert "extra_body" not in llm_stub.calls[0]
    assert resp_bypass.spancall.source == "llm"


def test_wrap_openai_async_hybrid_fill_and_circuit_breakers() -> None:
    def _res_fn(schemas, utt, ctx, now, kw):
        return BaseResolveResult(
            hit=True,
            tool_name="plot_series",
            payload={"title": "CPU", "values": [1]},
            payload_partial={"title": "CPU"},
            joint_margin=0.4,
        )

    engine = SpanCallEngine(_StubResolver(_res_fn))
    async_llm = _AsyncOpenAIStub(lambda kw: _mk_llm_completion(content='{"values": [10, 20, 30]}'))
    client = wrap_openai(async_llm, engine=engine, policy=PolicyConfig(mode="hybrid_fill_schema"))

    async def _run() -> None:
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Plot CPU as 10, 20, 30"}],
            tools=TOOLS,
        )
        assert resp.spancall.decision == "hybrid_fill"
        assert resp.spancall.source == "spancall+llm_fill"
        # Upstream fill prompt had tools removed
        assert "tools" not in async_llm.calls[0]
        args = json.loads(resp.choices[0].message.tool_calls[0].function.arguments)
        assert args == {"title": "CPU", "values": [10, 20, 30]}

    asyncio.run(_run())

    # Circuit breaker: prior call_spancall_* error forces LLM fallback
    sync_llm = _SyncOpenAIStub(lambda kw: _mk_llm_completion(content="Recovered via LLM"))
    sync_stub = _StubResolver(
        lambda *a: BaseResolveResult(
            hit=True, tool_name="get_weather", payload={"location": "Paris"}
        )
    )
    sync_client = wrap_openai(
        sync_llm, engine=SpanCallEngine(sync_stub), policy=PolicyConfig(mode="router_schema")
    )

    msgs_with_err = [
        {"role": "user", "content": "Weather in Paris"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_spancall_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location":"Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_spancall_123", "content": '{"error": "timeout"}'},
    ]
    r_err = sync_client.chat.completions.create(
        model="gpt-4o-mini", messages=msgs_with_err, tools=TOOLS
    )
    assert r_err.spancall.source == "llm"
    assert r_err.spancall.abstain_reason == "prior_spancall_error"
    assert len(sync_stub.calls) == 0

    # Duplicate guard blocks identical repeat read_only call, unless a write happened
    msgs_dup = [
        {"role": "user", "content": "Check Hanoi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location":"Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 20}'},
    ]
    r_dup = sync_client.chat.completions.create(model="gpt-4o-mini", messages=msgs_dup, tools=TOOLS)
    assert r_dup.spancall.source == "llm"
    assert r_dup.spancall.abstain_reason == "duplicate_call"


def test_shadow_mode_and_timeout_fail_open() -> None:
    agg = ShadowAggregator()
    stub = _StubResolver(
        lambda *a: BaseResolveResult(
            hit=True, tool_name="get_weather", payload={"location": "Hanoi"}, joint_margin=0.5
        )
    )
    llm_stub = _SyncOpenAIStub(
        lambda kw: _mk_llm_completion(content="Here is a joke about compilers.")
    )
    client = wrap_openai(
        llm_stub,
        engine=SpanCallEngine(stub),
        policy=PolicyConfig(mode="shadow"),
        sinks=[agg],
        shadow_inline=True,
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Tell me a joke"}],
        tools=TOOLS,
    )
    assert resp.choices[0].message.content == "Here is a joke about compilers."
    assert resp.spancall.decision == "shadow_comparison"
    s = agg.summary()
    assert s["shadow_total"] == 1
    assert s["shadow_matched"] == 0
    assert s["shadow_false_hit_on_prose"] == 1

    # Timeout SLA triggers fail-open to LLM
    def _slow_resolver(*a):
        time.sleep(0.15)
        return BaseResolveResult(hit=True, tool_name="get_weather", payload={"location": "Hanoi"})

    slow_client = wrap_openai(
        _SyncOpenAIStub(lambda kw: _mk_llm_completion(content="ok")),
        engine=SpanCallEngine(_StubResolver(_slow_resolver)),
        policy=PolicyConfig(mode="router_schema", spancall_timeout_ms=20.0, fail_open=True),
    )
    r_to = slow_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Weather in Hanoi"}],
        tools=TOOLS,
    )
    assert r_to.spancall.source == "llm"
    assert r_to.spancall.abstain_reason == "spancall_timeout"
