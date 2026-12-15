"""Tests for Layer 0 & Layer 1: SpanCallEngine, PolicyConfig, Telemetry, and zero-torch imports."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from spancall.infer.base import BaseResolver, BaseResolveResult
from spancall.policy import PolicyConfig, ToolRule, classify_tools
from spancall.runtime import SpanCallEngine
from spancall.telemetry import CallbackSink, JsonlEventSink, ShadowAggregator, SpanCallEvent


class _FakeResolver(BaseResolver):
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def try_resolve(self, schema, utterance, recent_context=None, now=None, **kwargs):
        return self.try_resolve_candidates(
            [schema], utterance, recent_context=recent_context, now=now, **kwargs
        )

    def try_resolve_candidates(
        self, candidate_schemas, utterance, recent_context=None, now=None, **kwargs
    ):
        self.calls.append(
            {
                "tools": [t.name for t in candidate_schemas],
                "utterance": utterance,
                "recent_context": list(recent_context or ()),
                "now": now,
                "kwargs": dict(kwargs),
            }
        )
        return BaseResolveResult(
            hit=True,
            tool_name=candidate_schemas[0].name,
            payload={"q": utterance},
            joint_margin=0.45,
            status="hit",
            confidence=0.92,
        )


def test_top_level_import_stays_torch_free() -> None:
    code = (
        "import sys, spancall; "
        "from spancall import SpanCallEngine, PolicyConfig, ToolRule, SpanCallEvent, "
        "SpanCallRouter, SpanCallMeta, wrap_openai, PrefetchMiddleware; "
        "assert 'torch' not in sys.modules, 'torch must not be imported eagerly'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_policy_classification_priority_and_annotations() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "description": "Fetch order",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
            "annotations": {"readOnlyHint": True},
        },
        {
            "type": "function",
            "function": {
                "name": "refund_order",
                "description": "Issue refund",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
                "x-spancall": {"risk_tier": "low"},
            },
            "annotations": {"destructiveHint": True},
        },
        {
            "type": "function",
            "function": {
                "name": "create_chart",
                "description": "Chart",
                "parameters": {
                    "type": "object",
                    "properties": {"series": {"type": "array", "items": {"type": "number"}}},
                    "required": ["series"],
                },
            },
        },
    ]
    policy = PolicyConfig(
        tool_rules=[ToolRule("refund_*", risk_tier="high", mode="llm_only")],
    )
    assert policy.resolve_mode == "single_pass"

    classified = {c.name: c for c in classify_tools(tools, policy)}
    assert classified["get_order"].risk_tier == "read_only"
    assert classified["get_order"].allow_prefetch is True
    assert classified["get_order"].is_complex is False

    # ToolRule overrides x-spancall which overrides MCP annotations
    assert classified["refund_order"].risk_tier == "high"
    assert classified["refund_order"].allow_prefetch is False
    assert classified["refund_order"].mode_override == "llm_only"

    assert classified["create_chart"].is_complex is True
    assert classified["create_chart"].complex_params == ("series",)


def test_engine_sync_async_and_remote_default_single_pass() -> None:
    fake = _FakeResolver()
    engine = SpanCallEngine(fake, backend="custom")
    assert engine.resolve_mode == "single_pass"

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        }
    ]
    r1 = engine.resolve("hello world", tools, now="2026-12-11")
    assert r1.hit is True
    assert r1.tool_name == "search_docs"
    assert fake.calls[-1]["kwargs"]["resolve_mode"] == "single_pass"

    r2 = asyncio.run(engine.aresolve("async hello", tools))
    assert r2.hit is True
    batch = asyncio.run(
        engine.aresolve_batch(
            [{"utterance": "b1", "tools": tools}, {"utterance": "b2", "tools": tools}]
        )
    )
    assert len(batch) == 2

    remote_engine = SpanCallEngine.from_remote("http://127.0.0.1:9999", timeout_s=0.25)
    assert remote_engine.backend == "remote"
    assert remote_engine.resolver.default_options["resolve_mode"] == "single_pass"


def test_telemetry_jsonl_and_shadow_aggregator(tmp_path: Path) -> None:
    log_path = tmp_path / "events.jsonl"
    sink = JsonlEventSink(log_path)
    agg = ShadowAggregator()
    seen: List[SpanCallEvent] = []
    cb = CallbackSink(seen.append)

    ev1 = SpanCallEvent(
        request_id="r1",
        policy="shadow",
        decision="shadow_comparison",
        source="llm",
        spancall_ms=12.0,
        llm_ms=300.0,
        total_ms=312.0,
        prompt_tokens=100,
        completion_tokens=20,
        estimated_tokens_saved=120,
        tool_name="get_order",
        joint_margin=0.31,
        shadow_matched=True,
        shadow_false_hit_on_prose=False,
        resolve_mode="single_pass",
    )
    ev2 = SpanCallEvent(
        request_id="r2",
        policy="shadow",
        decision="shadow_comparison",
        source="llm",
        spancall_ms=10.0,
        llm_ms=200.0,
        total_ms=210.0,
        prompt_tokens=80,
        completion_tokens=15,
        estimated_tokens_saved=0,
        tool_name="get_order",
        joint_margin=0.05,
        shadow_matched=False,
        shadow_false_hit_on_prose=True,
        resolve_mode="single_pass",
    )
    for ev in (ev1, ev2):
        sink.emit(ev)
        agg.emit(ev)
        cb.emit(ev)

    assert len(seen) == 2
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and lines[0]["resolve_mode"] == "single_pass"
    summary = agg.summary()
    assert summary["shadow_total"] == 2
    assert summary["shadow_matched"] == 1
    assert summary["shadow_false_hit_on_prose"] == 1
    assert summary["shadow_agreement"] == 0.5
    assert summary["shadow_prose_fpr"] == 0.5
