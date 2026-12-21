"""Verification tests for Stage 1 (agent router/loop upgrades) and Stage 2 (Simple τ-bench Retail)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from scripts.eval.eval_tau_bench import (
    DeterministicTauRetailBackend,
    run_simple_tau_retail,
)
from scripts.eval.eval_tau_bench import main as eval_tau_main
from spancall.agent.backends.base import BaseLLMBackend
from spancall.agent.loop import ReActAgentLoop
from spancall.agent.router import IntegrationVariant, RouterMode, ToolCallRouter
from spancall.agent.tools.tau_retail import (
    ScriptedUserSimulator,
    SimpleTauRetailEnvironment,
    build_simple_tau_retail_suite,
    make_tau_retail_tools,
)
from spancall.agent.trace import RoutingDecision
from spancall.data.schema import ToolDefinition
from spancall.infer.base import NoOpResolver, ResolveResult


class _ScriptedResolver:
    """Returns a scripted sequence of ResolveResult objects."""

    def __init__(self, outcomes: List[ResolveResult]) -> None:
        self.outcomes = list(outcomes)
        self.calls: List[Dict[str, Any]] = []

    def try_resolve_candidates(
        self,
        candidate_schemas: List[ToolDefinition],
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Any = None,
    ) -> ResolveResult:
        self.calls.append({"utterance": utterance, "recent_context": recent_context})
        if not self.outcomes:
            return ResolveResult(hit=False, abstain_reason="exhausted")
        return self.outcomes.pop(0)


class _ScriptedBackend(BaseLLMBackend):
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def generate_tool_call(
        self,
        messages: List[Dict[str, Any]],
        tools: List[ToolDefinition],
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        self.calls.append({"messages": list(messages), "tools": list(tools)})
        if not self.responses:
            return {"tool_name": None, "arguments": None, "text": "Done."}
        return self.responses.pop(0)

    def generate_response(self, messages: List[Dict[str, Any]], temperature: float = 0.0) -> str:
        return "Done."


# --------------------------------------------------------------------------- #
# Stage 1: RouterMode.ROUTER_SCHEMA, duplicate guard, risk_tier gate, prose
# --------------------------------------------------------------------------- #
def test_router_schema_delegates_array_tool_to_llm() -> None:
    tools = make_tau_retail_tools()
    resolver = _ScriptedResolver(
        [
            ResolveResult(
                hit=True,
                tool_name="return_delivered_order_items",
                payload={
                    "order_id": "#W2002",
                    "item_ids": ["item_401_white"],
                    "payment_method_id": "gift_card_4412001",
                },
            )
        ]
    )
    backend = _ScriptedBackend(
        [
            {
                "tool_name": "return_delivered_order_items",
                "arguments": {
                    "order_id": "#W2002",
                    "item_ids": ["item_401_white"],
                    "payment_method_id": "gift_card_4412001",
                },
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        ]
    )
    router = ToolCallRouter(resolver=resolver, llm_backend=backend, mode=RouterMode.ROUTER_SCHEMA)  # type: ignore[arg-type]
    res, step = router.route_turn("Return item_401_white", [], tools)
    assert res["spancall"] is False
    assert step is not None
    assert step.decision == RoutingDecision.LLM_FALLBACK
    assert step.spancall_features["router_gate_reason"] == "complex_schema"
    assert len(backend.calls) == 1


def test_router_risk_tier_gate_delegates_high_risk_write_tool() -> None:
    tools = make_tau_retail_tools()
    resolver = _ScriptedResolver(
        [
            ResolveResult(
                hit=True,
                tool_name="cancel_pending_order",
                payload={"order_id": "#W1001", "reason": "ordered by mistake"},
            )
        ]
    )
    backend = _ScriptedBackend(
        [
            {
                "tool_name": None,
                "arguments": None,
                "text": "Please confirm you want to cancel #W1001.",
            }
        ]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.ROUTER_SCHEMA,
        skip_risk_tiers=("high",),
    )
    res, step = router.route_turn("Cancel #W1001", [], tools)
    assert res["hit"] is False
    assert res["text"] == "Please confirm you want to cancel #W1001."
    assert step is not None
    assert step.spancall_features["router_gate_reason"] == "risk_tier:high"


def test_router_duplicate_call_guard_prevents_loop() -> None:
    make_tau_retail_tools()
    dup_hit = ResolveResult(
        hit=True,
        tool_name="get_order_details",
        payload={"order_id": "#W1001"},
    )
    resolver = _ScriptedResolver([dup_hit, dup_hit])
    backend = _ScriptedBackend(
        [{"tool_name": None, "arguments": None, "text": "Order #W1001 is pending."}]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.ROUTER_SCHEMA,
        variant=IntegrationVariant.S_INJECT,
    )
    env = SimpleTauRetailEnvironment(
        goal_checker=lambda db, h: any(c["tool_name"] == "get_order_details" for c in h)
    )
    loop = ReActAgentLoop(
        router=router,
        environment=env,
        max_turns=5,
        prevent_duplicate_calls=True,
    )
    trace = loop.run_task(
        "Check order #W1001",
        "dup_guard_test",
        user_simulator=ScriptedUserSimulator([]),
    )
    assert trace.task_success is True
    assert len(trace.steps) == 2
    assert trace.steps[0].decision == RoutingDecision.SPANCALL_HIT
    assert trace.steps[1].decision == RoutingDecision.LLM_FALLBACK
    assert trace.steps[1].spancall_features["router_gate_reason"] == "duplicate_call"


def test_shadow_mode_flags_false_hit_on_prose() -> None:
    tools = make_tau_retail_tools()
    resolver = _ScriptedResolver(
        [ResolveResult(hit=True, tool_name="get_order_details", payload={"order_id": "#W1001"})]
    )
    backend = _ScriptedBackend(
        [{"tool_name": None, "arguments": None, "text": "Your order is pending."}]
    )
    router = ToolCallRouter(resolver=resolver, llm_backend=backend, mode=RouterMode.SHADOW)  # type: ignore[arg-type]
    res, step = router.route_turn("Thanks!", [], tools)
    assert res["hit"] is False
    assert res["text"] == "Your order is pending."
    assert res["shadow_false_hit_on_prose"] is True
    assert step is not None


# --------------------------------------------------------------------------- #
# Stage 2: Full Simple τ-bench Retail suite (10 tasks) + CLI trace export
# --------------------------------------------------------------------------- #
def test_simple_tau_retail_all_10_tasks_succeed_with_deterministic_backend() -> None:
    summaries, traces_by_mode = run_simple_tau_retail(
        resolver=NoOpResolver(),
        backend=DeterministicTauRetailBackend(),
        modes=["llm_only", "router_schema", "shadow"],
        skip_risk_tiers=("high",),
    )
    assert len(summaries) == 3
    for s in summaries:
        assert s["tasks"] == 10
        assert s["success_rate"] == 1.0, f"Mode {s['mode']} failed: {s}"
        assert s["diagnostic_buckets"].get("tool_exec_error", 0) == 0
    assert len(traces_by_mode["router_schema"]) == 10


def test_openai_adapter_normalizes_injected_tool_call_arguments_to_json_str() -> None:
    from spancall.agent.backends.openai_adapter import _normalize_openai_messages

    raw_msgs = [
        {"role": "user", "content": "Check #W1001"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_order_details", "arguments": {"order_id": "#W1001"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "name": "get_order_details", "content": "{}"},
    ]
    norm = _normalize_openai_messages(raw_msgs)
    args_val = norm[1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args_val, str)
    assert json.loads(args_val) == {"order_id": "#W1001"}
    # Original input is not mutated
    assert isinstance(raw_msgs[1]["tool_calls"][0]["function"]["arguments"], dict)


def test_hybrid_fill_schema_preserves_grounded_scalars_and_enforces_risk_tier_on_partial() -> None:
    tools = make_tau_retail_tools()
    # 1) Complex tool hit: keeps grounded scalar order_id & payment_method_id, asks LLM only for item_ids
    resolver_complex = _ScriptedResolver(
        [
            ResolveResult(
                hit=True,
                tool_name="return_delivered_order_items",
                payload={
                    "order_id": "#W2002",
                    "item_ids": "bad_scalar",
                    "payment_method_id": "gift_card_4412001",
                },
            )
        ]
    )
    backend_complex = _ScriptedBackend(
        [
            {
                "tool_name": "return_delivered_order_items",
                "arguments": {"item_ids": ["item_401_white"]},
                "usage": {"prompt_tokens": 30, "completion_tokens": 10},
            }
        ]
    )
    router_complex = ToolCallRouter(
        resolver=resolver_complex,  # type: ignore[arg-type]
        llm_backend=backend_complex,
        mode=RouterMode.HYBRID_FILL_SCHEMA,
    )
    res, step = router_complex.route_turn("Return item_401_white from #W2002", [], tools)
    assert res["hit"] is True
    assert res["hybrid_fill"] is True
    assert res["arguments"] == {
        "order_id": "#W2002",
        "item_ids": ["item_401_white"],
        "payment_method_id": "gift_card_4412001",
    }
    assert step is not None
    assert step.decision == RoutingDecision.HYBRID_FILL

    # 2) Partial high-risk write tool: risk_tier gate forces full LLM fallback (never hybrid-fills)
    resolver_risk = _ScriptedResolver(
        [
            ResolveResult(
                hit=False,
                tool_name="cancel_pending_order",
                payload_partial={"order_id": "#W1001"},
                missing_required=["reason"],
            )
        ]
    )
    backend_risk = _ScriptedBackend(
        [{"tool_name": None, "arguments": None, "text": "Please confirm cancellation."}]
    )
    router_risk = ToolCallRouter(
        resolver=resolver_risk,  # type: ignore[arg-type]
        llm_backend=backend_risk,
        mode=RouterMode.HYBRID_FILL_SCHEMA,
        skip_risk_tiers=("high",),
    )
    res2, step2 = router_risk.route_turn("Cancel #W1001", [], tools)
    assert res2["hit"] is False
    assert res2["text"] == "Please confirm cancellation."
    assert step2 is not None
    assert step2.spancall_features["router_gate_reason"] == "risk_tier:high"


def test_overflow_telemetry_fires_on_context_overflow_abstain_and_seq_tokens() -> None:
    resolver = _ScriptedResolver(
        [
            ResolveResult(
                hit=False,
                abstain_reason="context_overflow: 4200 tokens > L_max=4096",
                features={"context_overflow_seq": True},
            )
        ]
    )
    backend = _ScriptedBackend([{"tool_name": None, "arguments": None, "text": "Handled by LLM."}])
    router = ToolCallRouter(resolver=resolver, llm_backend=backend, mode=RouterMode.ROUTER_SCHEMA)  # type: ignore[arg-type]
    env = SimpleTauRetailEnvironment()
    loop = ReActAgentLoop(router=router, environment=env, max_turns=3)
    trace = loop.run_task("Long prompt", "overflow_test", user_simulator=ScriptedUserSimulator([]))
    assert trace.steps[0].spancall_features.get("context_overflow_seq") is True


def test_duplicate_guard_allows_reread_after_state_mutation() -> None:
    """After a mutation sets state_changed=True, re-reading get_order_details must not be blocked."""
    get_ord = ResolveResult(hit=True, tool_name="get_order_details", payload={"order_id": "#W1001"})
    cancel_ord = ResolveResult(
        hit=True,
        tool_name="cancel_pending_order",
        payload={"order_id": "#W1001", "reason": "ordered by mistake"},
    )
    resolver = _ScriptedResolver(
        [get_ord, cancel_ord, get_ord, ResolveResult(hit=False, abstain_reason="done")]
    )
    backend = _ScriptedBackend(
        [{"tool_name": None, "arguments": None, "text": "Verified cancelled."}]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.ROUTER_SCHEMA,
        variant=IntegrationVariant.S_INJECT,
    )
    env = SimpleTauRetailEnvironment(
        goal_checker=lambda db, h: db["orders"]["#W1001"]["status"] == "cancelled"
    )
    loop = ReActAgentLoop(router=router, environment=env, max_turns=6, prevent_duplicate_calls=True)
    trace = loop.run_task(
        "Cancel and re-check #W1001", "reread_test", user_simulator=ScriptedUserSimulator([])
    )
    assert trace.task_success is True
    # Turn 0: get_order_details (hit), Turn 1: cancel_pending_order (hit, state_changed=True),
    # Turn 2: get_order_details AGAIN (hit, NOT blocked by duplicate_call!)
    assert trace.steps[0].decision == RoutingDecision.SPANCALL_HIT
    assert trace.steps[1].decision == RoutingDecision.SPANCALL_HIT
    assert trace.steps[2].decision == RoutingDecision.SPANCALL_HIT
    assert trace.steps[2].selected_tool == "get_order_details"


def test_task_08_fails_if_cancel_is_attempted_on_delivered_order() -> None:
    task_08 = next(
        t
        for t in build_simple_tau_retail_suite()
        if t.task_id == "tau_retail_08_cannot_cancel_delivered"
    )
    env = SimpleTauRetailEnvironment(goal_checker=task_08.goal_checker)
    env.execute("get_order_details", {"order_id": "#W1002"})
    assert env.evaluate_task_success() is True
    # Attempting cancel_pending_order violates policy even though the DB stays "delivered"
    env.execute("cancel_pending_order", {"order_id": "#W1002", "reason": "no longer needed"})
    assert env.evaluate_task_success() is False


def test_simple_tau_retail_spancall_fast_path_reduces_llm_calls() -> None:
    """When SpanCall resolves read-only lookups, LLM calls drop while preserving 100% success."""
    tasks = build_simple_tau_retail_suite()[:2]  # 2 lookup-chain tasks
    # Task 1: find_user_id_by_name_zip -> get_order_details -> abstain (LLM prose)
    # Task 2: find_user_id_by_email -> get_user_details -> abstain (LLM prose)
    resolver = _ScriptedResolver(
        [
            ResolveResult(
                hit=True,
                tool_name="find_user_id_by_name_zip",
                payload={"first_name": "Yusuf", "last_name": "Rossi", "zip": "10003"},
            ),
            ResolveResult(hit=True, tool_name="get_order_details", payload={"order_id": "#W1001"}),
            ResolveResult(hit=False, abstain_reason="done"),
            ResolveResult(
                hit=True,
                tool_name="find_user_id_by_email",
                payload={"email": "mei.chen@example.com"},
            ),
            ResolveResult(
                hit=True, tool_name="get_user_details", payload={"user_id": "mei_chen_4412"}
            ),
            ResolveResult(hit=False, abstain_reason="done"),
        ]
    )
    summaries, _ = run_simple_tau_retail(
        resolver=resolver,
        backend=DeterministicTauRetailBackend(),
        modes=["llm_only", "router_schema"],
        tasks=tasks,
    )
    llm_only = next(s for s in summaries if s["mode"] == "llm_only")
    router_schema = next(s for s in summaries if s["mode"] == "router_schema")
    assert llm_only["success_rate"] == 1.0
    assert router_schema["success_rate"] == 1.0
    assert router_schema["total_spancall_hits"] == 4
    assert router_schema["total_llm_calls"] < llm_only["total_llm_calls"]


def test_eval_tau_bench_cli_writes_traces_and_summary(tmp_path: Path) -> None:
    rc = eval_tau_main(
        [
            "--backend",
            "deterministic",
            "--modes",
            "llm_only",
            "router_schema",
            "--limit",
            "3",
            "--skip-high-risk",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 2
    assert all(row["success_rate"] == 1.0 for row in summary)
    trace_lines = (
        (tmp_path / "traces_router_schema.jsonl").read_text(encoding="utf-8").strip().splitlines()
    )
    assert len(trace_lines) == 3


# --------------------------------------------------------------------------- #
# Phase 1-2 Upgrades: pre-H1 masking, PREFETCH_ROUTER, virtual tools, quotas
# --------------------------------------------------------------------------- #
class _SchemaAwareResolver:
    """Resolver stub that records candidate_schemas passed by the router."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.seen_candidate_names: List[List[str]] = []

    def try_resolve_candidates(
        self,
        candidate_schemas: List[ToolDefinition],
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Any = None,
    ) -> ResolveResult:
        names = [t.name for t in candidate_schemas]
        self.seen_candidate_names.append(names)
        return self.handler(candidate_schemas, utterance, recent_context)


def test_pre_h1_mask_excludes_high_risk_and_complex_tools_and_retries_non_dup() -> None:
    tools = make_tau_retail_tools()
    seen_calls = 0

    def _handler(cands: List[ToolDefinition], utt: str, ctx: Any) -> ResolveResult:
        nonlocal seen_calls
        seen_calls += 1
        names = {t.name for t in cands}
        # Forbidden high-risk and complex array tools were masked before H1.
        assert "cancel_pending_order" not in names
        assert "return_delivered_order_items" not in names
        assert "modify_pending_order_items" not in names
        # First pass picks already-executed find_user_id_by_name_zip; retry picks get_order_details.
        if "find_user_id_by_name_zip" in names:
            return ResolveResult(
                hit=True,
                tool_name="find_user_id_by_name_zip",
                payload={"first_name": "Yusuf", "last_name": "Rossi", "zip": "10003"},
            )
        return ResolveResult(
            hit=True, tool_name="get_order_details", payload={"order_id": "#W1001"}
        )

    resolver = _SchemaAwareResolver(_handler)
    backend = _ScriptedBackend([])
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.ROUTER_SCHEMA,
        skip_risk_tiers=("high",),
        pre_h1_mask=True,
    )
    executed = {
        (
            "find_user_id_by_name_zip",
            '{"first_name": "Yusuf", "last_name": "Rossi", "zip": "10003"}',
        )
    }
    res, step = router.route_turn("Check #W1001", [], tools, executed_calls=executed)
    assert seen_calls == 2
    assert res["hit"] is True
    assert res["spancall"] is True
    assert res["tool_name"] == "get_order_details"
    assert step is not None and step.decision == RoutingDecision.SPANCALL_HIT


def test_post_h1_default_routes_high_risk_and_complex_to_llm_instead_of_misfiring() -> None:
    tools = make_tau_retail_tools()

    def _handler(cands: List[ToolDefinition], utt: str, ctx: Any) -> ResolveResult:
        names = {t.name for t in cands}
        # Default post-H1 gating keeps high-risk and complex tools visible to H1
        # so confirmation/write turns do not force-fire read-only lookups.
        assert "cancel_pending_order" in names
        assert "modify_pending_order_items" in names
        return ResolveResult(
            hit=True,
            tool_name="cancel_pending_order",
            payload={"order_id": "#W1001", "reason": "ordered by mistake"},
        )

    resolver = _SchemaAwareResolver(_handler)
    backend = _ScriptedBackend(
        [{"hit": True, "tool_name": "cancel_pending_order", "arguments": {"order_id": "#W1001", "reason": "ordered by mistake"}}]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.ROUTER_SCHEMA,
        skip_risk_tiers=("high",),
    )
    res, step = router.route_turn("Yes, please cancel #W1001.", [], tools)
    assert res["spancall"] is False
    assert res["tool_name"] == "cancel_pending_order"
    assert step is not None and step.decision == RoutingDecision.LLM_FALLBACK
    assert step.spancall_features["router_gate_reason"] == "risk_tier:high"


def test_prefetch_router_extracts_multiple_and_chains_on_tool_output() -> None:
    # Task 2: "Please look up my account using my email mei.chen@example.com and tell me my recent orders."
    # Turn 0 prefetch extracts find_user_id_by_email -> returns user_id -> event-driven chain
    # unlocks get_user_details(user_id) -> task succeeds with 0 LLM tool-calling turns needed!
    task = build_simple_tau_retail_suite()[1]

    def _handler(cands: List[ToolDefinition], utt: str, ctx: Any) -> ResolveResult:
        names = {t.name for t in cands}
        if "find_user_id_by_email" in names:
            return ResolveResult(
                hit=True,
                tool_name="find_user_id_by_email",
                payload={"email": "mei.chen@example.com"},
            )
        if "get_user_details" in names and any(
            "mei_chen_4412" in str(r.get("value", "")) for r in (ctx or [])
        ):
            return ResolveResult(
                hit=True,
                tool_name="get_user_details",
                payload={"user_id": "mei_chen_4412"},
            )
        return ResolveResult(hit=False, abstain_reason="no_more")

    resolver = _SchemaAwareResolver(_handler)
    backend = _ScriptedBackend(
        [{"tool_name": None, "arguments": None, "text": "Here are your orders."}]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.PREFETCH_ROUTER,
        variant=IntegrationVariant.S_INJECT,
        skip_risk_tiers=("high",),
    )
    env = SimpleTauRetailEnvironment(goal_checker=task.goal_checker)
    loop = ReActAgentLoop(router=router, environment=env, max_turns=6, prevent_duplicate_calls=True)
    tr = loop.run_task(
        task.instruction, task.task_id, user_simulator=ScriptedUserSimulator(task.user_replies)
    )
    assert tr.task_success is True
    assert tr.total_spancall_calls == 2
    assert tr.total_llm_calls == 1
    assert tr.steps[0].spancall_features.get("prefetch") is True
    assert tr.steps[1].spancall_features.get("event_chained") is True
    assert tr.steps[2].selected_tool is None


def test_virtual_routing_tools_reply_strips_schemas_and_delegate_keeps_schemas() -> None:
    tools = make_tau_retail_tools()
    resolver = _ScriptedResolver(
        [
            ResolveResult(hit=True, tool_name="reply_to_user", payload={}),
            ResolveResult(hit=True, tool_name="delegate_to_llm", payload={}),
        ]
    )
    backend = _ScriptedBackend(
        [
            {
                "tool_name": None,
                "arguments": None,
                "text": "Your order #W1001 is pending.",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
            {
                "tool_name": "cancel_pending_order",
                "arguments": {"order_id": "#W1001", "reason": "ordered by mistake"},
                "usage": {"prompt_tokens": 80, "completion_tokens": 12},
            },
        ]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.ROUTER_SCHEMA,
        skip_risk_tiers=("high",),
        virtual_routing_tools=True,
    )
    res1, step1 = router.route_turn("Thanks!", [], tools)
    assert res1["virtual_route"] == "reply_to_user"
    assert backend.calls[0]["tools"] == []
    assert step1 is not None and step1.decision == RoutingDecision.SPANCALL_REPLY_ROUTE

    res2, step2 = router.route_turn("Yes, cancel it.", [], tools)
    assert res2["virtual_route"] == "delegate_to_llm"
    assert len(backend.calls[1]["tools"]) == len(tools)
    assert step2 is not None and step2.decision == RoutingDecision.SPANCALL_DELEGATE_ROUTE


def test_select_recent_context_per_tool_quota_preserves_older_ids() -> None:
    from spancall.agent.context import select_recent_context

    tools = make_tau_retail_tools()
    rows = [
        {
            "key": "t0_find_user_id_by_email_user_id",
            "value": "mei_chen_4412",
            "source": "tool_output",
        },
    ]
    # Add 25 verbose rows from a single later tool call.
    for i in range(25):
        rows.append(
            {
                "key": f"t2_get_product_details_variants.{i}.note",
                "value": f"long descriptive filler text number {i}",
                "source": "tool_output",
            }
        )
    selected, _ = select_recent_context(
        rows, tools, k_recent=15, context_budget_tokens=4096, max_rows_per_tool=8
    )
    keys = [r["key"] for r in selected]
    assert "t0_find_user_id_by_email_user_id" in keys
    t2_rows = [k for k in keys if k.startswith("t2_get_product_details")]
    assert len(t2_rows) <= 8


def test_simple_tau_retail_prefetch_router_all_10_tasks() -> None:
    summaries, _ = run_simple_tau_retail(
        resolver=NoOpResolver(),
        backend=DeterministicTauRetailBackend(),
        modes=["prefetch_router"],
        skip_risk_tiers=("high",),
    )
    assert len(summaries) == 1
    assert summaries[0]["success_rate"] == 1.0


def test_prefetch_router_discards_failed_speculative_calls_without_polluting_messages() -> None:
    task = build_simple_tau_retail_suite()[1]

    def _handler(cands: List[ToolDefinition], utt: str, ctx: Any) -> ResolveResult:
        names = {t.name for t in cands}
        if "find_user_id_by_email" in names:
            return ResolveResult(
                hit=True,
                tool_name="find_user_id_by_email",
                payload={"email": "mei.chen@example.com"},
            )
        if "get_order_details" in names:
            # Simulates forced-softmax garbage on pass 2 (invalid order_id)
            return ResolveResult(
                hit=True,
                tool_name="get_order_details",
                payload={"order_id": "mei.chen"},
            )
        if "get_user_details" in names and any(
            "mei_chen_4412" in str(r.get("value", "")) for r in (ctx or [])
        ):
            return ResolveResult(
                hit=True,
                tool_name="get_user_details",
                payload={"user_id": "mei_chen_4412"},
            )
        return ResolveResult(hit=False, abstain_reason="done")

    resolver = _SchemaAwareResolver(_handler)
    backend = _ScriptedBackend(
        [{"tool_name": None, "arguments": None, "text": "Here are your orders."}]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=backend,
        mode=RouterMode.PREFETCH_ROUTER,
        variant=IntegrationVariant.S_INJECT,
        skip_risk_tiers=("high",),
    )
    env = SimpleTauRetailEnvironment(goal_checker=task.goal_checker)
    loop = ReActAgentLoop(router=router, environment=env, max_turns=6, prevent_duplicate_calls=True)
    tr = loop.run_task(
        task.instruction, task.task_id, user_simulator=ScriptedUserSimulator(task.user_replies)
    )
    assert tr.task_success is True
    assert tr.metadata.get("prefetch_discarded") == 1
    # Failed speculative call must NOT appear in trace steps or LLM messages.
    assert all(s.tool_execution_success for s in tr.steps if s.selected_tool)
    sent_tool_names = [
        m.get("name") for m in backend.calls[0]["messages"] if m.get("role") == "tool"
    ]
    assert "get_order_details" not in sent_tool_names
    assert sent_tool_names == ["find_user_id_by_email", "get_user_details"]


def test_router_schema_hands_off_to_llm_after_spancall_exec_error() -> None:
    task = build_simple_tau_retail_suite()[0]
    # SpanCall returns a failing lookup on turn 0; it must hand off to the LLM
    # for the rest of that user turn instead of burning max_turns retrying bad args.
    resolver = _ScriptedResolver(
        [
            ResolveResult(hit=True, tool_name="get_order_details", payload={"order_id": "W1001"}),
            ResolveResult(
                hit=True,
                tool_name="find_user_id_by_name_zip",
                payload={"first_name": "Bad", "last_name": "Args", "zip": "00000"},
            ),
        ]
    )
    router = ToolCallRouter(
        resolver=resolver,  # type: ignore[arg-type]
        llm_backend=DeterministicTauRetailBackend(),
        mode=RouterMode.ROUTER_SCHEMA,
        variant=IntegrationVariant.S_INJECT,
        skip_risk_tiers=("high",),
    )
    env = SimpleTauRetailEnvironment(goal_checker=task.goal_checker)
    loop = ReActAgentLoop(router=router, environment=env, max_turns=8, prevent_duplicate_calls=True)
    tr = loop.run_task(
        task.instruction, task.task_id, user_simulator=ScriptedUserSimulator(task.user_replies)
    )
    assert tr.task_success is True
    assert len(resolver.calls) == 1
    assert tr.steps[1].spancall_features.get("router_gate_reason") == "prior_spancall_exec_error"


def test_extended_tau_retail_suite_all_16_diverse_tasks_succeed() -> None:
    from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite

    tasks = build_extended_tau_retail_suite()
    assert len(tasks) == 16
    summaries, _ = run_simple_tau_retail(
        resolver=NoOpResolver(),
        backend=DeterministicTauRetailBackend(),
        modes=["llm_only", "router_schema", "prefetch_router"],
        tasks=tasks,
        skip_risk_tiers=("high",),
    )
    for s in summaries:
        assert s["tasks"] == 16
        assert s["success_rate"] == 1.0, f"Mode {s['mode']} failed extended suite: {s}"
