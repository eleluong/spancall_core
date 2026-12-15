"""Agentic multi-turn interaction loop."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from spancall.agent.router import (
    IntegrationVariant,
    RouterMode,
    ToolCallRouter,
    _canonical_call_key,
)
from spancall.agent.tools.base import BaseToolEnvironment, ToolExecutionResult
from spancall.agent.trace import ExecutionTrace, RoutingDecision, StepTrace


class BaseAgentLoop(ABC):
    """Abstract multi-turn agent interaction loop.

    Concrete loops execute a task against a :class:`BaseToolEnvironment`
    (routing through SpanCall and/or an LLM backend) and return an
    :class:`ExecutionTrace` telemetry record.
    """

    @abstractmethod
    def run_task(self, task_instruction: str, task_id: str) -> ExecutionTrace:
        """Runs a single task to completion (or the turn cap)."""
        raise NotImplementedError


class ReActAgentLoop(BaseAgentLoop):
    """Multi-turn agent loop with SpanCall routing integration.

    Each turn:
      1. Append the user's new instruction to the OpenAI-style message list.
      2. ``router.route_turn(...)`` decides between SpanCall fast path and the
         LLM backend (per ``RouterMode`` / ``IntegrationVariant``).
      3. When a tool call is produced — from SpanCall (``s_skip``) or from the
         LLM — the tool executes in the environment; the *tool response* is
         appended to ``messages`` so subsequent turns see the result.
      4. ``s_inject`` additionally synthesizes the assistant ``tool_calls``
         message so the history is byte-identical to native LLM tool calling.

    The loop never calls ``router.route_turn`` with a mutated system prompt;
    the fallback path always uses the LLM's unchanged native template
    (docs/architecture.md §7).

    Args:
        router: router managing SpanCall fast path + LLM fallback.
        environment: stateful mock/benchmark tool environment.
        max_turns: safety cap on total assistant+tool steps per task.
        system_prompt: optional system message prepended once to the history.
    """

    def __init__(
        self,
        router: ToolCallRouter,
        environment: BaseToolEnvironment,
        max_turns: int = 15,
        system_prompt: Optional[str] = None,
        max_context_tokens: int = 32768,
        keep_last_tool_turns: int = 8,
        k_recent: int = 32,
        context_budget_tokens: int = 16384,
        legacy_context: bool = False,
        tokenizer: Optional[Any] = None,
        prevent_duplicate_calls: bool = True,
    ) -> None:
        self.router = router
        self.environment = environment
        self.max_turns = int(max_turns)
        self.system_prompt = system_prompt
        self.max_context_tokens = int(max_context_tokens)
        self.keep_last_tool_turns = int(keep_last_tool_turns)
        self.k_recent = int(k_recent)
        self.context_budget_tokens = int(context_budget_tokens)
        self.legacy_context = bool(legacy_context)
        self.prevent_duplicate_calls = bool(prevent_duplicate_calls)
        # Real tokenizer => token-accurate budgets. Falls back to the resolver's
        # tokenizer (never the char-level FakeTokenizer, which overcounts ~4x),
        # else the length/4 estimate.
        if tokenizer is None:
            cand = getattr(getattr(router, "resolver", None), "tokenizer", None)
            if cand is not None and type(cand).__name__ != "FakeTokenizer":
                tokenizer = cand
        self.tokenizer = tokenizer

    def run_task(
        self,
        task_instruction: str,
        task_id: str,
        user_simulator: Optional[Callable[[str, List[Dict[str, Any]]], Optional[str]]] = None,
    ) -> ExecutionTrace:
        """Executes multi-turn task until completion or max_turns reached.

        When ``user_simulator`` is provided (e.g., τ-bench interactive user),
        any assistant prose turn (non-tool-call) is sent to ``user_simulator``;
        returning ``None`` or ``"###STOP###"`` ends the conversation, otherwise
        the simulated user reply is appended as a new ``role: "user"`` turn.
        """
        t0 = time.perf_counter()
        mode: RouterMode = (
            self.router.mode
            if isinstance(self.router.mode, RouterMode)
            else RouterMode(self.router.mode)
        )
        variant: IntegrationVariant = (
            self.router.variant
            if isinstance(self.router.variant, IntegrationVariant)
            else IntegrationVariant(self.router.variant)
        )

        messages: List[Dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": task_instruction})

        trace = ExecutionTrace(
            task_id=task_id,
            environment_name=self.environment.__class__.__name__,
            mode=mode.value,
            integration_variant=variant.value,
        )

        self.environment.reset()
        executed_calls: Set[Tuple[str, str]] = set()
        last_user_msg_idx = -1
        spancall_failed_user_idx = -1
        pending_chain_keys: Set[str] = set()
        prefetch_discarded = 0
        for turn in range(self.max_turns):
            if self.legacy_context:
                turn_utterance = task_instruction if turn == 0 else ""
                turn_context = self.environment.session_context()
                trimmed_count = 0
                recent_features = {}
            else:
                from spancall.agent.context import (
                    latest_user_utterance,
                    rows_from_messages,
                    select_recent_context,
                    trim_messages,
                )

                messages, trimmed_count = trim_messages(
                    messages,
                    max_context_tokens=self.max_context_tokens,
                    keep_last_tool_turns=self.keep_last_tool_turns,
                    tokenizer=self.tokenizer,
                )
                turn_utterance = latest_user_utterance(messages, fallback=task_instruction)
                traj_rows = rows_from_messages(messages, exclude_last_user=True)
                env_context = self.environment.session_context() or []
                combined_rows = traj_rows + list(env_context)
                turn_context, recent_features = select_recent_context(
                    combined_rows,
                    tools=self.environment.get_available_tools(),
                    k_recent=self.k_recent,
                    context_budget_tokens=self.context_budget_tokens,
                    tokenizer=self.tokenizer,
                )

            available_tools = self.environment.get_available_tools()
            cur_user_msg_idx = max(
                (idx for idx, m in enumerate(messages) if m.get("role") == "user"),
                default=-1,
            )

            # ---- PREFETCH_ROUTER: speculative read-only prefetch + chaining - #
            if mode == RouterMode.PREFETCH_ROUTER:
                is_new_user_turn = cur_user_msg_idx > last_user_msg_idx
                if is_new_user_turn:
                    last_user_msg_idx = cur_user_msg_idx
                    prefetched = self.router.prefetch_read_only_calls(
                        turn_utterance,
                        available_tools,
                        session_context=turn_context,
                        executed_calls=executed_calls,
                    )
                    for pf_res, pf_step in prefetched:
                        pf_step.turn_index = len(trace.steps)
                        pf_step.context_trimmed = trimmed_count
                        ok, new_keys = self._try_execute_speculative_step(
                            pf_res, pf_step, messages, variant, executed_calls, available_tools
                        )
                        if not ok:
                            prefetch_discarded += 1
                            # Stop speculative prefetch on first failed call to avoid
                            # forced-softmax noise on masked passes.
                            break
                        pending_chain_keys.update(new_keys)
                        trace.steps.append(pf_step)
                        trace.total_spancall_calls += 1

                # Event-driven chaining on newly surfaced tool_output keys (up to 2 hops).
                for _ in range(2):
                    if not pending_chain_keys:
                        break
                    chain_keys = set(pending_chain_keys)
                    pending_chain_keys.clear()
                    unlocked = [
                        t
                        for t in available_tools
                        if str(getattr(t, "risk_tier", "low") or "low").lower()
                        in ("low", "read_only", "")
                        and any(
                            getattr(p, "required", False) and p.name in chain_keys
                            for p in (t.parameters or ())
                        )
                    ]
                    if not unlocked:
                        break
                    if not self.legacy_context:
                        traj_rows = rows_from_messages(messages, exclude_last_user=True)
                        combined_rows = traj_rows + list(self.environment.session_context() or [])
                        turn_context, recent_features = select_recent_context(
                            combined_rows,
                            tools=unlocked,
                            k_recent=self.k_recent,
                            context_budget_tokens=self.context_budget_tokens,
                            tokenizer=self.tokenizer,
                        )
                    chained = self.router.prefetch_read_only_calls(
                        turn_utterance,
                        available_tools,
                        session_context=turn_context,
                        executed_calls=executed_calls,
                        candidate_tools=unlocked,
                        max_prefetch=2,
                    )
                    if not chained:
                        break
                    any_chain_ok = False
                    for ch_res, ch_step in chained:
                        ch_step.turn_index = len(trace.steps)
                        ch_step.context_trimmed = trimmed_count
                        ch_step.spancall_features["event_chained"] = True
                        ok, new_keys = self._try_execute_speculative_step(
                            ch_res, ch_step, messages, variant, executed_calls, available_tools
                        )
                        if not ok:
                            prefetch_discarded += 1
                            continue
                        any_chain_ok = True
                        pending_chain_keys.update(new_keys)
                        trace.steps.append(ch_step)
                        trace.total_spancall_calls += 1
                    if not any_chain_ok:
                        break

                if user_simulator is None and self.environment.evaluate_task_success():
                    trace.task_completed = True
                    trace.task_success = True
                    break

                # Now let the LLM handle policy, confirmation, high-risk writes, or prose.
                if self.router.virtual_routing_tools:
                    from spancall.agent.router import make_virtual_routing_tools

                    v_tools = make_virtual_routing_tools()
                    v_res = self.router.resolver.try_resolve_candidates(
                        v_tools, turn_utterance, recent_context=turn_context
                    )
                    if v_res.hit and v_res.tool_name in {t.name for t in v_tools}:
                        result, step = self.router._handle_virtual_route(
                            turn_utterance, messages, available_tools, v_res, time.perf_counter()
                        )
                    else:
                        result, step = self.router.llm_fallback_turn(
                            turn_utterance, messages, available_tools
                        )
                else:
                    result, step = self.router.llm_fallback_turn(
                        turn_utterance, messages, available_tools
                    )
            elif (
                mode
                in (
                    RouterMode.ROUTER,
                    RouterMode.ROUTER_SCHEMA,
                    RouterMode.HYBRID_FILL,
                    RouterMode.HYBRID_FILL_SCHEMA,
                )
                and spancall_failed_user_idx == cur_user_msg_idx
            ):
                # Hand off to the LLM for the remainder of this user turn after a
                # SpanCall tool execution error so it cannot burn turns retrying bad args.
                result, step = self.router.llm_fallback_turn(
                    turn_utterance,
                    messages,
                    available_tools,
                    gate_reason="prior_spancall_exec_error",
                )
            else:
                # ---- route this turn -------------------------------------- #
                route_kwargs: Dict[str, Any] = {
                    "utterance": turn_utterance,
                    "messages": messages,
                    "available_tools": available_tools,
                    "session_context": turn_context,
                }
                if self.prevent_duplicate_calls:
                    route_kwargs["executed_calls"] = executed_calls
                result, step = self.router.route_turn(**route_kwargs)
            step = step or self._bare_trace(turn, turn_utterance, result)
            step.turn_index = len(trace.steps) if mode == RouterMode.PREFETCH_ROUTER else turn
            step.context_trimmed = trimmed_count
            if isinstance(step.spancall_features, dict):
                step.spancall_features.update(recent_features)
                step.spancall_features["context_trimmed"] = trimmed_count
                resolver_max_seq = getattr(
                    getattr(self.router, "resolver", None), "max_seq_len", None
                )
                seq_tok = (
                    step.spancall_features.get("seq_tokens")
                    or step.spancall_features.get("seq_len")
                    or step.spancall_features.get("num_tokens")
                )
                abstain_str = str(
                    step.spancall_features.get("spancall_abstain_reason") or ""
                ).lower()
                if (
                    step.spancall_features.get("context_overflow_seq")
                    or "overflow" in abstain_str
                    or (resolver_max_seq and seq_tok and int(seq_tok) >= int(resolver_max_seq))
                ):
                    step.spancall_features["context_overflow_seq"] = True
                if "shadow_false_hit_on_prose" in result:
                    step.spancall_features["shadow_false_hit_on_prose"] = bool(
                        result["shadow_false_hit_on_prose"]
                    )
                if "spancall_matched" in result:
                    step.spancall_features["shadow_matched"] = bool(result["spancall_matched"])
            trace.total_context_trimmed += trimmed_count
            stop_requested = False
            if result.get("hit"):
                new_keys = self._execute_tool_step(
                    result, step, messages, variant, executed_calls, available_tools
                )
                if result.get("spancall") and not step.tool_execution_success:
                    spancall_failed_user_idx = cur_user_msg_idx
                if mode == RouterMode.PREFETCH_ROUTER and not self.legacy_context:
                    pending_chain_keys.update(new_keys)
            else:
                # no tool call this turn: LLM prose, or SpanCall abstain
                text = result.get("text") or (result.get("content") or "")
                if result.get("tool_name") is None and not text:
                    text = result.get("abstain_reason") or "no tool call"
                messages.append({"role": "assistant", "content": str(text)})
                if user_simulator is not None:
                    user_reply = user_simulator(str(text), list(messages))
                    if user_reply is None or "###STOP###" in str(user_reply):
                        stop_requested = True
                    else:
                        messages.append({"role": "user", "content": str(user_reply)})

            trace.steps.append(step)
            trace.total_llm_calls += (
                1
                if step.decision
                in (
                    RoutingDecision.LLM_FALLBACK,
                    RoutingDecision.SHADOW_COMPARISON,
                    RoutingDecision.HYBRID_FILL,
                    RoutingDecision.SPANCALL_REPLY_ROUTE,
                    RoutingDecision.SPANCALL_DELEGATE_ROUTE,
                )
                else 0
            )
            if step.decision in (
                RoutingDecision.SPANCALL_HIT,
                RoutingDecision.SPANCALL_ABSTAIN,
                RoutingDecision.HYBRID_FILL,
                RoutingDecision.SPANCALL_REPLY_ROUTE,
                RoutingDecision.SPANCALL_DELEGATE_ROUTE,
            ):
                trace.total_spancall_calls += 1
            trace.total_latency_ms += step.latency_ms
            trace.total_tokens_prompt += step.llm_tokens_in
            trace.total_tokens_completion += step.llm_tokens_out

            # ---- task-completion check -------------------------------------- #
            if stop_requested:
                trace.task_completed = True
                trace.task_success = bool(self.environment.evaluate_task_success())
                break
            if user_simulator is None and self.environment.evaluate_task_success():
                trace.task_completed = True
                trace.task_success = True
                break

        if not trace.task_completed and user_simulator is not None:
            trace.task_success = bool(self.environment.evaluate_task_success())

        if prefetch_discarded:
            trace.metadata["prefetch_discarded"] = prefetch_discarded
        trace.total_latency_ms = (time.perf_counter() - t0) * 1000
        if not trace.steps:
            # zero-turn degenerate: record the abstain for telemetry
            trace.steps.append(self._bare_trace(0, task_instruction, {"hit": False}))
        return trace

    def _try_execute_speculative_step(
        self,
        result: Dict[str, Any],
        step: StepTrace,
        messages: List[Dict[str, Any]],
        variant: IntegrationVariant,
        executed_calls: Set[Tuple[str, str]],
        available_tools: List[Any],
    ) -> Tuple[bool, Set[str]]:
        """Execute a speculative read-only prefetch call; inject ONLY on success."""
        from spancall.agent.context import extract_output_keys

        tool_name = str(result.get("tool_name") or "")
        arguments = result.get("arguments") or {}
        executed_calls.add(_canonical_call_key(tool_name, arguments))
        exec_result: ToolExecutionResult = self.environment.execute(tool_name, arguments)
        if not exec_result.success:
            return False, set()

        step.selected_tool = tool_name
        step.tool_arguments = dict(arguments)
        step.tool_execution_success = True
        step.tool_output = (
            exec_result.output
            if isinstance(exec_result.output, str)
            else _stringify(exec_result.output)
        )
        content = step.tool_output if step.tool_output else ""
        if variant == IntegrationVariant.S_INJECT:
            call_id = str(result.get("call_id") or f"call_spancall_{step.turn_index}")
            inj = self.router.synthesize_injected_call(tool_name, arguments, call_id)
            if result.get("spancall"):
                step.spancall_features["injected_call_id"] = call_id
            messages.append(inj)
            messages.append(self.router.synthesize_tool_response(tool_name, content, call_id))
        else:
            messages.append(self.router.synthesize_tool_response(tool_name, content))
        return True, extract_output_keys(exec_result.output)

    def _execute_tool_step(
        self,
        result: Dict[str, Any],
        step: StepTrace,
        messages: List[Dict[str, Any]],
        variant: IntegrationVariant,
        executed_calls: Set[Tuple[str, str]],
        available_tools: List[Any],
    ) -> Set[str]:
        """Execute a tool call, append S_INJECT/tool messages, and return output keys."""
        from spancall.agent.context import extract_output_keys

        tool_name = str(result.get("tool_name") or "")
        arguments = result.get("arguments") or {}
        step.selected_tool = tool_name
        step.tool_arguments = dict(arguments)
        executed_calls.add(_canonical_call_key(tool_name, arguments))

        if variant == IntegrationVariant.S_INJECT:
            call_id = str(result.get("call_id") or f"call_spancall_{step.turn_index}")
            inj = self.router.synthesize_injected_call(tool_name, arguments, call_id)
            if result.get("text"):
                inj["content"] = str(result["text"])
            if result.get("spancall"):
                step.spancall_features["injected_call_id"] = call_id
            messages.append(inj)
            tool_messages = [self.router.synthesize_tool_response(tool_name, None, call_id)]
        else:
            tool_messages = []

        exec_result: ToolExecutionResult = self.environment.execute(tool_name, arguments)
        step.tool_execution_success = exec_result.success
        if exec_result.state_changed and executed_calls:
            high_risk_names = {
                t.name
                for t in available_tools
                if str(getattr(t, "risk_tier", "low") or "low").lower() == "high"
            }
            executed_calls.intersection_update(
                {ck for ck in executed_calls if ck[0] in high_risk_names}
            )
        step.tool_output = (
            exec_result.output
            if isinstance(exec_result.output, str)
            else _stringify(exec_result.output)
        )
        content = step.tool_output if step.tool_output else ""
        if tool_messages:
            tool_messages[0]["content"] = content
            messages.extend(tool_messages)
        else:
            messages.append(self.router.synthesize_tool_response(tool_name, content))
            if result.get("text"):
                messages.append({"role": "assistant", "content": str(result["text"])})
        return extract_output_keys(exec_result.output)

    @staticmethod
    def _bare_trace(turn: int, user_input: str, result: Dict[str, Any]) -> StepTrace:
        return StepTrace(
            turn_index=turn,
            user_input=user_input,
            decision=(
                RoutingDecision.SPANCALL_HIT if result.get("hit") else RoutingDecision.LLM_FALLBACK
            ),
            selected_tool=result.get("tool_name"),
            tool_arguments=result.get("arguments"),
            latency_ms=float(result.get("latency_ms", 0.0) or 0.0),
        )


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        import json

        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)
