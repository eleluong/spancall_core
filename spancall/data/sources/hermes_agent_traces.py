"""Hermes Agent Reasoning Traces dataset loader (``lambda/hermes-agent-reasoning-traces``).

Ingests long-context multi-turn agentic trajectories from
``lambda/hermes-agent-reasoning-traces`` (configs: ``kimi`` and ``glm-5.1``)
or local JSONL files and unrolls them into :class:`UnifiedSample` records.

Key design choices for SpanCall v4 long-context agentic training:

1. **Trajectory unrolling (``unroll_turns=True``):** Every assistant turn in a
   multi-turn conversation produces an independent training sample carrying all
   prior user/assistant prose and flattened ``tool_output`` rows in
   ``recent_context``.
2. **Reasoning-trace stripping:** ``<think>...</think>`` blocks inside ``gpt``
   turns are stripped before adding prose to ``recent_context`` so SpanCall
   grounds only on user inputs, tool outputs, and visible assistant turns.
3. **Structured ``tool_output`` flattening:** Tool responses (unwrapped from
   ``<tool_response>...</tool_response>`` if present) are decomposed into
   ``t{turn}_{tool}_{path}`` rows via :func:`flatten_tool_output` so H3 learns
   multi-hop entity chaining across long 4K–32K trajectories.
4. **Post-tool stop-turn supervision (``include_stop_turns=True``):** Final
   prose-only assistant turns *after* at least one tool response are emitted as
   explicit abstention / stop samples (``gt_calls=[]``, ``turn_kind="post_tool_stop"``)
   to eliminate ``shadow_false_hit_on_prose`` in multi-turn agent loops.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Optional

from spancall.agent.context import flatten_tool_output, sanitize_key
from spancall.data.base import BaseDatasetLoader
from spancall.data.schema import (
    GroundTruthCall,
    Stratum,
    ToolDefinition,
    UnifiedSample,
)
from spancall.data.sources.hermes import (
    _iter_tool_call_payloads,
    _parse_tools_json,
    _safe_json_loads,
)

HERMES_AGENT_TRACES_HUB_ID = "lambda/hermes-agent-reasoning-traces"
HERMES_AGENT_TRACES_CONFIGS = ["kimi", "glm-5.1"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL | re.IGNORECASE)
_TOOL_RESPONSE_WRAP_RE = re.compile(
    r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.DOTALL | re.IGNORECASE
)


def strip_think_blocks(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks from an assistant turn."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    return cleaned.strip()


def _strip_tool_calls(text: str) -> str:
    return _TOOL_CALL_BLOCK_RE.sub("", text or "").strip()


def _unwrap_tool_response(text: str) -> str:
    m = _TOOL_RESPONSE_WRAP_RE.match(text or "")
    return m.group(1).strip() if m else (text or "").strip()


def _normalize_role(msg: Dict[str, Any]) -> str:
    raw = str(msg.get("from") or msg.get("role") or "").strip().lower()
    if raw in ("human", "user"):
        return "user"
    if raw in ("gpt", "assistant", "model"):
        return "assistant"
    if raw in ("tool", "function", "observation", "tool_response"):
        return "tool"
    if raw == "system":
        return "system"
    return raw


def _extract_calls_from_turn(msg: Dict[str, Any], raw_text: str) -> List[GroundTruthCall]:
    """Parse tool calls from either ``<tool_call>`` tags or OpenAI ``tool_calls``."""
    calls: List[GroundTruthCall] = []

    # 1. OpenAI-style structured tool_calls list if present
    raw_tc = msg.get("tool_calls")
    if isinstance(raw_tc, list):
        for tc in raw_tc:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name")
            args = fn.get("arguments")
            if isinstance(args, str):
                args = _safe_json_loads(args)
            if name and isinstance(args, dict):
                calls.append(GroundTruthCall(tool_name=str(name), arguments=args))

    # 2. Hermes-style <tool_call>{...}</tool_call> tags
    if not calls and raw_text:
        for payload in _iter_tool_call_payloads(raw_text):
            name = payload.get("name") or payload.get("function")
            args = payload.get("arguments")
            if isinstance(args, str):
                args = _safe_json_loads(args)
            if name and isinstance(args, dict):
                calls.append(GroundTruthCall(tool_name=str(name), arguments=args))

    return calls


class HermesAgentTracesLoader(BaseDatasetLoader):
    """Loader for ``lambda/hermes-agent-reasoning-traces`` multi-turn trajectories."""

    def __init__(
        self,
        data_path_or_hub_id: str = HERMES_AGENT_TRACES_HUB_ID,
        *,
        config_name: str = "kimi",
        split: str = "train",
        local_path: Optional[str] = None,
        limit: Optional[int] = None,
        single_call_only: bool = True,
        unroll_turns: bool = True,
        include_stop_turns: bool = True,
        max_rows_per_tool_output: int = 24,
        max_recent_rows: int = 64,
        max_turns_per_trajectory: int = 8,
        max_tool_value_chars: int = 512,
        shuffle_seed: Optional[int] = None,
    ) -> None:
        self.data_path_or_hub_id = data_path_or_hub_id
        self.config_name = config_name
        self.split = split
        self.local_path = local_path
        self.limit = limit
        self.single_call_only = bool(single_call_only)
        self.unroll_turns = bool(unroll_turns)
        self.include_stop_turns = bool(include_stop_turns)
        self.max_rows_per_tool_output = int(max_rows_per_tool_output)
        self.max_recent_rows = int(max_recent_rows)
        self.max_turns_per_trajectory = int(max_turns_per_trajectory)
        self.max_tool_value_chars = int(max_tool_value_chars)
        self.shuffle_seed = shuffle_seed
        self.stats: Dict[str, int] = {
            "rows_seen": 0,
            "samples_yielded": 0,
            "tool_call_samples": 0,
            "stop_turn_samples": 0,
            "dropped_no_tools": 0,
            "dropped_no_conversation": 0,
            "dropped_multi_call": 0,
            "dropped_unknown_tool": 0,
        }

    def _iter_raw_rows(self) -> Iterator[Dict[str, Any]]:
        if self.local_path:
            with open(self.local_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    yield json.loads(line)
            return

        from datasets import load_dataset

        ds = load_dataset(self.data_path_or_hub_id, self.config_name, split=self.split)
        if self.shuffle_seed is not None:
            ds = ds.shuffle(seed=int(self.shuffle_seed))
        for row in ds:
            yield dict(row)

    def load(self) -> Iterator[UnifiedSample]:
        for row_idx, row in enumerate(self._iter_raw_rows()):
            if self.limit is not None and self.stats["rows_seen"] >= self.limit:
                break
            self.stats["rows_seen"] += 1

            raw_tools = row.get("tools")
            if isinstance(raw_tools, list):
                raw_tools_str = json.dumps(raw_tools)
            else:
                raw_tools_str = str(raw_tools or "")
            tools: List[ToolDefinition] = _parse_tools_json(raw_tools_str)
            if not tools:
                self.stats["dropped_no_tools"] += 1
                continue
            tool_names = {t.name for t in tools}

            convs = row.get("conversations")
            if isinstance(convs, str):
                convs = _safe_json_loads(convs)
            if not isinstance(convs, list) or not convs:
                self.stats["dropped_no_conversation"] += 1
                continue

            row_id = str(row.get("id") or f"row_{row_idx}")
            category = str(row.get("category") or "")
            subcategory = str(row.get("subcategory") or "")

            recent_rows: List[Dict[str, Any]] = []
            latest_user = ""
            n_prior_tools = 0
            last_tool_name = "tool"
            row_samples: List[UnifiedSample] = []

            for turn_idx, msg in enumerate(convs):
                if not isinstance(msg, dict):
                    continue
                role = _normalize_role(msg)
                raw_val = str(msg.get("value") if "value" in msg else msg.get("content") or "")

                if role == "system":
                    continue

                if role == "user":
                    cleaned_u = raw_val.strip()
                    if cleaned_u:
                        if latest_user:
                            recent_rows.append({
                                "key": sanitize_key(f"turn_{turn_idx}_user"),
                                "value": latest_user[: self.max_tool_value_chars],
                                "source": "conversation",
                            })
                        latest_user = cleaned_u
                    continue

                if role == "tool":
                    unwrapped = _unwrap_tool_response(raw_val)
                    # Unwrap nested {"name": ..., "content": ...} tool response wrappers
                    parsed_wrap = _safe_json_loads(unwrapped)
                    t_name = str(msg.get("name") or last_tool_name or "tool")
                    payload_for_flatten: Any = unwrapped
                    if isinstance(parsed_wrap, dict) and "content" in parsed_wrap and len(parsed_wrap) <= 3:
                        if parsed_wrap.get("name"):
                            t_name = str(parsed_wrap["name"])
                        payload_for_flatten = parsed_wrap["content"]
                    flat = flatten_tool_output(turn_idx, t_name, payload_for_flatten)
                    if self.max_rows_per_tool_output > 0 and len(flat) > self.max_rows_per_tool_output:
                        flat = flat[: self.max_rows_per_tool_output]
                    for r in flat:
                        if len(r["value"]) > self.max_tool_value_chars:
                            r["value"] = r["value"][: self.max_tool_value_chars]
                    recent_rows.extend(flat)
                    if self.max_recent_rows > 0 and len(recent_rows) > self.max_recent_rows:
                        recent_rows = recent_rows[-self.max_recent_rows :]
                    n_prior_tools += 1
                    continue

                if role == "assistant":
                    no_think = strip_think_blocks(raw_val)
                    calls = _extract_calls_from_turn(msg, no_think)

                    if calls and latest_user:
                        valid_calls = [c for c in calls if c.tool_name in tool_names]
                        if len(valid_calls) != len(calls):
                            self.stats["dropped_unknown_tool"] += 1
                        elif self.single_call_only and len(valid_calls) > 1:
                            self.stats["dropped_multi_call"] += 1
                        else:
                            ctx_snapshot = [dict(r) for r in recent_rows]
                            char_len = len(latest_user) + sum(
                                len(r["key"]) + len(r["value"]) for r in ctx_snapshot
                            )
                            row_samples.append(
                                UnifiedSample(
                                    sample_id=f"hermes_agent::{self.config_name}::{row_id}::t{turn_idx}",
                                    source_dataset="hermes_agent_traces",
                                    utterance=latest_user,
                                    tools=tools,
                                    ground_truth_calls=valid_calls,
                                    recent_context=ctx_snapshot,
                                    metadata={
                                        "config": self.config_name,
                                        "trajectory_id": f"{self.config_name}::{row_id}",
                                        "category": category,
                                        "subcategory": subcategory,
                                        "turn_index": turn_idx,
                                        "n_prior_tools": n_prior_tools,
                                        "turn_kind": "tool_call",
                                        "char_len": char_len,
                                    },
                                )
                            )
                            last_tool_name = valid_calls[-1].tool_name
                    elif (
                        not calls
                        and self.include_stop_turns
                        and latest_user
                        and n_prior_tools > 0
                    ):
                        prose = _strip_tool_calls(no_think)
                        if prose:
                            ctx_snapshot = [dict(r) for r in recent_rows]
                            char_len = len(latest_user) + sum(
                                len(r["key"]) + len(r["value"]) for r in ctx_snapshot
                            )
                            row_samples.append(
                                UnifiedSample(
                                    sample_id=f"hermes_agent::{self.config_name}::{row_id}::t{turn_idx}_stop",
                                    source_dataset="hermes_agent_traces",
                                    utterance=latest_user,
                                    tools=tools,
                                    ground_truth_calls=[],
                                    recent_context=ctx_snapshot,
                                    stratum=Stratum.A,
                                    metadata={
                                        "config": self.config_name,
                                        "trajectory_id": f"{self.config_name}::{row_id}",
                                        "category": category,
                                        "subcategory": subcategory,
                                        "turn_index": turn_idx,
                                        "n_prior_tools": n_prior_tools,
                                        "turn_kind": "post_tool_stop",
                                        "char_len": char_len,
                                    },
                                )
                            )

                    prose_only = _strip_tool_calls(no_think)
                    if prose_only:
                        recent_rows.append({
                            "key": sanitize_key(f"turn_{turn_idx}_assistant"),
                            "value": prose_only[: self.max_tool_value_chars],
                            "source": "conversation",
                        })
                        if self.max_recent_rows > 0 and len(recent_rows) > self.max_recent_rows:
                            recent_rows = recent_rows[-self.max_recent_rows :]

            if not row_samples:
                continue
            if not self.unroll_turns:
                emitted = [row_samples[-1]]
            elif self.max_turns_per_trajectory > 0 and len(row_samples) > self.max_turns_per_trajectory:
                # Evenly sample across the trajectory while always preserving the
                # first turn and the final turn (often a post_tool_stop).
                k = self.max_turns_per_trajectory
                idxs = sorted({
                    0,
                    len(row_samples) - 1,
                    *(int(round(j * (len(row_samples) - 1) / max(1, k - 1))) for j in range(k)),
                })[:k]
                emitted = [row_samples[i] for i in idxs]
            else:
                emitted = row_samples
            for s in emitted:
                self.stats["samples_yielded"] += 1
                if s.metadata.get("turn_kind") == "post_tool_stop":
                    self.stats["stop_turn_samples"] += 1
                else:
                    self.stats["tool_call_samples"] += 1
                yield s
