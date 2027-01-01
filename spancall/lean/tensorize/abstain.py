"""Abstain / Stratum-A sample tensorization."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import torch

from span_template.template import build_input_multi
from spancall.data.align import tooldef_to_template_tool
from spancall.data.schema import (
    UnifiedSample,
)

# The one and only "absent / padded" sentinel for integer index tensors.
# ``0`` is a *real* index (the first candidate span, the ``<|cls|>`` token,
# candidate 0 of the tool packet), so it must never double as padding —
# otherwise a pad silently becomes a supervision target. Exported so
# ``spancall/lean/loss.py`` can use the same value as ``ignore_index``.
PAD_INDEX: int = -1

# Keys whose padding value is ``PAD_INDEX``. This is an EXPLICIT set, not a
# substring test on the key name: a substring test (``"cand_" in k``) silently
# mis-pads any future key that merely contains one of those words, which is
# exactly how a padding bug becomes invisible instead of loud.
PAD_INDEX_KEYS = frozenset(
    {
        "cand_starts",
        "cand_ends",
        # J2: one tool index per supervised call, and one owning-call index per
        # param anchor. Both are index tensors, so a pad must be PAD_INDEX (-1)
        # -- padding with 0 would claim "call 0 / tool 0 owns the anchor" on a
        # row that has neither.
        "call_param_index",
        "call_tool_targets",
        "pos_indices",
        "pointer_positives",
        "param_positions",
        "tool_positions",
        "tool_targets",
    }
)


from spancall.lean.tensorize.tool_pool import (
    _DEFAULT_SNAP_TOKEN_RANGE,
    ToolPool,
    _recent_rows,
    _snap_token_range,
    jitter_pack_tools,
)


def _tensorize_abstain_sample(
    sample: UnifiedSample,
    tokenizer: Any,
    max_seq_len: int,
    max_tools: Optional[int],
    k_recent: int,
    context_budget_tokens: int,
    stats: Optional[Dict[str, Any]],
    tool_pool: Optional[ToolPool] = None,
    pack_tools: int = 1,
    jitter: bool = True,
    jitter_seed: int = 42,
    jitter_min_tools: int = 1,
    force_single_tool: bool = False,
) -> Optional[Dict[str, Any]]:
    """Tensorize a Stratum-A (no-call) row."""
    native_tools = list(sample.tools or [])
    if not native_tools:
        return None
    primary_tool = native_tools[0]

    row_pack_tools = int(pack_tools)
    if jitter and tool_pool is not None:
        row_pack_tools = jitter_pack_tools(
            int(pack_tools),
            sample.sample_id or primary_tool.name,
            seed=jitter_seed,
            min_tools=jitter_min_tools,
        )
        if stats is not None:
            stats["jittered_rows"] = int(stats.get("jittered_rows", 0)) + 1

    if force_single_tool or (
        jitter and tool_pool is not None and row_pack_tools == 1 and len(native_tools) == 1
    ):
        tool_candidates = [primary_tool]
    elif tool_pool is not None:
        tool_candidates, _ = tool_pool.candidates_for(
            sample,
            primary_tool,
            row_pack_tools,
            max_tools=max_tools,
        )
    else:
        tool_candidates = native_tools
        if max_tools is not None and len(tool_candidates) > max(1, int(max_tools)):
            tool_candidates = tool_candidates[: max(1, int(max_tools))]

    base_date = date(2026, 1, 1)
    if sample.current_time_iso:
        try:
            base_date = date.fromisoformat(str(sample.current_time_iso)[:10])
        except ValueError:
            pass

    recent_rows = _recent_rows(
        sample,
        tools=tool_candidates,
        k_recent=k_recent,
        context_budget_tokens=context_budget_tokens,
        tokenizer=tokenizer,
        stats=stats,
    )
    try:
        out = build_input_multi(
            [tooldef_to_template_tool(t) for t in tool_candidates],
            sample.utterance,
            recent_context=recent_rows,
            now=base_date,
        )
    except Exception:
        return None

    enc = tokenizer(out.text, return_offsets_mapping=True, add_special_tokens=False)
    ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]
    if len(ids) > max_seq_len:
        if stats is not None:
            stats["dropped_over_length"] = int(stats.get("dropped_over_length", 0)) + 1
        return None

    try:
        from spancall.model.masks import _RowCtx

        abstain_ctx = _RowCtx.for_row(out.entries, offsets, max_seq_len)
    except Exception:
        abstain_ctx = None

    def _snap_abstain(cs: int, ce: int) -> Optional[Tuple[int, int]]:
        if ce <= cs:
            return None
        import spancall.lean.tensorize as _tz_pkg

        snap_fn = getattr(_tz_pkg, "_snap_token_range", _snap_token_range)
        if snap_fn is _DEFAULT_SNAP_TOKEN_RANGE and abstain_ctx is not None:
            return abstain_ctx.snap_char_range(cs, ce)
        return snap_fn(cs, ce, offsets, max_seq_len)

    utt_entries = [e for e in out.entries if getattr(e, "segment", None) == "utterance"]
    if not utt_entries:
        return None
    usnap = _snap_abstain(
        min(e.char_start for e in utt_entries),
        max(e.char_end for e in utt_entries),
    )
    if usnap is None:
        return None
    utt_starts, utt_ends = usnap

    t_entries = [
        e
        for e in out.entries
        if getattr(e, "kind", None) == "bridge_text" and getattr(e, "tool", None) is not None
    ]
    tool_positions: List[int] = []
    for e in t_entries:
        tsnap = _snap_abstain(e.char_start, e.char_end)
        tool_positions.append(PAD_INDEX if tsnap is None else tsnap[0])

    n_live_tools = int(sum(1 for p in tool_positions if p >= 0))
    if n_live_tools == 0:
        return None

    if stats is not None:
        stats["abstain_rows"] = int(stats.get("abstain_rows", 0)) + 1
        rth = stats.setdefault("render_T_hist", {})
        rth[int(n_live_tools)] = int(rth.get(int(n_live_tools), 0)) + 1
        if jitter and tool_pool is not None:
            jdh = stats.setdefault("jitter_draw_hist", {})
            jdh[int(row_pack_tools)] = int(jdh.get(int(row_pack_tools), 0)) + 1

    row: Dict[str, Any] = {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.ones(len(ids), dtype=torch.long),
        "param_positions": torch.tensor([PAD_INDEX], dtype=torch.long),
        "call_param_index": torch.tensor([PAD_INDEX], dtype=torch.long),
        "n_calls": torch.tensor(0, dtype=torch.long),
        "utt_starts": torch.tensor([utt_starts], dtype=torch.long),
        "utt_ends": torch.tensor([utt_ends], dtype=torch.long),
        "cand_starts": torch.tensor([[PAD_INDEX]], dtype=torch.long),
        "cand_ends": torch.tensor([[PAD_INDEX]], dtype=torch.long),
        "pos_indices": torch.tensor([[PAD_INDEX]], dtype=torch.long),
        "tool_positions": torch.tensor(tool_positions, dtype=torch.long),
        "tool_targets": torch.tensor(PAD_INDEX, dtype=torch.long),
        "call_tool_targets": torch.tensor([PAD_INDEX], dtype=torch.long),
        "is_abstain": torch.tensor(1, dtype=torch.long),
        "_n_tool_candidates": n_live_tools,
        "_lean_converted": True,
    }
    if sample.sample_id:
        row["_sample_id"] = str(sample.sample_id)
    _sample_meta = getattr(sample, "metadata", None) or {}
    _v6_meta = {
        k: _sample_meta[k]
        for k in ("pair_id", "aug_type", "root_sample_id", "v6_slice")
        if _sample_meta.get(k) is not None
    }
    if _v6_meta:
        row["_v6_meta"] = _v6_meta
    return row
