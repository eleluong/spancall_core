"""Isolated v4.1 Prefix-Causal tensorizer and collator (ModernBERT).

Reuses candidate mask construction, positive span matching logic, ``ToolPool``,
and ``LeanBatchCollate`` conventions from v4 without modifying any v4 module.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from spancall.data.align import tooldef_to_template_tool
from spancall.data.schema import GroundTruthCall, Stratum, UnifiedSample
from spancall.lean.tensorize import (
    PAD_INDEX,
    LeanBatchCollate,
    ToolPool,
    _recent_rows,
    _snap_token_range,
    jitter_pack_tools,
)
from spancall.model.masks import CandidateMaskBuilder, _RowCtx
from spancall.v4_1.template_prefix_causal import build_input_prefix_causal

__all__ = [
    "tensorize_prefix_causal_sample",
    "collate_prefix_causal",
    "PrefixCausalDataset",
]


def _match_param_positives(
    sample: UnifiedSample,
    param: Any,
    cands: Sequence[Any],
    gt_call: GroundTruthCall,
    utt_char_start: Optional[int],
) -> List[int]:
    """Match ground-truth targets/values for one param to candidate indices ``0..len(cands)-1``."""
    targets = list((sample.target_spans or {}).get(param.name, []) or [])
    arg_val = (gt_call.arguments or {}).get(param.name)

    matched: List[int] = []
    seen = set()

    def _add(ci: int) -> None:
        if ci not in seen:
            seen.add(ci)
            matched.append(ci)

    by_span: Dict[Tuple[int, int], List[int]] = {}
    by_val: Dict[str, List[int]] = {}
    null_ci: Optional[int] = None
    for ci, c in enumerate(cands):
        by_span.setdefault((c.char_start, c.char_end), []).append(ci)
        if getattr(c, "region", "") == "null":
            null_ci = ci
        cv = getattr(c, "canon_value", None)
        if cv is not None:
            by_val.setdefault(str(cv).strip().lower(), []).append(ci)

    # 1. Exact/relative utterance spans & canonical values from target_spans
    for t in targets:
        if t.target_type == "null_ctx":
            if null_ci is not None:
                _add(null_ci)
            continue
        if (
            t.target_type == "utterance_span"
            and utt_char_start is not None
            and t.utt_rel_start is not None
            and t.utt_rel_end is not None
        ):
            abs_span = (utt_char_start + int(t.utt_rel_start), utt_char_start + int(t.utt_rel_end))
            if abs_span in by_span:
                for ci in by_span[abs_span]:
                    _add(ci)
                continue
        if t.canonical_value is not None:
            key = str(t.canonical_value).strip().lower()
            for ci in by_val.get(key, ()):
                _add(ci)

    # 2. Fallback to ground_truth_calls.arguments[param.name]
    if not matched and arg_val is not None:
        if isinstance(arg_val, list):
            for elem in arg_val:
                for ci in by_val.get(str(elem).strip().lower(), ()):
                    _add(ci)
        else:
            key = str(arg_val).strip().lower()
            for ci in by_val.get(key, ()):
                _add(ci)

    # 3. Optional absent param with no value -> <|null|> slot if rendered
    if (
        not matched
        and arg_val is None
        and not getattr(param, "required", True)
        and null_ci is not None
    ):
        _add(null_ci)

    return matched


def tensorize_prefix_causal_sample(
    sample: UnifiedSample,
    tokenizer: Any,
    *,
    max_seq_len: int = 8192,
    max_span_width: int = 16,
    max_cands: int = 1024,
    max_tools: Optional[int] = None,
    k_recent: int = 32,
    context_budget_tokens: int = 4096,
    tool_pool: Optional[ToolPool] = None,
    pack_tools: int = 1,
    jitter: bool = True,
    jitter_seed: int = 42,
    jitter_min_tools: int = 1,
    include_abstain: bool = False,
    stats: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Render and tensorize one ``UnifiedSample`` under the v4.1 Prefix-Causal template."""
    if not sample.tools:
        return None
    if not sample.ground_truth_calls:
        if not include_abstain:
            return None
        native_tools = list(sample.tools)
        gt_tool = native_tools[0]
        row_pack = (
            jitter_pack_tools(
                int(pack_tools),
                sample.sample_id or gt_tool.name,
                seed=jitter_seed,
                min_tools=jitter_min_tools,
            )
            if (jitter and tool_pool is not None)
            else int(pack_tools)
        )
        if tool_pool is not None:
            tool_candidates, _ = tool_pool.candidates_for(
                sample, gt_tool, row_pack, max_tools=max_tools
            )
        else:
            tool_candidates = native_tools[:max_tools] if max_tools else native_tools
        gt_call = None
        gt_idx = PAD_INDEX
    else:
        gt_call = sample.ground_truth_calls[0]
        src_gt_idx = next(
            (i for i, t in enumerate(sample.tools) if t.name == gt_call.tool_name), None
        )
        if src_gt_idx is None:
            return None
        gt_tool = sample.tools[src_gt_idx]
        if not gt_tool.parameters:
            return None
        row_pack = (
            jitter_pack_tools(
                int(pack_tools),
                sample.sample_id or gt_tool.name,
                seed=jitter_seed,
                min_tools=jitter_min_tools,
            )
            if (jitter and tool_pool is not None)
            else int(pack_tools)
        )
        if tool_pool is not None:
            tool_candidates, gt_idx = tool_pool.candidates_for(
                sample, gt_tool, row_pack, max_tools=max_tools
            )
        else:
            tool_candidates = list(sample.tools)
            gt_idx = src_gt_idx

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
        out = build_input_prefix_causal(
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

    # Count prefix tokens whose char spans terminate inside [0, prefix_char_end]
    prefix_len = sum(1 for cs, ce in offsets if ce > cs and ce <= out.prefix_char_end)
    if prefix_len == 0 or prefix_len >= len(ids):
        return None

    row_ctx = _RowCtx.for_row(out.entries, offsets, max_seq_len)
    t_entries = [
        e
        for e in out.entries
        if getattr(e, "kind", None) == "bridge_text" and getattr(e, "tool", None) is not None
    ]
    tool_positions: List[int] = []
    for e in t_entries:
        tsnap = _snap_token_range(e.char_start, e.char_end, offsets, max_seq_len)
        tool_positions.append(PAD_INDEX if tsnap is None else tsnap[0])

    if gt_call is None:
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "prefix_len": torch.tensor(prefix_len, dtype=torch.long),
            "tool_positions": torch.tensor(tool_positions, dtype=torch.long),
            "tool_targets": torch.tensor(PAD_INDEX, dtype=torch.long),
            "param_positions": torch.tensor([PAD_INDEX], dtype=torch.long),
            "cand_starts": torch.tensor([[PAD_INDEX]], dtype=torch.long),
            "cand_ends": torch.tensor([[PAD_INDEX]], dtype=torch.long),
            "pos_indices": torch.tensor([[PAD_INDEX]], dtype=torch.long),
            "_lean_converted": True,
        }

    if gt_idx >= len(tool_positions) or tool_positions[gt_idx] < 0:
        return None

    # Param anchors belonging to the GT tool in suffix
    p_entries = [
        e
        for e in out.entries
        if getattr(e, "kind", None) == "param_anchor"
        and getattr(e, "tool", None) == gt_tool.name
        and getattr(e, "text", "") != "<|none|>"
    ]
    param_by_name = {p.name: p for p in gt_tool.parameters}
    anchors: List[int] = []
    anchor_params: List[Any] = []
    for e in p_entries:
        p_obj = param_by_name.get(str(e.text))
        if p_obj is None:
            continue
        psnap = _snap_token_range(e.char_start, e.char_end, offsets, max_seq_len)
        if psnap is None:
            return None
        anchors.append(psnap[0])
        anchor_params.append(p_obj)
    if not anchors:
        return None

    mask_builder = CandidateMaskBuilder(max_seq_len=max_seq_len, max_span_width=max_span_width)
    cand_start_rows: List[List[int]] = []
    cand_end_rows: List[List[int]] = []
    pos_rows: List[List[int]] = []

    is_stratum_f = (sample.stratum == Stratum.F) or (
        str(getattr(sample.stratum, "value", sample.stratum)) == "F"
    )

    utt_entries = [
        e
        for e in out.entries
        if getattr(e, "segment", None) == "utterance" and getattr(e, "selectable", False)
    ]
    utt_char_start = min((e.char_start for e in utt_entries), default=None)

    for p_obj in anchor_params:
        m = mask_builder.build_param_masks(
            p_obj,
            out.entries,
            offsets,
            out.text,
            ctx=row_ctx,
            max_cands=max_cands,
        )
        cands = list(m.get("candidates") or [])
        matched = (
            _match_param_positives(sample, p_obj, cands, gt_call, utt_char_start)
            if is_stratum_f
            else []
        )
        if len(cands) > max_cands:
            keep = set(matched)
            stride = max(1, len(cands) // max(1, max_cands - len(keep)))
            for ci in range(0, len(cands), stride):
                if len(keep) >= max_cands:
                    break
                keep.add(ci)
            kept = sorted(keep)[:max_cands]
            idx_map = {old: new for new, old in enumerate(kept)}
            cands = [cands[old] for old in kept]
            matched = [idx_map[m_i] for m_i in matched if m_i in idx_map]
        cand_start_rows.append([c.tok_start for c in cands])
        cand_end_rows.append([c.tok_end for c in cands])
        pos_rows.append(matched)

    p_width = max([len(r) for r in pos_rows] + [1])
    for i in range(len(pos_rows)):
        pos_rows[i] = (pos_rows[i] + [PAD_INDEX] * p_width)[:p_width]
    c_width = max([len(r) for r in cand_start_rows] + [1])
    for i in range(len(cand_start_rows)):
        pad_n = c_width - len(cand_start_rows[i])
        if pad_n > 0:
            cand_start_rows[i].extend([PAD_INDEX] * pad_n)
            cand_end_rows[i].extend([PAD_INDEX] * pad_n)

    if stats is not None:
        stats["kept_rows"] = int(stats.get("kept_rows", 0)) + 1
        stats["prefix_tokens_sum"] = int(stats.get("prefix_tokens_sum", 0)) + prefix_len
        stats["suffix_tokens_sum"] = int(stats.get("suffix_tokens_sum", 0)) + (
            len(ids) - prefix_len
        )

    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.ones(len(ids), dtype=torch.long),
        "prefix_len": torch.tensor(prefix_len, dtype=torch.long),
        "tool_positions": torch.tensor(tool_positions, dtype=torch.long),
        "tool_targets": torch.tensor(gt_idx, dtype=torch.long),
        "param_positions": torch.tensor(anchors, dtype=torch.long),
        "cand_starts": torch.tensor(cand_start_rows, dtype=torch.long),
        "cand_ends": torch.tensor(cand_end_rows, dtype=torch.long),
        "pos_indices": torch.tensor(pos_rows, dtype=torch.long),
        "_lean_converted": True,
    }


def collate_prefix_causal(
    batch: Sequence[Dict[str, Any]],
    *,
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Collate v4.1 Prefix-Causal tensor dicts and stack ``prefix_lens``."""
    base = LeanBatchCollate()(batch)
    if not base:
        return base
    if "prefix_len" in base:
        base["prefix_lens"] = base.pop("prefix_len")
    if pad_token_id != 0 and "input_ids" in base and "attention_mask" in base:
        base["input_ids"] = torch.where(
            base["attention_mask"] == 0,
            torch.full_like(base["input_ids"], int(pad_token_id)),
            base["input_ids"],
        )
    return base


class PrefixCausalDataset(Dataset):
    """Lightweight torch Dataset wrapping pre-tensorized v4.1 sample dicts."""

    def __init__(self, rows: Sequence[Dict[str, Any]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]
