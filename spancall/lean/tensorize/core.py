"""Core sample tensorization (:func:`tensorize_sample_lean`)."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import torch

from span_template.template import build_input_multi, resolve_utterance_span
from spancall.data.align import tooldef_to_template_tool
from spancall.data.flatten import safe_parse_literal
from spancall.data.schema import (
    GroundTruthCall,
    SpanTarget,
    Stratum,
    ToolDefinition,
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


from spancall.lean.tensorize.abstain import _tensorize_abstain_sample
from spancall.lean.tensorize.tool_pool import (
    _DEFAULT_SNAP_TOKEN_RANGE,
    ToolPool,
    _recent_rows,
    _snap_token_range,
    jitter_pack_tools,
)


def tensorize_sample_lean(
    sample: UnifiedSample,
    tokenizer: Any,
    mask_builder: Any,
    max_seq_len: int = 512,
    max_cands: int = 512,
    max_pos: int = 8,
    pack_multi_tools: bool = True,
    stats: Optional[Dict[str, Any]] = None,
    tool_pool: Optional[ToolPool] = None,
    pack_tools: int = 1,
    max_tools: Optional[int] = None,
    k_recent: int = 32,
    context_budget_tokens: int = 4096,
    jitter: bool = True,
    jitter_seed: int = 42,
    jitter_min_tools: int = 1,
    force_single_tool: bool = False,
    include_abstain: bool = False,
    allow_zero_param_tools: bool = False,
) -> Optional[Dict[str, Any]]:
    """Direct tensorization of UnifiedSample into Lean training format.

    Eliminates column-0 abstain: candidate positions are 0-indexed in [0, C).
    Rows with no positive candidate are padded with -1.

    Under the retrieval-first contract (docs/param_extraction_eval_coverage.md),
    unmatched Stratum-F params are classified instead of silently dropped:
    ``unresolved_target`` (genuinely unextractable → in-scope exclusion) vs
    ``match_missed`` (groundable target but matcher failed → bug indicator).
    Counts are accumulated into ``stats["param_drop_reasons"]`` when supplied,
    and the per-row classification is attached as ``_param_drop_reasons`` for
    the tensorize/sanity cells to report.

    H1 candidate sets: when ``tool_pool`` is supplied and ``pack_tools > 1``,
    the GT tool is packed together with real distractor ``ToolDefinition``s
    drawn deterministically from the corpus pool, and the candidate list is
    shuffled (``tool_targets`` recomputed accordingly). This is what makes
    ``tool_acc`` a real metric instead of the structurally forced 1.0 produced
    by a single candidate (see :class:`ToolPool`).

    Grammar: every row is rendered with ``template_multi.jinja`` via
    :func:`build_input_multi`, at *every* ``T >= 1``. ``pack_multi_tools`` is
    accepted-but-ignored so pre-existing call sites keep working; training and
    inference must never disagree about which template produced the anchors.
    """
    if not sample.tools:
        return None
    if not sample.ground_truth_calls:
        if include_abstain:
            return _tensorize_abstain_sample(
                sample=sample,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                max_tools=max_tools,
                k_recent=k_recent,
                context_budget_tokens=context_budget_tokens,
                stats=stats,
                tool_pool=tool_pool,
                pack_tools=pack_tools,
                jitter=jitter,
                jitter_seed=jitter_seed,
                jitter_min_tools=jitter_min_tools,
                force_single_tool=force_single_tool,
            )
        return None

    # R0.4/J2: the FIRST call still drives the row's grammar -- it supplies the
    # tool packet the renderer packs, the recent-context row selection and the
    # anchor layout -- while every other call adds SUPERVISION on that same
    # render. Nothing about the single-call path changes: ``multi_call`` stays
    # False and every structure added below reduces to its previous shape.
    gt_calls: List[GroundTruthCall] = list(sample.ground_truth_calls)
    primary_call_index = 0
    gt_call = gt_calls[primary_call_index]
    gt_tool_name = gt_call.tool_name
    src_gt_idx = next((i for i, t in enumerate(sample.tools) if t.name == gt_tool_name), None)
    if src_gt_idx is None:
        return None
    gt_tool = sample.tools[src_gt_idx]
    if not gt_tool.parameters and not allow_zero_param_tools:
        return None

    # Build the H1 candidate set (GT tool + EVERY native tool + distractors up
    # to the ``pack_tools`` floor), shuffled. ``pack_tools`` is a floor, not a
    # cap: dropping native tools here would train H1 on a subset of what eval
    # renders. Without a pool this degrades to sample.tools (honest case).
    row_pack_tools = int(pack_tools)
    if jitter and tool_pool is not None:
        # Per-row floor so T=1 is in-distribution (R1c). The ceiling is unchanged.
        row_pack_tools = jitter_pack_tools(
            int(pack_tools),
            sample.sample_id or gt_tool_name,
            seed=jitter_seed,
            min_tools=jitter_min_tools,
        )
        if stats is not None:
            # Counted at the point of the DRAW, so this includes rows that are
            # later dropped (over-length, dead anchor). ``jitter_draw_hist`` is
            # recorded at the kept-row return instead — see the T12a note there.
            stats["jittered_rows"] = int(stats.get("jittered_rows", 0)) + 1
    if force_single_tool or (
        jitter and tool_pool is not None and row_pack_tools == 1 and len(gt_calls) == 1
    ):
        tool_candidates = [gt_tool]
        gt_idx = 0
    elif tool_pool is not None:
        tool_candidates, gt_idx = tool_pool.candidates_for(
            sample,
            gt_tool,
            row_pack_tools,
            max_tools=max_tools,
        )
    else:
        tool_candidates = list(sample.tools)
        gt_idx = src_gt_idx

    # Map every GT call onto the H1 candidate index of ITS tool. A call whose
    # tool was truncated away (only possible under an explicit ``max_tools``)
    # cannot be supervised: it is counted, never silently dropped, and never
    # pointed at a foreign tool's slot.
    cand_tools: Dict[str, ToolDefinition] = {t.name: t for t in tool_candidates}
    supervised_calls: List[Tuple[int, GroundTruthCall, int]] = []
    for ci, c in enumerate(gt_calls):
        if ci == primary_call_index:
            ti: Optional[int] = int(gt_idx)
        else:
            ti = next(
                (i for i, t in enumerate(tool_candidates) if t.name == c.tool_name),
                None,
            )
        if ti is None or ti < 0:
            continue
        supervised_calls.append((ci, c, int(ti)))
    if not supervised_calls:
        return None
    if len(supervised_calls) < len(gt_calls) and stats is not None:
        stats["multi_call_unrendered_calls"] = int(stats.get("multi_call_unrendered_calls", 0)) + (
            len(gt_calls) - len(supervised_calls)
        )
    multi_call = len(supervised_calls) > 1

    if max_tools is not None and len(sample.tools or []) + 1 > max(1, int(max_tools)):
        # Loud, counted: a truncated row renders fewer tools than the user saw.
        if stats is not None:
            stats["tool_truncated_rows"] = int(stats.get("tool_truncated_rows", 0)) + 1

    # Resolve date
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

    # ONE grammar at every T >= 1: ``template_multi.jinja`` via build_input_multi.
    # The single-tool template (``template.jinja``/``build_input``) emits no
    # ``<|none|>`` anchor, so training on it while the resolver always rendered
    # the multi template produced a different anchor layout for the same row.
    # ``pack_multi_tools`` is kept as an accepted-but-ignored keyword so existing
    # call sites (the notebook's per-split groups) keep working unchanged.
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
        # Counted, never silent: once prompts carry every native tool this is the
        # only way to see how much of the split is being discarded for length.
        if stats is not None:
            stats["dropped_over_length"] = int(stats.get("dropped_over_length", 0)) + 1
        return None

    # Build shared row-level token & entry index ONCE right after tokenization
    # so utterance, tool, param snapping and all K mask builds use O(log L) bisect.
    try:
        from spancall.model.masks import _RowCtx  # local import: avoid import cycle

        row_ctx = _RowCtx.for_row(out.entries, offsets, max_seq_len)
    except Exception:  # pragma: no cover - never let an optimisation break tensorization
        row_ctx = None

    def _snap_fast(cs: int, ce: int) -> Optional[Tuple[int, int]]:
        if ce <= cs:
            return None
        import spancall.lean.tensorize as _tz_pkg

        snap_fn = getattr(_tz_pkg, "_snap_token_range", _snap_token_range)
        if snap_fn is _DEFAULT_SNAP_TOKEN_RANGE and row_ctx is not None:
            return row_ctx.snap_char_range(cs, ce)
        return snap_fn(cs, ce, offsets, max_seq_len)

    # Utterance extent
    utt_entries = [e for e in out.entries if getattr(e, "segment", None) == "utterance"]
    if not utt_entries:
        return None
    u_cs = min(e.char_start for e in utt_entries)
    u_ce = max(e.char_end for e in utt_entries)
    usnap = _snap_fast(u_cs, u_ce)
    if usnap is None:
        return None
    utt_starts, utt_ends = usnap

    # Tool positions — the ``<|tool|>`` bridge anchors emitted by the single
    # multi-tool grammar, one per rendered candidate tool.
    t_entries = [
        e
        for e in out.entries
        if getattr(e, "kind", None) == "bridge_text" and getattr(e, "tool", None) is not None
    ]
    tool_positions: List[int] = []
    tool_snap_misses = 0
    for e in t_entries:
        tsnap = _snap_fast(e.char_start, e.char_end)
        if tsnap is None:
            # ``PAD_INDEX`` (-1), NEVER 0: the trainer masks dead anchors with
            # ``tool_positions < 0`` and 0 is a real token (``<|cls|>``), so a
            # 0 here would resurrect the slot as a live candidate pointing at
            # the CLS embedding.
            tool_positions.append(PAD_INDEX)
            tool_snap_misses += 1
        else:
            tool_positions.append(tsnap[0])
    # Record the misses BEFORE the drop guard below: a row dropped because
    # its GT anchor failed to snap is precisely the case an operator must
    # see counted, not the case that silently reports zero.
    if tool_snap_misses and stats is not None:
        stats["tool_snap_misses"] = int(stats.get("tool_snap_misses", 0)) + tool_snap_misses
    # R9: record T on EVERY row, including T=1. Counting only T>1 would hide the
    # exact distribution mismatch this metric exists to expose (training packs
    # ``pack_tools`` distractors while oracle-tool eval renders the GT alone).
    if stats is not None:
        T = len(tool_positions)
        stats["render_T_sum"] = int(stats.get("render_T_sum", 0)) + T
        stats["render_T_rows"] = int(stats.get("render_T_rows", 0)) + 1
        hist = stats.get("render_T_hist")
        if not isinstance(hist, dict):
            hist = {}
            stats["render_T_hist"] = hist
        hist[T] = int(hist.get(T, 0)) + 1
    # The GT anchor must itself be live. If it is not, H1 has nothing to
    # teach on this row and cross-entropy against a -1e4-masked logit would
    # explode rather than train: drop the row (same policy as the
    # ``gt_idx >= len(t_entries)`` guard below).
    if gt_idx >= len(tool_positions) or tool_positions[gt_idx] < 0:
        return None

    # The renderer can drop a tool whose name/desc sanitizes badly; bail rather
    # than raising an IndexError here.
    if gt_idx >= len(t_entries):
        return None

    # Helper to attach lightweight v6 pairing/slice metadata under _-prefixed
    # keys so tensorized JSONL rows preserve pair_id / aug_type / root_sample_id
    # for PairedMicroBatchSampler and V6ContrastiveLossContainer without
    # affecting any tensor key contract.
    _sample_meta = getattr(sample, "metadata", None) or {}
    _v6_meta = {
        k: _sample_meta[k]
        for k in ("pair_id", "aug_type", "root_sample_id", "v6_slice")
        if _sample_meta.get(k) is not None
    }

    # H1-only 0-parameter tool/decision row (e.g. DecideBench D_split): no
    # pointer anchors to supervise, so emit padded param/candidate tensors
    # alongside the live H1 tool target.
    if not gt_tool.parameters:
        if stats is not None:
            stats["zero_param_rows"] = int(stats.get("zero_param_rows", 0)) + 1
        zero_row: Dict[str, Any] = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "param_positions": torch.tensor([PAD_INDEX], dtype=torch.long),
            "call_param_index": torch.tensor([PAD_INDEX], dtype=torch.long),
            "n_calls": torch.tensor(1, dtype=torch.long),
            "utt_starts": torch.tensor([utt_starts], dtype=torch.long),
            "utt_ends": torch.tensor([utt_ends], dtype=torch.long),
            "cand_starts": torch.tensor([[PAD_INDEX]], dtype=torch.long),
            "cand_ends": torch.tensor([[PAD_INDEX]], dtype=torch.long),
            "pos_indices": torch.tensor([[PAD_INDEX]], dtype=torch.long),
            "tool_positions": torch.tensor(tool_positions, dtype=torch.long),
            "tool_targets": torch.tensor(gt_idx, dtype=torch.long),
            "call_tool_targets": torch.tensor([gt_idx], dtype=torch.long),
            "is_abstain": torch.tensor(0, dtype=torch.long),
            "_n_tool_candidates": int(sum(1 for p in tool_positions if p >= 0)),
            "_lean_converted": True,
        }
        if sample.sample_id:
            zero_row["_sample_id"] = str(sample.sample_id)
        if _v6_meta:
            zero_row["_v6_meta"] = _v6_meta
        return zero_row

    # ---- Param anchors: the UNION across every supervised call (R0.4/J2) ----
    #
    # Each anchor is scoped to ITS OWN tool's render block, so a distractor that
    # happens to share a parameter name can never contribute an anchor. Anchors
    # are deduplicated by ``(tool, param)``: two calls to the same tool share
    # one anchor (and therefore one pointer distribution), while two calls to
    # different tools get one anchor each.
    #
    # Single-call rows are unaffected: one block, params in declaration order,
    # ``K == len(gt_tool.parameters)`` exactly as before.
    anchors: List[int] = []
    anchor_specs: List[Dict[str, Any]] = []
    anchor_index_by_key: Dict[Tuple[str, str], int] = {}
    param_snap_misses = 0
    primary_anchors_found = False
    for call_index, call, ti in supervised_calls:
        call_tool = cand_tools.get(call.tool_name)
        if call_tool is None or ti >= len(t_entries):
            continue
        b_cs = t_entries[ti].char_start
        b_ce = (
            t_entries[ti + 1].char_start
            if ti + 1 < len(t_entries)
            else min(e.char_start for e in utt_entries)
        )
        p_entries = [
            e
            for e in out.entries
            if getattr(e, "kind", None) == "param_anchor"
            and getattr(e, "value", None) != "<|none|>"
            and b_cs <= e.char_start < b_ce
        ]
        if len(p_entries) != len(call_tool.parameters):
            # A renderer that dropped an anchor for this tool: the primary call
            # cannot be supervised (drop the row, as before); a secondary call
            # is dropped alone and counted, so it cannot destroy the primary
            # row's supervision.
            if call_index == primary_call_index:
                return None
            if stats is not None:
                stats["multi_call_anchor_missing_calls"] = (
                    int(stats.get("multi_call_anchor_missing_calls", 0)) + 1
                )
            continue
        for param, e in zip(call_tool.parameters, p_entries):
            key = (call_tool.name, param.name)
            ai = anchor_index_by_key.get(key)
            if ai is None:
                psnap = _snap_fast(e.char_start, e.char_end)
                if psnap is None:
                    param_snap_misses += 1
                    anchors.append(PAD_INDEX)
                else:
                    anchors.append(psnap[0])
                ai = len(anchors) - 1
                anchor_index_by_key[key] = ai
                anchor_specs.append({"param": param, "calls": []})
            anchor_specs[ai]["calls"].append(call_index)
            if call_index == primary_call_index:
                primary_anchors_found = True
    if not primary_anchors_found:
        return None
    if param_snap_misses and stats is not None:
        stats["param_snap_misses"] = int(stats.get("param_snap_misses", 0)) + param_snap_misses
    # Drop row if any anchor failed to snap. A dead anchor has no live
    # distribution to supervise, and the trainer would otherwise receive a
    # column that can never be predicted.
    K = len(anchors)
    if K == 0 or any(a < 0 for a in anchors):
        return None

    cand_start_rows: List[List[int]] = []
    cand_end_rows: List[List[int]] = []
    pos_rows: List[List[int]] = []
    # L1: per-param drop-reason audit (only populated for Stratum-F rows when
    # a param ends up with NO matched positive). ``stats`` is an optional
    # mutable dict the caller (tensorize stats cell / sanity cell) can read.
    drop_reasons: List[str] = []

    call_by_index: Dict[int, GroundTruthCall] = {ci: c for ci, c, _ti in supervised_calls}
    is_stratum_f = (sample.stratum == Stratum.F) or (
        str(getattr(sample.stratum, "value", sample.stratum)) == "F"
    )
    # Counted, never silent: two calls demanding different answers on one shared
    # anchor cannot be separated by the Lean fast path (R0.4/J2 item 4).
    ambiguous_anchors = 0

    # L2: deterministic <|null|> supervision — the <|null|> slot is resolved
    # per param (candidate sets differ per param), always at the SAME position
    # the mask builder emitted it, with no best-effort region search that can
    # silently vanish when the mask builder changes.
    def _find_null_idx(cands_list: List[Any]) -> Optional[int]:
        for ci, c in enumerate(cands_list):
            if getattr(c, "region", "") == "null":
                return ci
        return None

    # Reuse row_ctx built above across all K parameters.
    # Cache (span_idx, val_lower_idx) for free-string params (identical candidate
    # lists up to the trailing <|null|> slot) to avoid O(K · targets · |cands|) scans.
    _free_str_idx_cache: Dict[
        bool, Tuple[Dict[Tuple[int, int], List[int]], Dict[str, List[int]]]
    ] = {}

    def _get_cand_indexes(
        cands_list: List[Any],
        param_obj: Any,
        has_null: bool,
    ) -> Tuple[Dict[Tuple[int, int], List[int]], Dict[str, List[int]]]:
        raw_t = (getattr(param_obj, "param_type", None) or "string").strip().lower()
        is_plain_str = (
            raw_t in ("string", "['string', 'null']", '["string", "null"]')
        ) and not getattr(param_obj, "enum", None)
        if is_plain_str and has_null in _free_str_idx_cache:
            return _free_str_idx_cache[has_null]
        by_span: Dict[Tuple[int, int], List[int]] = {}
        by_val: Dict[str, List[int]] = {}
        for ci, c in enumerate(cands_list):
            by_span.setdefault((c.char_start, c.char_end), []).append(ci)
            cv = c.canon_value
            if cv is not None:
                by_val.setdefault(str(cv).strip().lower(), []).append(ci)
        res = (by_span, by_val)
        if is_plain_str:
            _free_str_idx_cache[has_null] = res
        return res

    # For long sequences (> 512 tokens), pre-resolve all GT target spans in this
    # row once so build_param_masks can cap candidate materialisation to max_cands
    # (~1024 instead of ~60,000) while guaranteeing every positive span + nearby
    # hard negatives survive and sharing one row-level cache across all K params.
    use_bounded_masks = bool(len(offsets) > 512 and max_cands and row_ctx is not None)
    row_protected: set = set()
    if use_bounded_masks and is_stratum_f:
        text_lower: Optional[str] = None
        for spec in anchor_specs:
            p_name = spec["param"].name
            o_calls = spec["calls"]
            p_targets: List[SpanTarget] = []
            for ci in o_calls:
                p_targets.extend(sample.targets_for_call(ci).get(p_name, []))
            val_strs: List[str] = []
            for t in p_targets:
                if t.target_type in ("unresolved", "null_ctx"):
                    continue
                t_s, t_e = t.char_start, t.char_end
                if t.utt_rel_start is not None and t.utt_rel_end is not None:
                    res_span = resolve_utterance_span(
                        out,
                        int(t.utt_rel_start),
                        int(t.utt_rel_end),
                        expect=str(t.canonical_value) if t.canonical_value is not None else None,
                    )
                    if res_span is not None:
                        t_s, t_e = res_span
                if t_s is not None and t_e is not None and t_e > t_s:
                    sn = row_ctx.snap_char_range(t_s, t_e)
                    if sn is not None:
                        row_protected.add(sn)
                elif t.canonical_value is not None:
                    vs = str(t.canonical_value).strip().lower()
                    if vs:
                        val_strs.append(vs)
            for ci in o_calls:
                args = call_by_index[ci].arguments or {}
                if p_name in args and args[p_name] is not None:
                    vs = str(args[p_name]).strip().lower()
                    if vs and vs not in val_strs:
                        val_strs.append(vs)
            if val_strs:
                if text_lower is None:
                    text_lower = out.text.lower()
                for vs in val_strs:
                    pos = 0
                    hits = 0
                    while hits < 8:
                        idx = text_lower.find(vs, pos)
                        if idx < 0:
                            break
                        sn = row_ctx.snap_char_range(idx, idx + len(vs))
                        if sn is not None:
                            row_protected.add(sn)
                        pos = idx + max(1, len(vs))
                        hits += 1

    _prev_pack_fill = getattr(mask_builder, "pack_fill", "head")
    _prev_pack_protected = getattr(mask_builder, "pack_protected", None)
    if use_bounded_masks:
        mask_builder.pack_fill = "stratified"
        mask_builder.pack_protected = row_protected if row_protected else None

    try:
        for spec in anchor_specs:
            param = spec["param"]
            owner_calls: List[int] = spec["calls"]
            eff_mask_cap = max(max_cands * 2, max_cands + 64) if use_bounded_masks else None
            try:
                masks = mask_builder.build_param_masks(
                    param,
                    out.entries,
                    offsets,
                    out.text,
                    ctx=row_ctx,
                    max_cands=eff_mask_cap,
                    lightweight=True,
                )
            except TypeError:
                masks = mask_builder.build_param_masks(
                    param,
                    out.entries,
                    offsets,
                    out.text,
                    ctx=row_ctx,
                    max_cands=eff_mask_cap,
                )
            cands = list(masks["candidates"])

            # Per-param deterministic <|null|> slot (appended last by
            # _null_candidates; absent for required non-nullable params).
            null_ci: Optional[int] = _find_null_idx(cands)
            matched_cis: List[int] = []
            # Union of the per-call targets that landed on this anchor. For a
            # single-call sample ``targets_for_call`` returns the legacy bare keys,
            # so this is byte-identical to the old ``target_spans[param.name]``.
            targets: List[SpanTarget] = []
            for ci in owner_calls:
                targets.extend(sample.targets_for_call(ci).get(param.name, []))

            # What do the owning calls actually DEMAND for this anchor? Distinct
            # values only: repeating the same value in two calls is not a conflict.
            demanded: List[Any] = []
            any_null = False
            gt_present = False
            for ci in owner_calls:
                args = dict(call_by_index[ci].arguments or {})
                if param.name not in args:
                    continue
                gt_present = True
                v = args[param.name]
                if v is None:
                    any_null = True
                elif not any(str(v).strip().lower() == str(d).strip().lower() for d in demanded):
                    demanded.append(v)

            # Conflict detection also covers the ALIGNED targets, which are the
            # values the pointer loss is actually trained on.
            t_keys: List[str] = []
            for t in targets:
                if t.target_type == "unresolved":
                    continue
                k = (
                    f"v:{t.canonical_value}"
                    if t.canonical_value is not None
                    else f"s:{t.char_start}:{t.char_end}"
                )
                if k not in t_keys:
                    t_keys.append(k)
            if len(demanded) > 1 or (demanded and any_null) or len(t_keys) > 1:
                ambiguous_anchors += 1

            if is_stratum_f:
                _cand_indexes: Optional[
                    Tuple[Dict[Tuple[int, int], List[int]], Dict[str, List[int]]]
                ] = None

                def _indexes() -> Tuple[Dict[Tuple[int, int], List[int]], Dict[str, List[int]]]:
                    nonlocal _cand_indexes
                    if _cand_indexes is None:
                        _cand_indexes = _get_cand_indexes(cands, param, null_ci is not None)
                    return _cand_indexes

                for t in targets:
                    if t.target_type == "unresolved":
                        continue
                    if t.target_type == "null_ctx":
                        # L2: deterministic null slot instead of worst-effort search
                        if null_ci is not None and null_ci not in matched_cis:
                            matched_cis.append(null_ci)
                        continue
                    span_hits: List[int] = []
                    t_start, t_end = t.char_start, t.char_end
                    if t.utt_rel_start is not None and t.utt_rel_end is not None:
                        resolved = resolve_utterance_span(
                            out,
                            int(t.utt_rel_start),
                            int(t.utt_rel_end),
                            expect=str(t.canonical_value)
                            if t.canonical_value is not None
                            else None,
                        )
                        if resolved is not None:
                            t_start, t_end = resolved
                        elif stats is not None:
                            stats["utt_rel_unresolved"] = (
                                int(stats.get("utt_rel_unresolved", 0)) + 1
                            )
                    if t_start is not None and t_end is not None:
                        by_span, _ = _indexes()
                        span_hits = list(by_span.get((t_start, t_end), ()))
                    if span_hits:
                        for ci in span_hits:
                            if ci not in matched_cis:
                                matched_cis.append(ci)
                    elif t.canonical_value is not None:
                        t_str = str(t.canonical_value).strip().lower()
                        t_is_struct = isinstance(t.canonical_value, (dict, list))
                        _, by_val = _indexes()
                        val_hits = by_val.get(t_str)
                        if val_hits:
                            for ci in val_hits:
                                if ci not in matched_cis:
                                    matched_cis.append(ci)
                        if t_is_struct:
                            for ci, c in enumerate(cands):
                                if c.canon_value is None or ci in matched_cis:
                                    continue
                                if isinstance(c.canon_value, str):
                                    parsed_c = safe_parse_literal(c.canon_value)
                                    if (
                                        type(parsed_c) is type(t.canonical_value)
                                        and parsed_c == t.canonical_value
                                    ):
                                        matched_cis.append(ci)

                # L1/T5: classify WHY a Stratum-F param ended up with no positive,
                # BEFORE any fallback runs.
                #
                # Ordering matters and used to be wrong: the ``<|null|>`` fallback
                # below fills ``matched_cis`` whenever the param is optional or
                # nullable, which made the classifier's ``if not matched_cis`` guard
                # false, so a genuine matcher failure on an extractable target was
                # silently converted into "the answer is null" and never counted. The
                # model was then trained to predict null for a param whose value was
                # sitting in the utterance, and the ``match_missed`` tripwire could
                # never fire for exactly the params most likely to hit it.
                #
                # Only ONE of these reasons is expected under the retrieval-first
                # contract ('unresolved_target'); everything else is a data-pipeline
                # or alignment defect that must not hide behind the legitimate
                # exclusion. See docs/param_extraction_eval_coverage.md §4.
                drop_why: Optional[str] = None
                if not matched_cis:
                    has_unresolved = any(t.target_type == "unresolved" for t in targets)
                    has_null_target = any(t.target_type == "null_ctx" for t in targets)
                    all_unaligned = bool(targets) and all(
                        getattr(t, "canonical_value", None) is None
                        and getattr(t, "char_start", None) is None
                        for t in targets
                    )
                    gt_is_null = any_null
                    if has_unresolved:
                        # Expected: needs generation -> fast path must refuse.
                        drop_why = "unresolved_target"
                    elif all_unaligned and not has_null_target:
                        # Target row exists but carries neither a canonical value
                        # nor a span -> the aligner produced an unusable target.
                        drop_why = "unaligned_target"
                    elif (has_null_target or gt_is_null) and null_ci is None:
                        # We know the answer is "null" but the mask builder emitted
                        # no <|null|> candidate for this param -> cannot supervise.
                        drop_why = "null_slot_missing"
                    elif not targets and not gt_present:
                        # No target and no GT arg: the param simply is not part of
                        # this call's supervision set (e.g. optional, omitted).
                        drop_why = "absent_from_gt"
                    else:
                        # Extractable target existed but the matcher failed: BUG.
                        drop_why = "match_missed"

                # Direct argument fallback if target_spans missed.
                #
                # C1: distinguish "GT arg is explicitly null" from "GT arg absent".
                # ``.get()`` returns None for both; only the former is a real
                # supervision signal that must map to the <|null|> slot. Under
                # multi-call the fallback covers EVERY owning call's demanded value,
                # so a second call cannot lose its supervision to the first one.
                if not matched_cis:
                    if demanded:
                        _, by_val = _indexes()
                        for gt_val in demanded:
                            g_val = str(gt_val).strip().lower()
                            for ci in by_val.get(g_val, ()):
                                if ci not in matched_cis:
                                    matched_cis.append(ci)
                    # T5: never manufacture a null positive for a ``match_missed``
                    # param. The GT value was extractable and the matcher lost it;
                    # supervising null would teach the model that a wrong answer is
                    # the right one. Leaving the anchor unsupervised keeps the defect
                    # visible in ``param_drop_reasons`` instead of burying it.
                    if (
                        not matched_cis
                        and drop_why != "match_missed"
                        and (
                            any_null
                            or not param.required
                            or "null" in (param.param_type or "").lower()
                        )
                    ):
                        # Explicit null GT, or an optional/nullable param omitted by
                        # the utterance -> deterministic <|null|> slot.
                        if null_ci is not None and null_ci not in matched_cis:
                            matched_cis.append(null_ci)

                # Record the reason ONLY if the param is still empty after the
                # fallbacks above. ``drop_why`` is computed before them on purpose
                # (it must be able to suppress the null fallback), but a fallback
                # that RESCUED the anchor means the param is supervised, so nothing
                # was dropped. Recording it anyway double-counts: the audit cell
                # cross-checks ``params with zero positives`` against the recorded
                # reasons, and a spurious ``match_missed`` would inflate the
                # "supervision defects (must be 0)" tripwire with params that were
                # never defects. The invariant this branch enforces is:
                #     len(_param_drop_reasons) == #params with no positive slot.
                if drop_why is not None and not matched_cis:
                    drop_reasons.append(drop_why)
                    if stats is not None:
                        stats.setdefault("param_drop_reasons", {})
                        stats["param_drop_reasons"][drop_why] = (
                            stats["param_drop_reasons"].get(drop_why, 0) + 1
                        )
                elif drop_why is not None:
                    # Rescued by a fallback. This is NOT a drop, but it is still
                    # evidence that the primary path (target_spans / matcher)
                    # failed, so it must not be silently erased either: a large
                    # ``match_missed`` rescue count means the aligner/matcher is
                    # carrying a defect that the GT-argument fallback is papering
                    # over. Counted on its own channel so it never triggers the
                    # "supervision defects must be 0" tripwire.
                    if stats is not None:
                        rescued = stats.setdefault("param_rescued_by_fallback", {})
                        rescued[drop_why] = rescued.get(drop_why, 0) + 1

            # Cap candidates if necessary.
            #
            # ``keep_set`` is the ONE authoritative membership set: every index we
            # decide to keep goes into it, and the emitted candidate list is exactly
            # ``sorted(keep_set)``. Do NOT track kept indices in a second list as
            # well -- an earlier version appended to ``pool`` *and* ``keep_set``, so
            # the break test ``len(pool) + len(keep_set)`` counted each index twice
            # and ``keep_set + pool`` emitted duplicate (tok_start, tok_end) spans.
            # That silently filled the 512 columns with ~2x repeats, leaving the
            # model a softmax over duplicated candidates and roughly half the
            # distinct coverage the resolver gets.
            # A-1 (multi-span lists): array-typed params keep ALL their element
            # positives, not just the first ``max_pos`` (default 1). Supervising
            # only the first element of ``['chicken','broccoli','cheese']`` while
            # the other two are background is what produced the confident
            # 1-element list FPs in the v2.6 precision deep-dive.
            is_array_param = (param.param_type or "").strip().lower() == "array"
            eff_max_pos = max(max_pos, len(matched_cis)) if is_array_param else max_pos
            if len(cands) > max_cands:
                keep_pos = matched_cis[:eff_max_pos]
                # Positives first: a capped row must never lose the span it is
                # supervised on (matched_cis indices stay valid through idx_map).
                keep_set = set(keep_pos)
                # The deterministic <|null|> slot is a supervision target too, so it
                # is reserved rather than left to the stride fill.
                if null_ci is not None and null_ci < len(cands):
                    keep_set.add(null_ci)
                # Cheap neighbourhood context: +-15 candidates around each positive,
                # so the model can still discriminate near-miss spans.
                for pi in keep_pos:
                    if len(keep_set) >= max_cands:
                        break
                    for delta in range(-15, 16):
                        ni = pi + delta
                        if 0 <= ni < len(cands) and ni not in keep_set:
                            keep_set.add(ni)
                            if len(keep_set) >= max_cands:
                                break
                # Stratified fill over the remaining budget, so the retained set
                # spans the whole candidate range instead of only its head.
                rem = max_cands - len(keep_set)
                if rem > 0:
                    stride = max(1, len(cands) // rem)
                    for ci in range(0, len(cands), stride):
                        if len(keep_set) >= max_cands:
                            break
                        keep_set.add(ci)
                    if len(keep_set) < max_cands:
                        for ci in range(len(cands)):
                            if len(keep_set) >= max_cands:
                                break
                            keep_set.add(ci)
                kept_indices = sorted(keep_set)
                idx_map = {old_ci: new_ci for new_ci, old_ci in enumerate(kept_indices)}
                cands = [cands[ci] for ci in kept_indices]
                matched_cis = [idx_map[ci] for ci in keep_pos if ci in idx_map]

            cand_start_rows.append([c.tok_start for c in cands])
            cand_end_rows.append([c.tok_end for c in cands])

            # 0-indexed candidate positives! Array rows may exceed ``max_pos``
            # width; the row-wide width below re-pads them uniformly (a ragged
            # list would break torch.tensor), LeanBatchCollate pads across the
            # batch to the widest row, and the pointer loss masks slots < 0.
            pos_cols = [ci for ci in matched_cis[:eff_max_pos]]
            pos_rows.append(pos_cols)
    finally:
        if use_bounded_masks:
            mask_builder.pack_fill = _prev_pack_fill
            mask_builder.pack_protected = _prev_pack_protected

    # A-1: uniform positive width. Non-array rows are capped at ``max_pos``
    # columns; array rows keep ALL element positives (they may be wider).
    # PAD_INDEX (-1) fills the unused slots and the pointer loss ignores
    # them, so only the width semantics changed.
    P = max([len(r) for r in pos_rows] + [max_pos])
    for i in range(len(pos_rows)):
        pos_rows[i] = (pos_rows[i] + [-1] * P)[:P]

    C = max((len(c) for c in cand_start_rows), default=0)
    C = max(min(C, max_cands), 1)
    for i in range(len(cand_start_rows)):
        if len(cand_start_rows[i]) < C:
            cand_start_rows[i] += [-1] * (C - len(cand_start_rows[i]))
            cand_end_rows[i] += [-1] * (C - len(cand_end_rows[i]))
        else:
            cand_start_rows[i] = cand_start_rows[i][:C]
            cand_end_rows[i] = cand_end_rows[i][:C]

    # ``call_param_index``: which supervised call owns each param anchor, using
    # the call's position in ``sample.ground_truth_calls``. Single-call rows are
    # all zeros, which is exactly the old behaviour (one implicit call). A
    # shared anchor names its FIRST owner; the full ownership list stays in
    # ``_anchor_calls`` so a reader can see the fan-out.
    call_param_index = [spec["calls"][0] for spec in anchor_specs]

    row: Dict[str, Any] = {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.ones(len(ids), dtype=torch.long),
        "param_positions": torch.tensor(anchors, dtype=torch.long),
        "call_param_index": torch.tensor(call_param_index, dtype=torch.long),
        "n_calls": torch.tensor(len(supervised_calls), dtype=torch.long),
        "utt_starts": torch.tensor([utt_starts], dtype=torch.long),
        "utt_ends": torch.tensor([utt_ends], dtype=torch.long),
        "cand_starts": torch.tensor(cand_start_rows, dtype=torch.long),
        "cand_ends": torch.tensor(cand_end_rows, dtype=torch.long),
        "pos_indices": torch.tensor(pos_rows, dtype=torch.long),
        "is_abstain": torch.tensor(0, dtype=torch.long),
        "_lean_converted": True,
    }
    if sample.sample_id:
        row["_sample_id"] = str(sample.sample_id)
    if _v6_meta:
        row["_v6_meta"] = _v6_meta

    if multi_call:
        # Which calls share each anchor. Purely diagnostic, but it is the only
        # way to see WHY an anchor got several positives: a genuine multi-call
        # fan-out, or an ambiguous shared parameter.
        row["_anchor_calls"] = [list(spec["calls"]) for spec in anchor_specs]

    # L1: expose the per-row drop-reason classification (names, not just counts)
    # so callers can surface ``match_missed`` rates without re-deriving them.
    if drop_reasons:
        row["_param_drop_reasons"] = drop_reasons

    if ambiguous_anchors:
        # Honest, not silent: the fast path cannot tell two calls' demands apart
        # on a shared anchor, so the marginal likelihood treats BOTH as valid.
        row["_ambiguous_anchor"] = int(ambiguous_anchors)
        if stats is not None:
            stats["multi_call_ambiguous_anchors"] = int(
                stats.get("multi_call_ambiguous_anchors", 0)
            ) + int(ambiguous_anchors)

    if tool_positions:
        row["tool_positions"] = torch.tensor(tool_positions, dtype=torch.long)
        # ``tool_targets`` stays the SCALAR primary-call index: the H1 loss is
        # ``F.cross_entropy(tool_logits (B, T), tool_targets (B,))`` and widening
        # it here would silently break that shape contract. The per-call vector
        # rides a separate key that J3's multi-positive loss consumes.
        row["tool_targets"] = torch.tensor(gt_idx, dtype=torch.long)
        row["call_tool_targets"] = torch.tensor(
            [ti for _ci, _c, ti in supervised_calls], dtype=torch.long
        )
        # Diagnostic: H1 is only a real task when this is > 1. Reported by the
        # trainer as ``mean_n_candidates`` so a single-candidate (vacuous
        # tool_acc=1.0) run is visible on its face instead of looking perfect.
        # Counts LIVE anchors: dead (unsnapped) slots are -1 and must not inflate
        # the number of choices H1 actually has.
        row["_n_tool_candidates"] = int(sum(1 for p in tool_positions if p >= 0))

    # T12a: the histogram of the per-row jitter DRAW, keyed on the realised floor
    # the row was actually built with. Recorded HERE, on the single kept-row exit,
    # so rows dropped downstream (over-length, unmappable GT anchor) cannot skew
    # it — ``jittered_rows`` counts draws, this counts surviving rows. Together
    # they say whether the jitter actually reached the trainer's data.
    if stats is not None and jitter and tool_pool is not None:
        hist = stats.get("jitter_draw_hist")
        if not isinstance(hist, dict):
            hist = {}
            stats["jitter_draw_hist"] = hist
        hist[row_pack_tools] = int(hist.get(row_pack_tools, 0)) + 1

    return row
