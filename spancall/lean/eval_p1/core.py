"""Core P1 evaluation loop (:func:`eval_param_extraction_lean`)."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spancall.data.schema import Stratum, UnifiedSample

# --------------------------------------------------------------------------- #
# Groundability classification
# --------------------------------------------------------------------------- #

#: Target types the pointer model (fast path) can produce a value for.
EXTRACTABLE_TARGET_TYPES = frozenset(
    {
        "utterance_span",  # value literally in the utterance
        "recent_ctx",  # value from a recent_context row
        "time_ctx",  # date derivable from current_time_iso + clock
        "enum_ctx",  # schema enum value
        "boolean_ctx",  # yes/no phrasing in the utterance
        "null_ctx",  # legitimately null/omitted -> <|null|>
    }
)

#: Target types that require generation/reasoning (out of scope for the fast path).
NON_EXTRACTABLE_TARGET_TYPES = frozenset(
    {
        "unresolved",
    }
)


from spancall.lean.eval_p1.metrics import (
    _call_identity,
    _f1,
    _gt_params,
    _norm,
    _parity_spans_for_call,
    _predicted_calls,
    _print_report,
    _ratio,
    _round,
    classify_param,
    classify_sample_complexity,
    e3_aligner_violation,
    is_complex_param,
    param_is_groundable,
)


def eval_param_extraction_lean(
    split_name: str,
    resolver: Any,
    data_dir: str,
    limit: Optional[int] = 500,
    max_param_gap_report: int = 20,
    measure_candidate_parity: bool = True,
    protect_parity_spans: bool = False,
    context_mode: str = "all",
    stratum_filter: Optional[str] = None,
    only_tools: Optional[Sequence[str]] = None,
    exclude_tools: Optional[Sequence[str]] = None,
    quiet: bool = False,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Dict[str, Any]:
    """Run retrieval-first param-extraction eval on a canonical split.

    Args:
        split_name: canonical split name (e.g. ``hermes_eval``); the raw
            ``{split_name}.jsonl`` is read from ``data_dir``.
        resolver: object with ``try_resolve(tool, utterance, recent_context,
            current_time_iso)`` (``LeanResolver``).
        data_dir: directory containing ``{split_name}.jsonl``.
        limit: max samples to score (reported via ``truncation``).
        max_param_gap_report: cap on per-param table rows printed.
        measure_candidate_parity: T1 instrumentation. When True (default) every
            extractable GT span is checked for membership in the candidate set
            H3 was actually given, and the survival rate is reported as
            ``candidate_parity``. This is the number that distinguishes "the
            model picked wrong" from "the answer was never offerable" — the
            train/serve defect this eval exists to expose. Resolvers without
            the instrumented signature are silently skipped (the metric is
            reported as n/a rather than fabricated).
        protect_parity_spans: T2 fix-under-test switch, default False. When True
            the same GT spans are additionally forced past a ``max_cands``
            truncation, so ``candidate_parity`` should go to ~1.0 and the eval
            headroom (``extraction_recall`` minus the parity-limited ceiling)
            becomes measurable. This MUST stay a separate flag from
            ``measure_candidate_parity``: protection without measurement would
            make the diagnosis self-fulfilling. Requires a resolver exposing
            ``supports_candidate_parity``; ignored otherwise.

    Returns:
        A dict of metrics (also printed as a human-readable report).

    Raises:
        FileNotFoundError: if the split file does not exist. Returning ``{}``
            made a missing/misnamed split look like a silent zero-metric run.
    """
    src = (
        split_name if os.path.isfile(split_name) else os.path.join(data_dir, f"{split_name}.jsonl")
    )
    if not os.path.exists(src):
        raise FileNotFoundError(
            f"Eval split not found: {src}. Build the canonical split first "
            f"(scripts/prepare_data.py) or point data_dir at the processed dir."
        )
    ctx_mode = str(context_mode or "all").lower()
    if ctx_mode not in ("all", "single"):
        raise ValueError(f"context_mode must be 'all' or 'single', got {context_mode!r}")
    only_set = set(only_tools) if only_tools else None
    excl_set = set(exclude_tools) if exclude_tools else None

    with open(src, encoding="utf-8") as fh:
        total_available = sum(1 for line in fh if line.strip())

    # --- aggregate counters ---
    total = 0
    stratum_f_total = 0
    stratum_f_exact = 0
    stratum_f_hits = 0
    stratum_f_collapsed = 0

    # Groundable (extractable) param metrics — the headline fast-path quality
    ex_tp = 0
    ex_fp = 0
    ex_fn = 0

    # Legacy blended view (diagnostic)
    all_tp = 0
    all_fp = 0
    all_fn = 0

    extracted = 0  # samples with >= 1 non-null extracted value
    confs: List[float] = []
    buckets: Counter = Counter()

    # refusal vs failure split (replaces monolithic pointer_empty)
    refused_unextractable = 0
    missed_extractable = 0
    pointer_wrong = 0  # pred present and != GT (nulls included)
    # T12b: extractable GT params where a value WAS predicted but it is wrong.
    # These land in ``ex_fp``, which also collects predictions for params that are
    # not in the GT at all -- so ``ex_fp`` cannot serve as the "wrong answer"
    # denominator and a dedicated counter is required. Without it the headline
    # ``extraction_recall = tp / (tp + fn)`` silently omits this whole class,
    # making a 50%-correct parameter report as 100%.
    ex_wrong = 0

    # coverage accounting
    total_gt_params = 0  # params present in GT args (nulls included)
    groundable_gt_params = 0  # of those, extractable by the fast path
    calls_all_groundable = 0  # samples where every GT param is extractable

    # Normal (scalar) vs Complex (array / object / object-leaf) breakdown
    comp_stats: Dict[str, Dict[str, int]] = {
        "normal": {
            "ex_tp": 0,
            "ex_fp": 0,
            "ex_fn": 0,
            "ex_wrong": 0,
            "total_gt_params": 0,
            "groundable_gt_params": 0,
            "stratum_f_n": 0,
            "stratum_f_exact": 0,
        },
        "complex": {
            "ex_tp": 0,
            "ex_fp": 0,
            "ex_fn": 0,
            "ex_wrong": 0,
            "total_gt_params": 0,
            "groundable_gt_params": 0,
            "stratum_f_n": 0,
            "stratum_f_exact": 0,
        },
    }

    # J6 / R0.4: multi-call accounting. ``call_count_acc`` compares the number of
    # predicted calls to the number of GT calls; ``call_exact_set_match`` is the
    # set-level "every GT call exact, no extra call" headline that replaces the
    # silently call-0-only reading of a multi-call sample.
    #
    # IMPORTANT — Part 1 runs in the ORACLE-TOOL setting: it resolves exactly one
    # tool per GT call, so it can never predict FEWER calls than GT and never
    # invents a call for a tool it was not asked about. ``call_count_acc`` is
    # therefore bounded above by coverage of the GT calls and measures
    # "did resolving every GT tool produce a call, with no extra calls", NOT a
    # learned count head. Part 3 (``ToolCallEvaluator``) is the place where a
    # genuine predicted-call list is scored.
    n_calls_hist: Counter = Counter()  # GT calls per sample
    pred_n_calls_hist: Counter = Counter()  # predicted calls per sample
    call_count_correct = 0
    call_set_exact = 0  # all GT calls exact, no extra call
    call_set_exact_F = 0  # ... restricted to Stratum F

    # R9: the render count T (number of <|tool|> blocks) the RESOLVER actually
    # built. Reported here so the oracle-tool eval layout (T=1) can be compared
    # against the training distribution without guessing from the tensorize cell.
    render_T_hist: Counter = Counter()
    render_T_rows = 0
    recent_budget_effective: Counter = Counter()

    # Fix E3: Stratum-F alignment invariant tripwire
    e3_violations = 0
    e3_examples: List[str] = []

    # T1: candidate-parity accounting. ``parity_checked`` counts extractable GT
    # spans with a usable char span; ``parity_hit`` counts those that were
    # present in the candidate set H3 actually scored. The gap between
    # ``parity_hit/parity_checked`` and ``extraction_recall`` is the split
    # between "not offerable" (serve-time defect) and "offered but not chosen"
    # (model quality) — the two causes this eval used to conflate.
    parity_checked = 0
    parity_hit = 0
    parity_undetermined = 0  # resolver exposed no parity instrumentation
    # P1 accounting: HOW the checked spans were addressed. ``rel`` came from the
    # render-invariant pair (trustworthy), ``fallback`` from a stored absolute pair
    # (still exposed to serve-time render skew) and ``unresolvable`` from a rel
    # pair that did not map onto the served render (counted as a miss). Reported
    # separately because a silent fallback would make a legacy split look like a
    # clean P1 run.
    parity_rel_resolved = 0
    parity_rel_fallback = 0
    parity_unresolvable = 0
    parity_miss_reasons: Counter = Counter()
    cands_per_param_hist: Counter = Counter()
    cands_per_param_rows = 0
    cand_cap_seen: Counter = Counter()
    pack_fill_seen: Counter = Counter()

    per_param: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "extractable": 0, "unextractable": 0}
    )

    samples_to_eval: List[UnifiedSample] = []
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            s = UnifiedSample.from_dict(json.loads(line))
            if not s.ground_truth_calls or not s.tools:
                continue
            if stratum_filter is not None and s.stratum.value != str(stratum_filter):
                continue
            gt_name0 = s.ground_truth_calls[0].tool_name
            if only_set is not None and gt_name0 not in only_set:
                continue
            if excl_set is not None and gt_name0 in excl_set:
                continue
            samples_to_eval.append(s)
            if limit is not None and len(samples_to_eval) >= limit:
                break

    _supports_parity = bool(getattr(resolver, "supports_candidate_parity", False))
    _supports_ctx = bool(getattr(resolver, "supports_context_schemas", False))
    _use_batch = (
        hasattr(resolver, "resolve_oracle_batch")
        and _supports_ctx
        and _supports_parity
        and len(samples_to_eval) > 1
    )

    batch_call_items: List[Dict[str, Any]] = []
    batch_call_meta: List[Tuple[int, int, Any, Any, Any]] = []
    if _use_batch:
        for s_idx, s in enumerate(samples_to_eval):
            for ci, gt_call in enumerate(s.ground_truth_calls):
                gt_tool = next((t for t in s.tools if t.name == gt_call.tool_name), None)
                if gt_tool is None:
                    continue
                _p_spans = (
                    _parity_spans_for_call(s, ci)
                    if (measure_candidate_parity or protect_parity_spans)
                    else None
                )
                _ctx_schemas = [gt_tool] if ctx_mode == "single" else s.tools
                batch_call_items.append(
                    {
                        "schema": gt_tool,
                        "utterance": s.utterance,
                        "recent_context": s.recent_context,
                        "now": s.current_time_iso,
                        "context_schemas": _ctx_schemas,
                        "parity_spans": _p_spans,
                    }
                )
                batch_call_meta.append((s_idx, ci, gt_call, gt_tool, _p_spans))
        batch_results = resolver.resolve_oracle_batch(
            batch_call_items,
            batch_size=batch_size,
            num_workers=num_workers,
            protect_parity_spans=protect_parity_spans,
        )
        per_sample_calls: Dict[int, List[Tuple[int, Any, Any, Any, Any]]] = defaultdict(list)
        for (s_idx, ci, gt_call, gt_tool, _p_spans), res in zip(batch_call_meta, batch_results):
            per_sample_calls[s_idx].append((ci, gt_call, gt_tool, res, _p_spans))

    for s_idx, s in enumerate(samples_to_eval):
        gt_calls = list(s.ground_truth_calls)
        n_calls_gt = len(gt_calls)

        per_call: List[Tuple[int, Any, Any, Any]] = []
        if _use_batch:
            for ci, gt_call, gt_tool, res, _p_spans in per_sample_calls.get(s_idx, []):
                if _p_spans:
                    _f = getattr(res, "features", None) or {}
                    if "parity_checked" in _f:
                        parity_checked += int(_f.get("parity_checked", 0))
                        parity_hit += int(_f.get("parity_hit", 0))
                        parity_rel_resolved += int(_f.get("parity_rel_resolved", 0))
                        parity_rel_fallback += int(_f.get("parity_rel_fallback", 0))
                        parity_unresolvable += int(_f.get("parity_unresolvable", 0))
                        for _mr, _mc in (_f.get("parity_miss_reasons") or {}).items():
                            parity_miss_reasons[str(_mr)] += int(_mc)
                    else:
                        parity_undetermined += sum(len(v) for v in _p_spans.values())
                per_call.append((ci, gt_call, gt_tool, res))
        else:
            for ci, gt_call in enumerate(gt_calls):
                gt_tool = next((t for t in s.tools if t.name == gt_call.tool_name), None)
                if gt_tool is None:
                    continue
                _p_spans = (
                    _parity_spans_for_call(s, ci)
                    if (measure_candidate_parity or protect_parity_spans)
                    else None
                )
                _ctx_schemas = [gt_tool] if ctx_mode == "single" else s.tools
                if _supports_ctx:
                    if _supports_parity:
                        res = resolver.try_resolve(
                            gt_tool,
                            s.utterance,
                            s.recent_context,
                            s.current_time_iso,
                            context_schemas=_ctx_schemas,
                            parity_spans=_p_spans,
                            protect_parity_spans=protect_parity_spans,
                        )
                    else:
                        res = resolver.try_resolve(
                            gt_tool,
                            s.utterance,
                            s.recent_context,
                            s.current_time_iso,
                            context_schemas=_ctx_schemas,
                        )
                else:
                    res = resolver.try_resolve(
                        gt_tool, s.utterance, s.recent_context, s.current_time_iso
                    )
                if _p_spans:
                    _f = getattr(res, "features", None) or {}
                    if "parity_checked" in _f:
                        parity_checked += int(_f.get("parity_checked", 0))
                        parity_hit += int(_f.get("parity_hit", 0))
                        parity_rel_resolved += int(_f.get("parity_rel_resolved", 0))
                        parity_rel_fallback += int(_f.get("parity_rel_fallback", 0))
                        parity_unresolvable += int(_f.get("parity_unresolvable", 0))
                        for _mr, _mc in (_f.get("parity_miss_reasons") or {}).items():
                            parity_miss_reasons[str(_mr)] += int(_mc)
                    else:
                        parity_undetermined += sum(len(v) for v in _p_spans.values())
                per_call.append((ci, gt_call, gt_tool, res))
        if not per_call:
            continue

        total += 1
        n_calls_hist[n_calls_gt] += 1

        # R9/R2 telemetry is per SAMPLE: read it off the first resolution so a
        # 2-call row does not double-count the layout actually rendered.
        res0 = per_call[0][3]
        _feats = getattr(res0, "features", None) or {}
        _rt = _feats.get("render_T")
        if _rt is not None:
            render_T_hist[int(_rt)] += 1
            render_T_rows += 1
        _rb = _feats.get("recent_budget_effective")
        if _rb is not None:
            recent_budget_effective[int(_rb)] += 1
        # T1: record the retention policy and cap the resolver actually ran
        # under, plus the candidate-set size distribution. Without these a
        # low parity rate cannot be attributed to a specific policy.
        _fill = _feats.get("cand_pack_fill")
        if _fill is not None:
            pack_fill_seen[str(_fill)] += 1
        _cap = _feats.get("cand_cap")
        if _cap is not None:
            cand_cap_seen[int(_cap)] += 1
        _cpp = _feats.get("cands_per_param") or {}
        for _v in _cpp.values():
            cands_per_param_hist[int(_v)] += 1
            cands_per_param_rows += 1

        # J6: predicted call count vs GT call count (R0.4 call-count accuracy).
        #
        # A call set is a MULTISET: two GT calls to the SAME tool are two
        # calls. Deduping by tool name collapsed a perfectly predicted
        # [get_weather, get_weather] down to one call and scored
        # ``call_count_acc=0`` / ``call_exact_set_match=0`` for a correct
        # prediction. Part 3 matches per tool bucket (``multi_call_equal``);
        # Part 1 must not use a weaker rule.
        #
        # Two shapes reach here:
        #  1. a resolution that decoded the whole SET (``calls`` longer than
        #     1, e.g. ``try_resolve(..., call_schemas=...)``) — it repeats
        #     the set once per GT call, so counting every list would
        #     multiply the calls;
        #  2. a resolution that returns the call(s) produced BY that
        #     resolution — the normal Part 1 case. ONE call per resolution
        #     is exactly one predicted call, and two identical calls are
        #     still two calls.
        #
        # So: single-call resolutions always contribute (multiplicity is
        # real and is never deduped — name dedupe used to collapse a
        # same-tool multiset, content dedupe still collapses two identical
        # GT calls). Multi-call lists are unioned with a per-identity
        # MAXIMUM count rather than a sum, which reads a repeated whole-set
        # decode once while keeping any genuine extra call it carries.
        pred_calls: List[Any] = []
        _multi_counts: Dict[Tuple[str, str], int] = {}
        _multi_repr: Dict[Tuple[str, str], Any] = {}
        for _ci, _gc, _gt, r in per_call:
            _cs = _predicted_calls(r)
            if len(_cs) <= 1:
                pred_calls.extend(_cs)
                continue
            _local: Dict[Tuple[str, str], int] = {}
            for _c in _cs:
                _ident = _call_identity(_c)
                _local[_ident] = _local.get(_ident, 0) + 1
                _multi_repr.setdefault(_ident, _c)
            for _ident, _n in _local.items():
                if _n > _multi_counts.get(_ident, 0):
                    _multi_counts[_ident] = _n
        for _ident, _n in _multi_counts.items():
            pred_calls.extend([_multi_repr[_ident]] * _n)
        pred_n_calls_hist[len(pred_calls)] += 1
        if len(pred_calls) == n_calls_gt:
            call_count_correct += 1

        multi_call = n_calls_gt > 1
        sample_extracted = False
        sample_gt_params = 0
        sample_groundable = 0
        call0_exact = False
        all_calls_exact = True

        for k, (ci, gt_call, gt_tool, res) in enumerate(per_call):
            gt_args = dict(gt_call.arguments or {})
            key_prefix = f"{ci}::" if multi_call else ""

            # C1: the GT universe keeps explicitly-null args.
            gt_universe = _gt_params(gt_args, gt_tool)
            norm_gt = {kk: _norm(v) for kk, v in gt_universe.items()}

            # C4: null-aware prediction view — "null" != "no prediction".
            pred_view: Dict[str, Dict[str, Any]] = {}
            pred_args: Dict[str, Any] = {}
            n_non_null_pred = 0
            for p in gt_tool.parameters:
                pr = res.parameters.get(p.name)
                if pr is None:
                    continue
                src_type = str(getattr(pr, "source_type", "") or "")
                buckets[src_type] += 1
                confs.append(float(getattr(pr, "confidence", 0.0) or 0.0))
                is_null = pr.value is None and src_type == "null"
                present = pr.value is not None or is_null
                pred_view[p.name] = {
                    "present": present,
                    "is_null": is_null,
                    "value": None if is_null else pr.value,
                }
                if present:
                    pred_args[p.name] = None if is_null else pr.value
                    if not is_null:
                        n_non_null_pred += 1

            norm_pred = {kk: _norm(v) for kk, v in pred_args.items()}

            if n_non_null_pred:
                sample_extracted = True
            exact_this_call = norm_pred == norm_gt
            if k == 0:
                call0_exact = exact_this_call
            all_calls_exact = all_calls_exact and exact_this_call

            # Fix E3: per-call aligner-drift tripwire.
            if s.stratum == Stratum.F:
                viol = e3_aligner_violation(s, gt_args, gt_tool, ci)
                if viol is not None:
                    e3_violations += 1
                    if len(e3_examples) < 10:
                        tag = f"{ci}:" if multi_call else ""
                        e3_examples.append(f"{s.sample_id}:{tag}{viol}")

            # --- coverage / classification per param ---
            param_classes: Dict[str, str] = {}
            param_complexities: Dict[str, str] = {}
            gt_obj_paths = getattr(gt_tool, "object_paths", None) or {}
            n_groundable_this_call = 0
            n_gt_this_call = 0
            for p in gt_tool.parameters:
                pn = p.name
                pk = "complex" if is_complex_param(p, gt_obj_paths) else "normal"
                param_complexities[pn] = pk
                in_gt = pn in gt_universe
                if in_gt:
                    n_gt_this_call += 1
                    total_gt_params += 1
                    comp_stats[pk]["total_gt_params"] += 1
                is_groundable = param_is_groundable(s, pn, ci)
                if in_gt and is_groundable:
                    n_groundable_this_call += 1
                    groundable_gt_params += 1
                    comp_stats[pk]["groundable_gt_params"] += 1
                param_classes[pn] = classify_param(is_groundable)
            sample_gt_params += n_gt_this_call
            sample_groundable += n_groundable_this_call

            # --- blended (all-params) scoring, same as the legacy notebook ---
            for kk, v in norm_pred.items():
                if kk in norm_gt and norm_gt[kk] == v:
                    all_tp += 1
                else:
                    all_fp += 1
                    if kk in norm_gt:
                        # C4: a wrong value on a null GT param is a bad pointer.
                        pointer_wrong += 1
            for kk in norm_gt:
                if kk not in norm_pred:
                    all_fn += 1

            # --- single classified pass (S2): headline + refusal split ---
            for p in gt_tool.parameters:
                pn = p.name
                cls = param_classes.get(pn, "unextractable")
                pk = param_complexities.get(pn, "normal")
                pv = pred_view.get(pn)
                present = pv is not None and bool(pv["present"])
                if pn not in norm_gt:
                    # Predicted a param GT never mentions -> precision hit.
                    if present and cls == "extractable":
                        ex_fp += 1
                        comp_stats[pk]["ex_fp"] += 1
                    continue
                if cls != "extractable":
                    if not present:
                        refused_unextractable += 1
                    continue
                gt_v = norm_gt[pn]
                if not present:
                    ex_fn += 1
                    comp_stats[pk]["ex_fn"] += 1
                    missed_extractable += 1
                    continue
                pred_v = None if pv["is_null"] else _norm(pv["value"])
                if pred_v == gt_v:
                    ex_tp += 1
                    comp_stats[pk]["ex_tp"] += 1
                else:
                    ex_fp += 1
                    ex_wrong += 1
                    comp_stats[pk]["ex_fp"] += 1
                    comp_stats[pk]["ex_wrong"] += 1

            # --- per-param Stratum-F table ---
            # Multi-call rows are tagged ``call_index::param`` so two calls
            # declaring the same param name stay distinguishable instead of
            # being summed into one misleading row.
            if s.stratum == Stratum.F:
                for p in gt_tool.parameters:
                    pn = p.name
                    st = per_param[key_prefix + pn]
                    cls = param_classes.get(pn, "unextractable")
                    if cls == "extractable":
                        st["extractable"] += 1
                    else:
                        st["unextractable"] += 1
                    if pn in norm_gt:
                        st["gt"] += 1
                    if pn in norm_pred:
                        if pn in norm_gt and norm_pred[pn] == norm_gt[pn]:
                            st["tp"] += 1
                        else:
                            st["fp"] += 1
                    elif pn in norm_gt:
                        st["fn"] += 1

        if sample_extracted:
            extracted += 1
        if sample_gt_params > 0 and sample_groundable == sample_gt_params:
            calls_all_groundable += 1

        # J6: set-level exactness — every GT call matched exactly AND the
        # predicted call count agrees (no missing call, no extra call).
        # ``exact_payload_match_F`` stays call-0-only so its historical
        # meaning is unchanged; this is the new headline that no longer
        # penalises a row merely for having a second call.
        set_exact = (
            all_calls_exact and len(per_call) == n_calls_gt and len(pred_calls) == n_calls_gt
        )
        if set_exact:
            call_set_exact += 1

        if s.stratum == Stratum.F:
            stratum_f_total += 1
            if call0_exact:
                stratum_f_exact += 1
            sc = classify_sample_complexity(s)
            comp_stats[sc]["stratum_f_n"] += 1
            if call0_exact:
                comp_stats[sc]["stratum_f_exact"] += 1
            if res0.hit:
                stratum_f_hits += 1
            if bool(_feats.get("pointer_collapsed")):
                stratum_f_collapsed += 1
            if set_exact:
                call_set_exact_F += 1

        if limit is not None and total >= limit:
            break

    # --- metric computation ---
    ex_p = _ratio(ex_tp, ex_tp + ex_fp)
    ex_r = _ratio(ex_tp, ex_tp + ex_fn)
    all_p = _ratio(all_tp, all_tp + all_fp)
    all_r = _ratio(all_tp, all_tp + all_fn)
    f_exact = _ratio(stratum_f_exact, stratum_f_total)
    f_set_exact = _ratio(call_set_exact, total)
    f_set_exact_F = _ratio(call_set_exact_F, stratum_f_total)
    count_acc = _ratio(call_count_correct, total)
    n_multi_call = sum(v for k, v in n_calls_hist.items() if k > 1)
    f_resolver_hit = _ratio(stratum_f_hits, stratum_f_total)
    e3_rate = _ratio(e3_violations, stratum_f_total)
    mean_conf = sum(confs) / len(confs) if confs else float("nan")
    param_coverage = _ratio(groundable_gt_params, total_gt_params)
    # T12b (§3.1 caveat): the two headline ratios use DIFFERENT denominators —
    #   fast_path_param_coverage = groundable / ALL gt params
    #   extraction_recall        = ex_tp / (ex_tp + ex_fn)
    # so ``coverage - recall`` subtracts a share from a conditional rate and is
    # meaningless (it reads as a "generation gap" when nothing is wrong).
    # ``param_accuracy_all`` is the honest all-GT rate: the fraction of EVERY
    # ground-truth param the fast path retrieved correctly. It is comparable with
    # ``param_coverage`` (same denominator) and needs no subtraction.
    param_accuracy_all = _ratio(ex_tp, total_gt_params)
    # T12b (second, sharper finding): ``extraction_recall`` omits wrong-VALUE
    # predictions entirely. ``ex_fp`` mixes them with predictions for params that
    # are not in the GT at all, so it cannot be subtracted out — hence the
    # dedicated ``ex_wrong`` counter. A param answered INCORRECTLY is neither a
    # true positive nor a "not present" miss, so the headline denominator
    # (tp + fn) is missing a whole class and reads high. ``param_accuracy_scored``
    # uses the complete universe: correct / (correct + wrong + absent).
    params_scored_total = ex_tp + ex_wrong + ex_fn
    # Arithmetically ``<= ex_r`` because the denominator only grows; asserted by
    # test_eval_strict_recall_never_exceeds_the_headline so a future edit cannot
    # silently re-inflate the headline again.
    param_accuracy_scored = _ratio(ex_tp, params_scored_total)
    call_coverage = _ratio(calls_all_groundable, total)
    mean_render_T = (
        (sum(t * c for t, c in render_T_hist.items()) / render_T_rows)
        if render_T_rows
        else float("nan")
    )
    render_T_t1_share = (render_T_hist.get(1, 0) / render_T_rows) if render_T_rows else float("nan")
    truncation = {
        "evaluated": total,
        "total_available": total_available,
        "truncated": bool(limit is not None and total >= limit and total_available > total),
    }
    candidate_parity = _ratio(parity_hit, parity_checked)
    # Offered-but-not-chosen: of the extractable GT params whose span WAS in the
    # candidate set, how many did the pointer still miss? Reported as a rate so
    # it is directly comparable with extraction_recall.
    offered_miss_rate = (
        _ratio(parity_checked - parity_hit, parity_checked) if parity_checked else float("nan")
    )

    by_complexity: Dict[str, Dict[str, Any]] = {}
    for ck in ("normal", "complex"):
        cs = comp_stats[ck]
        cp = _ratio(cs["ex_tp"], cs["ex_tp"] + cs["ex_fp"])
        cr = _ratio(cs["ex_tp"], cs["ex_tp"] + cs["ex_fn"])
        c_scored = cs["ex_tp"] + cs["ex_wrong"] + cs["ex_fn"]
        by_complexity[ck] = {
            "extraction_precision": _round(cp),
            "extraction_recall": _round(cr),
            "extraction_f1": _round(_f1(cp, cr)),
            "param_accuracy_scored": _round(_ratio(cs["ex_tp"], c_scored)),
            "params_scored": int(c_scored),
            "total_gt_params": int(cs["total_gt_params"]),
            "groundable_gt_params": int(cs["groundable_gt_params"]),
            "tp": int(cs["ex_tp"]),
            "fp": int(cs["ex_fp"]),
            "fn": int(cs["ex_fn"]),
            "wrong": int(cs["ex_wrong"]),
            "stratum_f_n": int(cs["stratum_f_n"]),
            "exact_payload_match_F": _round(_ratio(cs["stratum_f_exact"], cs["stratum_f_n"])),
            "exact_payload_match_F_n": int(cs["stratum_f_exact"]),
        }

    metrics: Dict[str, Any] = {
        "split": split_name,
        "n": total,
        "stratum_f_n": stratum_f_total,
        # Headline fast-path metrics (extractable params only)
        "extraction_precision": _round(ex_p),
        "extraction_recall": _round(ex_r),
        "extraction_f1": _round(_f1(ex_p, ex_r)),
        # Legacy blended view (diagnostic)
        "recall_all": _round(all_r),
        "precision_all": _round(all_p),
        "f1_all": _round(_f1(all_p, all_r)),
        # Architecture-value metrics
        "fast_path_param_coverage": _round(param_coverage),
        # T12b: same denominator as coverage (ALL gt params), so this one MAY be
        # compared with it. No subtraction required.
        "fast_path_param_accuracy_all": _round(param_accuracy_all),
        # T12b: the STRICT counterpart of extraction_recall (see derivation).
        # Lower than ``extraction_recall`` whenever a value was predicted wrong.
        "fast_path_param_accuracy_scored": _round(param_accuracy_scored),
        "fast_path_params_scored": int(params_scored_total),
        "fast_path_total_gt_params": int(total_gt_params),
        "fast_path_extractable_gt_params": int(groundable_gt_params),
        # The refusal side of the partition: params the fast path is not expected
        # to solve. ``extractable + unextractable == total`` by construction.
        "fast_path_unextractable_gt_params": int(max(total_gt_params - groundable_gt_params, 0)),
        "fast_path_call_coverage": _round(call_coverage),
        # Refusal vs failure split
        "refused_unextractable": refused_unextractable,
        "missed_extractable": missed_extractable,
        "pointer_wrong": pointer_wrong,
        "extracted": extracted,
        "exact_payload_match_F": _round(f_exact),
        "exact_payload_match_F_n": stratum_f_exact,
        # S5: this is the resolver's own schema-valid hit flag, NOT GT accuracy.
        "resolver_hit_rate_F": _round(f_resolver_hit),
        "resolver_hit_rate_F_n": stratum_f_hits,
        "pointer_collapse_rate_F": _round(_ratio(stratum_f_collapsed, stratum_f_total)),
        "pointer_collapse_F_n": stratum_f_collapsed,
        # J6 / R0.4: multi-call view. ``exact_payload_match_F`` above still
        # scores ONLY call 0 so its historical number is unchanged; these are the
        # set-level metrics that stop silently ignoring every call but the first.
        "call_exact_set_match": _round(f_set_exact),
        "call_exact_set_match_F": _round(f_set_exact_F),
        "call_exact_set_match_n": call_set_exact,
        "call_count_acc": _round(count_acc),
        "call_count_correct_n": call_count_correct,
        "n_calls_hist": {str(k): v for k, v in sorted(n_calls_hist.items())},
        "pred_n_calls_hist": {str(k): v for k, v in sorted(pred_n_calls_hist.items())},
        "n_multi_call_samples": n_multi_call,
        # T1: candidate parity. The decisive split between the two failure modes:
        #   candidate_parity low  -> the GT span was never offerable (serve defect)
        #   candidate_parity high -> the model had it and picked wrong (quality)
        "candidate_parity": _round(candidate_parity),
        "candidate_parity_checked": parity_checked,
        "candidate_parity_hit": parity_hit,
        "candidate_parity_undetermined": parity_undetermined,
        "candidate_miss_rate": _round(offered_miss_rate),
        # P1: how the checked spans were ADDRESSED. ``rel_resolved`` is the
        # trustworthy population (mapped onto the served render); ``rel_fallback``
        # still carries stored absolute offsets and so is exposed to the very skew
        # this phase removes; ``unresolvable`` counts labels that pointed at
        # characters the served render does not have (a data bug).
        "parity_rel_resolved": parity_rel_resolved,
        "parity_rel_fallback": parity_rel_fallback,
        "parity_unresolvable": parity_unresolvable,
        "parity_miss_reasons": dict(parity_miss_reasons),
        # T2: which arm of the experiment produced the numbers above. Without
        # this a protected run and a diagnosis run are indistinguishable in the
        # metrics dict, and the "did the fix work" comparison is unfalsifiable.
        "parity_protection": bool(protect_parity_spans),
        "cand_pack_fill": {str(k): v for k, v in sorted(pack_fill_seen.items())},
        "cand_cap": {str(k): v for k, v in sorted(cand_cap_seen.items())},
        "cands_per_param_hist": {str(k): v for k, v in sorted(cands_per_param_hist.items())},
        "cands_per_param_rows": cands_per_param_rows,
        # Fix E3: aligner-drift tripwire (Stratum F only).
        "e3_aligner_drift": e3_violations,
        "e3_aligner_drift_rate": _round(e3_rate),
        "e3_examples": e3_examples,
        # S6: explicit truncation accounting.
        "truncation": truncation,
        # R9: the prompt layout the resolver actually rendered. A T=1 share of
        # 100% under a trainer that packed distractors is the silent
        # train/serve mismatch this metric exists to expose.
        "mean_render_T": _round(mean_render_T),
        "render_T_hist": {str(k): v for k, v in sorted(render_T_hist.items())},
        "render_T_rows": render_T_rows,
        "render_T_t1_share": _round(render_T_t1_share),
        # R2: the effective recent-context budget (post-clamp), so a silently
        # halved budget is visible instead of inferred.
        "recent_budget_effective": {str(k): v for k, v in sorted(recent_budget_effective.items())},
        "mean_confidence": _round(mean_conf),
        "param_counts": {
            "extractable_tp": ex_tp,
            "extractable_fp": ex_fp,
            "extractable_fn": ex_fn,
            "all_tp": all_tp,
            "all_fp": all_fp,
            "all_fn": all_fn,
            "total_gt_params": total_gt_params,
            "groundable_gt_params": groundable_gt_params,
        },
        "source_type_distribution": dict(buckets),
        "by_complexity": by_complexity,
    }

    if not quiet:
        _print_report(metrics, per_param, max_param_gap_report)
    return metrics
