"""Cohort classification, normalization, stratification, and reporting for Lean eval."""

from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spancall.data.schema import UnifiedSample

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


def param_targets(sample: UnifiedSample, param_name: str, call_index: int = 0) -> List[Any]:
    """SpanTarget list for a param of ONE call (empty when unaligned).

    J6/R0.4: targets are owned by a call, not by a sample. ``call_index=0`` on a
    single-call sample still resolves through the legacy bare keys via
    :meth:`UnifiedSample.targets_for_call`, so every existing caller reads
    exactly what it used to; a multi-call sample must ask for its own call.
    """
    return (sample.targets_for_call(call_index) or {}).get(param_name, [])


def param_is_groundable(sample: UnifiedSample, param_name: str, call_index: int = 0) -> bool:
    """True if the param has at least one extractable ground-truth target."""
    return any(
        t.target_type in EXTRACTABLE_TARGET_TYPES
        for t in param_targets(sample, param_name, call_index)
    )


def classify_param(is_groundable: bool) -> str:
    """Per-param coverage class used for the refusal-vs-failure split.

    - ``extractable``: the GT param has a groundable target — the fast path is
      expected to retrieve it; failure here is a real miss.
    - ``unextractable``: the target is ``unresolved`` or no targets were
      aligned — refusing is correct and routes the call to a slower path.
    """
    return "extractable" if is_groundable else "unextractable"


COMPLEX_PARAM_TYPES = frozenset({"array", "object"})


def is_complex_param(
    param: Any,
    object_paths: Optional[Dict[str, Sequence[str]]] = None,
) -> bool:
    """True when ``param`` is an ``array``, ``object``, or decomposed ``object-leaf``.

    Normal (scalar) types — ``string``, ``integer``, ``number``, ``boolean``,
    ``date``, ``datetime``, ``enum`` (and nullable scalars) — return ``False``.
    """
    if object_paths:
        pname = str(
            getattr(param, "name", None)
            or (param.get("name") if isinstance(param, dict) else "")
            or ""
        )
        root = pname.split(".", 1)[0]
        if any(str(leaf) == pname for leaf in (object_paths.get(root) or ())):
            return True
    raw_pt = (
        getattr(param, "param_type", None)
        if not isinstance(param, dict)
        else param.get("param_type")
    )
    if isinstance(raw_pt, (list, tuple)):
        return any(str(t).strip().lower() in COMPLEX_PARAM_TYPES for t in raw_pt)
    return str(raw_pt or "string").strip().lower() in COMPLEX_PARAM_TYPES


def classify_sample_complexity(sample_or_dict: Any) -> str:
    """Classify a sample as ``'complex'`` or ``'normal'`` based on its GT call(s).

    A sample is ``'complex'`` if any GT argument maps to an ``array``, ``object``,
    or ``object-leaf`` parameter (or carries a ``list``/``dict`` value). Otherwise
    it is ``'normal'`` (scalar-only).
    """
    if isinstance(sample_or_dict, dict):
        tools = sample_or_dict.get("tools") or []
        gt_calls = sample_or_dict.get("ground_truth_calls") or []
    else:
        tools = getattr(sample_or_dict, "tools", None) or []
        gt_calls = getattr(sample_or_dict, "ground_truth_calls", None) or []

    tool_by_name = {}
    for t in tools:
        tname = t.get("name") if isinstance(t, dict) else getattr(t, "name", None)
        if tname:
            tool_by_name[str(tname)] = t

    for call in gt_calls:
        cname = (
            call.get("tool_name") if isinstance(call, dict) else getattr(call, "tool_name", None)
        )
        cargs = (
            call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", None)
        ) or {}
        if any(isinstance(v, (list, dict)) for v in cargs.values()):
            return "complex"
        tdef = tool_by_name.get(str(cname or ""))
        if tdef is None and tools:
            tdef = tools[0]
        if tdef is None:
            continue
        obj_paths = (
            tdef.get("object_paths")
            if isinstance(tdef, dict)
            else getattr(tdef, "object_paths", None)
        ) or {}
        params = (
            tdef.get("parameters") if isinstance(tdef, dict) else getattr(tdef, "parameters", None)
        ) or []
        pmap = {}
        for p in params:
            pname = p.get("name") if isinstance(p, dict) else getattr(p, "name", None)
            if pname:
                pmap[str(pname)] = p
        for arg_name in cargs:
            p = pmap.get(str(arg_name))
            if p is not None and is_complex_param(p, obj_paths):
                return "complex"
            # Check if arg_name is an object root whose leaves are in object_paths
            if str(arg_name) in obj_paths:
                return "complex"
    return "normal"


def _gt_params(gt_args: Dict[str, Any], schema: Any) -> Dict[str, Any]:
    """GT param universe: every schema param with a GT entry, explicit nulls included.

    A GT value of ``None`` means "this param must be null/omitted", which the
    fast path can and must predict via ``<|null|>``. Filtering ``None`` out (as
    the previous implementation did) silently removed those params from
    coverage, from the per-param ``gt`` counts, and from every denominator.

    When ``schema.object_paths`` is populated (v2.7+ object decomposition),
    nested ``gt_args`` are flattened into the declared dotted-leaf key space
    so ``schema.parameters`` leaf names resolve against ``gt_args``.
    """
    obj_paths = getattr(schema, "object_paths", None)
    if obj_paths:
        from spancall.data.flatten import flatten_args

        eff_args = flatten_args(gt_args, obj_paths)
    else:
        eff_args = gt_args
    return {p.name: eff_args.get(p.name) for p in schema.parameters if p.name in eff_args}


def _predicted_calls(res: Any) -> List[Any]:
    """The predicted call list of a resolver result (J6 / R0.4).

    **The single definition of "a predicted call"**, shared with Part 3.

    A resolver that decoded the call axis exposes ``calls``; an old stub does
    not. In that case a result naming a tool is exactly ONE call, and a result
    naming none is zero calls — so ``call_count_acc`` stays honest instead of
    assuming the legacy path was multi-call or inventing a call that was never
    predicted.

    T8: a call must NAME A TOOL to count. ``LeanResolveResult.calls`` is
    populated for every emitted call even when the payload is empty, so counting
    ``len(res.calls)`` (what Part 3 used to do) counted a fully-abstained decode
    as a predicted call, while Part 1 filtered it out — the two parts reported
    different call counts for the same resolver output. A call with no tool name
    asserts nothing, so it is not a prediction; keep that rule in exactly one
    place and have both parts call it.
    """
    calls = getattr(res, "calls", None)
    if calls:
        return [c for c in calls if getattr(c, "tool_name", None)]
    return [res] if getattr(res, "tool_name", None) else []


def predicted_call_count(res: Any) -> int:
    """Number of calls that actually name a tool (T8, Part-3 parity).

    A thin wrapper over :func:`_predicted_calls` so the notebook's prediction
    records cannot drift back to ``len(res.calls)``.
    """
    return len(_predicted_calls(res))


def _call_identity(call: Any) -> Tuple[str, str]:
    """A content key for one predicted call: ``(tool_name, canonical payload)``."""
    name = str(getattr(call, "tool_name", None) or "")
    payload = getattr(call, "payload", None)
    if payload is None:
        payload = getattr(call, "arguments", None)
    payload = payload or {}
    try:
        serialised = json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - exotic payload object
        serialised = repr(payload)
    return name, serialised


def e3_aligner_violation(
    sample: UnifiedSample,
    gt_args: Dict[str, Any],
    schema: Any,
    call_index: int = 0,
) -> Optional[str]:
    """Return a violation string when a Stratum-F GT arg has no extractable target.

    Fix E3 (``docs/param_extraction_eval_coverage.md`` §4): every GT argument of
    a Stratum-F sample must be backed by a target of an
    :data:`EXTRACTABLE_TARGET_TYPES` type. Anything else — no target at all, or
    an ``unresolved`` target — is aligner drift: the param silently disappears
    from pointer supervision and would otherwise be indistinguishable from a
    model miss.
    """
    for pn in _gt_params(gt_args, schema):
        targets = param_targets(sample, pn, call_index)
        if not targets:
            return f"{pn}:no_target"
        bad = sorted({t.target_type for t in targets} - EXTRACTABLE_TARGET_TYPES)
        if bad:
            return f"{pn}:{bad[0]}"
    return None


# --------------------------------------------------------------------------- #
# Small numeric helpers
# --------------------------------------------------------------------------- #


def _norm(v: Any) -> Any:
    """Normalize a GT/pred value for comparison (None-safe, case tolerant).

    Null-ish strings are folded onto ``None`` so that a ``<|null|>`` selection
    cast to ``"null"``/``"None"`` compares equal to a GT ``null`` argument.
    """
    if v is None:
        return None
    s = str(v).strip()
    low = s.lower()
    if low in ("none", "null"):
        return None
    return low if low in ("true", "false") else s


def norm_value(v: Any) -> Any:
    """Public alias of :func:`_norm` so another module cannot fork the rule.

    ``spancall.lean.diagnostics`` scores the same GT/pred pairs outside the Part-1
    driver. Importing the private name would work but invites a copy-paste
    re-implementation, and two subtly different cast/normalisation rules would
    make the diagnostics disagree with the headline it is meant to explain.
    """
    return _norm(v)


def _ratio(num: int, den: int) -> float:
    """Ratio that is NaN — not a fake 1.0 — when the denominator is empty."""
    return num / den if den else float("nan")


def _f1(p: float, r: float) -> float:
    """Harmonic mean that propagates NaN instead of inventing a score."""
    if math.isnan(p) or math.isnan(r) or (p + r) <= 0:
        return float("nan")
    return 2 * p * r / (p + r)


def _round(v: float, nd: int = 4) -> float:
    return float("nan") if math.isnan(v) else round(v, nd)


def _fmt(v: Any, nd: int = 4) -> str:
    """Format a metric, rendering NaN as ``n/a``."""
    if isinstance(v, float) and math.isnan(v):
        return "n/a"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


# --------------------------------------------------------------------------- #
# Evaluation driver
# --------------------------------------------------------------------------- #


def _parity_spans_for_call(sample: UnifiedSample, call_index: int) -> Dict[str, List[Any]]:
    """T1: GT span addresses per param for ONE call, render-invariant first.

    Emits ``(rel_start, rel_end, expect)`` triples when the target carries the
    ``utt_rel_*`` pair, and ``(char_start, char_end)`` pairs only when it does
    not. The distinction is the whole P1 fix:

    ``char_start``/``char_end`` are absolute in whichever render the ALIGNER
    produced. The resolver builds a FRESH render at serve time (its own tool
    pack, its own template pass), so an absolute pair from the split file
    addresses different characters there — and the old membership check compared
    those stale coordinates against the live candidate set. That is a measurement
    defect, not a candidate-set defect: the reported parity 0.0806 was mostly the
    utterance sitting at a different offset, exactly the staleness class W1 fixed
    for training labels.

    ``utt_rel_start``/``utt_rel_end`` are offsets into the utterance TEXT, which
    is sanitize-stable, so the resolver can re-resolve them against its own
    render (see ``resolve_utterance_span``). Returning the canonical value as
    the third element makes the resolver verify the mapped slice rather than
    trusting an offset that may have drifted with the text.

    A target with no rel pair still yields its absolute pair so legacy splits
    keep working; the resolver counts those as ``parity_rel_fallback``, so a
    run that silently lost the rel pairs can never look like a clean one.

    Only extractable targets with a usable span can be parity-checked: an
    ``unresolved`` target has no span to offer, and a context-derived target
    (``canonical_value`` only) has no span in the utterance. Those are the
    correct refusals the retrieval-first contract already accounts for, so
    including them would inflate the parity failure rate for the wrong reason.
    """
    out: Dict[str, List[Any]] = {}
    for pname, targets in (sample.targets_for_call(call_index) or {}).items():
        spans: List[Any] = []
        for t in targets:
            if t.target_type in NON_EXTRACTABLE_TARGET_TYPES:
                continue
            rel_cs = getattr(t, "utt_rel_start", None)
            rel_ce = getattr(t, "utt_rel_end", None)
            if rel_cs is not None and rel_ce is not None:
                canon = getattr(t, "canonical_value", None)
                spans.append(
                    (
                        int(rel_cs),
                        int(rel_ce),
                        None if canon is None else str(canon),
                    )
                )
                continue
            # Legacy target: no render-invariant address exists. Hand over the
            # absolute pair instead of dropping it (that would hide the row), and
            # let the resolver count the fallback.
            cs = getattr(t, "char_start", None)
            ce = getattr(t, "char_end", None)
            if cs is None or ce is None:
                continue
            spans.append((int(cs), int(ce)))
        if spans:
            out[pname] = spans
    return out


def _is_adversarial_r7_dict(row: Dict[str, Any]) -> bool:
    """True when a canonical JSONL row is an adversarial ``::r7`` marker-injection sample."""
    sid = str(row.get("sample_id") or "")
    if "::r7" in sid:
        return True
    meta = row.get("metadata") or {}
    return (
        meta.get("aug_type") == "adversarial_r7" or meta.get("abstain_reason") == "marker_injection"
    )


def classify_eval_cohort(row: Dict[str, Any]) -> str:
    """Assign a canonical JSONL row to one non-overlapping evaluation cohort.

    Cohorts:
    - ``A_missing_gt_schema``: GT tool is absent from ``row['tools']`` (e.g.
      json-mode rows packed with ``ExpertQAExtractor``); excluded from model
      scoring so they cannot fabricate ``WRONG_TOOL`` errors.
    - ``A_adv``: Stratum-A adversarial ``::r7`` marker-injection rows (Step-0
      pre-encode sanitize gate benchmark).
    - ``A_clean``: Non-adversarial Stratum-A rows with GT tool present.
    - ``F_json``: Stratum-F ``json_output`` rows with GT tool present.
    - ``F_func``: Stratum-F standard function-calling rows with GT tool present.
    """
    gt_calls = row.get("ground_truth_calls") or []
    tools = row.get("tools") or []
    if not gt_calls or not tools:
        return "A_missing_gt_schema"
    gt_name = str(gt_calls[0].get("tool_name") or "")
    tool_names = {str(t.get("name") or "") for t in tools}
    if gt_name not in tool_names:
        return "A_missing_gt_schema"
    stratum = str(row.get("stratum") or "")
    if stratum == "A":
        return "A_adv" if _is_adversarial_r7_dict(row) else "A_clean"
    return "F_json" if gt_name == "json_output" else "F_func"


def build_stratified_eval_subset(
    split_name: str,
    data_dir: str,
    out_path: str,
    limit: Optional[int] = 500,
    seed: int = 42,
    cohort_ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Build a deterministic stratified evaluation subset across cohorts.

    Prevents sequential ``rows[:limit]`` slicing from landing on a single
    homogeneous block (such as the leading 100% ``json_output`` block in
    ``hermes_eval.jsonl``). Rows where ``gt_tool not in s.tools`` are excluded
    into ``A_missing_gt_schema`` and reported separately.
    """
    src = (
        split_name if os.path.isfile(split_name) else os.path.join(data_dir, f"{split_name}.jsonl")
    )
    if not os.path.exists(src):
        raise FileNotFoundError(f"Eval split not found: {src}")

    ratios = dict(cohort_ratios or {"F_func": 0.50, "F_json": 0.10, "A_clean": 0.30, "A_adv": 0.10})
    cohorts: Dict[str, List[str]] = {
        "F_func": [],
        "F_json": [],
        "A_clean": [],
        "A_adv": [],
        "A_missing_gt_schema": [],
    }
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            d = json.loads(raw)
            cohorts[classify_eval_cohort(d)].append(raw)

    available = {k: len(v) for k, v in cohorts.items()}
    scoreable_keys = ["F_func", "F_json", "A_clean", "A_adv"]
    total_scoreable = sum(available[k] for k in scoreable_keys)
    target_n = total_scoreable if limit is None else min(int(limit), total_scoreable)

    rng = random.Random(int(seed))
    shuffled: Dict[str, List[str]] = {}
    for k in scoreable_keys:
        items = list(cohorts[k])
        rng.shuffle(items)
        shuffled[k] = items

    # Allocate quotas proportionally, redistributing any shortfall.
    quotas: Dict[str, int] = {k: 0 for k in scoreable_keys}
    remaining = target_n
    weight_sum = sum(ratios.get(k, 0.0) for k in scoreable_keys) or 1.0
    for k in scoreable_keys:
        want = int(round(target_n * (ratios.get(k, 0.0) / weight_sum)))
        take = min(want, len(shuffled[k]), remaining)
        quotas[k] = take
        remaining -= take

    # Top up any remaining budget from cohorts that still have spare rows.
    for k in ("F_func", "A_clean", "F_json", "A_adv"):
        if remaining <= 0:
            break
        spare = len(shuffled[k]) - quotas[k]
        if spare > 0:
            add = min(spare, remaining)
            quotas[k] += add
            remaining -= add

    selected: List[str] = []
    for k in scoreable_keys:
        selected.extend(shuffled[k][: quotas[k]])

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for line in selected:
            fh.write(line + "\n")

    return {
        "source": src,
        "out_path": out_path,
        "seed": int(seed),
        "total_available": sum(available.values()),
        "available_by_cohort": available,
        "sampled_by_cohort": quotas,
        "sampled_total": len(selected),
    }


def _print_report(
    metrics: Dict[str, Any],
    per_param: Dict[str, Dict[str, int]],
    max_param_gap_report: int,
) -> None:
    tr = metrics["truncation"]
    print(
        f"=== Retrieval-First Param Extraction (Oracle Tool) on {metrics['split']} "
        f"(N={metrics['n']} of {tr['total_available']} available) ==="
    )
    if tr["truncated"]:
        print(
            f"  [!] truncated by limit: scored {tr['evaluated']} of {tr['total_available']} records"
        )
    print(
        f"HEADLINE (extractable params only): Prec={_fmt(metrics['extraction_precision'])} "
        f"Rec={_fmt(metrics['extraction_recall'])} F1={_fmt(metrics['extraction_f1'])}"
    )
    print(
        f"  -> legacy blended view (all GT args): Prec={_fmt(metrics['precision_all'])} "
        f"Rec={_fmt(metrics['recall_all'])} F1={_fmt(metrics['f1_all'])} (<= headline by construction)"
    )
    gap = metrics["recall_all"] - metrics["extraction_recall"]
    print(
        f"  -> generation/out-of-scope gap: recall_all - extraction_recall = "
        f"{'n/a' if math.isnan(gap) else f'{gap:+.4f}'}"
    )
    print(
        f"Exact Payload Match (Stratum F): {_fmt(metrics['exact_payload_match_F'])} "
        f"({metrics['exact_payload_match_F_n']} / {metrics['stratum_f_n']})"
    )
    print(
        f"Resolver Schema-Valid Hit Rate (Stratum F): {_fmt(metrics['resolver_hit_rate_F'])} "
        f"({metrics['resolver_hit_rate_F_n']} / {metrics['stratum_f_n']})"
    )
    print(
        f"Extraction Rate (>=1 non-null param): {_fmt(_ratio(metrics['extracted'], metrics['n']))}"
    )
    print(f"Mean candidate confidence: {_fmt(metrics['mean_confidence'])}")
    # R9: the prompt layout actually rendered, beside the extraction metrics it
    # is supposed to be comparable to. A T=1 share of 100% means this eval used
    # the oracle-tool layout while training packed distractors (R1b).
    print(
        f"Prompt layout: mean render_T={_fmt(metrics['mean_render_T'])} "
        f"hist={metrics['render_T_hist']} over {metrics['render_T_rows']} row(s); "
        f"T=1 share={_fmt(metrics['render_T_t1_share'])}"
    )
    _rb = metrics.get("recent_budget_effective") or {}
    if _rb:
        print(f"Recent-context budget (effective, post-clamp): {_rb}")
    # J6 / R0.4: the call-count view. A sample with 2 GT calls used to be scored
    # on call 0 alone; ``call_exact_set_match`` is what stops that being invisible.
    print(
        f"Call count: GT hist={metrics['n_calls_hist']} "
        f"pred hist={metrics['pred_n_calls_hist']} | "
        f"count acc={_fmt(metrics['call_count_acc'])} "
        f"({metrics['call_count_correct_n']} / {metrics['n']})"
    )
    print(
        f"Call set exact match: all={_fmt(metrics['call_exact_set_match'])} "
        f"({metrics['call_exact_set_match_n']} / {metrics['n']}) | "
        f"Stratum F={_fmt(metrics['call_exact_set_match_F'])} "
        f"(multi-call samples={metrics['n_multi_call_samples']})"
    )
    print(
        f"FAST-PATH COVERAGE: {_fmt(metrics['fast_path_param_coverage'])} of GT params are extractable; "
        f"{_fmt(metrics['fast_path_call_coverage'])} of calls fully extractable"
    )
    # T12b: coverage divides by ALL gt params; extraction_recall divides by the
    # extractable ones. They must be COMPOSED, never subtracted (§3.1 caveat).
    print(
        f"  (all-GT view) {_fmt(metrics['fast_path_param_accuracy_all'])} of ALL "
        f"{metrics['fast_path_total_gt_params']} GT params were retrieved "
        f"correctly ({metrics['fast_path_extractable_gt_params']} extractable, "
        f"{metrics['fast_path_unextractable_gt_params']} not). NEVER subtract "
        f"coverage from recall -- different denominators."
    )
    # T12b: extraction_recall EXCLUDES params that were answered wrongly, so it
    # reads high. This is the same rate over the complete scored universe.
    _strict = metrics["fast_path_param_accuracy_scored"]
    _lenient = metrics["extraction_recall"]
    if _strict == _strict and _lenient == _lenient and _strict < _lenient:
        print(
            f"  (strict recall) {_fmt(_strict)} over "
            f"{metrics['fast_path_params_scored']} scored extractable params "
            f"(correct+wrong+absent) vs headline {_fmt(_lenient)} — the headline "
            f"omits params answered WRONGLY; `pointer_wrong` counts them."
        )
    print(
        f"Refusal split: refused_unextractable={metrics['refused_unextractable']} "
        f"(correct refusals) | missed_extractable={metrics['missed_extractable']} (real fast-path failures) | "
        f"pointer_wrong={metrics['pointer_wrong']} (pred present, != GT)"
    )
    # T1: the parity split. Printed BEFORE the drift tripwire because it is the
    # metric that decides whether the fix belongs in serving (candidate set) or
    # in training (model quality).
    _pc = metrics["candidate_parity_checked"]
    if _pc:
        _arm = (
            "PROTECTED (T2 fix under test)"
            if metrics.get("parity_protection")
            else "DIAGNOSIS (protection off)"
        )
        print(
            f"CANDIDATE PARITY [{_arm}]: {_fmt(metrics['candidate_parity'])} of extractable "
            f"GT spans were IN the offered candidate set "
            f"({metrics['candidate_parity_hit']} / {_pc}) "
            f"| not offered = {_fmt(metrics['candidate_miss_rate'])}"
        )
        print(
            f"  -> pack_fill={metrics['cand_pack_fill']} cap={metrics['cand_cap']} "
            f"cands/param hist={metrics['cands_per_param_hist']} "
            f"over {metrics['cands_per_param_rows']} param(s)"
        )
        # P1: the addressing mix. Printed unconditionally next to the parity number
        # because the number means different things in each arm: all-rel is a clean
        # render-invariant measurement, while any fallback means stored absolute
        # offsets are still in play and the rate must be read as a lower bound.
        _rel = int(metrics.get("parity_rel_resolved", 0))
        _fb = int(metrics.get("parity_rel_fallback", 0))
        _ur = int(metrics.get("parity_unresolvable", 0))
        if _rel or _fb or _ur:
            print(
                f"  -> addressing: rel={_rel} (render-invariant) | "
                f"fallback={_fb} (absolute, still skew-exposed) | "
                f"unresolvable={_ur} (label points outside the served render)"
            )
            if _fb:
                print(
                    "     WARNING: fallback spans present -- the split lacks "
                    "utt_rel_* pairs, so parity is a LOWER BOUND, not the real rate"
                )
        _pmr = metrics.get("parity_miss_reasons") or {}
        if _pmr:
            print(f"  -> miss_reasons: {dict(sorted(_pmr.items(), key=lambda kv: -kv[1]))}")
        print(
            "  -> parity low  = serve-time defect (GT span never offerable): fix candidate packing"
        )
        print("  -> parity high = model picked the wrong candidate: fix training/signal")
    else:
        print(
            f"CANDIDATE PARITY: n/a (no instrumented GT spans; "
            f"undetermined={metrics['candidate_parity_undetermined']})"
        )
    print(
        f"E3 ALIGNER DRIFT (Stratum F): {metrics['e3_aligner_drift']} violating sample(s) "
        f"(rate={_fmt(metrics['e3_aligner_drift_rate'])}) — a non-zero value is a DATA bug, not a model miss"
    )
    for ex in metrics["e3_examples"]:
        print(f"    drift: {ex}")

    if per_param:
        print(
            "\n--- Per-parameter extraction (Stratum F only; extractable first, then most false-negatives) ---"
        )
        print(
            f"{'param':<26}{'gt':>5}{'tp':>5}{'fp':>5}{'fn':>5}{'prec':>7}{'rec':>7}{'f1':>7}  {'cls':<12}{'ext':>4}{'unx':>4}"
        )
        ranked = sorted(
            per_param.items(),
            key=lambda kv: (-kv[1]["extractable"], -kv[1]["fn"], -kv[1]["gt"]),
        )
        for pn, st in ranked[:max_param_gap_report]:
            prec = _ratio(st["tp"], st["tp"] + st["fp"])
            rec = _ratio(st["tp"], st["gt"])
            f1p = _f1(prec, rec)
            cls = "extractable" if st["extractable"] > 0 else "unextractable"
            print(
                f"{pn:<26}{st['gt']:>5}{st['tp']:>5}{st['fp']:>5}{st['fn']:>5}"
                f"{_fmt(prec, 3):>7}{_fmt(rec, 3):>7}{_fmt(f1p, 3):>7}  {cls:<12}"
                f"{st['extractable']:>4}{st['unextractable']:>4}"
            )
    print(
        "================================================================================================"
    )
