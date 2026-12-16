"""Parameter decoding, type casting, and collapse-guard finalization mixin."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from span_template.template import (
    SpanTemplateOutput,
)
from spancall.data.flatten import unflatten_args
from spancall.data.schema import ParameterSchema, ToolDefinition

#: The stage timers that make up a resolver's per-row cost. ``latency_ms`` is
#: defined as their sum (see ``_finalize_param_resolve``), so any per-row
#: measurement that reports latency MUST also report these under the same names.
LATENCY_STAGE_KEYS: Tuple[str, ...] = (
    "pre_ms",
    "mask_ms",
    "enc_ms",
    "heads_ms",
    "decode_ms",
    "post_ms",
)


from spancall.lean.resolver.types import (
    LeanParameterResolution,
    LeanResolveResult,
    _stage_sum,
    _with_calls,
)


def _coerce_default_value(val: Any, param_type: str) -> Any:
    """Coerce schema default to declared JSON type without raising on invalid input."""
    if val is None:
        return None
    pt = (param_type or "string").lower()
    if pt == "integer" and not isinstance(val, bool):
        if isinstance(val, int):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        if isinstance(val, str):
            try:
                return int(val.strip())
            except ValueError:
                return val
    elif pt == "number" and not isinstance(val, bool):
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            try:
                return float(val.strip())
            except ValueError:
                return val
    elif pt == "boolean":
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
    elif pt == "string" and not isinstance(val, str):
        return str(val)
    return val


class _LeanResolverFinalizeMixin:
    def _finalize_param_resolve(
        self,
        *,
        schema: ToolDefinition,
        output: SpanTemplateOutput,
        render_schemas: Sequence[ToolDefinition],
        cand_masks: Dict[str, Dict[str, Any]],
        _ctx: Any,
        anchors: List[Tuple[str, int]],
        per_param_scores: Dict[str, List[Tuple[Any, float]]],
        parity_absolutes: Dict[str, List[Tuple[int, int]]],
        parity_unresolvable: Dict[str, int],
        parity_counters: Dict[str, int],
        ctx_features: Dict[str, Any],
        t0: float,
        t_pre: float,
        t_mask: float,
        t_enc: float,
        t_heads: float,
        enc_ms: Optional[float] = None,
    ) -> LeanResolveResult:
        """Shared decode -> cast -> unflatten -> validate -> gate -> telemetry tail.

        ``enc_ms`` is the AMORTISED share of the batch forward this row rode in.
        A batched caller has already finished every row's prep before the first
        forward runs, so it cannot express encode cost as ``t_enc - t_mask`` — that
        difference is queue wait. Passing the amortised share makes ``latency_ms``
        the sum of this row's own stages, which is the only figure comparable
        across models. When omitted (the sequential ``_resolve`` path) the local
        ``t_enc - t_mask`` delta is correct and used instead.
        """

        # Stage timers, defined ONCE so latency and the reported stages can never
        # disagree. ``enc_ms`` is either the caller's amortised share or — on the
        # sequential path — the real local encode delta.
        stages = {
            "pre_ms": (t_pre - t0) * 1000,
            "mask_ms": (t_mask - t_pre) * 1000,
            "enc_ms": float(enc_ms) if enc_ms is not None else (t_enc - t_mask) * 1000,
            "heads_ms": (t_heads - t_enc) * 1000,
        }

        if schema.parameters and not anchors:
            reason = "no_param_anchors"
            req = [p.name for p in schema.parameters if p.required]
            opt = [p.name for p in schema.parameters if not p.required]
            early_stages = {**stages, "decode_ms": 0.0, "post_ms": 0.0}
            return _with_calls(
                LeanResolveResult(
                    hit=False,
                    tool_name=schema.name,
                    status="abstain",
                    missing_required=req,
                    missing_optional=opt,
                    abstain_reason=reason,
                    error_reason=reason,
                    latency_ms=_stage_sum(early_stages),
                    features={**ctx_features, **early_stages},
                )
            )

        # H3 must only see the anchors of the tool being scored: a distractor's
        # ``<|param|> date`` anchor is not this schema's ``date`` slot (R3).
        if schema.parameters and len(render_schemas) > 1:
            ctx_features = dict(ctx_features)
            ctx_features["n_foreign_param_anchors"] = int(
                sum(
                    1
                    for e in output.entries
                    if getattr(e, "kind", None) == "param_anchor"
                    and getattr(e, "tool", None) not in (None, schema.name)
                )
            )
        param_names = [p.name for p in schema.parameters]
        entity_classes = {p.name: p.entity_class for p in schema.parameters if p.entity_class}
        assignment, delta, chosen, n_valid = self.decoder.decode_detailed(
            per_param_scores, entity_classes=entity_classes, top_k=self.decoder.top_k
        )
        t_post = time.perf_counter()
        # T6: a param the decoder explicitly refused. Surfaced separately from
        # "missing" so Part-1 can report an honest abstention instead of scoring
        # it as a retrieval miss — those are different failures with different
        # fixes (threshold calibration vs candidate coverage).
        decode_refusals: Dict[str, str] = dict(getattr(self.decoder, "last_refusals", {}) or {})

        margins = self._param_margins(per_param_scores, param_names)

        parameters: Dict[str, LeanParameterResolution] = {}
        payload: Dict[str, Any] = {}
        payload_partial: Dict[str, Any] = {}
        missing_required: List[str] = []
        missing_optional: List[str] = []
        cast_failures: List[str] = []

        for p in schema.parameters:
            choice = chosen.get(p.name)
            raw_ptype = (p.param_type or "string").lower()
            is_nullable = "null" in raw_ptype
            is_array_param = "array" in raw_ptype

            if choice is not None and is_array_param and self.list_decode:
                # A-1 (multi-span lists): assemble the value from the top
                # non-conflicting element choices instead of letting the
                # joint winner collapse the list to its first element.
                elem_choices = self.decoder.select_list_choices(per_param_scores.get(p.name, []))
                if elem_choices and getattr(elem_choices[0], "region", "") != "null":
                    # Whole-list bracketed literal: cast directly as array `p`
                    # instead of wrapping into a 1-element list via `elem_param`.
                    if (
                        len(elem_choices) == 1
                        and isinstance(getattr(elem_choices[0], "value", None), str)
                        and elem_choices[0].value.strip().startswith("[")
                        and elem_choices[0].value.strip().endswith("]")
                    ):
                        ok_w, v_w, _rw = self.caster.cast_choice(elem_choices[0], p, output)
                        if ok_w and isinstance(v_w, list):
                            ec0 = elem_choices[0]
                            span0 = getattr(ec0, "span", None)
                            payload[p.name] = v_w
                            payload_partial[p.name] = v_w
                            parameters[p.name] = LeanParameterResolution(
                                name=p.name,
                                value=v_w,
                                confidence=float(getattr(ec0, "prob", 0.0)),
                                margin=float(margins.get(p.name, 0.0)),
                                source_type=str(getattr(ec0, "region", "value")),
                                char_span=(int(span0[0]), int(span0[1]))
                                if span0 is not None
                                else None,
                                p_abstain=0.0,
                            )
                            continue
                    items: List[Any] = []
                    spans: List[Tuple[int, int]] = []
                    src_regions: List[str] = []
                    elem_conf: List[float] = []
                    cast_ok = True
                    # Cast each ELEMENT against the element schema (items_type),
                    # not against the array param itself — otherwise the array
                    # caster wraps every element into its own 1-item list.
                    elem_param = ParameterSchema(
                        name=p.name,
                        description=p.description,
                        param_type=(getattr(p, "items_type", None) or "string"),
                        required=p.required,
                    )
                    for ec in elem_choices:
                        ok_e, v_e, _r = self.caster.cast_choice(ec, elem_param, output)
                        if not ok_e or v_e is None:
                            cast_ok = False
                            break
                        items.append(v_e)
                        ec_span = getattr(ec, "span", None)
                        if ec_span is not None:
                            spans.append((int(ec_span[0]), int(ec_span[1])))
                        src_regions.append(str(getattr(ec, "region", "value")))
                        elem_conf.append(float(getattr(ec, "prob", 0.0)))
                    if cast_ok and items:
                        span = spans[0] if spans else None
                        payload[p.name] = items
                        payload_partial[p.name] = items
                        parameters[p.name] = LeanParameterResolution(
                            name=p.name,
                            value=items,
                            confidence=min(elem_conf) if elem_conf else 0.0,
                            margin=float(margins.get(p.name, 0.0)),
                            source_type=src_regions[0] if src_regions else "value",
                            char_span=(int(span[0]), int(span[1])) if span is not None else None,
                            p_abstain=0.0,
                        )
                        continue
                # element cast failed or null won -> fall through to the
                # single-choice path below (old behaviour).

            if choice is not None:
                ok, value, reason = self.caster.cast_choice(choice, p, output)
                if ok:
                    span = getattr(choice, "span", None)
                    conf = float(getattr(choice, "prob", 0.0))
                    if value is None:
                        if not p.required:
                            if p.default is not None:
                                coerced_def = _coerce_default_value(p.default, getattr(p, "param_type", "string"))
                                payload[p.name] = coerced_def
                                payload_partial[p.name] = coerced_def
                            else:
                                missing_optional.append(p.name)
                        elif is_nullable:
                            payload[p.name] = None
                            payload_partial[p.name] = None
                        else:
                            cast_failures.append(f"{p.name}:null_for_required")
                            missing_required.append(p.name)
                    else:
                        payload[p.name] = value
                        payload_partial[p.name] = value

                    parameters[p.name] = LeanParameterResolution(
                        name=p.name,
                        value=value,
                        confidence=conf,
                        margin=float(margins.get(p.name, 0.0)),
                        source_type=str(getattr(choice, "region", "value")),
                        char_span=(int(span[0]), int(span[1])) if span is not None else None,
                        p_abstain=0.0,
                    )
                else:
                    cast_failures.append(f"{p.name}:{reason or 'cast_fail'}")
                    if p.required:
                        missing_required.append(p.name)
                    else:
                        missing_optional.append(p.name)
                    parameters[p.name] = LeanParameterResolution(
                        name=p.name,
                        value=None,
                        confidence=0.0,
                        margin=0.0,
                        source_type="cast_fail",
                        char_span=None,
                        p_abstain=0.0,
                    )
            else:
                if p.required:
                    cast_failures.append(f"missing:{p.name}")
                    missing_required.append(p.name)
                else:
                    if p.default is not None:
                        coerced_def = _coerce_default_value(p.default, getattr(p, "param_type", "string"))
                        payload[p.name] = coerced_def
                        payload_partial[p.name] = coerced_def
                    else:
                        missing_optional.append(p.name)
                # Distinguish "the decoder refused to pick" from "there was no
                # candidate to pick". Both land in the same missing branch, but
                # only the first is a T6 abstention the caller can act on.
                src = "refused" if p.name in decode_refusals else "missing"
                parameters[p.name] = LeanParameterResolution(
                    name=p.name,
                    value=None,
                    confidence=0.0,
                    margin=0.0,
                    source_type=src,
                    char_span=None,
                    p_abstain=0.0,
                )

        # Note: SchemaValidator.validate signature is validate(payload, tool_schema)
        valid, validation_reason = self.validator.validate(payload, schema)
        if valid:
            payload = self.validator.apply_defaults(payload, schema)

        object_paths = getattr(schema, "object_paths", None)
        if object_paths:
            payload = unflatten_args(payload, object_paths, strict=False)
            payload_partial = unflatten_args(payload_partial, object_paths, strict=False)

        is_hit = valid and len(missing_required) == 0 and len(cast_failures) == 0

        # W2 calibrated margin gate. Applied ONLY to a row the heads were willing
        # to call: a row already failing schema/cast validation keeps its own
        # (more specific) reason, so the gate never masks a real defect. The
        # effective floor is the max of the configured value and zero, so a
        # nonsense negative threshold degrades to "off" rather than accepting
        # everything with a fabricated justification.
        margin_gated = False
        if (
            self.min_joint_margin is not None
            and self.min_joint_margin > 0.0
            and is_hit
            and float(delta) < self.min_joint_margin
        ):
            margin_gated = True
            is_hit = False

        # W0.2 / W2.3: detect pointer collapse strictly across non-null
        # utterance-span parameters (ignoring legitimate shared <|null|>,
        # boolean, or enum slots).
        utterance_span_owners: Dict[Tuple[int, int], List[str]] = {}
        for pname, pr in parameters.items():
            if pr.source_type == "utterance" and pr.char_span is not None and pr.value is not None:
                sp = (int(pr.char_span[0]), int(pr.char_span[1]))
                utterance_span_owners.setdefault(sp, []).append(pname)
        collapsed_groups = [names for names in utterance_span_owners.values() if len(names) >= 2]
        collapsed_params = [n for grp in collapsed_groups for n in grp]
        pointer_collapsed = bool(collapsed_params)
        collapse_gated = False
        if self.collapse_guard and is_hit and pointer_collapsed:
            collapse_gated = True
            is_hit = False

        status = "hit" if is_hit else ("partial" if payload_partial else "abstain")

        if not valid:
            fail_reason: Optional[str] = f"schema_invalid: {validation_reason}"
        elif cast_failures:
            fail_reason = f"cast_failed:{','.join(cast_failures)}"
        elif margin_gated:
            fail_reason = f"low_joint_margin:{float(delta):.4f}<{self.min_joint_margin:.4f}"
        elif collapse_gated:
            fail_reason = f"pointer_collapse:{','.join(collapsed_params)}"
        else:
            fail_reason = None

        conf_values = [pr.confidence for pr in parameters.values() if pr.value is not None]
        overall_conf = (
            sum(conf_values) / len(conf_values) if conf_values else (1.0 if is_hit else 0.0)
        )

        # T1 candidate-parity telemetry. ``cands_per_param`` is the candidate
        # set size H3 actually chose from; ``cand_pack_fill`` names the retention
        # policy; ``parity_checked``/``parity_hit`` say whether the instrumented
        # GT span survived truncation. A low recall with ``parity_hit`` near 1.0
        # means the model picked the wrong candidate; a low recall with
        # ``parity_hit`` near 0.0 means the GT span was never offerable — the
        # train/serve defect (§3.3), which no amount of training data can fix.
        # NOTE: measured against ``parity_spans`` (the requested set), never
        # against ``protected_spans`` — otherwise the diagnosis would only run
        # when the fix was also on, and would then always report 1.0.
        # Accounting rules, all three deliberate:
        #   * the denominator stays MASK-GATED. A GT param that is not in this
        #     schema has no candidate set at all, and counting it as a miss would
        #     inflate the defect with rows where parity was never measurable.
        #   * an unresolvable rel pair IS a miss, not an "n/a": the label pointed
        #     at characters this render does not have, so the candidate set
        #     provably could not contain them. Dropping it would let a drifted
        #     label file report a clean parity number (the W1.3 accounting
        #     mistake, repeated on the eval side).
        #   * a fallback (absolute) pair is counted and checked exactly like a
        #     resolved one; only the provenance counter distinguishes them.
        from spancall.model.masks import classify_parity_miss

        parity_checked = 0
        parity_hit = 0
        parity_wrong_tool = 0
        parity_miss_reasons: Dict[str, int] = {}
        param_by_name = {p.name: p for p in schema.parameters}
        for p_name in set(parity_absolutes) | set(parity_unresolvable):
            if "::" in p_name:
                target_tool, bare_name = p_name.split("::", 1)
                if target_tool != schema.name:
                    parity_wrong_tool += int(parity_unresolvable.get(p_name, 0)) + len(
                        parity_absolutes.get(p_name) or ()
                    )
                    continue
                key = p_name
            else:
                bare_name = p_name
                key = self._mask_key(schema.name, p_name)
            m = cand_masks.get(key)
            if m is None:
                continue
            n_unres = int(parity_unresolvable.get(p_name, 0))
            if n_unres:
                parity_checked += n_unres
                parity_miss_reasons["fallback_address_unresolved"] = (
                    parity_miss_reasons.get("fallback_address_unresolved", 0) + n_unres
                )
            spans = parity_absolutes.get(p_name) or ()
            if not spans:
                continue
            have = {
                (int(getattr(c, "char_start", -1)), int(getattr(c, "char_end", -1)))
                for c in m["candidates"]
            }
            p_schema = param_by_name.get(bare_name)
            for cs, ce in spans:
                parity_checked += 1
                if (int(cs), int(ce)) in have:
                    parity_hit += 1
                elif p_schema is not None and _ctx is not None:
                    miss_r = classify_parity_miss(
                        p_schema, int(cs), int(ce), _ctx, self.max_span_width
                    )
                    parity_miss_reasons[miss_r] = parity_miss_reasons.get(miss_r, 0) + 1
        t_post_end = time.perf_counter()
        # ``latency_ms`` is the SUM of these stages (see the return below). It is
        # never ``perf_counter() - t0``: in a batched caller that delta also
        # contains every other row's prep and the whole batch forward.
        stages = {
            **stages,
            "decode_ms": (t_post - t_heads) * 1000,
            "post_ms": (t_post_end - t_post) * 1000,
        }
        features = {
            **ctx_features,
            **stages,
            "temperature": self.temperature,
            "n_valid": int(n_valid),
            "n_params": len(schema.parameters),
            "n_resolved": len(payload_partial),
            "abstain_p": 0.0,
            "cand_pack_fill": self.candidate_pack_fill,
            "cand_cap": self.max_cands if self.max_cands is not None else -1,
            "cands_per_param": {
                self._mask_key(schema.name, k.split("::")[-1]): int(v.get("num_candidates", 0))
                for k, v in cand_masks.items()
                if k.startswith(f"{schema.name}::")
            },
            "parity_checked": int(parity_checked),
            "parity_hit": int(parity_hit),
            # Where the checked spans came from. A non-zero ``parity_rel_fallback``
            # means the producer offered only absolute offsets, so the number stays
            # exposed to render skew and must be read as a lower bound. A non-zero
            # ``parity_unresolvable`` means labels pointed at characters this render
            # does not have -- a data bug, counted as a miss rather than an n/a.
            "parity_rel_resolved": int(parity_counters.get("rel_resolved", 0)),
            "parity_rel_fallback": int(parity_counters.get("rel_fallback", 0)),
            "parity_unresolvable": int(parity_counters.get("rel_unresolvable", 0)),
            "parity_wrong_tool": int(parity_wrong_tool),
            "parity_miss_reasons": parity_miss_reasons,
            "pointer_collapsed": bool(pointer_collapsed),
            "collapsed_params": collapsed_params,
            "collapse_gated": bool(collapse_gated),
            "decode_refusals": decode_refusals,
            "n_decode_refusals": len(decode_refusals),
            "min_confidence": self.min_confidence,
            "min_posterior": self.min_posterior,
            # Surfaced so an eval can recompute the margin sweep from stored
            # predictions without re-running inference.
            "min_joint_margin": self.min_joint_margin,
            "margin_gated": bool(margin_gated),
        }

        return _with_calls(
            LeanResolveResult(
                hit=bool(is_hit),
                tool_name=schema.name,
                payload=payload if valid else None,
                parameters=parameters,
                # The RAW margin is reported even when it gated the row: an eval that
                # reads a zeroed margin cannot tell "the heads were flat" from "the
                # gate suppressed a confident call", and could not recompute the
                # sweep at a different threshold.
                joint_margin=float(delta),
                accept_score=overall_conf,
                abstain_reason=fail_reason,
                status=status,
                payload_partial=payload_partial,
                missing_required=missing_required,
                missing_optional=missing_optional,
                confidence=overall_conf,
                latency_ms=_stage_sum(stages),
                features=features,
                error_reason=fail_reason,
            )
        )
