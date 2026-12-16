"""Result dataclasses and parity/context helpers for LeanResolver."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

from span_template.template import (
    RecentRow,
    SpanTemplateOutput,
    resolve_utterance_span,
)
from spancall.infer.base import (
    BaseResolveResult,
)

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


def _stage_sum(features: Dict[str, Any]) -> float:
    """Sum of the stage timers. One definition so latency can never drift from it."""
    return float(sum(float(features.get(k, 0.0) or 0.0) for k in LATENCY_STAGE_KEYS))


@dataclass
class LeanParameterResolution:
    """Resolved parameter detail in Lean flow."""

    name: str
    value: Any
    confidence: float
    margin: float
    source_type: str
    char_span: Optional[Tuple[int, int]] = None
    p_abstain: float = 0.0


@dataclass
class LeanCallResult:
    """One decoded tool call (R0.4).

    ``LeanResolveResult`` flattens the FIRST call into its own ``tool_name`` /
    ``payload`` / ``parameters`` fields so every existing caller keeps working;
    this type carries the per-call detail when more than one call resolves.
    """

    tool_name: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
    parameters: Dict[str, LeanParameterResolution] = field(default_factory=dict)
    joint_margin: float = 0.0
    confidence: float = 0.0
    status: str = "abstain"  # "hit" | "partial" | "abstain"
    hit: bool = False
    missing_required: List[str] = field(default_factory=list)
    call_index: int = 0
    tool_prob: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        """Serialisable form for prediction records and eval rows."""
        return {
            "call_index": int(self.call_index),
            "tool_name": self.tool_name,
            "payload": dict(self.payload or {}),
            "status": self.status,
            "hit": bool(self.hit),
            "confidence": float(self.confidence),
            "joint_margin": float(self.joint_margin),
            "tool_prob": float(self.tool_prob),
            "missing_required": list(self.missing_required),
        }


@dataclass
class LeanResolveResult(BaseResolveResult):
    """End-to-end outcome of LeanResolver."""

    error_reason: Optional[str] = None
    # R0.4: one entry per decoded call. Always non-empty once a tool was chosen,
    # with ``calls[0]`` mirrored by the scalar fields above.
    calls: List[LeanCallResult] = field(default_factory=list)


def _call_from_result(
    res: LeanResolveResult, call_index: int, tool_prob: float = 1.0
) -> LeanCallResult:
    """Project a single-call result onto the per-call record (R0.4)."""
    return LeanCallResult(
        tool_name=res.tool_name,
        payload=res.payload,
        parameters=dict(res.parameters),
        joint_margin=float(res.joint_margin),
        confidence=float(res.confidence),
        status=res.status,
        hit=bool(res.hit),
        missing_required=list(res.missing_required),
        call_index=int(call_index),
        tool_prob=float(tool_prob),
    )


def _with_calls(res: LeanResolveResult, tool_prob: float = 1.0) -> LeanResolveResult:
    """Populate ``res.calls`` from ``res`` itself for the single-call paths.

    ``tool_name`` is the marker for "a call was chosen": an abstain that still
    names a tool is a prediction of that tool with an incomplete payload, and
    eval needs it in ``calls`` to score it. An abstain that never picked a tool
    gets an empty list, so ``len(res.calls)`` stays honest.
    """
    res.calls = [_call_from_result(res, 0, tool_prob=tool_prob)] if res.tool_name else []
    return res


def _to_recent_rows(raw: Optional[Sequence[Any]]) -> List[RecentRow]:
    """Convert [{'key': ..., 'value': ...}] dicts or RecentRow instances to template RecentRow."""
    if not raw:
        return []
    rows: List[RecentRow] = []
    for r in raw:
        if isinstance(r, RecentRow):
            rows.append(r)
        elif isinstance(r, dict):
            try:
                rows.append(
                    RecentRow(
                        key=str(r.get("key", "")),
                        value=str(r.get("value", "")),
                        source=str(r.get("source", "recent")),
                    )
                )
            except ValueError:
                continue
        else:
            raise TypeError(f"recent_context rows must be dict/RecentRow, got {type(r).__name__}")
    return rows


def _to_date(val: Any) -> date:
    """Coerce now (date | ISO string | None) to a date (defaults to today)."""
    if val is None:
        return date.today()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        try:
            return date.fromisoformat(val[:10])
        except ValueError:
            return date.today()
    return date.today()


#: One parity entry, normalised. ``rel`` means "offset into the utterance TEXT";
#: ``abs`` means "offset into whatever render the producer happened to build".
_ParityEntry = Tuple[str, int, int, Optional[str]]


def _iter_parity_entries(spans: Sequence[Any]) -> List[_ParityEntry]:
    """Normalise one param's parity spans into explicit ``rel``/``abs`` entries.

    Accepted forms (all produced by real callers, so all must keep working):

    - ``(cs, ce)``                      -> absolute pair (legacy contract)
    - ``(rel_start, rel_end, expect)``  -> utterance-relative pair + optional
      expected substring; this is the render-invariant form
    - ``{"utt_rel_start", "utt_rel_end"[, "expect"|"canonical_value"]}``
    - ``{"char_start", "char_end"}``    -> absolute pair

    Arity disambiguates the tuple forms: an absolute pair is always exactly two
    numbers, so a 3-tuple can only be the rel form. Silently reinterpreting a
    2-tuple as a rel pair would turn every legacy caller's coordinates into
    garbage without any error, which is the failure mode this whole change
    exists to remove.
    """
    out: List[_ParityEntry] = []
    for e in spans or ():
        if isinstance(e, dict):
            rs = e.get("utt_rel_start")
            re_ = e.get("utt_rel_end")
            if rs is not None and re_ is not None:
                expect = e.get("expect", e.get("canonical_value"))
                out.append(("rel", int(rs), int(re_), None if expect is None else str(expect)))
                continue
            cs = e.get("char_start")
            ce = e.get("char_end")
            if cs is not None and ce is not None:
                out.append(("abs", int(cs), int(ce), None))
            continue
        if isinstance(e, (tuple, list)):
            if len(e) >= 3:
                expect = e[2]
                out.append(("rel", int(e[0]), int(e[1]), None if expect is None else str(expect)))
            elif len(e) == 2:
                out.append(("abs", int(e[0]), int(e[1]), None))
            continue
        raise TypeError(f"parity span must be a 2/3-tuple or dict, got {type(e).__name__}")
    return out


def _absolutize_parity_spans(
    output: SpanTemplateOutput,
    parity_spans: Dict[str, Sequence[Any]],
) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[str, int], Dict[str, int]]:
    """Map every parity entry onto ``output`` -- the render being served.

    Returns ``(absolutes, unresolvable, counters)``:

    - ``absolutes``: ``{param: [(abs_start, abs_end), ...]}`` for entries that
      address characters in THIS render.
    - ``unresolvable``: ``{param: n}`` for rel pairs that do not map onto this
      render (utterance text drifted, or the pair falls outside it). These are
      counted as parity MISSES by the caller, never dropped: an entry we cannot
      locate is not evidence that the candidate set contained it.
    - ``counters``: ``rel_resolved`` / ``rel_unresolvable`` / ``rel_fallback``.

    ``rel_fallback`` counts entries that arrived as an absolute pair, i.e. the
    producer had no render-invariant address to offer. Surfaced loudly because a
    silent fallback would make a legacy caller look like a clean rel-pair run.

    No render happens here: the caller passes the ``SpanTemplateOutput`` it is
    already about to serve, which is the only way the measurement can describe
    the real candidate set.
    """
    absolutes: Dict[str, List[Tuple[int, int]]] = {}
    unresolvable: Dict[str, int] = {}
    counters = {"rel_resolved": 0, "rel_unresolvable": 0, "rel_fallback": 0}
    for p_name, spans in (parity_spans or {}).items():
        for kind, a, b, expect in _iter_parity_entries(spans):
            if kind == "abs":
                absolutes.setdefault(p_name, []).append((a, b))
                counters["rel_fallback"] += 1
                continue
            resolved = resolve_utterance_span(output, a, b, expect=expect)
            if resolved is None:
                unresolvable[p_name] = unresolvable.get(p_name, 0) + 1
                counters["rel_unresolvable"] += 1
                continue
            absolutes.setdefault(p_name, []).append((int(resolved[0]), int(resolved[1])))
            counters["rel_resolved"] += 1
    return absolutes, unresolvable, counters
