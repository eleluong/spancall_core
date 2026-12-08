"""Lean Inference Resolver for SpanCall without abstain machinery.

Provides:
- LeanParameterResolution: resolved parameter detail (with p_abstain=0.0 for eval compatibility).
- LeanResolveResult: clean outcome dataclass (drop-in compatible with ResolveResult).
- LeanResolver: streamlined one-pass inference pipeline:
  render -> tokenize -> candidate masks -> forward (LeanSpanCallModel) ->
  candidate softmax over (0..C-1) -> LeanJointDecoder -> StrictTypeCaster -> SchemaValidator.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from spancall.agent.context import select_recent_context
from spancall.data.align import tooldef_to_template_tool
from spancall.data.flatten import unflatten_args
from spancall.data.schema import ParameterSchema, ToolDefinition
from spancall.infer.base import (
    BaseResolveResult,
    BaseResolver,
    FakeTokenizer,
    _backbone_max_seq_len,
    _groupkey,
)
from spancall.infer.cast import SchemaValidator, StrictTypeCaster
from spancall.lean.decode import LeanJointDecoder
from spancall.lean.model import LeanSpanCallModel
from span_template.parser import Entry
from span_template.sanitize import SanitizeError
from span_template.template import (
    RecentRow,
    SpanTemplateOutput,
    build_input_multi,
    resolve_utterance_span,
    tokenize_legend,
    tokenize_offset_mapping,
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
    """Coerce now (date | ISO string | None) to a date."""
    if val is None:
        return date(2026, 1, 1)
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        try:
            return date.fromisoformat(val[:10])
        except ValueError:
            return date(2026, 1, 1)
    return date(2026, 1, 1)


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
                out.append(("rel", int(rs), int(re_),
                            None if expect is None else str(expect)))
                continue
            cs = e.get("char_start")
            ce = e.get("char_end")
            if cs is not None and ce is not None:
                out.append(("abs", int(cs), int(ce), None))
            continue
        if isinstance(e, (tuple, list)):
            if len(e) >= 3:
                expect = e[2]
                out.append(("rel", int(e[0]), int(e[1]),
                            None if expect is None else str(expect)))
            elif len(e) == 2:
                out.append(("abs", int(e[0]), int(e[1]), None))
            continue
        raise TypeError(
            f"parity span must be a 2/3-tuple or dict, got {type(e).__name__}"
        )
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


class LeanResolver(BaseResolver):
    """Streamlined one-pass inference pipeline without abstain machinery."""

    # Capability flag, not a try/except: eval code that wants to pass
    # ``context_schemas`` must check this instead of catching TypeError, because
    # a TypeError silently swallowed would quietly restore the oracle-tool
    # prompt (R0.2) while looking like a successful evaluation run.
    supports_context_schemas: bool = True
    # T1 capability flag, same contract as ``supports_context_schemas``: eval
    # code checks this instead of catching TypeError. A swallowed TypeError
    # would silently drop the instrumentation and report parity as "n/a", which
    # reads like a clean run rather than a missing measurement.
    supports_candidate_parity: bool = True

    def __init__(
        self,
        model: Optional[LeanSpanCallModel] = None,
        encoder: Optional[Any] = None,
        model_path: Optional[str] = None,
        tokenizer: Optional[Any] = None,
        max_seq_len: Optional[int] = None,
        max_span_width: int = 16,
        temperature: float = 1.0,
        decoder: Optional[LeanJointDecoder] = None,
        caster: Optional[StrictTypeCaster] = None,
        validator: Optional[SchemaValidator] = None,
        k_recent: int = 32,
        context_budget_tokens: int = 4096,
        max_cands: Optional[int] = 2048,
        max_calls: int = 1,
        call_min_prob: float = 0.25,
        call_min_prob_ratio: float = 0.5,
        candidate_pack_fill: str = "stratified",
        min_confidence: Optional[float] = None,
        min_posterior: Optional[float] = None,
        min_joint_margin: Optional[float] = None,
        resolve_mode: str = "two_step",
        collapse_guard: bool = False,
        prevent_param_collapse: bool = False,
        list_decode: bool = True,
        **kwargs: Any,
    ) -> None:
        if model is None and encoder is not None:
            model = LeanSpanCallModel(encoder=encoder, max_span_width=max_span_width)
        self.model = model
        self.encoder = encoder or (getattr(model, "backbone", None) if model is not None else None)
        self.tokenizer = tokenizer or FakeTokenizer()
        self.max_seq_len = (
            int(max_seq_len)
            if max_seq_len is not None
            else _backbone_max_seq_len(self.encoder, tokenizer)
        )
        self.max_span_width = int(max_span_width)
        self.temperature = float(temperature)
        # T6: refusal on the decode axis. These are opt-in (None = never refuse)
        # so the default resolver stays byte-identical to the pre-T6 pipeline.
        # They are passed to the decoder through this constructor rather than
        # being mutated afterwards so an injected decoder cannot be left with a
        # stale threshold from a previous experiment.
        self.min_confidence = float(min_confidence) if min_confidence is not None else None
        self.min_posterior = float(min_posterior) if min_posterior is not None else None
        self.prevent_param_collapse = bool(prevent_param_collapse)
        # A-1 (multi-span lists): assemble array-typed params from the top
        # non-conflicting element choices. On old single-positive checkpoints
        # the element distribution puts ~all mass on one span, so this is
        # inert there; on multi-positive-trained checkpoints it recovers the
        # full list.
        self.list_decode = bool(list_decode)
        self.decoder = decoder or LeanJointDecoder(
            top_k=5,
            free_string_overlap_allowed=not self.prevent_param_collapse,
            normalize_scores=False,
            min_confidence=self.min_confidence,
            min_posterior=self.min_posterior,
        )
        if decoder is not None:
            # An injected decoder keeps its own other knobs but must honour this
            # resolver's refusal policy; otherwise ``min_confidence=0.4`` here
            # would silently do nothing.
            decoder.min_confidence = self.min_confidence
            decoder.min_posterior = self.min_posterior
        self.caster = caster or StrictTypeCaster()
        self.validator = validator or SchemaValidator()
        self.k_recent = int(k_recent)
        self.context_budget_tokens = int(context_budget_tokens)
        self.max_cands = int(max_cands) if max_cands is not None else None
        # Candidate-retention policy when ``max_cands`` truncates a mask.
        #
        # ``stratified`` (default) reproduces the trainer's retention rule: keep
        # every structured context slot, then spread the remaining budget over
        # the whole utterance. ``head`` is the legacy serve-time behaviour that
        # kept only the prompt's earliest utterance spans — which is why a GT
        # value appearing later in the utterance was never even a candidate at
        # serve time, while it always was during training. Kept selectable so the
        # parity experiment (same model, two pack policies) stays runnable.
        fill = str(candidate_pack_fill or "stratified").lower()
        if fill not in ("head", "stratified"):
            raise ValueError(
                f"candidate_pack_fill must be 'head' or 'stratified', got {candidate_pack_fill!r}"
            )
        self.candidate_pack_fill = fill
        # R0.4: how many tool calls may be emitted. ``max_calls=1`` (default)
        # preserves the single-call contract exactly; a sample that genuinely
        # needs two calls opts in. The count itself is a decision the model does
        # not make -- a dedicated count head is out of scope -- so the second
        # call is admitted only when H1 gives it non-trivial probability.
        self.max_calls = max(int(max_calls), 1)
        self.call_min_prob = float(call_min_prob)
        self.call_min_prob_ratio = float(call_min_prob_ratio)
        # W2 — calibrated joint-margin gate (zero training).
        #
        # ``joint_margin`` (H3's top1-minus-top2 posterior spread, aggregated over
        # parameters) is the only self-normalised score the Lean heads expose.
        # ``tool_prob`` is useless for this: with T=1 rendered tools the softmax
        # is over a single class and reports exactly 1.0 for every row, and
        # ``confidence`` is an uncalibrated mean of per-parameter probabilities.
        #
        # Measured on ``results/lean/12-11-26/preds_eval.jsonl`` (500 rows), over
        # the 243 rows the decoder already emitted:
        #
        #     threshold   kept  hits  precision  recall
        #     none         243   215      0.885   1.000
        #     >= 0.02      196   196      1.000   0.912
        #
        # i.e. a 0.02 floor buys 8.8 points of precision for the loss of 8.8
        # points of recall, and every emitted row it drops is wrong. The same
        # sweep on ``confidence`` never exceeds 0.903 precision at any threshold,
        # so the margin is the right knob.
        #
        # Opt-in (``None`` = never gate) so every existing caller and stored
        # prediction stays byte-identical; a resolved row below the floor is
        # demoted to an abstention instead of being silently emitted.
        self.min_joint_margin = (
            float(min_joint_margin) if min_joint_margin is not None else None
        )
        # Lean v3: ``two_step`` is the protocol, so it is the default. ``single_pass``
        # is retired but still constructible for reproducing pre-v3 numbers, which
        # must now be requested by name -- inheriting it by omission is the bug this
        # default exists to prevent.
        rmode = str(resolve_mode or "two_step").lower()
        if rmode not in ("single_pass", "two_step"):
            raise ValueError(f"resolve_mode must be 'single_pass' or 'two_step', got {resolve_mode!r}")
        self.resolve_mode = rmode
        self.collapse_guard = bool(collapse_guard)
        # T3: why the LAST ``_tool_scores`` call returned nothing. Eval reads this
        # to attribute an empty ``tool_scores`` row to a specific serve-side cause
        # (no anchors / anchor loss / class mismatch) instead of treating it as a
        # model outcome. Initialised here so the attribute always exists.
        self.last_tool_scores_reason: str = "uninitialized"

        if model_path is not None:
            self.load_checkpoint(model_path)

        if self.model is not None and hasattr(self.model, "eval"):
            self.model.eval()
        if self.encoder is not None and hasattr(self.encoder, "eval"):
            self.encoder.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str,
        config_path: str = "configs/default.yaml",
        calib_thresholds_path: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> "LeanResolver":
        """Build encoder + model + tokenizer from a YAML config and load weights.

        ``checkpoint_dir`` is a :meth:`LeanTrainer.save_checkpoint` directory.
        ``calib_thresholds_path`` is an optional JSON object with a top-level
        ``min_joint_margin`` key (the W2 floor). Explicit ``kwargs`` always win
        over config / calibration.
        """
        import json

        from transformers import AutoTokenizer

        from span_template.sanitize import SPECIAL_MARKER_TOKENS
        from spancall.model.encoder import SpanCallTransformerEncoder
        from spancall.train.config import TrainingConfig

        cfg = TrainingConfig.from_yaml(config_path)
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.backbone_name,
            use_fast=True,
            trust_remote_code=cfg.model.trust_remote_code,
        )
        encoder = SpanCallTransformerEncoder(
            model_name_or_path=cfg.model.backbone_name,
            hidden_dropout_prob=cfg.model.dropout,
            tokenizer=tokenizer,
            attn_implementation=cfg.model.attn_implementation,
            torch_dtype=cfg.model.torch_dtype,
            trust_remote_code=cfg.model.trust_remote_code,
        )
        encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
        model = LeanSpanCallModel(
            encoder=encoder,
            head_dim=cfg.model.head_dim,
            max_span_width=cfg.model.max_span_width,
            hidden_dim=encoder.hidden_dim,
        )

        opts: Dict[str, Any] = {
            "max_seq_len": cfg.model.max_seq_len,
            "max_span_width": cfg.model.max_span_width,
            "max_calls": cfg.data.max_calls,
            "call_min_prob": cfg.data.call_min_prob,
            "call_min_prob_ratio": cfg.data.call_min_prob_ratio,
            "k_recent": cfg.data.recent.k_recent,
            "context_budget_tokens": cfg.data.recent.context_budget_tokens,
        }
        if calib_thresholds_path:
            calib = json.loads(Path(calib_thresholds_path).read_text(encoding="utf-8"))
            floor = calib.get("min_joint_margin") if isinstance(calib, dict) else None
            if floor is not None:
                opts["min_joint_margin"] = float(floor)
        opts.update(kwargs)

        resolver = cls(
            model=model,
            encoder=encoder,
            model_path=checkpoint_dir,
            tokenizer=tokenizer,
            **opts,
        )
        if device:
            model.to(device)
        return resolver

    def load_checkpoint(self, model_path: str) -> None:
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {model_path}")
        state_path = p / "model.pt" if p.is_dir() else p
        if not state_path.exists():
            raise FileNotFoundError(f"model weights not found: {state_path}")
        # ``weights_only=True``: ``model.pt`` is a plain tensor state dict (same
        # contract as ``spancall.hub.load_resolver``), and the resolver also runs
        # on checkpoints pulled from the Hub, which crosses a trust boundary.
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if self.model is not None:
            self.model.load_state_dict(state, strict=False)
            self.model.eval()
            backbone = getattr(self.model, "backbone", None)
            if backbone is not None:
                self.encoder = backbone

    def _residual_context_budget(
        self,
        schemas: Sequence[ToolDefinition],
        utterance: str,
        now: Any = None,
    ) -> int:
        """Compute effective token budget for ``<|ctx_recent|>`` within ``max_seq_len``.

        Preserves the R2 ``min(context_budget_tokens, max(64, max_seq_len // 2))``
        contract for ``<= 4096`` windows (and avoids double-tokenization when the
        configured budget already fits in ``max_seq_len // 2``). For >4K windows
        (e.g. ModernBERT-large at 8192), expands up to the true residual capacity
        ``max_seq_len - base_tokens - 128``.
        """
        half_cap = max(64, int(self.max_seq_len) // 2)
        if int(self.max_seq_len) <= 4096 or int(self.context_budget_tokens) <= half_cap:
            return min(int(self.context_budget_tokens), half_cap)
        base_tokens = 0
        try:
            base_out = build_input_multi(
                [tooldef_to_template_tool(s) for s in schemas],
                utterance,
                recent_context=[],
                now=_to_date(now),
            )
            if self.tokenizer is not None and type(self.tokenizer).__name__ != "FakeTokenizer":
                ids, _ = tokenize_offset_mapping(base_out, self.tokenizer, max_len=self.max_seq_len)
                base_tokens = len(ids)
            else:
                base_tokens = max(1, len(getattr(base_out, "text", str(base_out))) // 4)
        except Exception:
            base_tokens = max(64, int(self.max_seq_len) // 4)
        residual = max(half_cap, int(self.max_seq_len) - int(base_tokens) - 128)
        return min(int(self.context_budget_tokens), residual)

    def predict_tool(
        self,
        candidate_schemas: List[ToolDefinition],
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Optional[Any] = None,
        raw_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Directly evaluate H1 tool selection across candidate tools."""
        if not candidate_schemas:
            return {
                "tool_name": None,
                "tool_idx": -1,
                "tool_prob": 0.0,
                "tool_margin": 0.0,
                "tool_scores": [],
                "gated_hit": False,
                "abstain_reason": "no_candidates",
            }
        if len(candidate_schemas) == 1:
            return {
                "tool_name": candidate_schemas[0].name,
                "tool_idx": 0,
                "tool_prob": 1.0,
                "tool_margin": 1.0,
                "tool_scores": [(candidate_schemas[0].name, 1.0)],
                "gated_hit": True,
                "abstain_reason": None,
            }
        if self.model is None:
            return {
                "tool_name": None,
                "tool_idx": -1,
                "tool_prob": 0.0,
                "tool_margin": 0.0,
                "tool_scores": [],
                "gated_hit": False,
                "abstain_reason": "no_model_loaded",
            }

        eff_budget = self._residual_context_budget(candidate_schemas, utterance, now=now)
        selected_recent, _ = select_recent_context(
            recent_context or [],
            candidate_schemas,
            k_recent=self.k_recent,
            context_budget_tokens=eff_budget,
            tokenizer=self.tokenizer,
        )
        try:
            output = build_input_multi(
                [tooldef_to_template_tool(s) for s in candidate_schemas],
                utterance,
                recent_context=_to_recent_rows(selected_recent),
                now=_to_date(now),
            )
            ids, per_token = tokenize_offset_mapping(output, self.tokenizer, max_len=self.max_seq_len)
            H, _cls_h = self._encode(ids)
        except SanitizeError as exc:
            return {
                "tool_name": None,
                "tool_idx": -1,
                "tool_prob": 0.0,
                "tool_margin": 0.0,
                "tool_scores": [],
                "gated_hit": False,
                "abstain_reason": f"sanitize: {exc}",
                "tool_scores_reason": "sanitize_error",
            }

        choices = self._tool_scores(output, H, per_token)
        if not choices:
            return {
                "tool_name": None,
                "tool_idx": -1,
                "tool_prob": 0.0,
                "tool_margin": 0.0,
                "tool_scores": [],
                "gated_hit": False,
                # T3: the concrete cause, not just "no scores". An eval row can
                # then say "anchor_loss:1of2" instead of blaming H1.
                "abstain_reason": f"no_tool_scores:{self.last_tool_scores_reason}",
                "tool_scores_reason": self.last_tool_scores_reason,
            }

        winner_name, winner_p = choices[0]
        margin = winner_p - (choices[1][1] if len(choices) > 1 else 0.0)
        winner_idx = next(
            (idx for idx, s in enumerate(candidate_schemas) if s.name == winner_name),
            0,
        )
        return {
            "tool_name": winner_name,
            "tool_idx": winner_idx,
            "tool_prob": float(winner_p),
            "tool_margin": float(margin),
            "tool_scores": choices,
            "gated_hit": True,
            "abstain_reason": None,
            # "ok" on the normal path; "anchor_loss:kofN" / "class_mismatch:..."
            # still yields scores but flags a degraded layout (T3).
            "tool_scores_reason": self.last_tool_scores_reason,
        }

    def try_resolve_candidates(
        self,
        candidate_schemas: List[ToolDefinition],
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Optional[Any] = None,
        raw_mode: Optional[bool] = None,
        parity_spans: Optional[Dict[str, Sequence[Any]]] = None,
        protect_parity_spans: bool = False,
        resolve_mode: Optional[str] = None,
    ) -> LeanResolveResult:
        """Score candidate tools via H1 and resolve the top tool."""
        mode = str(resolve_mode or getattr(self, "resolve_mode", "two_step") or "two_step").lower()
        if mode not in ("single_pass", "two_step"):
            raise ValueError(f"resolve_mode must be 'single_pass' or 'two_step', got {mode!r}")
        if not candidate_schemas:
            return LeanResolveResult(
                hit=False,
                status="abstain",
                abstain_reason="no_candidates",
                error_reason="no_candidates",
                features={"n_candidates": 0, "empty_candidates": True, "resolve_mode": mode},
            )
        if len(candidate_schemas) == 1:
            res = self.try_resolve(
                candidate_schemas[0],
                utterance,
                recent_context,
                now,
                parity_spans=parity_spans,
                protect_parity_spans=protect_parity_spans,
            )
            res.features["resolve_mode"] = mode
            return res

        if self.model is None or self.tokenizer is None:
            return LeanResolveResult(
                hit=False,
                status="abstain",
                abstain_reason="no_model_or_tokenizer",
                error_reason="no_model_or_tokenizer",
            )

        t0 = time.perf_counter()
        eff_budget = self._residual_context_budget(candidate_schemas, utterance, now=now)
        selected_recent, ctx_features = select_recent_context(
            recent_context or [],
            candidate_schemas,
            k_recent=self.k_recent,
            context_budget_tokens=eff_budget,
            tokenizer=self.tokenizer,
        )

        try:
            output = build_input_multi(
                [tooldef_to_template_tool(s) for s in candidate_schemas],
                utterance,
                recent_context=_to_recent_rows(selected_recent),
                now=_to_date(now),
            )
            ids, per_token = tokenize_offset_mapping(output, self.tokenizer, max_len=self.max_seq_len)
            H, _cls_h = self._encode(ids)
        except Exception as exc:
            is_overflow = isinstance(exc, SanitizeError) and (
                getattr(exc, "code", None) == "overflow" or "overflow" in str(exc).lower()
            )
            if is_overflow:
                reason = f"context_overflow: {exc}"
            elif isinstance(exc, SanitizeError):
                reason = f"sanitize: {exc}"
            else:
                reason = f"pre_error: {exc}"
            return LeanResolveResult(
                hit=False,
                status="abstain",
                abstain_reason=reason,
                error_reason=reason,
                latency_ms=(time.perf_counter() - t0) * 1000,
                features={
                    **ctx_features,
                    "context_overflow_seq": bool(is_overflow),
                },
            )
        t_enc = time.perf_counter()

        choices = self._tool_scores(output, H, per_token)
        features = {
            **ctx_features,
            "seq_tokens": len(ids),
            "n_candidates": len(candidate_schemas),
            "pre_ms": (t_enc - t0) * 1000,
            "enc_ms": (time.perf_counter() - t_enc) * 1000,
            "tool_scores": dict(choices),
            "temperature": self.temperature,
            # T3: same attribution as ``predict_tool`` so Part-2 and Part-3 can
            # never disagree about why H1 produced no distribution.
            "tool_scores_reason": self.last_tool_scores_reason,
        }
        if not choices:
            features["n_tool_anchors"] = 0
            features["no_tool_anchors"] = True
            return LeanResolveResult(
                hit=False,
                status="abstain",
                # T3: carry the cause in the reason itself; "no_tool_scores"
                # alone was indistinguishable across four different defects.
                abstain_reason=f"no_tool_scores:{self.last_tool_scores_reason}",
                error_reason=f"no_tool_scores:{self.last_tool_scores_reason}",
                latency_ms=(time.perf_counter() - t0) * 1000,
                features=features,
            )

        winner_name, winner_p = choices[0]
        winner = next((s for s in candidate_schemas if s.name == winner_name), candidate_schemas[0])

        # R0.4: decide how many calls to emit. The winner is always call 0. A
        # further call is admitted only if H1 gives its tool real probability --
        # both an absolute floor and a ratio against the winner -- so a confident
        # single call is never split in two by a rounding-level runner-up.
        admitted: List[Tuple[str, float]] = [(winner_name, float(winner_p))]
        for name, p in choices[1:]:
            if len(admitted) >= self.max_calls:
                break
            if p < self.call_min_prob or p < float(winner_p) * self.call_min_prob_ratio:
                break
            admitted.append((name, float(p)))

        step1_render_T = int(sum(
            1 for e in output.entries
            if getattr(e, "kind", None) == "bridge_text"
            and getattr(e, "tool", None) is not None
        ))
        encoded_bundle = (output, H, per_token, ctx_features)
        calls: List[LeanCallResult] = []
        first_res: Optional[LeanResolveResult] = None
        for call_index, (name, p) in enumerate(admitted):
            schema_i = next((s for s in candidate_schemas if s.name == name), None)
            if schema_i is None:
                continue
            if mode == "two_step":
                part = self._resolve(
                    schema_i,
                    utterance,
                    selected_recent,
                    now,
                    encoded_bundle=None,
                    context_schemas=[schema_i],
                    parity_spans=parity_spans,
                    protect_parity_spans=protect_parity_spans,
                )
            else:
                part = self._resolve(
                    schema_i,
                    utterance,
                    selected_recent,
                    now,
                    encoded_bundle=encoded_bundle,
                    parity_spans=parity_spans,
                    protect_parity_spans=protect_parity_spans,
                )
            if first_res is None:
                first_res = part
            calls.append(_call_from_result(part, call_index, tool_prob=p))
        if first_res is None:  # every admitted tool vanished -- impossible, but loud
            if mode == "two_step":
                first_res = self._resolve(
                    winner,
                    utterance,
                    selected_recent,
                    now,
                    encoded_bundle=None,
                    context_schemas=[winner],
                    parity_spans=parity_spans,
                    protect_parity_spans=protect_parity_spans,
                )
            else:
                first_res = self._resolve(
                    winner,
                    utterance,
                    selected_recent,
                    now,
                    encoded_bundle=encoded_bundle,
                    parity_spans=parity_spans,
                    protect_parity_spans=protect_parity_spans,
                )
            calls = [_call_from_result(first_res, 0, tool_prob=float(winner_p))]
        res = first_res

        # R5: latency must be ADDITIVE. ``_resolve`` starts its own clock and
        # already reports the sum of its own stages, so the ONLY thing to add here
        # is the work this frame owned: step-1 render/tokenize (``pre_ms``) and
        # step-1 encode (``enc_ms``). Adding ``perf_counter() - t0`` here would
        # charge the render and encode a second time.
        res.latency_ms = (
            float(res.latency_ms or 0.0)
            + float(features.get("pre_ms", 0.0) or 0.0)
            + float(features.get("enc_ms", 0.0) or 0.0)
        )
        step2_pre_ms = float(res.features.get("pre_ms", 0.0) or 0.0)
        step2_enc_ms = float(res.features.get("enc_ms", 0.0) or 0.0)
        step2_render_T = res.features.get("render_T")
        res.features.update(features)
        res.features["resolve_mode"] = mode
        if mode == "two_step":
            res.features["step1_pre_ms"] = float(features["pre_ms"])
            res.features["step1_enc_ms"] = float(features["enc_ms"])
            res.features["step1_render_T"] = step1_render_T
            res.features["step2_pre_ms"] = step2_pre_ms
            res.features["step2_enc_ms"] = step2_enc_ms
            res.features["step2_render_T"] = step2_render_T
            res.features["pre_ms"] = float(features["pre_ms"]) + step2_pre_ms
            res.features["enc_ms"] = float(features["enc_ms"]) + step2_enc_ms
        # Not every stage name exists in both frames; report the uncovered
        # remainder explicitly rather than letting it vanish into the total.
        res.features["stage_sum_ms"] = _stage_sum(res.features)
        res.features["unattributed_ms"] = float(max(0.0, res.latency_ms - res.features["stage_sum_ms"]))
        res.features["winner_prob"] = float(winner_p)
        res.features["n_calls"] = len(calls)
        res.features["call_probs"] = [round(float(p), 6) for _n, p in admitted[: len(calls)]]
        res.calls = calls
        return res

    def try_resolve(
        self,
        schema: ToolDefinition,
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Optional[Any] = None,
        raw_mode: Optional[bool] = None,
        context_schemas: Optional[Sequence[ToolDefinition]] = None,
        call_schemas: Optional[Sequence[ToolDefinition]] = None,
        parity_spans: Optional[Dict[str, Sequence[Any]]] = None,
        protect_parity_spans: bool = False,
    ) -> LeanResolveResult:
        """Resolve a single tool call.

        Args:
            schema: the tool whose parameters are scored and returned.
            context_schemas: the tools to RENDER into the prompt. Defaults to
                ``[schema]``, which is the oracle-tool setting. Passing
                ``sample.tools`` reproduces the training prompt exactly (every
                native tool present, ``T = 1 + len(native)``). Without this the
                eval prompt carried one ``<|tool|>`` block while training
                carried ``pack_tools``, so H1/H3 saw an anchor layout at eval
                time that they were never trained on (R0.2 / R1b).
            call_schemas: R0.4 oracle multi-call input. When given, ONE call is
                decoded per entry (skipping ``schema`` itself, which is call 0)
                and appended to ``calls``. ``schema``'s own result still
                populates ``tool_name``/``payload``, so single-call callers are
                unaffected.
            parity_spans: T1 candidate-parity hook. ``{param_name: [address,
                ...]}`` GT spans whose presence in the candidate set is reported
                in ``features["parity_hit"]``. An ``address`` is either
                ``(utt_rel_start, utt_rel_end, expect)`` — PREFERRED, because it
                is resolved against the render THIS call serves — or a legacy
                ``(char_start, char_end)`` pair, which is used verbatim and
                counted as ``features["parity_rel_fallback"]``. Dicts with the
                same keys are accepted. Evaluation-only; leave ``None`` in
                production so the mask builder takes its fastest path.
            protect_parity_spans: T2 switch. When True the same spans are also
                forced past a ``max_cands`` truncation, which is the parity fix
                under test. Keep it False when *measuring* the defect — with
                protection on, parity is perfect by construction.
        """
        res = self._resolve(
            schema, utterance, recent_context, now, context_schemas=context_schemas,
            parity_spans=parity_spans, protect_parity_spans=protect_parity_spans,
        )
        extra = [s for s in (call_schemas or ()) if s.name != schema.name]
        if not extra:
            return res
        render = list(context_schemas) if context_schemas else [schema, *extra]
        for other in extra:
            if not any(r.name == other.name for r in render):
                render = [*render, other]
            part = self._resolve(
                other, utterance, recent_context, now, context_schemas=render,
                parity_spans=parity_spans, protect_parity_spans=protect_parity_spans,
            )
            res.calls.append(_call_from_result(part, len(res.calls)))
        res.features["n_calls"] = len(res.calls)
        return res

    def _resolve(
        self,
        schema: ToolDefinition,
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]],
        now: Optional[Any],
        encoded_bundle: Optional[Tuple[SpanTemplateOutput, torch.Tensor, Sequence[Optional[Entry]], Dict[str, Any]]] = None,
        context_schemas: Optional[Sequence[ToolDefinition]] = None,
        parity_spans: Optional[Dict[str, Sequence[Any]]] = None,
        protect_parity_spans: bool = False,
    ) -> LeanResolveResult:
        # T1/T2 split, deliberately two switches:
        #   ``parity_spans`` alone      -> DIAGNOSIS. Report whether each GT span
        #                                  is inside the candidate set the model
        #                                  was actually given. Protection stays
        #                                  off, so the number is the real miss.
        #   ``protect_parity_spans``    -> FIX under test. Same spans are also
        #                                  forced past ``max_cands`` truncation.
        # Fusing them would make every diagnosis report a trivially perfect
        # parity rate, which is precisely the bug that section 3.3 describes.
        # NOTE: ``protected_spans`` is NOT computed here. Every span address must
        # first be mapped onto the render we are about to SERVE; only then can
        # protection and measurement agree. Computing it from the raw input would
        # protect whichever render the producer had in mind while the candidate
        # set came from this one — the exact skew the parity number was measuring.
        protected_spans: Optional[Dict[str, Sequence[Tuple[str, str]]]] = None
        # Normalised parity state, filled in both render branches below.
        parity_absolutes: Dict[str, List[Tuple[int, int]]] = {}
        parity_unresolvable: Dict[str, int] = {}
        parity_counters = {"rel_resolved": 0, "rel_unresolvable": 0, "rel_fallback": 0}
        # ``render_schemas`` is what actually goes into the prompt; ``schema`` is
        # only what we score. Keeping them separate is the whole point of R0.2.
        render_schemas: List[ToolDefinition] = list(context_schemas) if context_schemas else [schema]
        if not any(s.name == schema.name for s in render_schemas):
            # Never render a prompt that omits the tool we are about to score.
            render_schemas = [schema, *render_schemas]
        t0 = time.perf_counter()
        if self.model is None or self.tokenizer is None:
            return LeanResolveResult(
                hit=False,
                status="abstain",
                abstain_reason="no_model_or_tokenizer",
                error_reason="no_model_or_tokenizer",
            )

        if encoded_bundle is not None:
            output, H, per_token, ctx_features = encoded_bundle
            # The bundle's tokenization is the one that produced ``per_token``,
            # so rebuild the offsets from it rather than re-encoding: the
            # offsets are a pure function of ``output.text`` and the tokenizer,
            # and _RowCtx identity-checks the list it was built from.
            # R5: the stage clocks must describe THIS call, not the caller's.
            # Previously this branch set ``t_pre = t0`` and THEN immediately
            # overwrote ``t_mask`` before any work, so ``pre_ms`` was 0 and
            # ``mask_ms``/``enc_ms`` were attributed to the wrong stages. The
            # render and the encode both happened in ``try_resolve_candidates``,
            # so the honest report is: pre=0, enc=0, and mask = the work below.
            # Parity normalisation happens HERE, against the bundle's own render,
            # so the candidate membership check below is computed in the same
            # coordinate system the mask builder used.
            parity_absolutes, parity_unresolvable, parity_counters = (
                _absolutize_parity_spans(output, parity_spans or {})
            )
            if protect_parity_spans:
                protected_spans = parity_absolutes
            t_pre = time.perf_counter()
            # Recovering offsets by re-encoding would be a second full pass. The
            # bundle already carries the token count; derive the geometry from
            # the one encode the caller performed.
            offset_map = self.tokenizer(
                output.text, return_offsets_mapping=True, add_special_tokens=False
            )["offset_mapping"]
            cand_masks, _ctx = self._candidate_masks(
                output, output.text, [schema], token_offsets=offset_map,
                protected_spans=protected_spans,
            )
            t_mask = time.perf_counter()
            # In the bundle path the prompt was already rendered by
            # ``try_resolve_candidates``, so reuse ITS anchor count (R9).
            ctx_features = dict(ctx_features)
            ctx_features.setdefault("render_T", sum(
                1 for e in output.entries
                if getattr(e, "kind", None) == "bridge_text"
                and getattr(e, "tool", None) is not None
            ))
            # No encode happened here — it is carried by the bundle.
            t_enc = t_mask
        else:
            # ``eff_budget`` is reported, never silent: R2 was that the resolver
            # quietly halved ``context_budget_tokens`` so inference evicted rows
            # the configured budget said were affordable.
            eff_budget = self._residual_context_budget(render_schemas, utterance, now=now)
            selected_recent, ctx_features = select_recent_context(
                recent_context or [],
                render_schemas,
                k_recent=self.k_recent,
                context_budget_tokens=eff_budget,
                tokenizer=self.tokenizer,
            )
            ctx_features = dict(ctx_features)
            ctx_features["recent_budget_tokens"] = int(self.context_budget_tokens)
            ctx_features["recent_budget_effective"] = int(eff_budget)
            ctx_features["recent_budget_clamped"] = bool(eff_budget < int(self.context_budget_tokens))

            try:
                # Render EVERY tool: same grammar, same anchor count as training.
                output = build_input_multi(
                    [tooldef_to_template_tool(s) for s in render_schemas],
                    utterance,
                    recent_context=_to_recent_rows(selected_recent),
                    now=_to_date(now),
                )
                # Same normalisation as the bundle path, against THIS render.
                parity_absolutes, parity_unresolvable, parity_counters = (
                    _absolutize_parity_spans(output, parity_spans or {})
                )
                if protect_parity_spans:
                    protected_spans = parity_absolutes
                t_pre = time.perf_counter()
                # ONE tokenization: the same offsets feed both the legend mapping
                # and the candidate masks (R4). Previously this encoded the text
                # a second time inside _candidate_masks.
                ids, per_token, token_offsets = tokenize_legend(
                    output, self.tokenizer, max_len=self.max_seq_len
                )
                text = output.text
                cand_masks, _ctx = self._candidate_masks(
                    output, text, [schema], token_offsets=token_offsets,
                    protected_spans=protected_spans,
                )
                t_mask = time.perf_counter()
                H, _cls_h = self._encode(ids)
                t_enc = time.perf_counter()
                # R9: the anchor count actually rendered, so a T mismatch is
                # visible on every eval row instead of being inferred.
                ctx_features["render_T"] = int(sum(
                    1 for e in output.entries
                    if getattr(e, "kind", None) == "bridge_text"
                    and getattr(e, "tool", None) is not None
                ))
            except Exception as exc:
                reason = f"sanitize: {exc}" if isinstance(exc, SanitizeError) else f"render_or_encode_error: {exc}"
                req = [p.name for p in schema.parameters if p.required]
                opt = [p.name for p in schema.parameters if not p.required]
                return LeanResolveResult(
                    hit=False,
                    tool_name=schema.name,
                    status="abstain",
                    missing_required=req,
                    missing_optional=opt,
                    abstain_reason=reason,
                    error_reason=reason,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    features=dict(ctx_features),
                )

        # Run pointer head
        anchors, per_param_scores = self._score_parameters(output, H, per_token, cand_masks, schema=schema)
        t_heads = time.perf_counter()

        return self._finalize_param_resolve(
            schema=schema,
            output=output,
            render_schemas=render_schemas,
            cand_masks=cand_masks,
            _ctx=_ctx,
            anchors=anchors,
            per_param_scores=per_param_scores,
            parity_absolutes=parity_absolutes,
            parity_unresolvable=parity_unresolvable,
            parity_counters=parity_counters,
            ctx_features=ctx_features,
            t0=t0,
            t_pre=t_pre,
            t_mask=t_mask,
            t_enc=t_enc,
            t_heads=t_heads,
        )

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
            return _with_calls(LeanResolveResult(
                hit=False,
                tool_name=schema.name,
                status="abstain",
                missing_required=req,
                missing_optional=opt,
                abstain_reason=reason,
                error_reason=reason,
                latency_ms=_stage_sum(early_stages),
                features={**ctx_features, **early_stages},
            ))

        # H3 must only see the anchors of the tool being scored: a distractor's
        # ``<|param|> date`` anchor is not this schema's ``date`` slot (R3).
        if schema.parameters and len(render_schemas) > 1:
            ctx_features = dict(ctx_features)
            ctx_features["n_foreign_param_anchors"] = int(sum(
                1 for e in output.entries
                if getattr(e, "kind", None) == "param_anchor"
                and getattr(e, "tool", None) not in (None, schema.name)
            ))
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
                elem_choices = self.decoder.select_list_choices(
                    per_param_scores.get(p.name, [])
                )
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
                                char_span=(int(span0[0]), int(span0[1])) if span0 is not None else None,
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
                                payload[p.name] = p.default
                                payload_partial[p.name] = p.default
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
                        payload[p.name] = p.default
                        payload_partial[p.name] = p.default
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
            if (
                pr.source_type == "utterance"
                and pr.char_span is not None
                and pr.value is not None
            ):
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
        overall_conf = sum(conf_values) / len(conf_values) if conf_values else (1.0 if is_hit else 0.0)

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

        return _with_calls(LeanResolveResult(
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
        ))

    def _encode(self, ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(ids) > self.max_seq_len:
            raise SanitizeError("overflow", f"sequence {len(ids)} tokens > L_max={self.max_seq_len}")
        backbone = self.model.backbone if self.model is not None else self.encoder
        device = next(backbone.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            H = backbone(input_ids, attention_mask)
        if self.model is not None:
            head_p = next(
                (p for n, p in self.model.named_parameters() if not n.startswith(("encoder.", "backbone."))),
                None,
            )
            if head_p is not None and H.dtype != head_p.dtype:
                H = H.to(dtype=head_p.dtype)
        cls_h = H[:, 0]
        return H, cls_h

    @staticmethod
    def _mask_key(tool: Optional[str], param: str) -> str:
        """Qualified mask key. ``param`` alone collides across schemas (R3).

        Two tools may legitimately both declare ``query`` (or ``date``, ``id``).
        Keying by the bare parameter name let the LAST schema silently overwrite
        the first, so H3 scored schema A's anchor against schema B's candidate
        set — a wrong-tool span could win and be cast into A's payload.
        """
        return f"{tool}::{param}" if tool else str(param)

    def _candidate_masks(
        self,
        output: SpanTemplateOutput,
        text: str,
        schemas: Sequence[ToolDefinition],
        token_offsets: Optional[Sequence[Tuple[int, int]]] = None,
        protected_spans: Optional[Dict[str, Sequence[Tuple[str, str]]]] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], Any]:
        """Build candidate sets for every parameter of every rendered schema.

        Returns ``(masks, ctx)``. ``masks`` is keyed by ``tool::param`` so a
        shared parameter name across tools cannot collide, and ``ctx`` is the
        per-row :class:`_RowCtx` that every parameter reused — building it once
        here is what removes the K-fold rebuild of the token/entry indexes (R4).

        ``token_offsets`` must be the offsets from the SAME tokenization that
        produced ``output``; when omitted we fall back to a self-consistent local
        encode, but every in-resolver caller passes it.

        ``protected_spans`` is the candidate-parity instrumentation hook (T1):
        ``{mask_key: [(char_start, char_end), ...]}`` names GT spans that must
        survive a ``max_cands`` truncation. Without it, a parity experiment can
        only prove that recall is low, never that the *candidate set* was the
        reason — the GT span could have been dropped before scoring.
        """
        from spancall.model.masks import CandidateMaskBuilder, _RowCtx

        if token_offsets is None:
            enc = self.tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            token_offsets = list(enc["offset_mapping"])
        offsets = list(token_offsets)

        builder = CandidateMaskBuilder(
            max_seq_len=self.max_seq_len, max_span_width=self.max_span_width
        )
        builder.pack_fill = self.candidate_pack_fill
        entries = output.entries
        max_tok = builder._effective_max_seq_len(offsets)
        ctx = _RowCtx.for_row(entries, offsets, max_tok)

        masks: Dict[str, Dict[str, Any]] = {}
        # Identical parameter signatures across tools produce identical masks, so
        # build once and alias. Keeps the qualified keys without paying twice.
        built: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for schema in schemas:
            for p in schema.parameters:
                # Accept BOTH key forms. ``try_resolve`` documents
                # ``{param_name: spans}`` (that is what the eval harness builds
                # from a sample's ``target_spans``), while the resolver's own
                # internal key is ``tool::param`` (R3: a distractor schema may
                # share a parameter name). Looking up only the qualified key
                # made protection a silent no-op for every caller that followed
                # the documented contract -- the T2 "fix" did nothing at all,
                # and the experiment would have reported "fix has no effect".
                _p_spans = ()
                if protected_spans:
                    _p_spans = (
                        protected_spans.get(self._mask_key(schema.name, p.name))
                        or protected_spans.get(p.name)
                        or ()
                    )
                sig = (
                    p.name,
                    p.param_type,
                    tuple(p.enum) if p.enum else None,
                    p.entity_class,
                    # A protected set changes the retained candidates, so masks
                    # with different protection must not alias.
                    tuple(_p_spans) if protected_spans else None,
                )
                m = built.get(sig)
                if m is None:
                    builder.pack_protected = self._protected_token_spans(
                        ctx, entries, offsets, protected_spans,
                        self._mask_key(schema.name, p.name), p.name,
                    )
                    m = builder.build_param_masks(
                        p, entries, offsets, text, ctx=ctx, max_cands=self.max_cands
                    )
                    built[sig] = m
                masks[self._mask_key(schema.name, p.name)] = m
        builder.pack_protected = None
        return masks, ctx

    @staticmethod
    def _protected_token_spans(
        ctx: Any,
        entries: Sequence[Any],
        offsets: Sequence[Tuple[int, int]],
        protected_spans: Optional[Dict[str, Sequence[Tuple[str, str]]]],
        mask_key: str,
        param_name: Optional[str] = None,
    ) -> Optional[set]:
        """Map GT char spans to token pairs so ``_pack`` can protect them (T1).

        Returns ``None`` when nothing is protected for this mask, which keeps
        the fast path allocation-free for the normal (non-instrumented) case.
        A char span that does not snap onto token boundaries protects nothing:
        the pointer head could never have scored it anyway.

        ``spans`` is resolved from the qualified ``mask_key`` first and the bare
        ``param_name`` second: the public contract for ``try_resolve`` is
        ``{param_name: spans}``, so accepting only ``tool::param`` silently
        disabled protection for every documented caller (T2 was a no-op).
        """
        if not protected_spans:
            return None
        spans = protected_spans.get(mask_key) or (
            protected_spans.get(param_name) if param_name else None
        ) or ()
        if not spans:
            return None
        out: set = set()
        for cs, ce in spans:
            snapped = ctx.snap_char_range(int(cs), int(ce))
            if snapped is not None:
                out.add((int(snapped[0]), int(snapped[1])))
        return out or None

    def _score_parameters(
        self,
        output: SpanTemplateOutput,
        H: torch.Tensor,
        per_token: Sequence[Optional[Entry]],
        cand_masks: Dict[str, Dict[str, Any]],
        schema: Optional[ToolDefinition] = None,
    ) -> Tuple[List[Tuple[str, int]], Dict[str, List[Tuple[Any, float]]]]:
        anchors: List[Tuple[str, int]] = []
        # ``anchor_keys[k]`` mirrors ``anchors[k]`` with the qualified mask key so
        # a distractor tool that shares a parameter name can never supply this
        # schema's candidate set (R3).
        anchor_keys: List[str] = []
        for i, e in enumerate(per_token):
            if e is not None and e.kind == "param_anchor" and e.value != "<|none|>":
                # Anchor ownership: prefer the entry's own tool tag; when the
                # legend is untagged, fall back to the schema we were asked for.
                owner = e.tool if e.tool is not None else (schema.name if schema else None)
                if schema is not None and owner is not None and owner != schema.name:
                    continue
                anchors.append((str(e.text or ""), i))
                anchor_keys.append(self._mask_key(owner, str(e.text or "")))

        param_names = [a[0] for a in anchors]
        device = H.device
        B, _L, _d = H.shape
        K = len(anchors)
        per_param_scores: Dict[str, List[Tuple[Any, float]]] = {
            p.name: [] for p in (schema.parameters if schema else ())
        }
        for n in param_names:
            per_param_scores.setdefault(n, [])
        if K == 0 or self.model is None or self.model.pointer_head is None:
            return anchors, per_param_scores

        max_tok_idx = max(H.size(1) - 1, 0)
        param_pos = torch.tensor([[a[1] for a in anchors]], dtype=torch.long, device=device).clamp(min=0, max=max_tok_idx)
        param_h = H.gather(1, param_pos.unsqueeze(-1).expand(-1, -1, H.size(-1)))

        starts_rows: List[List[int]] = []
        ends_rows: List[List[int]] = []
        for key in anchor_keys:
            m = cand_masks.get(key)
            starts_rows.append([a for a, _ in m["cand_index"]] if m else [])
            ends_rows.append([b for _, b in m["cand_index"]] if m else [])
        C = max((len(r) for r in starts_rows), default=0)

        if C == 0:
            return anchors, per_param_scores

        starts = torch.full((B, K, C), -1, dtype=torch.long, device=device)
        ends = torch.full((B, K, C), -1, dtype=torch.long, device=device)
        for k in range(K):
            if starts_rows[k]:
                starts[0, k, : len(starts_rows[k])] = torch.tensor(starts_rows[k], dtype=torch.long, device=device)
                ends[0, k, : len(ends_rows[k])] = torch.tensor(ends_rows[k], dtype=torch.long, device=device)

        with torch.no_grad():
            res = self.model.pointer_head(param_h, H, candidate_masks={"starts": starts, "ends": ends})
            span_logits = res["span_logits"]  # (1, K, C)

        for k, name in enumerate(param_names):
            m = cand_masks.get(anchor_keys[k])
            if not m or not m["candidates"]:
                continue
            cands = m["candidates"]
            n_cands = len(cands)
            raw_logits = span_logits[0, k, :n_cands]
            temp = max(self.temperature, 1e-6)
            probs = torch.softmax(raw_logits / temp, dim=-1)
            if torch.isnan(probs).any():
                probs = torch.zeros_like(probs)
            per_param_scores[name] = [
                (cands[ci], float(probs[ci].detach().item())) for ci in range(n_cands)
            ]

        return anchors, per_param_scores

    def _tool_scores(
        self,
        output: SpanTemplateOutput,
        H: torch.Tensor,
        per_token: Sequence[Optional[Entry]],
    ) -> List[Tuple[str, float]]:
        """H1 softmax scores over ``<|tool|>`` anchors (bridge_text with e.tool != None), descending.

        T3: an empty return used to be indistinguishable from a real H1 result of
        "no anchors", so an eval row with ``tool_scores == []`` looked like a
        model outcome when it was actually a *serve-side* failure. The concrete
        trigger is now recorded in ``self.last_tool_scores_reason`` and surfaced
        by every caller, so "0 scores" can be attributed instead of guessed at.
        """
        self.last_tool_scores_reason = "ok"
        if self.model is None:
            self.last_tool_scores_reason = "no_model"
            return []
        _head = self.model.tool_head
        if _head is None:
            self.last_tool_scores_reason = "no_tool_head"
            return []

        positions = [
            i
            for i, e in enumerate(per_token)
            if e is not None and e.kind == "bridge_text" and e.tool is not None
        ]
        if not positions:
            # The rendered prompt carries no ``<|tool|>`` bridge anchor at all.
            # Either the template omitted it or tokenization dropped the owning
            # entry — both are layout defects, never a model abstention.
            self.last_tool_scores_reason = "no_tool_anchors"
            return []
        n_rendered = sum(
            1 for e in output.entries
            if getattr(e, "kind", None) == "bridge_text" and getattr(e, "tool", None) is not None
        )
        if len(positions) != n_rendered:
            # Tokens were lost between parse and tokenize. Recorded, not raised:
            # the surviving anchors still produce a usable distribution, but the
            # mismatch must be visible in eval instead of silently shrinking T.
            self.last_tool_scores_reason = f"anchor_loss:{len(positions)}of{n_rendered}"

        device = H.device
        max_tok_idx = max(H.size(1) - 1, 0)
        pos_t = torch.tensor([positions], dtype=torch.long, device=device).clamp(min=0, max=max_tok_idx)
        tool_h = H.gather(1, pos_t.unsqueeze(-1).expand(-1, -1, H.size(-1)))
        cls_h = H[:, 0]

        with torch.no_grad():
            tl = _head(tool_h, cls_h)  # (1, n_tools)
            tp = torch.softmax(tl / max(self.temperature, 1e-6), dim=-1)

        names = [t.name for t in output.tools]
        if int(tp.size(-1)) != len(names):
            # H1's class count must equal the rendered tool count; a mismatch
            # means the head was trained/loaded against a different tool layout.
            self.last_tool_scores_reason = f"class_mismatch:{int(tp.size(-1))}vs{len(names)}"
        choices = [
            (names[i] if i < len(names) else f"tool{i}", float(tp[0, i].detach().item()))
            for i in range(tp.size(-1))
        ]
        choices.sort(key=lambda c: c[1], reverse=True)
        return choices

    @staticmethod
    def _param_margins(
        per_param_scores: Dict[str, List[Tuple[Any, float]]],
        param_names: Sequence[str],
    ) -> Dict[str, float]:
        """Per-parameter margin = p_top - p_second after R4 value aggregation."""
        margins: Dict[str, float] = {}
        for name in param_names:
            entries = per_param_scores.get(name) or []
            if not entries:
                margins[name] = 0.0
                continue
            raw = [max(float(s), 0.0) for _, s in entries]
            total = sum(raw)
            if total <= 0:
                margins[name] = 0.0
                continue
            probs = [r / total for r in raw]
            groups: Dict[str, float] = {}
            for (cand, _score), prob in zip(entries, probs):
                value = getattr(cand, "canon_value", None)
                groups[_groupkey(value)] = groups.get(_groupkey(value), 0.0) + prob
            ranked = sorted(groups.values(), reverse=True)
            margins[name] = ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0)
        return margins

    # ------------------------------------------------------------------ #
    # Batched & Parallel Evaluation Inference (v3.1)
    # ------------------------------------------------------------------ #

    def _run_encoded_batches(
        self,
        prepared: Sequence[Tuple[int, List[int]]],
        on_encoded: Any,
        batch_size: int = 32,
        max_tokens_per_batch: int = 65536,
    ) -> None:
        """Length-sort, pad, and batch-encode ``(orig_idx, ids)`` items on the backbone.

        ``on_encoded(orig_idx, H_k, enc_ms)`` fires once per item with THAT item's
        amortised share of the batch forward (``forward_ms / rows_in_batch``).
        Every prep finishes before the first forward runs, so a callback that
        times itself with ``perf_counter() - t0`` measures its own queue wait plus
        the whole batch rather than its own cost — an error that grows linearly
        with the number of rows sharing the batch. The amortised share is the only
        honest per-row encode cost a padded batched forward can offer.
        """
        if not prepared or self.model is None:
            return
        backbone = self.model.backbone if self.model is not None else self.encoder
        device = next(backbone.parameters()).device
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0
        head_p = next(
            (p for n, p in self.model.named_parameters() if not n.startswith(("encoder.", "backbone."))),
            None,
        )
        head_dtype = head_p.dtype if head_p is not None else None

        ordered = sorted(prepared, key=lambda x: len(x[1]))
        bs = max(1, int(batch_size))
        tok_cap = max(int(max_tokens_per_batch), self.max_seq_len)

        batches: List[List[Tuple[int, List[int]]]] = []
        cur: List[Tuple[int, List[int]]] = []
        cur_max = 0
        for item in ordered:
            L = len(item[1])
            new_max = max(cur_max, L)
            if cur and (len(cur) >= bs or (len(cur) + 1) * new_max > tok_cap):
                batches.append(cur)
                cur = [item]
                cur_max = L
            else:
                cur.append(item)
                cur_max = new_max
        if cur:
            batches.append(cur)

        use_bf16 = str(device).startswith("cuda") and torch.cuda.is_available()
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else nullcontext()
        )
        with torch.inference_mode():
            for grp in batches:
                max_l = max(len(ids) for _, ids in grp)
                B = len(grp)
                pad_v = int(pad_id)
                id_rows = [ids + [pad_v] * (max_l - len(ids)) for _, ids in grp]
                mask_rows = [[1] * len(ids) + [0] * (max_l - len(ids)) for _, ids in grp]
                input_ids = torch.tensor(id_rows, dtype=torch.long).to(device, non_blocking=True)
                attn_mask = torch.tensor(mask_rows, dtype=torch.long).to(device, non_blocking=True)
                t_fwd_0 = time.perf_counter()
                with amp_ctx:
                    H_batch = backbone(input_ids, attn_mask)
                if head_dtype is not None and H_batch.dtype != head_dtype:
                    H_batch = H_batch.to(dtype=head_dtype)
                enc_ms_share = (time.perf_counter() - t_fwd_0) * 1000.0 / float(B)
                for b_i, (orig_idx, ids) in enumerate(grp):
                    on_encoded(orig_idx, H_batch[b_i : b_i + 1, : len(ids)], enc_ms_share)

    def predict_tools_batch(
        self,
        items: Sequence[Tuple[List[ToolDefinition], str, Optional[List[Dict[str, Any]]], Optional[Any]]],
        *,
        batch_size: int = 32,
        num_workers: int = 4,
    ) -> List[Dict[str, Any]]:
        """Batched equivalent of :meth:`predict_tool` with parallel CPU prep."""
        n = len(items)
        results: List[Optional[Dict[str, Any]]] = [None] * n

        to_prep: List[Tuple[int, List[ToolDefinition], str, Optional[List[Dict[str, Any]]], Optional[Any]]] = []
        for idx, (cands, utt, rc, now) in enumerate(items):
            if not cands:
                results[idx] = {
                    "tool_name": None, "tool_idx": -1, "tool_prob": 0.0, "tool_margin": 0.0,
                    "tool_scores": [], "gated_hit": False, "abstain_reason": "no_candidates",
                }
            elif len(cands) == 1:
                results[idx] = {
                    "tool_name": cands[0].name, "tool_idx": 0, "tool_prob": 1.0, "tool_margin": 1.0,
                    "tool_scores": [(cands[0].name, 1.0)], "gated_hit": True, "abstain_reason": None,
                }
            elif self.model is None:
                results[idx] = {
                    "tool_name": None, "tool_idx": -1, "tool_prob": 0.0, "tool_margin": 0.0,
                    "tool_scores": [], "gated_hit": False, "abstain_reason": "no_model_loaded",
                }
            else:
                to_prep.append((idx, cands, utt, rc, now))

        if not to_prep:
            return [r for r in results if r is not None]

        eff_budget = min(self.context_budget_tokens, max(64, self.max_seq_len // 2))

        def _prep_one(arg: Tuple[int, List[ToolDefinition], str, Optional[List[Dict[str, Any]]], Optional[Any]]):
            idx, cands, utt, rc, now = arg
            selected_recent, _ = select_recent_context(
                rc or [], cands, k_recent=self.k_recent,
                context_budget_tokens=eff_budget, tokenizer=self.tokenizer,
            )
            try:
                output = build_input_multi(
                    [tooldef_to_template_tool(s) for s in cands],
                    utt, recent_context=_to_recent_rows(selected_recent), now=_to_date(now),
                )
                ids, per_token = tokenize_offset_mapping(output, self.tokenizer, max_len=self.max_seq_len)
                if len(ids) > self.max_seq_len:
                    raise SanitizeError("overflow", f"sequence {len(ids)} tokens > L_max={self.max_seq_len}")
                return idx, cands, output, ids, per_token, None
            except SanitizeError as exc:
                return idx, cands, None, None, None, str(exc)

        if num_workers > 1 and len(to_prep) > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                prepped = list(pool.map(_prep_one, to_prep))
        else:
            prepped = [_prep_one(x) for x in to_prep]

        enc_queue: List[Tuple[int, List[int]]] = []
        meta_by_idx: Dict[int, Tuple[List[ToolDefinition], SpanTemplateOutput, Sequence[Optional[Entry]]]] = {}
        for idx, cands, output, ids, per_token, err in prepped:
            if err is not None or ids is None or output is None or per_token is None:
                results[idx] = {
                    "tool_name": None, "tool_idx": -1, "tool_prob": 0.0, "tool_margin": 0.0,
                    "tool_scores": [], "gated_hit": False, "abstain_reason": f"sanitize: {err}",
                    "tool_scores_reason": "sanitize_error",
                }
            else:
                meta_by_idx[idx] = (cands, output, per_token)
                enc_queue.append((idx, ids))

        def _on_enc(idx: int, H_k: torch.Tensor, enc_ms: float) -> None:
            cands, output, per_token = meta_by_idx[idx]
            choices = self._tool_scores(output, H_k, per_token)
            if not choices:
                results[idx] = {
                    "tool_name": None, "tool_idx": -1, "tool_prob": 0.0, "tool_margin": 0.0,
                    "tool_scores": [], "gated_hit": False,
                    "abstain_reason": f"no_tool_scores:{self.last_tool_scores_reason}",
                    "tool_scores_reason": self.last_tool_scores_reason,
                    "enc_ms": float(enc_ms),
                }
                return
            winner_name, winner_p = choices[0]
            margin = winner_p - (choices[1][1] if len(choices) > 1 else 0.0)
            winner_idx = next((i for i, s in enumerate(cands) if s.name == winner_name), 0)
            results[idx] = {
                "tool_name": winner_name, "tool_idx": winner_idx,
                "tool_prob": float(winner_p), "tool_margin": float(margin),
                "tool_scores": choices, "gated_hit": True,
                "abstain_reason": None,
                "tool_scores_reason": self.last_tool_scores_reason,
                "enc_ms": float(enc_ms),
            }

        self._run_encoded_batches(enc_queue, _on_enc, batch_size=batch_size)
        return [r for r in results if r is not None]

    def _prep_step2_item(
        self,
        key: Any,
        schema: ToolDefinition,
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]],
        now: Optional[Any],
        context_schemas: Optional[Sequence[ToolDefinition]],
        parity_spans: Optional[Dict[str, Sequence[Any]]],
        protect_parity_spans: bool,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        render_schemas: List[ToolDefinition] = list(context_schemas) if context_schemas else [schema]
        if not any(s.name == schema.name for s in render_schemas):
            render_schemas = [schema, *render_schemas]
        eff_budget = min(self.context_budget_tokens, max(64, self.max_seq_len // 2))
        selected_recent, ctx_features = select_recent_context(
            recent_context or [], render_schemas, k_recent=self.k_recent,
            context_budget_tokens=eff_budget, tokenizer=self.tokenizer,
        )
        ctx_features = dict(ctx_features)
        ctx_features["recent_budget_tokens"] = int(self.context_budget_tokens)
        ctx_features["recent_budget_effective"] = int(eff_budget)
        ctx_features["recent_budget_clamped"] = bool(eff_budget < int(self.context_budget_tokens))
        try:
            output = build_input_multi(
                [tooldef_to_template_tool(s) for s in render_schemas],
                utterance, recent_context=_to_recent_rows(selected_recent), now=_to_date(now),
            )
            parity_absolutes, parity_unresolvable, parity_counters = (
                _absolutize_parity_spans(output, parity_spans or {})
            )
            protected_spans = parity_absolutes if protect_parity_spans else None
            t_pre = time.perf_counter()
            ids, per_token, token_offsets = tokenize_legend(
                output, self.tokenizer, max_len=self.max_seq_len
            )
            if len(ids) > self.max_seq_len:
                raise SanitizeError("overflow", f"sequence {len(ids)} tokens > L_max={self.max_seq_len}")
            cand_masks, _ctx = self._candidate_masks(
                output, output.text, [schema], token_offsets=token_offsets,
                protected_spans=protected_spans,
            )
            t_mask = time.perf_counter()
            ctx_features["render_T"] = int(sum(
                1 for e in output.entries
                if getattr(e, "kind", None) == "bridge_text" and getattr(e, "tool", None) is not None
            ))
            return {
                "key": key, "ok": True, "schema": schema, "output": output,
                "render_schemas": render_schemas, "ids": ids, "per_token": per_token,
                "cand_masks": cand_masks, "_ctx": _ctx,
                "parity_absolutes": parity_absolutes, "parity_unresolvable": parity_unresolvable,
                "parity_counters": parity_counters, "ctx_features": ctx_features,
                "t0": t0, "t_pre": t_pre, "t_mask": t_mask,
            }
        except Exception as exc:
            reason = f"sanitize: {exc}" if isinstance(exc, SanitizeError) else f"render_or_encode_error: {exc}"
            req = [p.name for p in schema.parameters if p.required]
            opt = [p.name for p in schema.parameters if not p.required]
            return {
                "key": key, "ok": False,
                "result": LeanResolveResult(
                    hit=False, tool_name=schema.name, status="abstain",
                    missing_required=req, missing_optional=opt,
                    abstain_reason=reason, error_reason=reason,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    features=dict(ctx_features),
                ),
            }

    def resolve_oracle_batch(
        self,
        items: Sequence[Dict[str, Any]],
        *,
        batch_size: int = 32,
        num_workers: int = 4,
        max_tokens_per_batch: int = 65536,
        protect_parity_spans: bool = False,
    ) -> List[LeanResolveResult]:
        """Batched equivalent of :meth:`try_resolve` (Step 2 oracle-tool eval)."""
        n = len(items)
        results: List[Optional[LeanResolveResult]] = [None] * n
        if self.model is None or self.tokenizer is None:
            return [
                LeanResolveResult(
                    hit=False, status="abstain",
                    abstain_reason="no_model_or_tokenizer", error_reason="no_model_or_tokenizer",
                )
                for _ in range(n)
            ]

        def _prep_idx(idx: int) -> Dict[str, Any]:
            it = items[idx]
            return self._prep_step2_item(
                idx, it["schema"], it["utterance"], it.get("recent_context"),
                it.get("now"), it.get("context_schemas"), it.get("parity_spans"),
                protect_parity_spans,
            )

        eff_workers = min(max(int(num_workers), 1), 4)
        if eff_workers > 1 and n > 1:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                prepped = list(pool.map(_prep_idx, range(n)))
        else:
            prepped = [_prep_idx(i) for i in range(n)]

        enc_queue: List[Tuple[int, List[int]]] = []
        meta_by_idx: Dict[int, Dict[str, Any]] = {}
        for rec in prepped:
            idx = rec["key"]
            if not rec["ok"]:
                results[idx] = rec["result"]
            else:
                meta_by_idx[idx] = rec
                enc_queue.append((idx, rec["ids"]))

        def _on_enc(idx: int, H_k: torch.Tensor, enc_ms: float) -> None:
            rec = meta_by_idx[idx]
            t_enc = time.perf_counter()
            anchors, per_param_scores = self._score_parameters(
                rec["output"], H_k, rec["per_token"], rec["cand_masks"], schema=rec["schema"]
            )
            t_heads = time.perf_counter()
            results[idx] = self._finalize_param_resolve(
                schema=rec["schema"], output=rec["output"], render_schemas=rec["render_schemas"],
                cand_masks=rec["cand_masks"], _ctx=rec["_ctx"],
                anchors=anchors, per_param_scores=per_param_scores,
                parity_absolutes=rec["parity_absolutes"], parity_unresolvable=rec["parity_unresolvable"],
                parity_counters=rec["parity_counters"], ctx_features=rec["ctx_features"],
                t0=rec["t0"], t_pre=rec["t_pre"], t_mask=rec["t_mask"],
                t_enc=t_enc, t_heads=t_heads, enc_ms=enc_ms,
            )

        self._run_encoded_batches(
            enc_queue, _on_enc, batch_size=batch_size, max_tokens_per_batch=max_tokens_per_batch
        )
        return [r for r in results if r is not None]

    def resolve_candidates_batch(
        self,
        items: Sequence[Dict[str, Any]],
        *,
        batch_size: int = 32,
        num_workers: int = 4,
        max_tokens_per_batch: int = 65536,
        protect_parity_spans: bool = False,
    ) -> List[LeanResolveResult]:
        """Batched ``two_step`` E2E resolution across a list of candidate-tool samples."""
        n = len(items)
        results: List[Optional[LeanResolveResult]] = [None] * n

        if self.model is None or self.tokenizer is None:
            return [
                LeanResolveResult(
                    hit=False, status="abstain",
                    abstain_reason="no_model_or_tokenizer", error_reason="no_model_or_tokenizer",
                )
                for _ in range(n)
            ]

        # Phase 1: Step-1 tool selection for multi-tool rows (len(candidate_schemas) >= 2)
        eff_budget = min(self.context_budget_tokens, max(64, self.max_seq_len // 2))
        step1_indices: List[int] = []
        single_indices: List[int] = []
        for idx, it in enumerate(items):
            cands = it.get("candidate_schemas") or []
            if not cands:
                results[idx] = LeanResolveResult(
                    hit=False, status="abstain", abstain_reason="no_candidates",
                    error_reason="no_candidates",
                    features={"n_candidates": 0, "empty_candidates": True, "resolve_mode": "two_step"},
                )
            elif len(cands) == 1:
                single_indices.append(idx)
            else:
                step1_indices.append(idx)

        def _prep_s1(idx: int):
            it = items[idx]
            cands = it["candidate_schemas"]
            t0 = time.perf_counter()
            selected_recent, ctx_features = select_recent_context(
                it.get("recent_context") or [], cands, k_recent=self.k_recent,
                context_budget_tokens=eff_budget, tokenizer=self.tokenizer,
            )
            try:
                output = build_input_multi(
                    [tooldef_to_template_tool(s) for s in cands],
                    it["utterance"], recent_context=_to_recent_rows(selected_recent),
                    now=_to_date(it.get("now")),
                )
                ids, per_token = tokenize_offset_mapping(output, self.tokenizer, max_len=self.max_seq_len)
                if len(ids) > self.max_seq_len:
                    raise SanitizeError("overflow", f"sequence {len(ids)} tokens > L_max={self.max_seq_len}")
                return idx, output, ids, per_token, ctx_features, selected_recent, t0, time.perf_counter(), None
            except Exception as exc:
                reason = f"sanitize: {exc}" if isinstance(exc, SanitizeError) else f"pre_error: {exc}"
                return idx, None, None, None, ctx_features, selected_recent, t0, time.perf_counter(), reason

        step1_meta: Dict[int, Dict[str, Any]] = {}
        step1_admitted: Dict[int, List[Tuple[str, float]]] = {}
        eff_workers = min(max(int(num_workers), 1), 4)
        if step1_indices:
            if eff_workers > 1 and len(step1_indices) > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    s1_prepped = list(pool.map(_prep_s1, step1_indices))
            else:
                s1_prepped = [_prep_s1(i) for i in step1_indices]

            s1_queue: List[Tuple[int, List[int]]] = []
            for idx, output, ids, per_token, ctx_f, sel_rc, t0, t_pre_end, err in s1_prepped:
                if err is not None or ids is None or output is None or per_token is None:
                    results[idx] = LeanResolveResult(
                        hit=False, status="abstain", abstain_reason=err, error_reason=err,
                        latency_ms=(t_pre_end - t0) * 1000,
                        features={**ctx_f},
                    )
                else:
                    step1_meta[idx] = {
                        "output": output, "per_token": per_token, "ctx_f": ctx_f,
                        "selected_recent": sel_rc, "t0": t0, "pre_ms": (t_pre_end - t0) * 1000,
                    }
                    s1_queue.append((idx, ids))

            def _on_s1_enc(idx: int, H_k: torch.Tensor, enc_ms: float) -> None:
                m = step1_meta[idx]
                t_score_0 = time.perf_counter()
                choices = self._tool_scores(m["output"], H_k, m["per_token"])
                # Step 1 owns three stages: its own render/tokenize (``pre_ms``,
                # measured in the worker), its amortised share of the batch
                # forward (``enc_ms``, handed in by the batcher), and H1 scoring
                # here (``heads_ms``). Previously the scoring time was mislabelled
                # ``enc_ms`` while the real forward was never counted at all, so
                # step 1 looked free to encode and expensive to score.
                heads_ms = (time.perf_counter() - t_score_0) * 1000
                s1_stages = {
                    "pre_ms": float(m["pre_ms"]),
                    "mask_ms": 0.0,
                    "enc_ms": float(enc_ms),
                    "heads_ms": heads_ms,
                    "decode_ms": 0.0,
                    "post_ms": 0.0,
                }
                cands = items[idx]["candidate_schemas"]
                feats = {
                    **m["ctx_f"],
                    "n_candidates": len(cands),
                    **s1_stages,
                    "tool_scores": dict(choices),
                    "temperature": self.temperature,
                    "tool_scores_reason": self.last_tool_scores_reason,
                }
                if not choices:
                    feats["n_tool_anchors"] = 0
                    feats["no_tool_anchors"] = True
                    results[idx] = LeanResolveResult(
                        hit=False, status="abstain",
                        abstain_reason=f"no_tool_scores:{self.last_tool_scores_reason}",
                        error_reason=f"no_tool_scores:{self.last_tool_scores_reason}",
                        latency_ms=_stage_sum(s1_stages),
                        features=feats,
                    )
                    return
                winner_name, winner_p = choices[0]
                admitted: List[Tuple[str, float]] = [(winner_name, float(winner_p))]
                for name, p in choices[1:]:
                    if len(admitted) >= self.max_calls:
                        break
                    if p < self.call_min_prob or p < float(winner_p) * self.call_min_prob_ratio:
                        break
                    admitted.append((name, float(p)))
                m["step1_features"] = feats
                m["step1_render_T"] = int(sum(
                    1 for e in m["output"].entries
                    if getattr(e, "kind", None) == "bridge_text" and getattr(e, "tool", None) is not None
                ))
                m["admitted"] = admitted
                step1_admitted[idx] = admitted

            self._run_encoded_batches(
                s1_queue, _on_s1_enc, batch_size=batch_size, max_tokens_per_batch=max_tokens_per_batch
            )

        # Phase 2: Step-2 param extraction (T=1) for single-tool & admitted calls
        s2_jobs: List[Tuple[int, int, ToolDefinition, float]] = []
        for idx in single_indices:
            s2_jobs.append((idx, 0, items[idx]["candidate_schemas"][0], 1.0))
        for idx, admitted in step1_admitted.items():
            cands = items[idx]["candidate_schemas"]
            for ci, (name, p) in enumerate(admitted):
                schema_i = next((s for s in cands if s.name == name), None)
                if schema_i is not None:
                    s2_jobs.append((idx, ci, schema_i, p))

        def _prep_s2(job: Tuple[int, int, ToolDefinition, float]) -> Dict[str, Any]:
            idx, ci, schema_i, p = job
            it = items[idx]
            rc = step1_meta[idx]["selected_recent"] if idx in step1_meta else it.get("recent_context")
            rec = self._prep_step2_item(
                (idx, ci), schema_i, it["utterance"], rc, it.get("now"),
                [schema_i], it.get("parity_spans"), protect_parity_spans,
            )
            rec["tool_prob"] = p
            return rec

        s2_results: Dict[Tuple[int, int], LeanResolveResult] = {}
        if s2_jobs:
            if eff_workers > 1 and len(s2_jobs) > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    s2_prepped = list(pool.map(_prep_s2, s2_jobs))
            else:
                s2_prepped = [_prep_s2(j) for j in s2_jobs]

            s2_queue: List[Tuple[Tuple[int, int], List[int]]] = []
            s2_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for rec in s2_prepped:
                k = rec["key"]
                if not rec["ok"]:
                    s2_results[k] = rec["result"]
                else:
                    s2_meta[k] = rec
                    s2_queue.append((k, rec["ids"]))

            def _on_s2_enc(k: Tuple[int, int], H_k: torch.Tensor, enc_ms: float) -> None:
                rec = s2_meta[k]
                t_enc = time.perf_counter()
                anchors, per_param_scores = self._score_parameters(
                    rec["output"], H_k, rec["per_token"], rec["cand_masks"], schema=rec["schema"]
                )
                t_heads = time.perf_counter()
                s2_results[k] = self._finalize_param_resolve(
                    schema=rec["schema"], output=rec["output"], render_schemas=rec["render_schemas"],
                    cand_masks=rec["cand_masks"], _ctx=rec["_ctx"],
                    anchors=anchors, per_param_scores=per_param_scores,
                    parity_absolutes=rec["parity_absolutes"], parity_unresolvable=rec["parity_unresolvable"],
                    parity_counters=rec["parity_counters"], ctx_features=rec["ctx_features"],
                    t0=rec["t0"], t_pre=rec["t_pre"], t_mask=rec["t_mask"],
                    t_enc=t_enc, t_heads=t_heads, enc_ms=enc_ms,
                )

            self._run_encoded_batches(
                s2_queue, _on_s2_enc, batch_size=batch_size, max_tokens_per_batch=max_tokens_per_batch
            )

        for idx in single_indices:
            res = s2_results[(idx, 0)]
            res.features["resolve_mode"] = "two_step"
            results[idx] = res

        for idx, admitted in step1_admitted.items():
            m = step1_meta[idx]
            s1_feats = m["step1_features"]
            calls: List[LeanCallResult] = []
            first_res: Optional[LeanResolveResult] = None
            for ci, (_name, p) in enumerate(admitted):
                part = s2_results.get((idx, ci))
                if part is None:
                    continue
                if first_res is None:
                    first_res = part
                calls.append(_call_from_result(part, ci, tool_prob=p))
            if first_res is None:
                continue
            res = first_res
            # Two-step cost = step 1 + step 2, every stage added. The old merge
            # only added step-1 ``pre_ms`` and ``enc_ms`` — and step-1 ``enc_ms``
            # was really its head-scoring time, so the step-1 forward was never
            # charged anywhere. Each stage is now summed under its own name so the
            # total stays the honest per-row cost.
            s2_stages = {k: float(res.features.get(k, 0.0) or 0.0) for k in LATENCY_STAGE_KEYS}
            s1_stages = {k: float(s1_feats.get(k, 0.0) or 0.0) for k in LATENCY_STAGE_KEYS}
            merged_stages = {k: s1_stages[k] + s2_stages[k] for k in LATENCY_STAGE_KEYS}
            step2_render_T = res.features.get("render_T")
            res.features.update(s1_feats)
            res.features["resolve_mode"] = "two_step"
            res.features["step1_pre_ms"] = s1_stages["pre_ms"]
            res.features["step1_enc_ms"] = s1_stages["enc_ms"]
            res.features["step1_heads_ms"] = s1_stages["heads_ms"]
            res.features["step1_render_T"] = m["step1_render_T"]
            res.features["step2_pre_ms"] = s2_stages["pre_ms"]
            res.features["step2_enc_ms"] = s2_stages["enc_ms"]
            res.features["step2_heads_ms"] = s2_stages["heads_ms"]
            res.features["step2_render_T"] = step2_render_T
            res.features.update(merged_stages)
            res.features["stage_sum_ms"] = _stage_sum(merged_stages)
            res.latency_ms = res.features["stage_sum_ms"]
            res.features["unattributed_ms"] = float(max(0.0, res.latency_ms - res.features["stage_sum_ms"]))
            res.features["winner_prob"] = float(admitted[0][1])
            res.features["n_calls"] = len(calls)
            res.features["call_probs"] = [round(float(p), 6) for _n, p in admitted[: len(calls)]]
            res.calls = calls
            results[idx] = res

        return [r for r in results if r is not None]
