"""Canonical data schemas for SpanCall datasets and pipeline processing.

Defines schemas without hardcoding any domain-specific data or values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from typing import Any, Dict, List, Mapping, Optional, Type


class Stratum(str, Enum):
    """Data stratum classification per docs/mechanism.md §0."""
    F = "F"  # Fully specified: all arguments groundable in utterance/context
    A = "A"  # Absent/unresolvable: at least one argument missing, implicit, or requiring reasoning


class Split(str, Enum):
    """Dataset partition types for unbiased research evaluation."""
    TRAIN = "train"
    DEV = "dev"
    CALIB = "calib"                     # Paraphrase-disjoint calibration set
    TEST_ID = "test_id"                 # In-distribution test
    TEST_OOD_SCHEMA = "test_ood_schema" # Zero-shot unseen tool schemas
    TEST_OOD_PARA = "test_ood_para"     # Unseen phrasing / paraphrases
    TEST_ADVERSARIAL = "test_adversarial"


def _enum_of(enum_type: Type[Enum], value: Any) -> Any:
    """Coerce a stored string/Enum into the enum ``enum_type`` (identity ok)."""
    if isinstance(value, enum_type):
        return value
    return enum_type(str(value))


@dataclass
class SpanTarget:
    """Represents a ground truth target for a parameter.

    ``char_start``/``char_end`` are ABSOLUTE offsets into the render the aligner
    produced. That render is only one of several legal renders of the same
    sample (single-tool vs packed multi-tool, template revisions, distractor
    packing), so absolute offsets go stale whenever the grammar or the packed
    tool set changes — the defect the v2 re-alignment
    fixed (100% stale ``utterance_span`` offsets, drift +29..+43).

    ``utt_rel_start``/``utt_rel_end`` are the RENDER-INVARIANT form: offsets
    relative to the start of the utterance entry. The utterance text itself is
    sanitize-stable, so a consumer that re-renders the sample (tensorize,
    resolver) resolves the rel pair against ITS OWN render and gets the correct
    absolute span no matter how many ``<|tool|>`` blocks were packed. New
    alignments populate both; readers should prefer the rel pair when present.
    """
    param_name: str
    target_type: str  # "utterance_span", "recent_ctx", "time_ctx", "enum_ctx", "boolean_ctx", "unresolved"
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    token_start: Optional[int] = None
    token_end: Optional[int] = None
    ctx_key: Optional[str] = None
    canonical_value: Optional[Any] = None
    utt_rel_start: Optional[int] = None
    utt_rel_end: Optional[int] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SpanTarget":
        return cls(
            param_name=str(d.get("param_name", "")),
            target_type=str(d.get("target_type", "unresolved")),
            char_start=d.get("char_start"),
            char_end=d.get("char_end"),
            token_start=d.get("token_start"),
            token_end=d.get("token_end"),
            ctx_key=d.get("ctx_key"),
            canonical_value=d.get("canonical_value"),
            utt_rel_start=d.get("utt_rel_start"),
            utt_rel_end=d.get("utt_rel_end"),
        )


@dataclass
class GroundTruthCall:
    """Ground truth tool call representation."""
    tool_name: str
    arguments: Dict[str, Any]
    call_id: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GroundTruthCall":
        return cls(
            tool_name=str(d.get("tool_name", "")),
            arguments=dict(d.get("arguments") or {}),
            call_id=d.get("call_id"),
        )


@dataclass
class ParameterSchema:
    """Specification of a tool parameter."""
    name: str
    description: str
    param_type: str  # "string", "integer", "number", "boolean", "array", "object"
    required: bool = True
    enum: Optional[List[Any]] = None
    default: Optional[Any] = None
    items_type: Optional[str] = None
    entity_class: Optional[str] = None  # Group for exclusivity constraints

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ParameterSchema":
        raw_items = d.get("items_type")
        if isinstance(raw_items, (list, tuple)):
            parts = [str(x).strip().lower() for x in raw_items if x is not None and str(x).strip().lower() != "null"]
            norm_items: Optional[str] = parts[0] if parts else "string"
        elif raw_items is not None:
            norm_items = str(raw_items)
        else:
            norm_items = None
        return cls(
            name=str(d.get("name", "")),
            description=str(d.get("description", "")),
            param_type=str(d.get("param_type", "string")),
            required=bool(d.get("required", True)),
            enum=list(d["enum"]) if d.get("enum") is not None else None,
            default=d.get("default"),
            items_type=norm_items,
            entity_class=d.get("entity_class"),
        )


@dataclass
class ToolDefinition:
    """Specification of an available tool.

    ``object_paths`` records the Lean v2.7 object decomposition: for every
    declared ``object`` param that was flattened into scalar leaves it maps the
    root name to the leaf dotted paths (``{"filters": ["filters.color",
    "filters.size"]}``). ``None`` means "this tool has no decomposed objects" and
    is byte-identical to the pre-v2.7 schema. The resolver uses it to reassemble
    leaves before casting/validation; see :mod:`spancall.data.flatten`.
    """
    name: str
    description: str
    parameters: List[ParameterSchema] = field(default_factory=list)
    risk_tier: str = "read_only"  # "read_only", "idempotent", "side_effecting"
    object_paths: Optional[Dict[str, List[str]]] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ToolDefinition":
        params = [ParameterSchema.from_dict(p) for p in (d.get("parameters") or [])]
        raw_paths = d.get("object_paths")
        object_paths: Optional[Dict[str, List[str]]] = None
        if raw_paths:
            object_paths = {
                str(k): [str(x) for x in (v or [])] for k, v in dict(raw_paths).items()
            }
        else:
            # Back-compat derive: a dataset that was flattened by the aligner
            # but whose tool record predates ``object_paths`` still round-trips.
            # ``validate_object_paths`` guarantees this never shadows a literal
            # param namespace, because such a tool is rejected at ingest time.
            from spancall.data.flatten import object_paths_from_params, validate_object_paths

            candidate = object_paths_from_params(params)
            if candidate and not validate_object_paths([p.name for p in params], candidate):
                object_paths = candidate
        return cls(
            name=str(d.get("name", "")),
            description=str(d.get("description", "")),
            parameters=params,
            risk_tier=str(d.get("risk_tier", "read_only")),
            object_paths=object_paths,
        )

    def has_object_paths(self) -> bool:
        """True when at least one object param was decomposed into leaves."""
        return bool(self.object_paths)


@dataclass
class UnifiedSample:
    """Single canonical record across all ingestion sources."""
    sample_id: str
    source_dataset: str
    utterance: str
    tools: List[ToolDefinition]
    ground_truth_calls: List[GroundTruthCall]
    recent_context: List[Dict[str, Any]] = field(default_factory=list)
    current_time_iso: Optional[str] = None
    stratum: Stratum = Stratum.F
    # Keys are ``f"{call_index}::{param_name}"`` for multi-call alignment, plus
    # the legacy bare ``param_name`` for single-call samples (see
    # ``ReverseAligner._emit``). Never assume a bare key in new code -- go
    # through ``targets_for_call``.
    target_spans: Dict[str, List[SpanTarget]] = field(default_factory=dict)
    split: Split = Split.TRAIN
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_calls(self) -> int:
        """Number of ground-truth calls this sample asks the model to emit (R0.4)."""
        return len(self.ground_truth_calls or [])

    def targets_for_call(self, call_index: int) -> Dict[str, List[SpanTarget]]:
        """Ground-truth targets owned by ONE call, keyed by bare param name.

        This is the migration accessor for R0.4: call-aware alignment stores
        spans under ``f"{call_index}::{param}"`` so two calls declaring the same
        parameter name no longer collide. Readers that have not migrated still
        find data for the overwhelmingly common single-call case, because the
        bare key is (a) written by ``ReverseAligner._emit`` for single-call
        samples and (b) used as a fallback below.

        The fallback is deliberately restricted to ``n_calls == 1``: in a legacy
        multi-call file the bare key is a *flattened collision* of every call, so
        handing it to ``call_index=1`` would fabricate supervision out of
        another call's arguments. An empty dict is the honest answer there.
        """
        out: Dict[str, List[SpanTarget]] = {}
        prefix = f"{int(call_index)}::"
        for key, spans in (self.target_spans or {}).items():
            if key.startswith(prefix):
                out[key[len(prefix):]] = list(spans)
        if not out and self.n_calls == 1:
            for key, spans in (self.target_spans or {}).items():
                if "::" not in key:
                    out[key] = list(spans)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "UnifiedSample":
        """Deserialize a canonical split JSON record (JSONL line) into the dataclass."""
        return cls(
            sample_id=str(d.get("sample_id", "")),
            source_dataset=str(d.get("source_dataset", "")),
            utterance=str(d.get("utterance", "")),
            tools=[ToolDefinition.from_dict(t) for t in (d.get("tools") or [])],
            ground_truth_calls=[
                GroundTruthCall.from_dict(c) for c in (d.get("ground_truth_calls") or [])
            ],
            recent_context=[dict(r) for r in (d.get("recent_context") or [])],
            current_time_iso=d.get("current_time_iso"),
            stratum=_enum_of(Stratum, d.get("stratum") or Stratum.F.value),
            target_spans={
                str(k): [SpanTarget.from_dict(t) for t in (v or [])]
                for k, v in (d.get("target_spans") or {}).items()
            },
            split=_enum_of(Split, d.get("split") or Split.TRAIN.value),
            metadata=dict(d.get("metadata") or {}),
        )

    @classmethod
    def from_hf_row(cls, row: Mapping[str, Any]) -> "UnifiedSample":
        """Deserialize a Hugging Face Parquet row (transparent schema or legacy ``payload_json``)."""
        return cls.from_dict(hf_row_to_sample_dict(row))


def hf_row_to_sample_dict(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a Hugging Face ``convoicon/spancall`` row into a canonical ``UnifiedSample`` dict.

    Supports both the transparent column schema (``utterance``, ``tools_json``,
    ``ground_truth_calls_json``, ``recent_context``, ``target_spans_json``,
    ``metadata_json``) and legacy configs that store a single ``payload_json`` blob.
    """
    legacy = row.get("payload_json")
    if legacy:
        return json.loads(legacy) if isinstance(legacy, str) else dict(legacy)

    def _loads(val: Any, default: Any) -> Any:
        if val is None:
            return default
        if isinstance(val, str):
            return json.loads(val) if val.strip() else default
        return val

    raw_rc = row.get("recent_context") or []
    recent_context = [dict(r) for r in raw_rc]
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "source_dataset": str(row.get("source_dataset") or ""),
        "utterance": str(row.get("utterance") or ""),
        "tools": _loads(row.get("tools_json"), []),
        "ground_truth_calls": _loads(row.get("ground_truth_calls_json"), []),
        "recent_context": recent_context,
        "current_time_iso": row.get("current_time_iso"),
        "stratum": str(row.get("stratum") or Stratum.F.value),
        "target_spans": _loads(row.get("target_spans_json"), {}),
        "split": str(row.get("split") or Split.TRAIN.value),
        "metadata": _loads(row.get("metadata_json"), {}),
    }
