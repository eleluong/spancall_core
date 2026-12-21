"""Safety policy, tool classification, and schema/MCP coercion (Layer 1).

Zero-torch module shared by ``SpanCallEngine``, ``SpanCallRouter``,
``PrefetchMiddleware``, and ``wrap_openai``.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

from spancall.data.schema import ParameterSchema, ToolDefinition

__all__ = [
    "ToolLike",
    "ToolRule",
    "PolicyConfig",
    "ClassifiedTool",
    "coerce_tool",
    "coerce_tool_definitions",
    "complex_param_names",
    "is_complex_tool",
    "classify_tool",
    "classify_tools",
]

ToolLike = Union[ToolDefinition, Mapping[str, Any]]

_JSON_TYPES = {"float": "number", "int": "integer", "bool": "boolean", "str": "string"}
_VALID_MODES = (
    "router_schema",
    "hybrid_fill_schema",
    "prefetch_router",
    "shadow",
    "spancall_only",
    "llm_only",
    "router",
    "hybrid_fill",
)
_VALID_RESOLVE_MODES = ("single_pass", "two_step")


@dataclass(frozen=True)
class ToolRule:
    """Glob-matched policy override for one or more tools."""

    pattern: str
    risk_tier: Optional[str] = None
    allow_prefetch: Optional[bool] = None
    mode: Optional[str] = None

    def matches(self, name: str) -> bool:
        return fnmatch.fnmatchcase(name, self.pattern)


@dataclass
class PolicyConfig:
    """Unified Layer 1 routing, safety, and latency-SLA policy."""

    mode: str = "router_schema"
    resolve_mode: str = "single_pass"
    skip_risk_tiers: Tuple[str, ...] = ("high",)
    pre_h1_mask: bool = False
    min_joint_margin: Optional[float] = None
    prevent_duplicate_calls: bool = True
    circuit_break_on_tool_error: bool = True
    fail_open: bool = True
    spancall_timeout_ms: float = 250.0
    max_prefetch: int = 3
    max_chain_hops: int = 2
    tool_rules: List[ToolRule] = field(default_factory=list)

    def __post_init__(self) -> None:
        m = str(self.mode or "router_schema").strip().lower()
        if m not in _VALID_MODES:
            raise ValueError(
                f"Unsupported policy mode {self.mode!r}; expected one of {_VALID_MODES}"
            )
        self.mode = m
        rm = str(self.resolve_mode or "single_pass").strip().lower()
        if rm not in _VALID_RESOLVE_MODES:
            raise ValueError(
                f"Unsupported resolve_mode {self.resolve_mode!r}; expected one of {_VALID_RESOLVE_MODES}"
            )
        self.resolve_mode = rm
        self.skip_risk_tiers = tuple(str(t).strip().lower() for t in (self.skip_risk_tiers or ()))

    def rule_for(self, name: str) -> Optional[ToolRule]:
        for rule in self.tool_rules:
            if rule.matches(name):
                return rule
        return None


@dataclass
class ClassifiedTool:
    """Coerced ``ToolDefinition`` enriched with safety and complexity flags."""

    schema: ToolDefinition
    risk_tier: str = "low"
    allow_prefetch: bool = False
    is_complex: bool = False
    complex_params: Tuple[str, ...] = ()
    mode_override: Optional[str] = None

    @property
    def name(self) -> str:
        return self.schema.name

    @property
    def zero_param(self) -> bool:
        return not bool(self.schema.parameters)


def _json_type(spec: Mapping[str, Any]) -> str:
    t = spec.get("type", "string")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    t = _JSON_TYPES.get(str(t), str(t))
    if t == "string" and spec.get("format") in ("date", "date-time"):
        return "date"
    return t


def _raw_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _coerce_parameters(raw: Any) -> List[ParameterSchema]:
    if not raw:
        return []
    if isinstance(raw, Mapping):
        required = {str(x) for x in (raw.get("required") or ())}
        params: List[ParameterSchema] = []
        for pname, spec in (raw.get("properties") or {}).items():
            spec_m = spec if isinstance(spec, Mapping) else {}
            items = spec_m.get("items") or {}
            items_type = (
                _json_type(items) if isinstance(items, Mapping) and "type" in items else None
            )
            params.append(
                ParameterSchema(
                    name=str(pname),
                    description=str(spec_m.get("description", "") or ""),
                    param_type=_json_type(spec_m),
                    required=str(pname) in required,
                    enum=list(spec_m["enum"]) if spec_m.get("enum") is not None else None,
                    default=spec_m.get("default"),
                    items_type=items_type,
                    entity_class=spec_m.get("entity_class"),
                )
            )
        return params
    return [p if isinstance(p, ParameterSchema) else ParameterSchema.from_dict(p) for p in raw]


def coerce_tool(tool: ToolLike) -> ToolDefinition:
    """Coerce a ``ToolDefinition``, OpenAI function dict, or MCP tool dict."""
    if isinstance(tool, ToolDefinition):
        return tool
    fn = tool.get("function", tool) if isinstance(tool, Mapping) else tool
    name = _raw_get(fn, "name")
    if not name:
        raise TypeError("tool must be a ToolDefinition, OpenAI function dict, or MCP tool object")
    raw_params = (
        _raw_get(fn, "parameters")
        or _raw_get(fn, "inputSchema")
        or _raw_get(fn, "input_schema")
        or []
    )
    params = _coerce_parameters(raw_params)
    ext = _raw_get(fn, "x-spancall") or (
        tool.get("x-spancall") if isinstance(tool, Mapping) else None
    )
    annotations = _raw_get(fn, "annotations") or (
        tool.get("annotations") if isinstance(tool, Mapping) else None
    )
    risk_tier = str(_raw_get(fn, "risk_tier") or "")
    if not risk_tier and isinstance(ext, Mapping) and ext.get("risk_tier"):
        risk_tier = str(ext["risk_tier"])
    if not risk_tier and annotations is not None:
        if bool(_raw_get(annotations, "destructiveHint", False)):
            risk_tier = "high"
        elif bool(_raw_get(annotations, "readOnlyHint", False)):
            risk_tier = "read_only"
    if not risk_tier:
        risk_tier = "read_only"
    obj_paths = _raw_get(fn, "object_paths")
    return ToolDefinition(
        name=str(name),
        description=str(_raw_get(fn, "description", "") or ""),
        parameters=params,
        risk_tier=risk_tier,
        object_paths=dict(obj_paths) if isinstance(obj_paths, Mapping) else None,
    )


def coerce_tool_definitions(tools: Sequence[ToolLike]) -> List[ToolDefinition]:
    """Convert any sequence of OpenAI/MCP/SpanCall tool specs to ``ToolDefinition``s."""
    return [coerce_tool(t) for t in tools]


def complex_param_names(schema: ToolDefinition) -> List[str]:
    """Top-level parameter names that are ``array``, ``object``, or decomposed object roots."""
    names: List[str] = []
    for p in schema.parameters or ():
        if str(getattr(p, "param_type", "")).lower() in ("array", "object"):
            if p.name not in names:
                names.append(p.name)
    for root in (schema.object_paths or {}).keys():
        root_s = str(root)
        if root_s not in names:
            names.append(root_s)
    return names


def is_complex_tool(schema: Optional[ToolDefinition]) -> bool:
    return bool(schema is not None and complex_param_names(schema))


def classify_tool(tool: ToolLike, policy: Optional[PolicyConfig] = None) -> ClassifiedTool:
    """Classify one tool using priority: ToolRule > x-spancall > MCP annotations > default."""
    schema = coerce_tool(tool)
    fn = tool.get("function", tool) if isinstance(tool, Mapping) else tool
    ext = None
    annotations = None
    if not isinstance(tool, ToolDefinition):
        ext = _raw_get(fn, "x-spancall") or (
            tool.get("x-spancall") if isinstance(tool, Mapping) else None
        )
        annotations = _raw_get(fn, "annotations") or (
            tool.get("annotations") if isinstance(tool, Mapping) else None
        )

    risk_tier: Optional[str] = None
    allow_prefetch: Optional[bool] = None
    mode_override: Optional[str] = None

    # 1. MCP ToolAnnotations (lowest override priority)
    if annotations is not None:
        if bool(_raw_get(annotations, "destructiveHint", False)):
            risk_tier = "high"
            allow_prefetch = False
        elif bool(_raw_get(annotations, "readOnlyHint", False)):
            risk_tier = "read_only"
            allow_prefetch = True

    # 2. Inline x-spancall metadata
    if isinstance(ext, Mapping):
        if ext.get("risk_tier"):
            risk_tier = str(ext["risk_tier"]).strip().lower()
        if ext.get("allow_prefetch") is not None:
            allow_prefetch = bool(ext["allow_prefetch"])
        if ext.get("mode"):
            mode_override = str(ext["mode"]).strip().lower()

    # 3. Explicit ToolDefinition.risk_tier if provided without annotations/x-spancall
    if risk_tier is None and isinstance(tool, ToolDefinition) and tool.risk_tier:
        risk_tier = str(tool.risk_tier).strip().lower()

    # 4. Centralized PolicyConfig.tool_rules (highest priority)
    rule = policy.rule_for(schema.name) if policy is not None else None
    if rule is not None:
        if rule.risk_tier is not None:
            risk_tier = str(rule.risk_tier).strip().lower()
        if rule.allow_prefetch is not None:
            allow_prefetch = bool(rule.allow_prefetch)
        if rule.mode is not None:
            mode_override = str(rule.mode).strip().lower()

    eff_risk = risk_tier or "low"
    if allow_prefetch is None:
        allow_prefetch = eff_risk == "read_only"
    # Never allow prefetch if resolved risk tier is gated/non-read-only unless explicitly allowed by rule.
    if eff_risk == "high" and (rule is None or rule.allow_prefetch is not True):
        allow_prefetch = False

    c_params = tuple(complex_param_names(schema))
    eff_schema = ToolDefinition(
        name=schema.name,
        description=schema.description,
        parameters=schema.parameters,
        risk_tier=eff_risk,
        object_paths=schema.object_paths,
    )
    return ClassifiedTool(
        schema=eff_schema,
        risk_tier=eff_risk,
        allow_prefetch=bool(allow_prefetch),
        is_complex=bool(c_params),
        complex_params=c_params,
        mode_override=mode_override,
    )


def classify_tools(
    tools: Sequence[ToolLike], policy: Optional[PolicyConfig] = None
) -> List[ClassifiedTool]:
    """Classify all candidate tools against ``policy``."""
    return [classify_tool(t, policy) for t in tools]
