"""Model Context Protocol (MCP) tool coercion & proxy adapter (Layer 2C)."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from spancall.data.schema import ToolDefinition
from spancall.policy import PolicyConfig, ToolRule, coerce_tool
from spancall.runtime import SpanCallEngine
from spancall.sdk.prefetch import PrefetchMiddleware, PrefetchResult
from spancall.sdk.router import RouteOutcome, SpanCallRouter

__all__ = ["MCPToolAdapter", "SpanCallMCPProxy"]


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


class MCPToolAdapter:
    """Convert MCP tool definitions + ``ToolAnnotations`` into SpanCall tools & rules."""

    @staticmethod
    def from_mcp_tools(mcp_tools: Sequence[Any]) -> Tuple[List[ToolDefinition], List[ToolRule]]:
        schemas: List[ToolDefinition] = []
        rules: List[ToolRule] = []
        for raw in mcp_tools:
            td = coerce_tool(raw)
            ann = _get_field(raw, "annotations")
            risk_tier = td.risk_tier
            allow_prefetch: Optional[bool] = None
            mode: Optional[str] = None
            if ann is not None:
                if bool(_get_field(ann, "destructiveHint", False)):
                    risk_tier = "high"
                    allow_prefetch = False
                    mode = "llm_only"
                elif bool(_get_field(ann, "readOnlyHint", False)):
                    risk_tier = "read_only"
                    allow_prefetch = True
            schemas.append(
                ToolDefinition(
                    name=td.name,
                    description=td.description,
                    parameters=td.parameters,
                    risk_tier=risk_tier,
                    object_paths=td.object_paths,
                )
            )
            if ann is not None:
                rules.append(
                    ToolRule(
                        pattern=td.name,
                        risk_tier=risk_tier,
                        allow_prefetch=allow_prefetch,
                        mode=mode,
                    )
                )
        return schemas, rules


class SpanCallMCPProxy:
    """Middleware wrapping an MCP session/client with fast SpanCall routing & prefetch."""

    def __init__(
        self,
        engine: SpanCallEngine,
        *,
        mcp_client: Any = None,
        policy: Optional[PolicyConfig] = None,
    ) -> None:
        self.engine = engine
        self.mcp_client = mcp_client
        self.policy = policy or PolicyConfig(mode="router_schema")

    def prepare_tools(self, mcp_tools: Sequence[Any]) -> Tuple[List[ToolDefinition], PolicyConfig]:
        schemas, mcp_rules = MCPToolAdapter.from_mcp_tools(mcp_tools)
        merged = PolicyConfig(
            mode=self.policy.mode,
            resolve_mode=self.policy.resolve_mode,
            skip_risk_tiers=self.policy.skip_risk_tiers,
            pre_h1_mask=self.policy.pre_h1_mask,
            min_joint_margin=self.policy.min_joint_margin,
            prevent_duplicate_calls=self.policy.prevent_duplicate_calls,
            circuit_break_on_tool_error=self.policy.circuit_break_on_tool_error,
            fail_open=self.policy.fail_open,
            spancall_timeout_ms=self.policy.spancall_timeout_ms,
            max_prefetch=self.policy.max_prefetch,
            max_chain_hops=self.policy.max_chain_hops,
            tool_rules=[*mcp_rules, *self.policy.tool_rules],
        )
        return schemas, merged

    async def aprefetch(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        mcp_tools: Sequence[Any],
        executor: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        now: Optional[str] = None,
    ) -> PrefetchResult:
        schemas, eff_policy = self.prepare_tools(mcp_tools)
        exec_fn = executor or self._default_mcp_executor
        mw = PrefetchMiddleware(self.engine, policy=eff_policy)
        return await mw.arun(messages=messages, tools=schemas, executor=exec_fn, now=now)

    async def aroute(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        mcp_tools: Sequence[Any],
        async_llm_caller: Callable[[Sequence[Mapping[str, Any]], Optional[Sequence[Any]]], Any],
        now: Optional[str] = None,
    ) -> RouteOutcome:
        schemas, eff_policy = self.prepare_tools(mcp_tools)
        router = SpanCallRouter(self.engine, policy=eff_policy)
        return await router.aroute(
            messages=messages,
            tools=schemas,
            async_llm_caller=async_llm_caller,
            now=now,
        )

    async def _default_mcp_executor(self, name: str, arguments: Dict[str, Any]) -> Any:
        if self.mcp_client is None:
            raise RuntimeError("SpanCallMCPProxy requires mcp_client or explicit executor")
        call_fn = getattr(self.mcp_client, "call_tool")
        res = call_fn(name, arguments)
        if inspect.isawaitable(res):
            res = await res
        return res
