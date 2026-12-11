"""Unified runtime interface (Layer 0): ``SpanCallEngine``.

Provides one sync/async entry point across CTranslate2, PyTorch, and Remote
(``spancall-server`` over HTTP or Unix socket) while keeping ``torch`` out of
top-level imports for remote deployments.
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from spancall.infer.base import BaseResolveResult, BaseResolver
from spancall.policy import ToolLike, coerce_tool_definitions

__all__ = ["SpanCallEngine"]


def _coerce_recent_rows(recent_context: Optional[Sequence[Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for r in recent_context or ():
        if isinstance(r, Mapping):
            out.append(
                {
                    "key": str(r.get("key", "")),
                    "value": str(r.get("value", "")),
                    "source": str(r.get("source", "recent")),
                }
            )
        else:
            out.append(
                {
                    "key": str(getattr(r, "key", "")),
                    "value": str(getattr(r, "value", "")),
                    "source": str(getattr(r, "source", "recent")),
                }
            )
    return out


class SpanCallEngine:
    """Unified, runtime-agnostic Layer 0 engine over ``BaseResolver``."""

    def __init__(
        self,
        resolver: BaseResolver,
        *,
        backend: str = "custom",
        resolve_mode: str = "single_pass",
    ) -> None:
        self.resolver = resolver
        self.backend = str(backend)
        self.resolve_mode = str(resolve_mode or "single_pass").lower()

    @classmethod
    def from_remote(
        cls,
        base_url: Optional[str] = "http://127.0.0.1:8080",
        *,
        unix_socket: Optional[str] = None,
        timeout_s: float = 0.5,
        headers: Optional[Mapping[str, str]] = None,
        resolve_mode: str = "single_pass",
        **resolver_kwargs: Any,
    ) -> "SpanCallEngine":
        """Zero-PyTorch remote engine talking to ``spancall-server``."""
        from spancall.infer.remote import RemoteResolver

        resolver = RemoteResolver(
            base_url=base_url,
            unix_socket=unix_socket,
            timeout_s=float(timeout_s),
            headers=headers,
            resolve_mode=resolve_mode,
            **resolver_kwargs,
        )
        return cls(resolver, backend="remote", resolve_mode=resolve_mode)

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        backend: str = "auto",
        device: str = "auto",
        compute_type: str = "default",
        resolve_mode: str = "single_pass",
        **resolver_kwargs: Any,
    ) -> "SpanCallEngine":
        """Load a local/Hub model on CTranslate2, PyTorch, or remote runtime."""
        b = str(backend or "auto").strip().lower()
        if b == "remote":
            return cls.from_remote(
                base_url=str(source),
                resolve_mode=resolve_mode,
                **resolver_kwargs,
            )

        if b == "auto":
            src_path = Path(source)
            has_ct2 = (src_path / "model.bin").is_file() and (
                importlib.util.find_spec("ctranslate2") is not None
            )
            b = "ct2" if has_ct2 else "pytorch"

        if b == "ct2":
            from spancall.infer.ct2_encoder import load_ct2_resolver

            eff_dev = "cpu" if device == "auto" else device
            resolver = load_ct2_resolver(
                source,
                device=eff_dev,
                compute_type=compute_type,
                resolve_mode=resolve_mode,
                **resolver_kwargs,
            )
            return cls(resolver, backend="ct2", resolve_mode=resolve_mode)

        if b == "pytorch":
            from spancall.hub import load_resolver

            eff_dev = None if device == "auto" else device
            resolver = load_resolver(
                str(source),
                device=eff_dev,
                resolve_mode=resolve_mode,
                **resolver_kwargs,
            )
            return cls(resolver, backend="pytorch", resolve_mode=resolve_mode)

        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'auto', 'ct2', 'pytorch', or 'remote'"
        )

    def resolve(
        self,
        utterance: str,
        tools: Sequence[ToolLike],
        *,
        recent_context: Optional[Sequence[Any]] = None,
        now: Optional[Any] = None,
        resolve_mode: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> BaseResolveResult:
        """Resolve one turn against ``tools`` (accepts OpenAI/MCP dicts or ``ToolDefinition``)."""
        schemas = coerce_tool_definitions(tools)
        recent = _coerce_recent_rows(recent_context)
        eff_mode = str(resolve_mode or self.resolve_mode or "single_pass").lower()

        if self.backend == "remote":
            opts = dict(options or {})
            opts.setdefault("resolve_mode", eff_mode)
            return self.resolver.try_resolve_candidates(
                schemas,
                utterance,
                recent_context=recent,
                now=now,
                options=opts,
            )

        kwargs: Dict[str, Any] = {"resolve_mode": eff_mode}
        if options:
            for k in (
                "min_joint_margin",
                "min_confidence",
                "min_posterior",
                "collapse_guard",
                "prevent_param_collapse",
                "temperature",
            ):
                if k in options and options[k] is not None:
                    kwargs[k] = options[k]
        return self.resolver.try_resolve_candidates(
            schemas,
            utterance,
            recent_context=recent,
            now=now,
            **kwargs,
        )

    def resolve_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        resolve_mode: Optional[str] = None,
    ) -> list[BaseResolveResult]:
        """Resolve a batch of requests (uses server batching when on ``remote``)."""
        eff_mode = str(resolve_mode or self.resolve_mode or "single_pass").lower()
        if self.backend == "remote" and hasattr(self.resolver, "resolve_candidates_batch"):
            prepared = []
            for item in items:
                opts = dict(item.get("options") or {})
                opts.setdefault("resolve_mode", eff_mode)
                prepared.append(
                    {
                        "tools": coerce_tool_definitions(item.get("tools") or ()),
                        "utterance": str(item.get("utterance", "")),
                        "recent_context": _coerce_recent_rows(item.get("recent_context")),
                        "now": item.get("now"),
                        "options": opts,
                    }
                )
            return self.resolver.resolve_candidates_batch(prepared)

        return [
            self.resolve(
                str(item.get("utterance", "")),
                item.get("tools") or (),
                recent_context=item.get("recent_context"),
                now=item.get("now"),
                resolve_mode=eff_mode,
                options=item.get("options"),
            )
            for item in items
        ]

    async def aresolve(
        self,
        utterance: str,
        tools: Sequence[ToolLike],
        *,
        recent_context: Optional[Sequence[Any]] = None,
        now: Optional[Any] = None,
        resolve_mode: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> BaseResolveResult:
        """Async wrapper executing ``resolve`` in a worker thread."""
        return await asyncio.to_thread(
            self.resolve,
            utterance,
            tools,
            recent_context=recent_context,
            now=now,
            resolve_mode=resolve_mode,
            options=options,
        )

    async def aresolve_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        resolve_mode: Optional[str] = None,
    ) -> list[BaseResolveResult]:
        """Async wrapper executing ``resolve_batch`` in a worker thread."""
        return await asyncio.to_thread(
            self.resolve_batch,
            items,
            resolve_mode=resolve_mode,
        )
