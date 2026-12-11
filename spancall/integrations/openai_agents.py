"""OpenAI Agents SDK / PydanticAI client helper (Layer 2C)."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from spancall.policy import PolicyConfig
from spancall.runtime import SpanCallEngine
from spancall.sdk.openai_wrapper import wrap_openai
from spancall.telemetry import EventSink, SpanCallEvent

__all__ = ["create_spancall_openai_client"]


def create_spancall_openai_client(
    engine: SpanCallEngine,
    *,
    openai_client: Any = None,
    policy: Optional[PolicyConfig] = None,
    on_event: Optional[Callable[[SpanCallEvent], Any]] = None,
    sinks: Optional[Sequence[EventSink]] = None,
    is_async: bool = True,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Any:
    """Return a SpanCall-wrapped OpenAI / AsyncOpenAI client for Agents SDK or PydanticAI."""
    client = openai_client
    if client is None:
        from openai import AsyncOpenAI, OpenAI

        kw = {}
        if base_url is not None:
            kw["base_url"] = base_url
        if api_key is not None:
            kw["api_key"] = api_key
        client = AsyncOpenAI(**kw) if is_async else OpenAI(**kw)

    return wrap_openai(
        client,
        engine=engine,
        policy=policy,
        on_event=on_event,
        sinks=sinks,
        is_async=is_async,
    )
