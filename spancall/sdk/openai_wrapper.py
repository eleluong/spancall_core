"""Drop-in OpenAI SDK wrapper (``wrap_openai``) for sync and async clients."""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from spancall.policy import PolicyConfig
from spancall.runtime import SpanCallEngine
from spancall.sdk.router import RouteOutcome, SpanCallMeta, SpanCallRouter
from spancall.telemetry import EventSink, SpanCallEvent

__all__ = ["wrap_openai"]


@dataclass
class _FallbackFn:
    name: str
    arguments: str


@dataclass
class _FallbackToolCall:
    id: str
    type: str
    function: _FallbackFn


@dataclass
class _FallbackMsg:
    role: str
    content: Optional[str]
    tool_calls: Optional[List[_FallbackToolCall]]


@dataclass
class _FallbackChoice:
    index: int
    message: _FallbackMsg
    finish_reason: str


@dataclass
class _FallbackUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class _FallbackCompletion:
    id: str
    object: str
    created: int
    model: str
    choices: List[_FallbackChoice]
    usage: _FallbackUsage
    spancall: Optional[SpanCallMeta] = None


@dataclass
class _FallbackDeltaFn:
    name: Optional[str] = None
    arguments: Optional[str] = None


@dataclass
class _FallbackDeltaTC:
    index: int
    id: Optional[str] = None
    type: Optional[str] = None
    function: Optional[_FallbackDeltaFn] = None


@dataclass
class _FallbackDelta:
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[List[_FallbackDeltaTC]] = None


@dataclass
class _FallbackChunkChoice:
    index: int
    delta: _FallbackDelta
    finish_reason: Optional[str] = None


@dataclass
class _FallbackChunk:
    id: str
    object: str
    created: int
    model: str
    choices: List[_FallbackChunkChoice]
    spancall: Optional[SpanCallMeta] = None


def _build_chat_completion(
    model: str,
    outcome: RouteOutcome,
) -> Any:
    req_id = f"chatcmpl_spancall_{outcome.event.request_id}"
    created = int(time.time())
    try:
        from openai.types.chat import ChatCompletion, ChatCompletionMessage
        from openai.types.chat.chat_completion import Choice
        from openai.types.chat.chat_completion_message_tool_call import (
            ChatCompletionMessageToolCall,
            Function,
        )
        from openai.types.completion_usage import CompletionUsage

        tcs = [
            ChatCompletionMessageToolCall(
                id=str(tc["id"]),
                type="function",
                function=Function(
                    name=str(tc["function"]["name"]),
                    arguments=str(tc["function"]["arguments"]),
                ),
            )
            for tc in outcome.tool_calls
        ] or None
        finish = "tool_calls" if tcs else "stop"
        msg = ChatCompletionMessage(role="assistant", content=outcome.content, tool_calls=tcs)
        resp = ChatCompletion(
            id=req_id,
            choices=[Choice(finish_reason=finish, index=0, message=msg)],
            created=created,
            model=model,
            object="chat.completion",
            usage=CompletionUsage(
                prompt_tokens=outcome.prompt_tokens,
                completion_tokens=outcome.completion_tokens,
                total_tokens=outcome.prompt_tokens + outcome.completion_tokens,
            ),
        )
        try:
            object.__setattr__(resp, "spancall", outcome.meta)
        except Exception:
            pass
        return resp
    except Exception:
        tcs_fb = [
            _FallbackToolCall(
                id=str(tc["id"]),
                type="function",
                function=_FallbackFn(
                    name=str(tc["function"]["name"]),
                    arguments=str(tc["function"]["arguments"]),
                ),
            )
            for tc in outcome.tool_calls
        ] or None
        finish = "tool_calls" if tcs_fb else "stop"
        return _FallbackCompletion(
            id=req_id,
            object="chat.completion",
            created=created,
            model=model,
            choices=[
                _FallbackChoice(
                    index=0,
                    message=_FallbackMsg(
                        role="assistant", content=outcome.content, tool_calls=tcs_fb
                    ),
                    finish_reason=finish,
                )
            ],
            usage=_FallbackUsage(
                prompt_tokens=outcome.prompt_tokens,
                completion_tokens=outcome.completion_tokens,
                total_tokens=outcome.prompt_tokens + outcome.completion_tokens,
            ),
            spancall=outcome.meta,
        )


def _build_stream_chunks(model: str, outcome: RouteOutcome) -> List[Any]:
    chunk_id = f"chatcmpl_spancall_{outcome.event.request_id}"
    created = int(time.time())
    try:
        from openai.types.chat import ChatCompletionChunk
        from openai.types.chat.chat_completion_chunk import (
            Choice,
            ChoiceDelta,
            ChoiceDeltaToolCall,
            ChoiceDeltaToolCallFunction,
        )

        delta_tcs = [
            ChoiceDeltaToolCall(
                index=idx,
                id=str(tc["id"]),
                type="function",
                function=ChoiceDeltaToolCallFunction(
                    name=str(tc["function"]["name"]),
                    arguments=str(tc["function"]["arguments"]),
                ),
            )
            for idx, tc in enumerate(outcome.tool_calls)
        ] or None
        c1 = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant", content=outcome.content, tool_calls=delta_tcs
                    ),
                    finish_reason=None,
                )
            ],
        )
        c2 = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            object="chat.completion.chunk",
            choices=[
                Choice(
                    index=0,
                    delta=ChoiceDelta(),
                    finish_reason="tool_calls" if delta_tcs else "stop",
                )
            ],
        )
        for c in (c1, c2):
            try:
                object.__setattr__(c, "spancall", outcome.meta)
            except Exception:
                pass
        return [c1, c2]
    except Exception:
        delta_tcs_fb = [
            _FallbackDeltaTC(
                index=idx,
                id=str(tc["id"]),
                type="function",
                function=_FallbackDeltaFn(
                    name=str(tc["function"]["name"]),
                    arguments=str(tc["function"]["arguments"]),
                ),
            )
            for idx, tc in enumerate(outcome.tool_calls)
        ] or None
        c1 = _FallbackChunk(
            id=chunk_id,
            object="chat.completion.chunk",
            created=created,
            model=model,
            choices=[
                _FallbackChunkChoice(
                    index=0,
                    delta=_FallbackDelta(
                        role="assistant", content=outcome.content, tool_calls=delta_tcs_fb
                    ),
                    finish_reason=None,
                )
            ],
            spancall=outcome.meta,
        )
        c2 = _FallbackChunk(
            id=chunk_id,
            object="chat.completion.chunk",
            created=created,
            model=model,
            choices=[
                _FallbackChunkChoice(
                    index=0,
                    delta=_FallbackDelta(),
                    finish_reason="tool_calls" if delta_tcs_fb else "stop",
                )
            ],
            spancall=outcome.meta,
        )
        return [c1, c2]


def _attach_meta(resp: Any, meta: SpanCallMeta) -> Any:
    try:
        object.__setattr__(resp, "spancall", meta)
    except Exception:
        pass
    return resp


def _clean_kwargs(kwargs: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    clean = dict(kwargs)
    sc_override: Optional[Dict[str, Any]] = None
    eb = clean.get("extra_body")
    if isinstance(eb, Mapping) and "spancall" in eb:
        eb_mut = dict(eb)
        raw_sc = eb_mut.pop("spancall")
        if isinstance(raw_sc, Mapping):
            sc_override = dict(raw_sc)
        if eb_mut:
            clean["extra_body"] = eb_mut
        else:
            clean.pop("extra_body", None)
    return clean, sc_override


class _CompletionsProxy:
    def __init__(self, inner: Any, router: SpanCallRouter, shadow_inline: bool) -> None:
        self._inner = inner
        self._router = router
        self._shadow_inline = shadow_inline

    def create(self, **kwargs: Any) -> Any:
        clean_kw, sc_override = _clean_kwargs(kwargs)
        stream = bool(clean_kw.get("stream", False))
        messages = clean_kw.get("messages") or ()
        tools = clean_kw.get("tools") or ()
        tool_choice = clean_kw.get("tool_choice", "auto")
        model = str(clean_kw.get("model") or "spancall")
        now = sc_override.get("now") if sc_override else None

        def _llm_call(
            msgs: Sequence[Mapping[str, Any]], call_tools: Optional[Sequence[Any]]
        ) -> Any:
            fwd = dict(clean_kw)
            fwd["messages"] = list(msgs)
            if call_tools is None:
                fwd.pop("tools", None)
                fwd.pop("tool_choice", None)
            else:
                fwd["tools"] = list(call_tools)
            if stream and call_tools is not None:
                # Passthrough live upstream stream directly
                return self._inner.create(**fwd)
            fwd["stream"] = False
            return self._inner.create(**fwd)

        outcome = self._router.route_sync(
            messages=messages,
            tools=tools,
            llm_caller=_llm_call,
            policy_override=sc_override,
            now=now,
            tool_choice=tool_choice,
            shadow_inline=self._shadow_inline,
        )
        if outcome.upstream_response is not None:
            return _attach_meta(outcome.upstream_response, outcome.meta)
        if stream:
            chunks = _build_stream_chunks(model, outcome)

            def _iter() -> Iterator[Any]:
                for ch in chunks:
                    yield ch

            return _iter()
        return _build_chat_completion(model, outcome)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AsyncCompletionsProxy:
    def __init__(self, inner: Any, router: SpanCallRouter, shadow_inline: bool) -> None:
        self._inner = inner
        self._router = router
        self._shadow_inline = shadow_inline

    async def create(self, **kwargs: Any) -> Any:
        clean_kw, sc_override = _clean_kwargs(kwargs)
        stream = bool(clean_kw.get("stream", False))
        messages = clean_kw.get("messages") or ()
        tools = clean_kw.get("tools") or ()
        tool_choice = clean_kw.get("tool_choice", "auto")
        model = str(clean_kw.get("model") or "spancall")
        now = sc_override.get("now") if sc_override else None

        async def _llm_call_async(
            msgs: Sequence[Mapping[str, Any]], call_tools: Optional[Sequence[Any]]
        ) -> Any:
            fwd = dict(clean_kw)
            fwd["messages"] = list(msgs)
            if call_tools is None:
                fwd.pop("tools", None)
                fwd.pop("tool_choice", None)
            else:
                fwd["tools"] = list(call_tools)
            if stream and call_tools is not None:
                return await self._inner.create(**fwd)
            fwd["stream"] = False
            return await self._inner.create(**fwd)

        outcome = await self._router.aroute(
            messages=messages,
            tools=tools,
            async_llm_caller=_llm_call_async,
            policy_override=sc_override,
            now=now,
            tool_choice=tool_choice,
            shadow_inline=self._shadow_inline,
        )
        if outcome.upstream_response is not None:
            return _attach_meta(outcome.upstream_response, outcome.meta)
        if stream:
            chunks = _build_stream_chunks(model, outcome)

            async def _aiter() -> AsyncIterator[Any]:
                for ch in chunks:
                    yield ch

            return _aiter()
        return _build_chat_completion(model, outcome)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ChatProxy:
    def __init__(self, inner: Any, completions_proxy: Any) -> None:
        self._inner = inner
        self.completions = completions_proxy

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _OpenAIClientProxy:
    def __init__(self, inner: Any, router: SpanCallRouter, completions_proxy: Any) -> None:
        self._inner = inner
        self.spancall_router = router
        self.chat = _ChatProxy(inner.chat, completions_proxy)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def wrap_openai(
    client: Any,
    *,
    engine: SpanCallEngine,
    policy: Optional[PolicyConfig] = None,
    on_event: Optional[Callable[[SpanCallEvent], Any]] = None,
    sinks: Optional[Sequence[EventSink]] = None,
    is_async: Optional[bool] = None,
    shadow_inline: bool = False,
) -> Any:
    """Wrap an ``openai.OpenAI`` or ``openai.AsyncOpenAI`` client with SpanCall routing."""
    router = SpanCallRouter(
        engine=engine,
        policy=policy,
        on_event=on_event,
        sinks=sinks,
    )
    if is_async is None:
        create_fn = getattr(
            getattr(getattr(client, "chat", None), "completions", None), "create", None
        )
        unwrapped = inspect.unwrap(create_fn) if create_fn is not None else None
        is_async = (
            inspect.iscoroutinefunction(create_fn)
            or inspect.iscoroutinefunction(unwrapped)
            or "async" in type(client).__name__.lower()
        )
    completions_inner = client.chat.completions
    comp_proxy = (
        _AsyncCompletionsProxy(completions_inner, router, shadow_inline)
        if is_async
        else _CompletionsProxy(completions_inner, router, shadow_inline)
    )
    return _OpenAIClientProxy(client, router, comp_proxy)
