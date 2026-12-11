"""Layer 2 SDK surfaces: message-native router, OpenAI wrapper, and prefetch middleware."""

from spancall.sdk.prefetch import PrefetchMiddleware, PrefetchResult
from spancall.sdk.router import RouteOutcome, SpanCallMeta, SpanCallRouter
from spancall.sdk.openai_wrapper import wrap_openai

__all__ = [
    "SpanCallRouter",
    "SpanCallMeta",
    "RouteOutcome",
    "wrap_openai",
    "PrefetchMiddleware",
    "PrefetchResult",
]
