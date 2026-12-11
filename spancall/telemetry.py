"""Structured observability events and telemetry sinks (Layer 1)."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Protocol

__all__ = [
    "SpanCallEvent",
    "EventSink",
    "CallbackSink",
    "JsonlEventSink",
    "ShadowAggregator",
]


@dataclass
class SpanCallEvent:
    """Telemetry record emitted per routing/prefetch decision."""

    request_id: str
    policy: str
    decision: str
    source: str
    spancall_ms: float
    llm_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_tokens_saved: int
    tool_name: Optional[str] = None
    joint_margin: Optional[float] = None
    abstain_or_gate_reason: Optional[str] = None
    shadow_matched: Optional[bool] = None
    shadow_false_hit_on_prose: Optional[bool] = None
    resolve_mode: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventSink(Protocol):
    def emit(self, event: SpanCallEvent) -> None: ...


class CallbackSink:
    """Wrap any callable ``fn(SpanCallEvent)`` as an ``EventSink``."""

    def __init__(self, fn: Callable[[SpanCallEvent], Any]) -> None:
        self._fn = fn

    def emit(self, event: SpanCallEvent) -> None:
        self._fn(event)


class JsonlEventSink:
    """Thread-safe append-only JSONL telemetry sink."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, event: SpanCallEvent) -> None:
        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class ShadowAggregator:
    """In-memory roll-up of live + shadow rollout telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total = 0
        self.spancall_hits = 0
        self.hybrid_fills = 0
        self.llm_fallbacks = 0
        self.shadow_total = 0
        self.shadow_spancall_would_hit = 0
        self.shadow_matched = 0
        self.shadow_false_hit_on_prose = 0
        self.estimated_tokens_saved = 0
        self.by_tool: Dict[str, Dict[str, int]] = {}

    def emit(self, event: SpanCallEvent) -> None:
        with self._lock:
            self.total += 1
            self.estimated_tokens_saved += int(event.estimated_tokens_saved or 0)
            if event.decision == "spancall_hit":
                self.spancall_hits += 1
            elif event.decision == "hybrid_fill":
                self.hybrid_fills += 1
            elif event.decision == "llm_fallback":
                self.llm_fallbacks += 1
            elif event.decision == "shadow_comparison":
                self.shadow_total += 1
                if event.tool_name is not None and event.abstain_or_gate_reason is None:
                    self.shadow_spancall_would_hit += 1
                if event.shadow_matched is True:
                    self.shadow_matched += 1
                if event.shadow_false_hit_on_prose is True:
                    self.shadow_false_hit_on_prose += 1

            tname = event.tool_name or "__none__"
            bucket = self.by_tool.setdefault(tname, {"total": 0, "hits": 0, "shadow_matched": 0})
            bucket["total"] += 1
            if event.decision == "spancall_hit":
                bucket["hits"] += 1
            if event.shadow_matched is True:
                bucket["shadow_matched"] += 1

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            hit_rate = self.spancall_hits / self.total if self.total else 0.0
            shadow_agr = (
                self.shadow_matched / self.shadow_total if self.shadow_total else 0.0
            )
            prose_fpr = (
                self.shadow_false_hit_on_prose / self.shadow_total if self.shadow_total else 0.0
            )
            return {
                "total": self.total,
                "spancall_hits": self.spancall_hits,
                "hybrid_fills": self.hybrid_fills,
                "llm_fallbacks": self.llm_fallbacks,
                "hit_rate": hit_rate,
                "shadow_total": self.shadow_total,
                "shadow_matched": self.shadow_matched,
                "shadow_agreement": shadow_agr,
                "shadow_false_hit_on_prose": self.shadow_false_hit_on_prose,
                "shadow_prose_fpr": prose_fpr,
                "estimated_tokens_saved": self.estimated_tokens_saved,
                "by_tool": {k: dict(v) for k, v in self.by_tool.items()},
            }
