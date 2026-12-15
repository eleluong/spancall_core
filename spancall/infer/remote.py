"""Zero-PyTorch HTTP / Unix-socket clients for ``spancall-server`` (Candle).

Provides:
- :class:`RemoteModelClient`: Stage 1 client wrapping ``/v1/forward/step1`` and
  ``/v1/forward/step2`` for neural offload.
- :class:`RemoteResolver`: Stage 2 :class:`~spancall.infer.base.BaseResolver`
  drop-in client wrapping ``/v1/resolve`` and ``/v1/resolve/batch`` so
  ``ToolCallRouter``, ``ReActAgentLoop``, ``SpanCallLLM``, and
  ``ToolCallEvaluator`` run without ``torch`` or ``transformers`` installed.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from spancall.data.schema import ToolDefinition
from spancall.infer.base import BaseResolver, BaseResolveResult, ParameterResolution


@dataclass
class RemoteCallResult:
    """Wire mirror of ``LeanCallResult`` (torch-free)."""

    tool_name: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
    parameters: Dict[str, ParameterResolution] = field(default_factory=dict)
    joint_margin: float = 0.0
    confidence: float = 0.0
    status: str = "abstain"
    hit: bool = False
    missing_required: List[str] = field(default_factory=list)
    call_index: int = 0
    tool_prob: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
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
class RemoteResolveResult(BaseResolveResult):
    """Wire mirror of ``LeanResolveResult`` (torch-free)."""

    error_reason: Optional[str] = None
    calls: List[RemoteCallResult] = field(default_factory=list)


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 connection over a local Unix domain socket."""

    def __init__(self, socket_path: str, timeout: float = 10.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class _JsonTransport:
    """Minimal stdlib HTTP/Unix-socket JSON transport (no third-party deps)."""

    def __init__(
        self,
        base_url: Optional[str] = "http://127.0.0.1:8080",
        *,
        unix_socket: Optional[str] = None,
        timeout_s: float = 10.0,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        if not unix_socket and not base_url:
            raise ValueError("Provide either base_url or unix_socket")
        self.unix_socket = unix_socket
        self.timeout_s = float(timeout_s)
        self.default_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
            **dict(headers or {}),
        }
        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        if unix_socket:
            self.scheme = "http"
            self.host = "localhost"
            self.port = None
            self.base_path = ""
        else:
            parsed = urllib.parse.urlparse(str(base_url))
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError(f"Unsupported base_url: {base_url!r}")
            self.scheme = parsed.scheme
            self.host = parsed.hostname
            self.port = parsed.port
            self.base_path = parsed.path.rstrip("/")

    def _open_conn(self) -> http.client.HTTPConnection:
        if self.unix_socket:
            return _UnixHTTPConnection(self.unix_socket, timeout=self.timeout_s)
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout_s)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def request_json(
        self,
        method: str,
        path: str,
        body: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        full_path = f"{self.base_path}{path}"
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = dict(self.default_headers)
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                if self._conn is None:
                    self._conn = self._open_conn()
                try:
                    self._conn.request(method, full_path, body=payload, headers=headers)
                    resp = self._conn.getresponse()
                    raw = resp.read()
                    if resp.will_close:
                        self._conn.close()
                        self._conn = None
                    if resp.status >= 400:
                        msg = raw.decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"spancall-server {method} {path} returned HTTP {resp.status}: {msg}"
                        )
                    if not raw:
                        return {}
                    return json.loads(raw.decode("utf-8"))
                except (http.client.HTTPException, OSError):
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    if attempt == 0 and reused:
                        continue
                    raise
        return {}


def _serialize_tool(tool: ToolDefinition) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "name": tool.name,
        "description": tool.description or "",
        "risk_tier": getattr(tool, "risk_tier", "read_only") or "read_only",
        "parameters": [
            {
                "name": p.name,
                "description": p.description or "",
                "param_type": p.param_type or "string",
                "required": bool(p.required),
                "enum": list(p.enum) if p.enum is not None else None,
                "default": p.default,
                "items_type": p.items_type,
                "entity_class": p.entity_class,
            }
            for p in (tool.parameters or ())
        ],
    }
    obj_paths = getattr(tool, "object_paths", None)
    if obj_paths:
        out["object_paths"] = {str(k): list(v) for k, v in obj_paths.items()}
    return out


def _serialize_now(now: Optional[Any]) -> Optional[str]:
    if now is None:
        return None
    if isinstance(now, (date, datetime)):
        return now.isoformat()[:10]
    return str(now)


def _serialize_recent(recent_context: Optional[Sequence[Any]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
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


def _deserialize_resolve_result(data: Mapping[str, Any]) -> RemoteResolveResult:
    params: Dict[str, ParameterResolution] = {}
    for pname, raw in (data.get("parameters") or {}).items():
        if not isinstance(raw, Mapping):
            continue
        span = raw.get("char_span")
        char_span: Optional[Tuple[int, int]] = (
            (int(span[0]), int(span[1]))
            if isinstance(span, (list, tuple)) and len(span) == 2
            else None
        )
        params[str(pname)] = ParameterResolution(
            name=str(raw.get("name", pname)),
            value=raw.get("value"),
            confidence=float(raw.get("confidence", 0.0) or 0.0),
            margin=float(raw.get("margin", 0.0) or 0.0),
            source_type=str(raw.get("source_type", "value")),
            char_span=char_span,
            p_abstain=float(raw.get("p_abstain", 0.0) or 0.0),
        )

    calls: List[RemoteCallResult] = []
    for raw_c in data.get("calls") or ():
        if not isinstance(raw_c, Mapping):
            continue
        calls.append(
            RemoteCallResult(
                tool_name=raw_c.get("tool_name"),
                payload=dict(raw_c.get("payload") or {}),
                parameters={},
                joint_margin=float(raw_c.get("joint_margin", 0.0) or 0.0),
                confidence=float(raw_c.get("confidence", 0.0) or 0.0),
                status=str(raw_c.get("status", "abstain")),
                hit=bool(raw_c.get("hit", False)),
                missing_required=list(raw_c.get("missing_required") or []),
                call_index=int(raw_c.get("call_index", len(calls))),
                tool_prob=float(raw_c.get("tool_prob", 0.0) or 0.0),
            )
        )

    return RemoteResolveResult(
        hit=bool(data.get("hit", False)),
        tool_name=data.get("tool_name"),
        payload=dict(data["payload"]) if data.get("payload") is not None else None,
        parameters=params,
        joint_margin=float(data.get("joint_margin", 0.0) or 0.0),
        accept_score=float(data.get("accept_score", 1.0 if data.get("hit") else 0.0) or 0.0),
        abstain_reason=data.get("abstain_reason"),
        latency_ms=float(data.get("latency_ms", 0.0) or 0.0),
        features=dict(data.get("features") or {}),
        status=str(data.get("status", "hit" if data.get("hit") else "abstain")),
        payload_partial=dict(data.get("payload_partial") or {}),
        missing_required=list(data.get("missing_required") or []),
        missing_optional=list(data.get("missing_optional") or []),
        confidence=float(data.get("confidence", 0.0) or 0.0),
        error_reason=data.get("error_reason"),
        calls=calls,
    )


class RemoteModelClient:
    """Stage 1 client for neural-only offload to ``spancall-server``."""

    def __init__(
        self,
        base_url: Optional[str] = "http://127.0.0.1:8080",
        *,
        unix_socket: Optional[str] = None,
        timeout_s: float = 10.0,
        headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._transport = _JsonTransport(
            base_url=base_url,
            unix_socket=unix_socket,
            timeout_s=timeout_s,
            headers=headers,
        )

    def health(self) -> Dict[str, Any]:
        return self._transport.request_json("GET", "/health")

    def info(self) -> Dict[str, Any]:
        return self._transport.request_json("GET", "/v1/info")

    def forward_step1(
        self,
        input_ids: Sequence[Sequence[int]],
        attention_mask: Sequence[Sequence[int]],
        tool_positions: Sequence[Sequence[int]],
        cls_position: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "input_ids": [list(r) for r in input_ids],
            "attention_mask": [list(r) for r in attention_mask],
            "tool_positions": [list(r) for r in tool_positions],
        }
        if cls_position is not None:
            body["cls_position"] = list(cls_position)
        return self._transport.request_json("POST", "/v1/forward/step1", body)

    def forward_step2(
        self,
        input_ids: Sequence[Sequence[int]],
        attention_mask: Sequence[Sequence[int]],
        param_positions: Sequence[Sequence[int]],
        cand_starts: Sequence[Sequence[Sequence[int]]],
        cand_ends: Sequence[Sequence[Sequence[int]]],
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "input_ids": [list(r) for r in input_ids],
            "attention_mask": [list(r) for r in attention_mask],
            "param_positions": [list(r) for r in param_positions],
            "cand_starts": [[list(c) for c in row] for row in cand_starts],
            "cand_ends": [[list(c) for c in row] for row in cand_ends],
        }
        return self._transport.request_json("POST", "/v1/forward/step2", body)


class RemoteResolver(BaseResolver):
    """Stage 2 zero-PyTorch ``BaseResolver`` backed by ``spancall-server``."""

    supports_context_schemas: bool = True
    supports_candidate_parity: bool = True

    def __init__(
        self,
        base_url: Optional[str] = "http://127.0.0.1:8080",
        *,
        unix_socket: Optional[str] = None,
        timeout_s: float = 10.0,
        headers: Optional[Mapping[str, str]] = None,
        max_calls: int = 1,
        call_min_prob: float = 0.25,
        call_min_prob_ratio: float = 0.5,
        min_joint_margin: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_posterior: Optional[float] = None,
        collapse_guard: bool = True,
        prevent_param_collapse: bool = True,
        list_decode: bool = True,
        temperature: Optional[float] = None,
        candidate_pack_fill: str = "stratified",
        decoder_top_k: int = 5,
        list_decode_max_items: int = 32,
        list_decode_rel_threshold: float = 0.25,
        list_decode_step_ratio: float = 0.35,
        joint_search_max_nodes: int = 50_000,
        skip_step2_if_complex: bool = False,
        resolve_mode: Optional[str] = "single_pass",
        verbose: bool = False,
    ) -> None:
        self._transport = _JsonTransport(
            base_url=base_url,
            unix_socket=unix_socket,
            timeout_s=timeout_s,
            headers=headers,
        )
        self.default_options: Dict[str, Any] = {
            "max_calls": max(1, int(max_calls)),
            "call_min_prob": float(call_min_prob),
            "call_min_prob_ratio": float(call_min_prob_ratio),
            "min_joint_margin": float(min_joint_margin) if min_joint_margin is not None else None,
            "min_confidence": float(min_confidence) if min_confidence is not None else None,
            "min_posterior": float(min_posterior) if min_posterior is not None else None,
            "collapse_guard": bool(collapse_guard),
            "prevent_param_collapse": bool(prevent_param_collapse),
            "list_decode": bool(list_decode),
            "temperature": float(temperature) if temperature is not None else None,
            "candidate_pack_fill": str(candidate_pack_fill),
            "decoder_top_k": max(1, int(decoder_top_k)),
            "list_decode_max_items": max(1, int(list_decode_max_items)),
            "list_decode_rel_threshold": float(list_decode_rel_threshold),
            "list_decode_step_ratio": float(list_decode_step_ratio),
            "joint_search_max_nodes": max(1, int(joint_search_max_nodes)),
            "skip_step2_if_complex": bool(skip_step2_if_complex),
            "resolve_mode": str(resolve_mode) if resolve_mode is not None else None,
            "verbose": bool(verbose),
        }

    def health(self) -> Dict[str, Any]:
        return self._transport.request_json("GET", "/health")

    def info(self) -> Dict[str, Any]:
        return self._transport.request_json("GET", "/v1/info")

    def _build_request_payload(
        self,
        candidate_schemas: Sequence[ToolDefinition],
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Optional[Any] = None,
        options_override: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        opts = dict(self.default_options)
        if options_override:
            opts.update(options_override)
        return {
            "utterance": utterance,
            "tools": [_serialize_tool(t) for t in candidate_schemas],
            "recent_context": _serialize_recent(recent_context),
            "now": _serialize_now(now),
            "options": opts,
        }

    def try_resolve(
        self,
        schema: ToolDefinition,
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Optional[Any] = None,
        **kwargs: Any,
    ) -> RemoteResolveResult:
        return self.try_resolve_candidates(
            [schema], utterance, recent_context=recent_context, now=now, **kwargs
        )

    def try_resolve_candidates(
        self,
        candidate_schemas: List[ToolDefinition],
        utterance: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        now: Optional[Any] = None,
        **kwargs: Any,
    ) -> RemoteResolveResult:
        if not candidate_schemas:
            return RemoteResolveResult(
                hit=False,
                status="abstain",
                abstain_reason="no_candidates",
                error_reason="no_candidates",
                features={"n_candidates": 0, "empty_candidates": True},
            )
        override = kwargs.get("options") if isinstance(kwargs.get("options"), Mapping) else None
        payload = self._build_request_payload(
            candidate_schemas,
            utterance,
            recent_context=recent_context,
            now=now,
            options_override=override,
        )
        raw = self._transport.request_json("POST", "/v1/resolve", payload)
        return _deserialize_resolve_result(raw)

    def resolve_candidates_batch(
        self,
        items: Sequence[Mapping[str, Any]],
    ) -> List[RemoteResolveResult]:
        """Batch resolve via ``POST /v1/resolve/batch``.

        Each item is a dict with ``tools`` (list of ``ToolDefinition``),
        ``utterance``, and optional ``recent_context`` / ``now`` / ``options``.
        """
        reqs = [
            self._build_request_payload(
                item["tools"],
                item["utterance"],
                recent_context=item.get("recent_context"),
                now=item.get("now"),
                options_override=item.get("options"),
            )
            for item in items
        ]
        raw = self._transport.request_json("POST", "/v1/resolve/batch", {"requests": reqs})
        return [_deserialize_resolve_result(r) for r in (raw.get("results") or ())]
