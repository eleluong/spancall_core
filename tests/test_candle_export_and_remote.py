"""Tests for Candle Safetensors bundle export, parity fixtures, and RemoteResolver."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch
from safetensors.torch import load_file

from scripts.runtime.export_parity_fixtures import _build_synthetic_resolver, export_parity_fixtures
from span_template.sanitize import SPECIAL_MARKER_TOKENS
from span_template.stamp import template_fingerprint
from spancall.agent.backends.base import BaseLLMBackend
from spancall.agent.router import RouterMode, ToolCallRouter
from spancall.combine import CombinePolicy, SpanCallLLM
from spancall.data.schema import ParameterSchema, ToolDefinition
from spancall.infer.export import expected_head_param_count, export_candle_bundle
from spancall.infer.remote import RemoteModelClient, RemoteResolver, _JsonTransport


class _StubLLMBackend(BaseLLMBackend):
    def __init__(self) -> None:
        self.calls: int = 0

    def generate_tool_call(
        self,
        messages: List[Dict[str, Any]],
        tools: List[ToolDefinition],
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        self.calls += 1
        return {
            "tool_name": tools[0].name if tools else None,
            "arguments": {"items": ["a", "b"]} if tools else {},
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "latency_ms": 1.0,
        }

    def generate_response(self, messages: List[Dict[str, Any]], temperature: float = 0.0) -> str:
        return "ok"


def test_export_candle_bundle_normalizes_keys_dtypes_and_vocab(tmp_path: Path) -> None:
    resolver, rc = _build_synthetic_resolver(max_cands=1536, hidden_size=32, head_dim=16)
    rc["max_cands"] = 1536
    rc["max_tokens_per_batch"] = 8192

    bundle_dir = tmp_path / "bundle"
    summary = export_candle_bundle(
        resolver.model,
        resolver.tokenizer,
        bundle_dir,
        resolve_config=rc,
        backbone_dtype="bf16",
    )

    assert (bundle_dir / "model.safetensors").is_file()
    assert (bundle_dir / "config.json").is_file()
    assert (bundle_dir / "tokenizer.json").is_file()
    assert (bundle_dir / "resolve_config.json").is_file()

    tensors = load_file(str(bundle_dir / "model.safetensors"))
    assert any(k.startswith("backbone.") for k in tensors)
    assert not any(k.startswith("backbone.backbone.") for k in tensors)
    for k, t in tensors.items():
        if k.startswith(("tool_head.", "pointer_head.")):
            assert t.dtype == torch.float32, f"{k} must stay fp32, got {t.dtype}"
        elif k.startswith("backbone.") and t.is_floating_point():
            assert t.dtype == torch.bfloat16, f"{k} expected bf16, got {t.dtype}"

    cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["vocab_size"] == len(resolver.tokenizer)

    tok_json = json.loads((bundle_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added = {entry["content"] for entry in tok_json.get("added_tokens", [])}
    for tok in SPECIAL_MARKER_TOKENS:
        assert tok in added

    out_rc = json.loads((bundle_dir / "resolve_config.json").read_text(encoding="utf-8"))
    assert out_rc["max_cands"] == 1536
    assert out_rc["max_tokens_per_batch"] == 8192
    assert isinstance(out_rc["pad_token_id"], int)
    assert out_rc["template_stamp"] == template_fingerprint()
    assert out_rc["head_param_count"] == expected_head_param_count(32, 16, 16)
    assert summary["head_param_count"] == out_rc["head_param_count"]


def test_export_parity_fixtures_synthetic(tmp_path: Path) -> None:
    out = export_parity_fixtures(out_dir=tmp_path / "parity", synthetic=True, limit=2)
    doc = json.loads(Path(out["fixtures_path"]).read_text(encoding="utf-8"))
    assert doc["n_fixtures"] == 2
    assert doc["template_stamp"] == template_fingerprint()
    f0 = doc["fixtures"][0]
    assert f0["neural"]["step1"] is not None
    assert len(f0["neural"]["step1"]["tool_logits"]) == 2
    assert len(f0["neural"]["step2"]["span_logits"]) > 0
    assert "tool_scores" in f0["result"]["features"]


def _mock_resolve(req: Mapping[str, Any]) -> Dict[str, Any]:
    tools = req["tools"]
    first = tools[0]
    is_complex = any(p["param_type"] in ("array", "object") for p in first["parameters"])
    if is_complex:
        return {
            "hit": True,
            "status": "hit",
            "tool_name": first["name"],
            "payload": {"items": ["x"]},
            "payload_partial": {"items": ["x"]},
            "missing_required": [],
            "missing_optional": [],
            "joint_margin": 0.9,
            "accept_score": 0.95,
            "confidence": 0.95,
            "latency_ms": 2.5,
            "calls": [
                {
                    "call_index": 0,
                    "tool_name": first["name"],
                    "payload": {"items": ["x"]},
                    "status": "hit",
                    "hit": True,
                    "confidence": 0.95,
                    "joint_margin": 0.9,
                    "tool_prob": 0.98,
                    "missing_required": [],
                }
            ],
            "parameters": {},
            "abstain_reason": None,
            "error_reason": None,
            "features": {"resolve_mode": "two_step", "tool_scores": {first["name"]: 0.98}},
        }
    return {
        "hit": True,
        "status": "hit",
        "tool_name": first["name"],
        "payload": {"city": "Hanoi"},
        "payload_partial": {"city": "Hanoi"},
        "missing_required": [],
        "missing_optional": [],
        "joint_margin": 0.85,
        "accept_score": 0.96,
        "confidence": 0.96,
        "latency_ms": 2.1,
        "calls": [
            {
                "call_index": 0,
                "tool_name": first["name"],
                "payload": {"city": "Hanoi"},
                "status": "hit",
                "hit": True,
                "confidence": 0.96,
                "joint_margin": 0.85,
                "tool_prob": 0.99,
                "missing_required": [],
            }
        ],
        "parameters": {
            "city": {
                "name": "city",
                "value": "Hanoi",
                "confidence": 0.96,
                "margin": 0.85,
                "source_type": "utterance",
                "char_span": [11, 16],
                "p_abstain": 0.0,
            }
        },
        "abstain_reason": None,
        "error_reason": None,
        "features": {"resolve_mode": "two_step", "tool_scores": {first["name"]: 0.99}},
    }


def _mock_request_json(
    method: str,
    path: str,
    body: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    # Round-trip through JSON to verify wire serializability of all request fields.
    wire_body = json.loads(json.dumps(body)) if body is not None else {}
    if method == "GET" and path == "/health":
        return {"status": "ok", "model_loaded": True, "device": "Cpu", "dtype": "F32"}
    if method == "GET" and path == "/v1/info":
        return {"backbone_type": "modernbert", "max_cands": 2048}
    if method == "POST" and path == "/v1/forward/step1":
        n_t = len(wire_body["tool_positions"][0])
        return {"tool_logits": [[1.0] * n_t], "enc_ms": 1.2, "heads_ms": 0.1}
    if method == "POST" and path == "/v1/forward/step2":
        k = len(wire_body["param_positions"][0])
        c = len(wire_body["cand_starts"][0][0]) if k else 0
        return {"span_logits": [[[0.5] * c for _ in range(k)]], "enc_ms": 1.4, "heads_ms": 0.2}
    if method == "POST" and path == "/v1/resolve":
        return _mock_resolve(wire_body)
    if method == "POST" and path == "/v1/resolve/batch":
        return {"results": [_mock_resolve(r) for r in wire_body["requests"]]}
    raise AssertionError(f"Unexpected route: {method} {path}")


def test_remote_clients_and_router_integration() -> None:
    tcp_transport = _JsonTransport("http://127.0.0.1:8080/api")
    assert tcp_transport.scheme == "http"
    assert tcp_transport.host == "127.0.0.1"
    assert tcp_transport.port == 8080
    assert tcp_transport.base_path == "/api"

    unix_transport = _JsonTransport(base_url=None, unix_socket="/tmp/spancall.sock")
    assert unix_transport.unix_socket == "/tmp/spancall.sock"

    mc = RemoteModelClient("http://127.0.0.1:8080")
    mc._transport.request_json = _mock_request_json  # type: ignore[method-assign]
    assert mc.health()["model_loaded"] is True
    assert mc.info()["max_cands"] == 2048
    s1 = mc.forward_step1([[1, 2, 3]], [[1, 1, 1]], [[1, 2]], [0])
    assert s1["tool_logits"] == [[1.0, 1.0]]
    s2 = mc.forward_step2([[1, 2, 3]], [[1, 1, 1]], [[1]], [[[0, 1]]], [[[0, 2]]])
    assert s2["span_logits"] == [[[0.5, 0.5]]]

    resolver = RemoteResolver("http://127.0.0.1:8080", min_joint_margin=0.02)
    resolver._transport.request_json = _mock_request_json  # type: ignore[method-assign]
    assert resolver.supports_context_schemas is True
    assert resolver.supports_candidate_parity is True

    weather = ToolDefinition(
        name="get_weather",
        description="Get weather",
        parameters=[
            ParameterSchema(name="city", description="City", param_type="string", required=True)
        ],
    )
    batch_tool = ToolDefinition(
        name="batch_lookup",
        description="Batch lookup",
        parameters=[
            ParameterSchema(
                name="items",
                description="Items",
                param_type="array",
                items_type="string",
                required=True,
            )
        ],
    )

    llm = _StubLLMBackend()
    router = ToolCallRouter(resolver=resolver, llm_backend=llm, mode=RouterMode.ROUTER_SCHEMA)

    # Scalar hit stays on SpanCall (0 LLM calls)
    res_hit, _trace = router.route_turn(
        "Weather in Hanoi",
        [{"role": "user", "content": "Weather in Hanoi"}],
        [weather],
    )
    assert res_hit["hit"] is True
    assert res_hit["spancall"] is True
    assert res_hit["arguments"] == {"city": "Hanoi"}
    assert llm.calls == 0

    # Complex array schema gates to LLM fallback
    res_complex, _trace2 = router.route_turn(
        "Batch lookup a and b",
        [{"role": "user", "content": "Batch lookup a and b"}],
        [batch_tool],
    )
    assert res_complex["spancall"] is False
    assert llm.calls == 1

    # Batch API + SpanCallLLM
    batch_out = resolver.resolve_candidates_batch(
        [{"tools": [weather], "utterance": "Weather in Hanoi", "now": "2026-10-23"}]
    )
    assert len(batch_out) == 1 and batch_out[0].payload == {"city": "Hanoi"}

    caller = SpanCallLLM(resolver=resolver, policy=CombinePolicy.SPANCALL_ONLY)
    outcome = caller("Weather in Hanoi", tools=[weather], now="2026-10-23")
    assert outcome.hit is True
    assert outcome.source == "spancall"
    assert outcome.arguments == {"city": "Hanoi"}

    # Verify decoder/search options flow into /v1/resolve payloads.
    captured: List[Mapping[str, Any]] = []

    def _capture_request(
        method: str, path: str, body: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        if path == "/v1/resolve" and body is not None:
            captured.append(json.loads(json.dumps(body)))
        return _mock_request_json(method, path, body)

    custom_resolver = RemoteResolver(
        "http://127.0.0.1:8080",
        decoder_top_k=7,
        list_decode_max_items=16,
        list_decode_rel_threshold=0.2,
        list_decode_step_ratio=0.3,
        joint_search_max_nodes=1234,
    )
    custom_resolver._transport.request_json = _capture_request  # type: ignore[method-assign]
    custom_resolver.try_resolve_candidates([weather], "Weather in Hanoi")
    assert len(captured) == 1
    opts = captured[0]["options"]
    assert opts["decoder_top_k"] == 7
    assert opts["list_decode_max_items"] == 16
    assert opts["list_decode_rel_threshold"] == 0.2
    assert opts["list_decode_step_ratio"] == 0.3
    assert opts["joint_search_max_nodes"] == 1234


def test_export_candle_bundle_int8_with_fp16_layers(tmp_path: Path) -> None:
    resolver, rc = _build_synthetic_resolver(max_cands=1024, hidden_size=32, head_dim=16)
    bundle_dir = tmp_path / "bundle_int8"
    summary = export_candle_bundle(
        resolver.model,
        resolver.tokenizer,
        bundle_dir,
        resolve_config=rc,
        backbone_dtype="int8",
        fp16_layers=[0],
    )
    assert summary["quantized_tensor_count"] > 0
    assert summary["fp16_layers"] == [0]

    tensors = load_file(str(bundle_dir / "model.safetensors"))
    i8_keys = [k for k, t in tensors.items() if t.dtype == torch.int8]
    assert i8_keys, "Expected quantized int8 tensors in model.safetensors"
    for k in i8_keys:
        assert not k.startswith("backbone.layers.0."), f"layer 0 should stay fp16, got {k}"
        scale_key = f"{k}_scale"
        assert scale_key in tensors
        assert tensors[scale_key].dtype == torch.float32
        assert tensors[scale_key].shape[0] == tensors[k].shape[0]

    for k, t in tensors.items():
        if k.startswith(("tool_head.", "pointer_head.")):
            assert t.dtype == torch.float32, f"{k} must stay fp32"
        if k.startswith("backbone.layers.0.") and t.is_floating_point():
            assert t.dtype == torch.float16, f"layer 0 tensor {k} expected fp16"

    out_rc = json.loads((bundle_dir / "resolve_config.json").read_text(encoding="utf-8"))
    assert out_rc["quantization"] == "int8"
    assert out_rc["fp16_layers"] == [0]
