"""Run and benchmark a SpanCall model on CTranslate2 (with optional PyTorch parity check).

Usage:
    python scripts/runtime/run_ct2_spancall.py \\
        --bundle results/ct2_v4_modernbert_8k_fp32 \\
        --device cpu \\
        --compute-type float32 \\
        --compare-pytorch convoicon/spancall-lean-v4-modernbert-8k
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

import torch

from spancall.data.schema import ParameterSchema, ToolDefinition
from spancall.infer.ct2_encoder import load_ct2_resolver

DEMO_TOOLS: List[ToolDefinition] = [
    ToolDefinition(
        name="search_flights",
        description="Search available flights between two cities",
        parameters=[
            ParameterSchema(
                name="origin", param_type="string", description="Departure city", required=True
            ),
            ParameterSchema(
                name="destination", param_type="string", description="Arrival city", required=True
            ),
            ParameterSchema(
                name="departure_date",
                param_type="string",
                description="Departure date YYYY-MM-DD",
                required=True,
            ),
            ParameterSchema(
                name="passengers",
                param_type="integer",
                description="Number of passengers",
                required=False,
            ),
        ],
    ),
    ToolDefinition(
        name="get_weather",
        description="Get current weather forecast for a city",
        parameters=[
            ParameterSchema(
                name="location", param_type="string", description="City name", required=True
            ),
            ParameterSchema(
                name="unit",
                param_type="string",
                description="Temperature unit",
                required=False,
                enum=["celsius", "fahrenheit"],
            ),
        ],
    ),
    ToolDefinition(
        name="book_hotel",
        description="Book a hotel room in a city",
        parameters=[
            ParameterSchema(
                name="city", param_type="string", description="City name", required=True
            ),
            ParameterSchema(
                name="check_in", param_type="string", description="Check-in date", required=True
            ),
            ParameterSchema(
                name="nights", param_type="integer", description="Number of nights", required=True
            ),
        ],
    ),
]

DEMO_PROMPTS: List[Dict[str, Any]] = [
    {
        "label": "flight_search",
        "utterance": "Find flights from San Francisco to Tokyo on 2026-12-15 for 2 passengers.",
        "now": "2026-12-08",
    },
    {
        "label": "weather_check",
        "utterance": "What's the weather like in Hanoi in celsius?",
        "now": "2026-12-08",
    },
    {
        "label": "hotel_booking",
        "utterance": "Please book a hotel in Paris checking in on 2026-12-20 for 3 nights.",
        "now": "2026-12-08",
    },
    {
        "label": "abstention_chitchat",
        "utterance": "Tell me a short joke about compilers.",
        "now": "2026-12-08",
    },
]


def _format_result(res: Any) -> Dict[str, Any]:
    return {
        "hit": bool(res.hit),
        "status": res.status,
        "tool_name": res.tool_name,
        "payload": res.payload,
        "joint_margin": round(float(res.joint_margin), 4) if res.joint_margin is not None else None,
        "error_reason": getattr(res, "error_reason", None),
    }


def _load_pytorch_reference(source: str) -> Any:
    """Load PyTorch LeanResolver from cached checkpoint without downloading unused base weights."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from span_template.sanitize import SPECIAL_MARKER_TOKENS
    from spancall.hub import _resolve_file
    from spancall.lean.model import LeanSpanCallModel
    from spancall.lean.resolver import LeanResolver
    from spancall.model.encoder import SpanCallTransformerEncoder

    with open(_resolve_file(source, "resolve_config.json", None), encoding="utf-8") as fh:
        cfg = json.load(fh)
    backbone_name = cfg.get("backbone_name") or cfg.get("backbone")
    trust = bool(cfg.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=trust)
    bb_cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=trust)
    if hasattr(bb_cfg, "reference_compile"):
        bb_cfg.reference_compile = False
    hf_backbone = AutoModel.from_config(bb_cfg, trust_remote_code=trust)
    encoder = SpanCallTransformerEncoder(
        model_name_or_path=backbone_name,
        tokenizer=tokenizer,
        backbone=hf_backbone,
        trust_remote_code=trust,
    )
    encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
    model = LeanSpanCallModel(
        encoder=encoder,
        head_dim=int(cfg["head_dim"]),
        max_span_width=int(cfg.get("max_span_width", 16)),
        hidden_dim=encoder.hidden_dim,
    )
    state = torch.load(
        _resolve_file(source, "model.pt", None), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return LeanResolver(
        model=model,
        encoder=encoder,
        tokenizer=tokenizer,
        max_seq_len=cfg.get("max_seq_len"),
        max_span_width=int(cfg.get("max_span_width", 16)),
        max_cands=int(cfg.get("max_cands", 1024)),
        min_joint_margin=cfg.get("min_joint_margin"),
        resolve_mode=cfg.get("resolve_mode", "two_step"),
        collapse_guard=bool(cfg.get("collapse_guard", True)),
        prevent_param_collapse=bool(cfg.get("prevent_param_collapse", True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpanCall on CTranslate2.")
    parser.add_argument(
        "--bundle", required=True, help="Path to CTranslate2 SpanCall bundle directory"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"])
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--intra-threads", type=int, default=0)
    parser.add_argument(
        "--compare-pytorch", default=None, help="Optional HF repo/dir for PyTorch parity comparison"
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    ct2_resolver = load_ct2_resolver(
        args.bundle,
        device=args.device,
        compute_type=args.compute_type,
        intra_threads=args.intra_threads,
    )
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Loaded CTranslate2 bundle '{args.bundle}' on {args.device} ({args.compute_type}) in {load_ms:.1f} ms"
    )

    pt_resolver = None
    if args.compare_pytorch:
        t0 = time.perf_counter()
        pt_resolver = _load_pytorch_reference(args.compare_pytorch)
        print(
            f"Loaded PyTorch reference '{args.compare_pytorch}' in {(time.perf_counter() - t0) * 1000.0:.1f} ms"
        )

    # Warmup
    _ = ct2_resolver.try_resolve_candidates(
        DEMO_TOOLS, DEMO_PROMPTS[0]["utterance"], now=DEMO_PROMPTS[0]["now"]
    )
    if pt_resolver is not None:
        _ = pt_resolver.try_resolve_candidates(
            DEMO_TOOLS, DEMO_PROMPTS[0]["utterance"], now=DEMO_PROMPTS[0]["now"]
        )

    ct2_times: List[float] = []
    pt_times: List[float] = []
    exact_matches = 0

    for item in DEMO_PROMPTS:
        t0 = time.perf_counter()
        ct2_res = ct2_resolver.try_resolve_candidates(
            DEMO_TOOLS, item["utterance"], now=item["now"]
        )
        ct2_ms = (time.perf_counter() - t0) * 1000.0
        ct2_times.append(ct2_ms)
        ct2_fmt = _format_result(ct2_res)

        print(f'\n[{item["label"]}] "{item["utterance"]}"')
        print(f"  CTranslate2 ({ct2_ms:6.1f} ms): {json.dumps(ct2_fmt)}")

        if pt_resolver is not None:
            t0 = time.perf_counter()
            pt_res = pt_resolver.try_resolve_candidates(
                DEMO_TOOLS, item["utterance"], now=item["now"]
            )
            pt_ms = (time.perf_counter() - t0) * 1000.0
            pt_times.append(pt_ms)
            pt_fmt = _format_result(pt_res)
            match = (
                ct2_res.hit == pt_res.hit
                and ct2_res.tool_name == pt_res.tool_name
                and ct2_res.payload == pt_res.payload
            )
            exact_matches += int(match)
            print(f"  PyTorch CPU ({pt_ms:6.1f} ms): {json.dumps(pt_fmt)}  | match={match}")

    mean_ct2 = sum(ct2_times) / len(ct2_times)
    print(f"\nMean CTranslate2 latency: {mean_ct2:.1f} ms/turn")
    if pt_times:
        mean_pt = sum(pt_times) / len(pt_times)
        print(
            f"Mean PyTorch CPU latency: {mean_pt:.1f} ms/turn "
            f"(speedup: {mean_pt / mean_ct2:.2f}x, exact parity: {exact_matches}/{len(DEMO_PROMPTS)})"
        )


if __name__ == "__main__":
    main()
