"""Export a Candle bundle + golden PyTorch parity fixtures for Rust verification.

Usage:
    # From a trained checkpoint (local dir or HF repo):
    python scripts/runtime/export_parity_fixtures.py --checkpoint convoicon/spancall-lean-v3-3 --out results/candle_parity --limit 200

    # Offline synthetic ModernBERT bundle (CI / unit test):
    python scripts/runtime/export_parity_fixtures.py --synthetic --out /tmp/candle_synth --limit 5
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from span_template.sanitize import SPECIAL_MARKER_TOKENS
from span_template.stamp import template_fingerprint
from span_template.template import build_input_multi, tokenize_legend
from spancall.agent.context import select_recent_context
from spancall.data.align import tooldef_to_template_tool
from spancall.data.schema import ToolDefinition, UnifiedSample
from spancall.infer.export import expected_head_param_count, export_candle_bundle
from spancall.lean.model import LeanSpanCallModel
from spancall.lean.resolver import LeanResolver, _to_date, _to_recent_rows
from spancall.model.encoder import SpanCallTransformerEncoder


def _build_synthetic_resolver(
    *,
    vocab_extra: Optional[Sequence[str]] = None,
    max_seq_len: int = 2048,
    max_cands: int = 256,
    max_span_width: int = 16,
    hidden_size: int = 32,
    head_dim: int = 16,
    seed: int = 42,
) -> tuple[LeanResolver, Dict[str, Any]]:
    """Build a deterministic tiny ModernBERT LeanResolver + fast tokenizer for offline parity."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

    torch.manual_seed(seed)
    byte_vocab: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
    # Byte-level printable ASCII + unicode fallback via ByteLevel pre_tokenizer
    alphabet = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        " .,;:!?-_/'\"()[]{}=+<>|@#$%^&*~`\n\t\\"
    )
    for ch in alphabet:
        if ch not in byte_vocab:
            byte_vocab[ch] = len(byte_vocab)

    tok_backend = Tokenizer(models.WordLevel(vocab=byte_vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok_backend.decoder = decoders.Fuse()

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=max_seq_len,
    )
    fast_tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})

    cfg = ModernBertConfig(
        vocab_size=len(fast_tok),
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=max_seq_len,
        local_attention=64,
        global_attn_every_n_layers=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        cls_token_id=1,
        sep_token_id=1,
    )
    bb = ModernBertModel(cfg)
    encoder = SpanCallTransformerEncoder(
        model_name_or_path="synthetic-modernbert-tiny",
        hidden_dropout_prob=0.0,
        tokenizer=fast_tok,
        backbone=bb,
        bidirectional=False,
    )
    encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
    model = LeanSpanCallModel(
        encoder=encoder,
        head_dim=head_dim,
        max_span_width=max_span_width,
        hidden_dim=hidden_size,
    )
    model.eval()
    resolve_cfg = {
        "backbone_type": "modernbert",
        "backbone_name": "synthetic-modernbert-tiny",
        "head_dim": head_dim,
        "max_span_width": max_span_width,
        "max_seq_len": max_seq_len,
        "max_cands": max_cands,
        "min_joint_margin": 0.02,
        "resolve_mode": "two_step",
        "collapse_guard": True,
        "prevent_param_collapse": True,
    }
    resolver = LeanResolver(
        model=model,
        encoder=encoder,
        tokenizer=fast_tok,
        max_seq_len=max_seq_len,
        max_span_width=max_span_width,
        max_cands=max_cands,
        min_joint_margin=0.02,
        collapse_guard=True,
        prevent_param_collapse=True,
    )
    return resolver, resolve_cfg


def _default_synthetic_samples() -> List[Dict[str, Any]]:
    return [
        {
            "sample_id": "synth_flight_0",
            "utterance": "Book a flight from Hanoi to Da Nang tomorrow for 2 passengers",
            "now": "2026-10-23",
            "recent_context": [{"key": "user_tier", "value": "gold", "source": "recent"}],
            "tools": [
                {
                    "name": "search_flights",
                    "description": "Search available flights",
                    "risk_tier": "read_only",
                    "parameters": [
                        {
                            "name": "origin",
                            "description": "Origin city",
                            "param_type": "string",
                            "required": True,
                        },
                        {
                            "name": "destination",
                            "description": "Destination city",
                            "param_type": "string",
                            "required": True,
                        },
                        {
                            "name": "date",
                            "description": "Departure date",
                            "param_type": "date",
                            "required": True,
                        },
                        {
                            "name": "passengers",
                            "description": "Seat count",
                            "param_type": "integer",
                            "required": False,
                        },
                    ],
                },
                {
                    "name": "get_weather",
                    "description": "Get forecast for a city",
                    "risk_tier": "read_only",
                    "parameters": [
                        {
                            "name": "city",
                            "description": "City name",
                            "param_type": "string",
                            "required": True,
                        },
                    ],
                },
            ],
        },
        {
            "sample_id": "synth_single_tool_1",
            "utterance": "Set thermostat to 22 degrees in bedroom",
            "now": "2026-10-23",
            "recent_context": [],
            "tools": [
                {
                    "name": "set_temperature",
                    "description": "Set room temperature",
                    "risk_tier": "idempotent",
                    "parameters": [
                        {
                            "name": "temperature",
                            "description": "Target temp",
                            "param_type": "integer",
                            "required": True,
                        },
                        {
                            "name": "room",
                            "description": "Room name",
                            "param_type": "string",
                            "required": True,
                            "enum": ["living_room", "bedroom", "kitchen"],
                        },
                    ],
                }
            ],
        },
    ]


def _load_eval_samples(data_path: Path, limit: int, seed: int = 42) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(data_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            s = UnifiedSample.from_dict(json.loads(line))
            rows.append(
                {
                    "sample_id": s.sample_id,
                    "utterance": s.utterance,
                    "now": s.current_time_iso or "2026-01-01",
                    "recent_context": list(s.recent_context or []),
                    "tools": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "risk_tier": t.risk_tier,
                            "object_paths": t.object_paths,
                            "parameters": [
                                {
                                    "name": p.name,
                                    "description": p.description,
                                    "param_type": p.param_type,
                                    "required": p.required,
                                    "enum": p.enum,
                                    "default": p.default,
                                    "items_type": p.items_type,
                                    "entity_class": p.entity_class,
                                }
                                for p in t.parameters
                            ],
                        }
                        for t in s.tools
                    ],
                }
            )
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in idxs]
    return rows


def _serialize_resolve_result(res: Any) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for k, pr in (res.parameters or {}).items():
        params[k] = {
            "name": pr.name,
            "value": pr.value.isoformat() if hasattr(pr.value, "isoformat") else pr.value,
            "confidence": float(pr.confidence),
            "margin": float(pr.margin),
            "source_type": str(pr.source_type),
            "char_span": list(pr.char_span) if pr.char_span is not None else None,
            "p_abstain": float(getattr(pr, "p_abstain", 0.0)),
        }

    def _json_safe(obj: Any) -> Any:
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        if isinstance(obj, dict):
            return {str(k): _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        return obj

    return {
        "hit": bool(res.hit),
        "status": str(res.status),
        "tool_name": res.tool_name,
        "payload": _json_safe(res.payload),
        "payload_partial": _json_safe(res.payload_partial),
        "missing_required": list(res.missing_required or []),
        "missing_optional": list(res.missing_optional or []),
        "joint_margin": float(res.joint_margin),
        "accept_score": float(res.accept_score),
        "confidence": float(res.confidence),
        "abstain_reason": res.abstain_reason,
        "error_reason": res.error_reason,
        "calls": _json_safe([c.as_dict() for c in (res.calls or [])]),
        "parameters": params,
        "features": _json_safe(res.features or {}),
    }


def _compute_neural_traces(resolver: LeanResolver, sample: Dict[str, Any]) -> Dict[str, Any]:
    """Capture exact Step-1 and Step-2 tensors and PyTorch logits for a sample."""
    tools = [ToolDefinition.from_dict(t) for t in sample["tools"]]
    utterance = sample["utterance"]
    recent = sample.get("recent_context") or []
    now = sample.get("now")
    traces: Dict[str, Any] = {}

    if len(tools) > 1:
        eff_budget = resolver._residual_context_budget(tools, utterance, now=now)
        sel_recent, _ = select_recent_context(
            recent,
            tools,
            k_recent=resolver.k_recent,
            context_budget_tokens=eff_budget,
            tokenizer=resolver.tokenizer,
        )
        out1 = build_input_multi(
            [tooldef_to_template_tool(s) for s in tools],
            utterance,
            recent_context=_to_recent_rows(sel_recent),
            now=_to_date(now),
        )
        ids1, per_tok1, off1 = tokenize_legend(
            out1, resolver.tokenizer, max_len=resolver.max_seq_len
        )
        H1, cls_h1 = resolver._encode(ids1)
        tool_positions = [
            i
            for i, e in enumerate(per_tok1)
            if e is not None and e.kind == "bridge_text" and e.tool is not None
        ]
        if tool_positions:
            pos_t = torch.tensor([tool_positions], dtype=torch.long, device=H1.device)
            tool_h = H1.gather(1, pos_t.unsqueeze(-1).expand(-1, -1, H1.size(-1)))
            with torch.no_grad():
                tl = resolver.model.tool_head(tool_h, cls_h1)
            step1_logits = [float(x) for x in tl[0].detach().cpu().tolist()]
        else:
            step1_logits = []
        traces["step1"] = {
            "text": out1.text,
            "input_ids": ids1,
            "attention_mask": [1] * len(ids1),
            "offset_mapping": [list(p) for p in off1],
            "tool_positions": tool_positions,
            "cls_position": 0,
            "tool_logits": step1_logits,
        }
        scores = resolver._tool_scores(out1, H1, per_tok1)
        winner_name = scores[0][0] if scores else tools[0].name
        focus_tool = next((s for s in tools if s.name == winner_name), tools[0])
    else:
        focus_tool = tools[0]

    # Focused Step-2 (T=1) trace
    eff_budget2 = resolver._residual_context_budget([focus_tool], utterance, now=now)
    sel_recent2, _ = select_recent_context(
        recent,
        [focus_tool],
        k_recent=resolver.k_recent,
        context_budget_tokens=eff_budget2,
        tokenizer=resolver.tokenizer,
    )
    out2 = build_input_multi(
        [tooldef_to_template_tool(focus_tool)],
        utterance,
        recent_context=_to_recent_rows(sel_recent2),
        now=_to_date(now),
    )
    ids2, per_tok2, off2 = tokenize_legend(out2, resolver.tokenizer, max_len=resolver.max_seq_len)
    cand_masks, _ = resolver._candidate_masks(out2, out2.text, [focus_tool], token_offsets=off2)
    H2, _ = resolver._encode(ids2)
    anchors = [
        (str(e.text or ""), i)
        for i, e in enumerate(per_tok2)
        if e is not None
        and e.kind == "param_anchor"
        and e.value != "<|none|>"
        and (e.tool in (None, focus_tool.name))
    ]
    param_positions = [a[1] for a in anchors]
    starts_rows = [
        [a for a, _ in cand_masks[resolver._mask_key(focus_tool.name, name)]["cand_index"]]
        for name, _ in anchors
    ]
    ends_rows = [
        [b for _, b in cand_masks[resolver._mask_key(focus_tool.name, name)]["cand_index"]]
        for name, _ in anchors
    ]
    max_c = max((len(r) for r in starts_rows), default=0)
    span_logits_out: List[List[float]] = []
    if anchors and max_c > 0:
        starts_t = torch.full((1, len(anchors), max_c), -1, dtype=torch.long, device=H2.device)
        ends_t = torch.full((1, len(anchors), max_c), -1, dtype=torch.long, device=H2.device)
        for k in range(len(anchors)):
            if starts_rows[k]:
                starts_t[0, k, : len(starts_rows[k])] = torch.tensor(
                    starts_rows[k], dtype=torch.long, device=H2.device
                )
                ends_t[0, k, : len(ends_rows[k])] = torch.tensor(
                    ends_rows[k], dtype=torch.long, device=H2.device
                )
        pos_p = torch.tensor([param_positions], dtype=torch.long, device=H2.device)
        param_h = H2.gather(1, pos_p.unsqueeze(-1).expand(-1, -1, H2.size(-1)))
        with torch.no_grad():
            res_h3 = resolver.model.pointer_head(
                param_h, H2, candidate_masks={"starts": starts_t, "ends": ends_t}
            )
        span_logits_out = res_h3["span_logits"][0].detach().cpu().tolist()
        padded_starts = starts_t[0].tolist()
        padded_ends = ends_t[0].tolist()
    else:
        padded_starts = []
        padded_ends = []

    traces["step2"] = {
        "focus_tool": focus_tool.name,
        "text": out2.text,
        "input_ids": ids2,
        "attention_mask": [1] * len(ids2),
        "offset_mapping": [list(p) for p in off2],
        "param_names": [a[0] for a in anchors],
        "param_positions": param_positions,
        "cand_starts": padded_starts,
        "cand_ends": padded_ends,
        "span_logits": span_logits_out,
        "candidates": {
            p_name: [
                {
                    "tok_start": c.tok_start,
                    "tok_end": c.tok_end,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "region": c.region,
                    "canon_value": c.canon_value.isoformat()
                    if hasattr(c.canon_value, "isoformat")
                    else c.canon_value,
                    "entry_index": c.entry_index,
                }
                for c in cand_masks[resolver._mask_key(focus_tool.name, p_name)]["candidates"]
            ]
            for p_name, _ in anchors
        },
    }
    return traces


def export_parity_fixtures(
    *,
    out_dir: str | Path,
    checkpoint: Optional[str] = None,
    synthetic: bool = False,
    data_path: Optional[str | Path] = None,
    limit: int = 200,
    backbone_dtype: str = "fp32",
    seed: int = 42,
    trust_remote_code: Optional[bool] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle_dir = out / "bundle"

    if synthetic:
        resolver, rc = _build_synthetic_resolver(seed=seed)
    elif checkpoint:
        import os

        from spancall.hub import _resolve_file, load_resolver

        hf_token = token or os.environ.get("HF_TOKEN") or None
        with open(
            _resolve_file(checkpoint, "resolve_config.json", hf_token), encoding="utf-8"
        ) as fh:
            rc = json.load(fh)
        resolver = load_resolver(
            checkpoint,
            device="cpu",
            token=hf_token,
            torch_dtype="fp32",
            trust_remote_code=trust_remote_code,
        )
    else:
        raise ValueError("Provide either --checkpoint or --synthetic")

    bundle_summary = export_candle_bundle(
        resolver.model,
        resolver.tokenizer,
        bundle_dir,
        resolve_config=rc,
        backbone_dtype=backbone_dtype,
    )

    # Assertions required by docs/deployment_candle.md §10 (items #4, #5, #6)
    keys = bundle_summary["tensor_keys"]
    assert any(k.startswith("backbone.") for k in keys), "Expected normalized backbone.* keys"
    assert not any(k.startswith("backbone.backbone.") for k in keys), (
        "Found unstripped backbone.backbone.* key"
    )
    assert all(k.startswith(("backbone.", "tool_head.", "pointer_head.")) for k in keys), (
        f"Unexpected tensor key prefixes: {keys}"
    )
    exp_heads = expected_head_param_count(
        resolver.model.hidden_dim, resolver.model.head_dim, resolver.model.max_span_width
    )
    assert bundle_summary["head_param_count"] == exp_heads, (
        f"Head param count {bundle_summary['head_param_count']} != {exp_heads}"
    )
    assert bundle_summary["resolve_config"]["max_cands"] == rc.get("max_cands", 2048)

    if data_path and Path(data_path).is_file():
        samples = _load_eval_samples(Path(data_path), limit=limit, seed=seed)
    elif synthetic:
        samples = _default_synthetic_samples()[:limit]
    else:
        raise FileNotFoundError(f"Eval data file not found: {data_path}")

    fixtures: List[Dict[str, Any]] = []
    stamp = template_fingerprint()
    for sample in samples:
        tools = [ToolDefinition.from_dict(t) for t in sample["tools"]]
        res = resolver.try_resolve_candidates(
            tools,
            sample["utterance"],
            recent_context=sample.get("recent_context"),
            now=sample.get("now"),
        )
        traces = _compute_neural_traces(resolver, sample)
        fixtures.append(
            {
                "sample_id": sample["sample_id"],
                "template_stamp": stamp,
                "request": {
                    "utterance": sample["utterance"],
                    "tools": sample["tools"],
                    "recent_context": sample.get("recent_context") or [],
                    "now": sample.get("now"),
                },
                "neural": traces,
                "result": _serialize_resolve_result(res),
            }
        )

    fixtures_doc = {
        "template_stamp": stamp,
        "resolve_config": bundle_summary["resolve_config"],
        "tensor_keys": keys,
        "n_fixtures": len(fixtures),
        "fixtures": fixtures,
    }
    fixtures_path = out / "fixtures.json"
    with open(fixtures_path, "w", encoding="utf-8") as fh:
        json.dump(fixtures_doc, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return {
        "bundle_dir": str(bundle_dir),
        "fixtures_path": str(fixtures_path),
        "n_fixtures": len(fixtures),
        "bundle_summary": bundle_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Candle bundle and PyTorch parity fixtures."
    )
    parser.add_argument("--checkpoint", default=None, help="Local checkpoint dir or HF Hub repo id")
    parser.add_argument(
        "--synthetic", action="store_true", help="Use tiny synthetic ModernBERT model"
    )
    parser.add_argument(
        "--data", default="data/eval_v3_3/fair_eval_combined.jsonl", help="Eval JSONL path"
    )
    parser.add_argument("--limit", type=int, default=200, help="Max fixtures to export")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--backbone-dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override trust_remote_code when loading --checkpoint (required for UltraBERT)",
    )
    parser.add_argument("--token", default=None, help="Optional HF Hub token")
    args = parser.parse_args()

    summary = export_parity_fixtures(
        out_dir=args.out,
        checkpoint=args.checkpoint,
        synthetic=args.synthetic,
        data_path=args.data if not args.synthetic else None,
        limit=args.limit,
        backbone_dtype=args.backbone_dtype,
        seed=args.seed,
        trust_remote_code=args.trust_remote_code,
        token=args.token,
    )
    print(
        json.dumps(
            {
                "bundle_dir": summary["bundle_dir"],
                "fixtures_path": summary["fixtures_path"],
                "n_fixtures": summary["n_fixtures"],
                "head_param_count": summary["bundle_summary"]["head_param_count"],
                "backbone_param_count": summary["bundle_summary"]["backbone_param_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
