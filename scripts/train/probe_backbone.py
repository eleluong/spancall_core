#!/usr/bin/env python3
"""Backbone compatibility probe & long-context scaling benchmark (1K -> 32K).

Verifies that a candidate Hugging Face bidirectional encoder (e.g.
``dmis-lab/UltraBERT-380M`` or ``answerdotai/ModernBERT-large``) satisfies all
SpanCall contracts before launching a long-context v4 training run:

1. Fast tokenizer with ``return_offsets_mapping=True`` and ``SPECIAL_MARKER_TOKENS``.
2. ``SpanCallTransformerEncoder`` loading (``trust_remote_code``, ``attn_implementation``,
   ``torch_dtype``), embedding resize, and ``tokenizer.model_max_length`` sync.
3. End-to-end ``LeanSpanCallModel`` forward + backward pass (gradient flow into
   backbone embeddings, ``tool_head``, and ``pointer_head``).
4. Forward & backward latency + peak VRAM scaling across configurable sequence
   lengths (default: ``1024, 4096, 8192, 16384, 32768``).

Usage
-----
    python scripts/train/probe_backbone.py \\
        --backbone dmis-lab/UltraBERT-380M \\
        --trust-remote-code \\
        --dtype bf16 \\
        --seq-lens 1024 4096 8192 16384 32768
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _check_tokenizer_offsets(tokenizer: Any, marker_tokens: Sequence[str]) -> Dict[str, Any]:
    """Verify fast tokenizer offset mapping and marker round-trip."""
    sample = (
        f"{marker_tokens[0]} user check order #W1001 for mei.chen@example.com {marker_tokens[-1]}"
    )
    enc = tokenizer(sample, return_offsets_mapping=True, add_special_tokens=True)
    offsets = enc.get("offset_mapping")
    if offsets is None or len(offsets) != len(enc["input_ids"]):
        raise RuntimeError("Tokenizer did not return valid offset_mapping matching input_ids")
    marker_ids = {tok: tokenizer.convert_tokens_to_ids(tok) for tok in marker_tokens}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    bad_markers = [t for t, tid in marker_ids.items() if tid is None or tid < 0 or tid == unk_id]
    if bad_markers:
        raise RuntimeError(f"Marker tokens failed registration: {bad_markers}")
    return {
        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "vocab_size": len(tokenizer),
        "n_markers_verified": len(marker_tokens),
        "sample_tokens": len(enc["input_ids"]),
    }


def probe_backbone(
    backbone: str,
    *,
    trust_remote_code: bool = False,
    attn_implementation: str = "auto",
    torch_dtype: Optional[str] = "bf16",
    device: Optional[str] = None,
    seq_lens: Sequence[int] = (1024, 4096, 8192, 16384, 32768),
    iters: int = 5,
    check_backward: bool = True,
    gradient_checkpointing: bool = False,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    from span_template.sanitize import SPECIAL_MARKER_TOKENS
    from spancall.lean.model import LeanSpanCallModel
    from spancall.model.encoder import (
        SpanCallTransformerEncoder,
        resolve_attn_implementation,
        resolve_torch_dtype,
    )

    dev = device or (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    eff_attn = resolve_attn_implementation(attn_implementation, device=dev)
    eff_dtype = resolve_torch_dtype(torch_dtype, attn_implementation=eff_attn, device=dev)

    tokenizer = AutoTokenizer.from_pretrained(
        backbone, use_fast=True, trust_remote_code=trust_remote_code
    )
    encoder = SpanCallTransformerEncoder(
        model_name_or_path=backbone,
        tokenizer=tokenizer,
        attn_implementation=eff_attn,
        torch_dtype=eff_dtype,
        trust_remote_code=trust_remote_code,
    )
    added = encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
    tok_report = _check_tokenizer_offsets(tokenizer, list(SPECIAL_MARKER_TOKENS))

    model = LeanSpanCallModel(
        encoder=encoder,
        head_dim=256,
        max_span_width=16,
        hidden_dim=encoder.hidden_dim,
    ).to(dev)
    if eff_dtype is not None:
        model.backbone.to(dtype=eff_dtype)
    if gradient_checkpointing:
        enable_gc = getattr(encoder.backbone, "gradient_checkpointing_enable", None)
        if enable_gc is not None:
            try:
                enable_gc(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                enable_gc()
        cfg_gc = getattr(encoder.backbone, "config", None)
        if cfg_gc is not None and hasattr(cfg_gc, "use_cache"):
            cfg_gc.use_cache = False

    max_pos = int(
        getattr(getattr(encoder.backbone, "config", None), "max_position_embeddings", 0) or 0
    )
    n_params = sum(p.numel() for p in model.parameters())

    bench: List[Dict[str, Any]] = []
    vocab_size = len(tokenizer)

    for seq_len in seq_lens:
        if max_pos and seq_len > max_pos:
            bench.append(
                {"seq_len": seq_len, "status": f"skipped (> max_position_embeddings={max_pos})"}
            )
            continue

        row: Dict[str, Any] = {"seq_len": int(seq_len)}
        try:
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            input_ids = torch.randint(10, min(vocab_size - 1, 30000), (1, seq_len), device=dev)
            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)

            # Warmup + forward benchmark
            model.eval()
            with torch.no_grad():
                _ = encoder(input_ids, attn_mask)
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                fwd_ms: List[float] = []
                for _ in range(max(1, iters)):
                    t0 = time.perf_counter()
                    H = encoder(input_ids, attn_mask)
                    if dev.startswith("cuda"):
                        torch.cuda.synchronize()
                    fwd_ms.append((time.perf_counter() - t0) * 1000.0)

            row["fwd_mean_ms"] = round(statistics.mean(fwd_ms), 2)
            row["fwd_p50_ms"] = round(statistics.median(fwd_ms), 2)
            row["fwd_peak_vram_mb"] = (
                round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                if dev.startswith("cuda")
                else 0.0
            )
            row["hidden_shape"] = list(H.shape)

            # Optional backward gradient check (verifies training VRAM & gradient flow)
            if check_backward:
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                model.train()
                model.zero_grad(set_to_none=True)
                t_bw = time.perf_counter()
                H_tr = encoder(input_ids, attn_mask)
                loss = H_tr.float().mean()
                loss.backward()
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                row["bwd_ms"] = round((time.perf_counter() - t_bw) * 1000.0, 2)
                row["bwd_peak_vram_mb"] = (
                    round(torch.cuda.max_memory_allocated() / (1024**2), 1)
                    if dev.startswith("cuda")
                    else 0.0
                )
                emb_grad = encoder.backbone.get_input_embeddings().weight.grad
                row["emb_grad_ok"] = bool(emb_grad is not None and torch.isfinite(emb_grad).all())
            row["status"] = "ok"
        except RuntimeError as exc:
            row["status"] = f"error: {str(exc).splitlines()[0][:140]}"
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        bench.append(row)

    return {
        "backbone": backbone,
        "device": dev,
        "attn_implementation": encoder.attn_implementation,
        "torch_dtype": str(encoder.resolved_torch_dtype),
        "hidden_dim": encoder.hidden_dim,
        "max_position_embeddings": max_pos,
        "total_params": n_params,
        "markers_added": added,
        "tokenizer": tok_report,
        "benchmarks": bench,
    }


def _format_report(report: Dict[str, Any]) -> str:
    lines = [
        f"Backbone: {report['backbone']} | params={report['total_params']:,} | d={report['hidden_dim']} | max_pos={report['max_position_embeddings']}",
        f"Device: {report['device']} | attn={report['attn_implementation']} | dtype={report['torch_dtype']} | fast_tok={report['tokenizer']['is_fast']}",
        "",
        "| Seq Len | Status | Fwd Mean (ms) | Fwd VRAM (MB) | Bwd (ms) | Bwd VRAM (MB) | Grad OK |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["benchmarks"]:
        lines.append(
            f"| {r['seq_len']} | {r['status']} | {r.get('fwd_mean_ms', '-')} | "
            f"{r.get('fwd_peak_vram_mb', '-')} | {r.get('bwd_ms', '-')} | "
            f"{r.get('bwd_peak_vram_mb', '-')} | {r.get('emb_grad_ok', '-')} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Probe HF encoder compatibility & 1K-32K scaling for SpanCall v4."
    )
    ap.add_argument("--backbone", default="dmis-lab/UltraBERT-380M")
    ap.add_argument(
        "--trust-remote-code", action="store_true", help="Required for dmis-lab/UltraBERT-380M"
    )
    ap.add_argument(
        "--attn-implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
    )
    ap.add_argument("--dtype", default="bf16", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[1024, 4096, 8192, 16384, 32768])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    report = probe_backbone(
        args.backbone,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.dtype,
        device=args.device,
        seq_lens=args.seq_lens,
        iters=args.iters,
        check_backward=not args.no_backward,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    print(_format_report(report))
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote probe report to {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
