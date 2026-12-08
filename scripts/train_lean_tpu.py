#!/usr/bin/env python3
"""CLI entrypoint for training the Lean SpanCall v4 model on Google Cloud / Colab TPUs.

Uses :class:`spancall.lean.tpu_trainer.LeanTPUTrainer` (PyTorch/XLA + static-shape
bucketing + native TPU bf16 autocast) and keeps GPU/CPU ``scripts/train_lean.py``
completely untouched.

Usage:
    python scripts/train_lean_tpu.py \\
        --config configs/v4_modernbert_8k.yaml \\
        --experiment_name spancall_v4_modernbert_8k_tpu \\
        --data_dir data/tensorized_v4_modernbert_8k_f5_t5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ensure repo root is on sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spancall.lean.model import LeanSpanCallModel
from spancall.lean.tpu_trainer import (
    LeanTPUTrainer,
    default_seq_buckets,
    is_xla_available,
    xla_is_master,
)
from spancall.train.config import TrainingConfig

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None  # type: ignore[assignment]


def _parse_int_tuple(raw: Optional[str]) -> Optional[Tuple[int, ...]]:
    if not raw or not str(raw).strip():
        return None
    return tuple(int(x.strip()) for x in str(raw).split(",") if x.strip())


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpanCall Lean TPU (PyTorch/XLA) Training Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/v4_modernbert_8k.yaml",
        help="Path to config YAML (TrainingConfig.from_yaml)",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment identifier (overrides config.experiment.name)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save artifacts (overrides config.experiment.output_dir)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Directory holding the tensorized split files (t2.jsonl, dev_*.jsonl, ...)",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="T2",
        help="Comma-separated curriculum stages to run (e.g. T2)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="xla",
        help="Device ('xla' / 'tpu' for TPU, or 'cpu' for local dry-run)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Manual seed override (config.experiment.seed default)",
    )
    parser.add_argument(
        "--seq-buckets",
        type=str,
        default=None,
        help="Comma-separated static sequence length buckets (default: powers of 2 up to max_seq_len)",
    )
    parser.add_argument(
        "--param-buckets",
        type=str,
        default="8,16,32,64",
        help="Comma-separated static parameter count buckets",
    )
    parser.add_argument(
        "--cand-buckets",
        type=str,
        default="128,256,512,1024",
        help="Comma-separated static candidate span count buckets",
    )
    parser.add_argument(
        "--tool-buckets",
        type=str,
        default="12,16",
        help="Comma-separated static candidate tool count buckets",
    )
    parser.add_argument(
        "--no-pad-batch-size",
        action="store_true",
        help="Disable padding trailing batches to the bucket's target batch size",
    )
    parser.add_argument(
        "--tpu-cores",
        type=int,
        default=1,
        help="Number of TPU cores/processes (1 for Colab v5e-1/v6e-1; 8 for v2-8/v3-8)",
    )
    return parser.parse_args(argv)


def build_tpu_encoder(cfg: TrainingConfig, tokenizer: Any):
    """Construct the backbone encoder configured cleanly for TPU/XLA.

    - Never selects CUDA-only ``flash_attention_2`` (uses ``sdpa`` unless
      ``eager`` was explicitly requested).
    - Keeps master weights in fp32 so AdamW updates stay numerically stable
      while ``torch.amp.autocast("xla", dtype=torch.bfloat16)`` runs matmuls
      on TPU MXUs in bf16.
    """
    from spancall.model.encoder import SpanCallTransformerEncoder

    req_attn = str(getattr(cfg.model, "attn_implementation", "sdpa") or "sdpa").strip().lower()
    tpu_attn = "eager" if req_attn == "eager" else "sdpa"

    enc = SpanCallTransformerEncoder(
        model_name_or_path=cfg.model.backbone_name,
        hidden_dropout_prob=cfg.model.dropout,
        tokenizer=tokenizer,
        attn_implementation=tpu_attn,
        torch_dtype="fp32",
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer is not None:
        from span_template.sanitize import SPECIAL_MARKER_TOKENS

        enc.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
    return enc


def _run_worker(index: int, args_dict: Dict[str, Any]) -> Dict[str, Any]:
    cfg = TrainingConfig.from_yaml(args_dict["config"])
    if args_dict.get("experiment_name") is not None:
        cfg.experiment_name = args_dict["experiment_name"]
    if args_dict.get("output_dir") is not None:
        cfg.output_dir = args_dict["output_dir"]
    if args_dict.get("data_dir") is not None:
        cfg.data_dir = args_dict["data_dir"]
    if args_dict.get("seed") is not None:
        cfg.seed = int(args_dict["seed"])

    seq_buckets = _parse_int_tuple(args_dict.get("seq_buckets")) or default_seq_buckets(cfg.model.max_seq_len)
    param_buckets = _parse_int_tuple(args_dict.get("param_buckets")) or (8, 16, 32, 64)
    cand_buckets = _parse_int_tuple(args_dict.get("cand_buckets")) or (128, 256, 512, 1024)
    tool_buckets = _parse_int_tuple(args_dict.get("tool_buckets")) or (12, 16)

    if index == 0:
        print(f"[SpanCall Lean TPU Train] config: {args_dict['config']}")
        print(f"[SpanCall Lean TPU Train] backbone={cfg.model.backbone_name} | max_seq_len={cfg.model.max_seq_len}")
        print(
            f"[SpanCall Lean TPU Train] static buckets: seq={seq_buckets} "
            f"param={param_buckets} cand={cand_buckets} tool={tool_buckets}"
        )

    tokenizer = None
    if AutoTokenizer is not None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.model.backbone_name,
                use_fast=True,
                trust_remote_code=cfg.model.trust_remote_code,
            )
        except Exception as exc:
            print(f"[SpanCall Lean TPU Train] tokenizer unavailable: {exc}")
            tokenizer = None

    encoder = build_tpu_encoder(cfg, tokenizer)

    model = LeanSpanCallModel(
        encoder=encoder,
        head_dim=cfg.model.head_dim,
        max_span_width=cfg.model.max_span_width,
        hidden_dim=encoder.hidden_dim,
    )

    trainer = LeanTPUTrainer(
        model=model,
        config=cfg,
        tokenizer=tokenizer,
        device=args_dict.get("device") or "xla",
        seq_buckets=seq_buckets,
        param_buckets=param_buckets,
        cand_buckets=cand_buckets,
        tool_buckets=tool_buckets,
        pad_to_bucket_batch_size=not bool(args_dict.get("no_pad_batch_size", False)),
    )

    if index == 0:
        print(
            f"[SpanCall Lean TPU Train] device={trainer.device} | is_xla={trainer._is_xla} "
            f"| amp={trainer.use_amp} ({trainer.mixed_precision})"
        )

    if tokenizer is not None and cfg.output_dir:
        trainer.save_checkpoint(str(Path(cfg.output_dir) / "model_init"))

    stages = tuple(s.strip() for s in str(args_dict["stages"]).split(",") if s.strip())
    summary = trainer.train(stages=stages)

    if xla_is_master():
        n_shapes = len(getattr(trainer.collator, "observed_shapes", {}))
        overflows = {
            f"{axis}:{size}": int(n)
            for (axis, size), n in getattr(trainer.collator, "bucket_overflows", {}).items()
        }
        summary["tpu_unique_shapes"] = n_shapes
        summary["tpu_bucket_overflows"] = overflows
        out_dir = Path(cfg.output_dir) / f"{cfg.experiment_name}_seed{cfg.seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=str)

        print(
            f"[SpanCall Lean TPU Train] done (unique XLA shapes={n_shapes}). "
            f"summary -> {out_dir / 'summary.json'}"
        )
        if overflows:
            # Not fatal, but it means the configured *-buckets were too small and
            # each entry cost an extra XLA graph compile. Say so explicitly.
            print(
                "[SpanCall Lean TPU Train] WARNING: runtime shapes exceeded the "
                "configured buckets and were grown to: "
                + ", ".join(f"{k} (x{v})" for k, v in sorted(overflows.items()))
                + " -- raise the matching --*-buckets setting to keep the XLA "
                "graph count at its minimum."
            )
        print(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args_dict = vars(args)

    tpu_cores = max(int(args.tpu_cores or 1), 1)
    if tpu_cores > 1 and str(args.device).lower() in ("xla", "tpu", "auto") and is_xla_available():
        try:
            import torch_xla  # type: ignore[import-not-found]

            if hasattr(torch_xla, "launch"):
                torch_xla.launch(_run_worker, args=(args_dict,))
            else:
                import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]

                # start_method="spawn": "fork" after the PJRT runtime has been
                # initialised (which is what `is_xla_available()` above does, and
                # what the TPU notebook's early device probe already did) leaves
                # forked workers with a half-initialised XLA client and typically
                # hangs the first collective.
                xmp.spawn(_run_worker, args=(args_dict,), nprocs=tpu_cores, start_method="spawn")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to launch {tpu_cores}-core TPU training via torch_xla: {exc}"
            ) from exc
    else:
        _run_worker(0, args_dict)

    return 0


if __name__ == "__main__":
    sys.exit(main())
