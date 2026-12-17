#!/usr/bin/env python3
"""CLI entrypoint for training the Lean SpanCall model (without abstain machinery).

Usage:
    python scripts/train/train_lean.py --config configs/default.yaml \
        --experiment_name spancall_lean --data_dir data/processed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

# Ensure repo root is on sys.path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spancall.lean.model import LeanSpanCallModel
from spancall.lean.trainer import LeanTrainer
from spancall.train.config import TrainingConfig

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None  # type: ignore[assignment]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpanCall Lean Training Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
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
        help="Directory holding the tensorized split files (t2.jsonl, dev.jsonl, ...)",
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
        default=None,
        help="Torch device override (cpu / mps / cuda); default auto-detect",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Manual seed override (config.experiment.seed default)",
    )
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help=(
            "HF Hub repo ID or local checkpoint directory to warm-start from "
            "(loads model.pt with strict=True; fails loudly on mismatch)."
        ),
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="Optional Hugging Face token for private --init_from repos.",
    )
    return parser.parse_args(argv)


def build_encoder(cfg: TrainingConfig, tokenizer: Any):
    """Construct the backbone encoder, registering the marker tokens.

    Master weights are kept in fp32 so AdamW updates at ~2.5e-5 do not
    underflow bfloat16's 7-bit mantissa; ``LeanTrainer`` runs forward/backward
    under ``torch.amp.autocast("cuda", dtype=torch.bfloat16)`` for bf16 compute.
    """
    from spancall.model.encoder import SpanCallTransformerEncoder

    enc = SpanCallTransformerEncoder(
        model_name_or_path=cfg.model.backbone_name,
        hidden_dropout_prob=cfg.model.dropout,
        tokenizer=tokenizer,
        attn_implementation=cfg.model.attn_implementation,
        torch_dtype="fp32",
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer is not None:
        from span_template.sanitize import SPECIAL_MARKER_TOKENS

        enc.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
    return enc


def _seed_everything(seed: int) -> None:
    """Fix Python, NumPy, PyTorch, and CUDA RNG seeds for reproducible v5 training."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _manifest_sha256(data_dir: Optional[str]) -> Optional[str]:
    if not data_dir:
        return None
    mpath = Path(data_dir) / "v5_manifest.json"
    if not mpath.is_file():
        return None
    return hashlib.sha256(mpath.read_bytes()).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = TrainingConfig.from_yaml(args.config)
    if args.experiment_name is not None:
        cfg.experiment_name = args.experiment_name
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.seed is not None:
        cfg.seed = int(args.seed)

    _seed_everything(int(cfg.seed))

    print(f"[SpanCall Lean Train] config: {args.config}")
    print(f"[SpanCall Lean Train] backbone={cfg.model.backbone_name}")

    tokenizer = None
    if AutoTokenizer is not None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                cfg.model.backbone_name,
                use_fast=True,
                trust_remote_code=cfg.model.trust_remote_code,
            )
        except Exception as exc:
            print(f"[SpanCall Lean Train] tokenizer unavailable: {exc}")
            tokenizer = None

    encoder = build_encoder(cfg, tokenizer)

    model = LeanSpanCallModel(
        encoder=encoder,
        head_dim=cfg.model.head_dim,
        max_span_width=cfg.model.max_span_width,
        hidden_dim=encoder.hidden_dim,
    )

    if args.init_from:
        import torch

        from spancall.hub import _resolve_file

        init_src = str(args.init_from).strip()
        print(f"[SpanCall Lean Train] warm-starting from: {init_src}")
        rc_path = _resolve_file(init_src, "resolve_config.json", args.hf_token)
        with open(rc_path, "r", encoding="utf-8") as fh:
            init_rc = json.load(fh)
        init_bb = init_rc.get("backbone_name") or init_rc.get("backbone")
        if init_bb and init_bb != cfg.model.backbone_name:
            raise ValueError(
                f"--init_from backbone mismatch: checkpoint has {init_bb!r}, "
                f"config expects {cfg.model.backbone_name!r}"
            )
        if int(init_rc.get("head_dim", cfg.model.head_dim)) != int(cfg.model.head_dim):
            raise ValueError(
                f"--init_from head_dim mismatch: checkpoint has {init_rc.get('head_dim')}, "
                f"config expects {cfg.model.head_dim}"
            )
        weights_path = _resolve_file(init_src, "model.pt", args.hf_token)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        print(f"[SpanCall Lean Train] loaded init_from weights strictly ({len(state)} tensors)")

    trainer = LeanTrainer(
        model=model,
        config=cfg,
        tokenizer=tokenizer,
        device=args.device or None,
    )

    if tokenizer is not None and cfg.output_dir:
        trainer.save_checkpoint(str(Path(cfg.output_dir) / "model_init"))

    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    summary = trainer.train(stages=stages)

    out_dir = Path(cfg.output_dir) / f"{cfg.experiment_name}_seed{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    train_log_entry = {
        "spec_version": "v5",
        "experiment_name": cfg.experiment_name,
        "backbone_name": cfg.model.backbone_name,
        "init_from": args.init_from,
        "seed": int(cfg.seed),
        "git_sha": _git_sha(),
        "v5_manifest_sha256": _manifest_sha256(cfg.data_dir),
        "stages": list(stages),
        "summary": summary,
    }
    with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(train_log_entry, default=str) + "\n")

    print(f"[SpanCall Lean Train] done. summary -> {out_dir / 'summary.json'}")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
