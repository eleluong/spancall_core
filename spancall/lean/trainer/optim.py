"""Optimizer grouping, LoRA wrapping, and slot-weighted loss accumulation for LeanTrainer."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import torch.nn as nn


def _log_loss(value: Any) -> float:
    """Clamp a loss scalar at 0 for LOGGING only (T12c).

    A bf16/fp16 reduction can emit a tiny negative scalar even though the true
    value is non-negative (the CE terms are clamped internally). Clamping at
    the metric boundary keeps logs honest without touching the gradient path.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v != v:  # NaN: keep it visible rather than silently reporting "fine"
        return v
    return max(0.0, v)


class _MicroLossAccumulator:
    """Slot-weighted average of a loss, invariant to batch composition.

    Accumulates ``sum(term_sum_i) / sum(term_count_i)`` so every supervised
    param slot (pointer) or supervised row (tool) contributes once, regardless
    of length-bucketed batching.
    """

    __slots__ = ("_sums", "_counts")

    def __init__(self) -> None:
        self._sums: Dict[str, float] = {}
        self._counts: Dict[str, float] = {}

    def add(self, out: Dict[str, Any]) -> None:
        """Accumulate one batch's ``*_sum`` / ``*_count`` pairs from the loss dict."""
        for key in ("pointer", "tool"):
            s = out.get(f"{key}_sum")
            c = out.get(f"{key}_count")
            if s is None or c is None:
                continue
            try:
                s_f = float(s)
                c_f = float(c)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(s_f) or not math.isfinite(c_f):
                continue
            self._sums[key] = self._sums.get(key, 0.0) + s_f
            self._counts[key] = self._counts.get(key, 0.0) + c_f

    def value(self, key: str) -> float:
        """Micro-averaged loss for ``key``; NaN when nothing was supervised."""
        c = self._counts.get(key, 0.0)
        if c <= 0.0:
            return float("nan")
        return _log_loss(self._sums.get(key, 0.0) / c)

    def combined(
        self,
        lambda_pointer: float = 1.0,
        lambda_tool: float = 1.0,
    ) -> float:
        """Weighted combination mirroring ``lambda_ptr * L_ptr + lambda_tool * L_tool``."""
        parts = []
        if math.isfinite(self.value("pointer")):
            parts.append(lambda_pointer * self.value("pointer"))
        if math.isfinite(self.value("tool")):
            parts.append(lambda_tool * self.value("tool"))
        if not parts:
            return float("nan")
        return _log_loss(sum(parts))


def apply_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: Optional[Sequence[str]] = None,
) -> int:
    """Wrap the backbone in LoRA adapters in place; return adapter param count (T10)."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "training.use_lora=True requires the `peft` package. Install it with "
            "`pip install peft`, or set training.use_lora=False to full fine-tune."
        ) from exc

    targets = list(target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"])
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        raise ValueError("apply_lora: model has no `backbone` to adapt")

    mod_names = {n.split(".")[-1] for n, _ in backbone.named_modules()}
    if not any(t in mod_names for t in targets) and "Wqkv" in mod_names:
        targets = [t for t in ("Wqkv", "Wo", "Wi") if t in mod_names]

    lora_cfg = LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        target_modules=targets,
        bias="none",
    )
    model.backbone = get_peft_model(backbone, lora_cfg)
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)


def build_lean_optimizer_groups(
    model: nn.Module,
    lr_encoder: float = 2e-5,
    lr_head: float = 1e-4,
    weight_decay: float = 0.01,
    layer_decay: float = 0.85,
    lora_lr: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Create optimizer parameter groups with layer-wise decay for the backbone."""
    enc_param_names: set = set()
    layer_index: Dict[str, int] = {}
    n_layers: int = 1

    for attr in (
        "layers",
        "encoder.layer",
        "bert.encoder.layer",
        "backbone.backbone.layers",
        "backbone.backbone.encoder.layer",
    ):
        obj = model
        for part in attr.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if isinstance(obj, (list, nn.ModuleList)):
            n_layers = len(obj)
            for layer_idx, layer in enumerate(obj):
                for name, _p in layer.named_parameters():
                    full = f"{attr}.{layer_idx}.{name}"
                    layer_index[full] = layer_idx
                    enc_param_names.add(full)
            break

    def is_encoder(name: str) -> bool:
        if name.startswith("backbone."):
            return True
        return bool(enc_param_names and name in enc_param_names)

    groups: Dict[str, Dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = param.dim() <= 1 or any(nd in name.lower() for nd in ("bias", "layernorm"))
        decay = 0.0 if no_decay else weight_decay

        if lora_lr is not None and "lora_" in name:
            g = groups.setdefault(
                "lora", {"params": [], "lr": float(lora_lr), "weight_decay": decay}
            )
            g["params"].append(param)
            continue

        if is_encoder(name):
            layer_idx = layer_index.get(name, n_layers - 1)
            lr = lr_encoder * (layer_decay ** (n_layers - 1 - layer_idx))
            key = f"enc_l{layer_idx}"
        else:
            lr = lr_head
            key = "head"

        g = groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": decay})
        g["params"].append(param)

    return sorted(groups.values(), key=lambda g: -g["lr"])


__all__ = [
    "_log_loss",
    "_MicroLossAccumulator",
    "apply_lora",
    "build_lean_optimizer_groups",
]
