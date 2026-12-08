"""CTranslate2 encoder runtime and LeanResolver loader for SpanCall.

Wraps ``ctranslate2.Encoder`` as a drop-in :class:`~spancall.model.encoder.BaseEncoder`
so :class:`~spancall.lean.model.LeanSpanCallModel` and
:class:`~spancall.lean.resolver.LeanResolver` run the transformer backbone in
CTranslate2 (CPU with Accelerate/Ruy or Apple MPS / CUDA) while keeping the
lightweight FP32 prediction heads (``ToolHead`` and ``LeanPointerHead``) exact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import torch
import torch.nn as nn

from spancall.model.encoder import BaseEncoder


class CTranslate2SpanCallEncoder(BaseEncoder, nn.Module):
    """Drop-in ``BaseEncoder`` backed by ``ctranslate2.Encoder``."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        hidden_dim: int,
        device: str = "cpu",
        device_index: int = 0,
        compute_type: str = "default",
        inter_threads: int = 1,
        intra_threads: int = 0,
        tokenizer: Any = None,
    ) -> None:
        super().__init__()
        import ctranslate2

        self.model_dir = str(model_dir)
        self.hidden_dim = int(hidden_dim)
        self.ct2_device = str(device)
        self.ct2_compute_type = str(compute_type)
        self.tokenizer = tokenizer

        self._ct2_encoder = ctranslate2.Encoder(
            self.model_dir,
            device=self.ct2_device,
            device_index=device_index,
            compute_type=self.ct2_compute_type,
            inter_threads=inter_threads,
            intra_threads=intra_threads,
        )
        # Anchor parameter so callers doing `next(backbone.parameters()).device`
        # (such as LeanResolver._encode) get CPU cleanly.
        self._device_anchor = nn.Parameter(
            torch.empty(0, dtype=torch.float32), requires_grad=False
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode ``(B, L)`` token IDs via CTranslate2 and return ``(B, L, d)`` FP32."""
        del token_type_ids  # ModernBERT / UltraBERT do not use token_type_ids.
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
            if attention_mask is not None and attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)

        batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        ids_cpu = input_ids.detach().to("cpu")

        batch_ids: List[List[int]] = []
        if attention_mask is not None:
            mask_cpu = attention_mask.detach().to("cpu")
            lengths = mask_cpu.sum(dim=-1).tolist()
            for b in range(batch_size):
                length = max(1, int(lengths[b]))
                batch_ids.append(ids_cpu[b, :length].tolist())
        else:
            for b in range(batch_size):
                batch_ids.append(ids_cpu[b].tolist())

        ct2_out = self._ct2_encoder.forward_batch(batch_ids)
        sv = ct2_out.last_hidden_state
        if getattr(sv, "device", "cpu") != "cpu":
            import ctranslate2

            sv = sv.to_device(ctranslate2.Device.cpu)
        arr = np.array(sv, copy=True)
        out = torch.from_numpy(arr)
        if out.dtype != torch.float32:
            out = out.to(dtype=torch.float32)

        # Pad back to input_ids seq_len if all sequences in the batch had trailing pads.
        if out.shape[1] < seq_len:
            pad = torch.zeros(
                (batch_size, seq_len - out.shape[1], out.shape[2]),
                dtype=out.dtype,
            )
            out = torch.cat([out, pad], dim=1)
        elif out.shape[1] > seq_len:
            out = out[:, :seq_len, :]

        return out

    def add_marker_tokens(self, tokens: List[str]) -> int:
        """No-op for pre-exported CTranslate2 bundles (markers are baked in)."""
        if self.tokenizer is None:
            return 0
        return int(self.tokenizer.add_special_tokens({"additional_special_tokens": list(tokens)}))


def load_ct2_resolver(
    bundle_dir: str | Path,
    *,
    device: str = "cpu",
    device_index: int = 0,
    compute_type: str = "default",
    inter_threads: int = 1,
    intra_threads: int = 0,
    **resolver_kwargs: Any,
) -> Any:
    """Load a converted CTranslate2 SpanCall bundle and return a ready ``LeanResolver``."""
    from transformers import AutoTokenizer

    from spancall.lean.model import LeanSpanCallModel
    from spancall.lean.resolver import LeanResolver

    root = Path(bundle_dir)
    rc_path = root / "resolve_config.json"
    heads_path = root / "spancall_heads.pt"
    if not rc_path.is_file():
        raise FileNotFoundError(f"resolve_config.json not found in {root}")
    if not heads_path.is_file():
        raise FileNotFoundError(f"spancall_heads.pt not found in {root}")

    with open(rc_path, encoding="utf-8") as fh:
        cfg = json.load(fh)

    tokenizer = AutoTokenizer.from_pretrained(str(root))
    hidden_dim = int(cfg["hidden_dim"])
    head_dim = int(cfg["head_dim"])
    max_span_width = int(cfg.get("max_span_width", 16))

    encoder = CTranslate2SpanCallEncoder(
        root,
        hidden_dim=hidden_dim,
        device=device,
        device_index=device_index,
        compute_type=compute_type,
        inter_threads=inter_threads,
        intra_threads=intra_threads,
        tokenizer=tokenizer,
    )
    model = LeanSpanCallModel(
        encoder=encoder,
        head_dim=head_dim,
        max_span_width=max_span_width,
        hidden_dim=hidden_dim,
    )

    head_state = torch.load(str(heads_path), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(head_state, strict=False)
    # Only backbone._device_anchor should be missing; all head params must load.
    bad_missing = [k for k in missing if not k.startswith("backbone.")]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Head state mismatch loading {heads_path}: missing={bad_missing}, unexpected={unexpected}"
        )
    model.eval()

    opts: dict[str, Any] = {
        "max_seq_len": cfg.get("max_seq_len"),
        "max_span_width": max_span_width,
        "max_cands": cfg.get("max_cands", 1024),
        "min_joint_margin": cfg.get("min_joint_margin"),
        "resolve_mode": cfg.get("resolve_mode", "two_step"),
        "collapse_guard": bool(cfg.get("collapse_guard", True)),
        "prevent_param_collapse": bool(cfg.get("prevent_param_collapse", True)),
    }
    for k in ("max_calls", "call_min_prob", "call_min_prob_ratio"):
        if k in cfg:
            opts[k] = cfg[k]
    opts.update(resolver_kwargs)
    return LeanResolver(model=model, encoder=encoder, tokenizer=tokenizer, **opts)
