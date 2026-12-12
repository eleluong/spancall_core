"""v4.1 Prefix-Causal ModernBERT encoder wrapper for continual finetuning."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from spancall.model.encoder import SpanCallTransformerEncoder
from spancall.v4_1.mask import build_prefix_causal_modernbert_masks

__all__ = ["ModernBertPrefixCausalEncoder"]


class ModernBertPrefixCausalEncoder(nn.Module):
    """Wraps a v4 ``SpanCallTransformerEncoder`` (ModernBERT) with 4D block-causal masks."""

    def __init__(self, base_encoder: SpanCallTransformerEncoder) -> None:
        super().__init__()
        self.base_encoder = base_encoder
        self.hidden_dim = base_encoder.hidden_dim
        self.tokenizer = base_encoder.tokenizer
        bb_cfg = getattr(base_encoder.backbone, "config", None)
        self.local_attention_size = int(getattr(bb_cfg, "local_attention", 128) or 128)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        prefix_lens: Optional[Sequence[int] | torch.Tensor] = None,
    ) -> torch.Tensor:
        if prefix_lens is None:
            return self.base_encoder(input_ids=input_ids, attention_mask=attention_mask)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        # Align mask dtype with active autocast dtype (e.g. FP16 on T4, BF16 on Ampere+)
        # or fall back to backbone parameter dtype.
        dev_type = input_ids.device.type
        mask_dtype = None
        if dev_type in ("cuda", "cpu", "mps"):
            try:
                if torch.is_autocast_enabled(dev_type):
                    mask_dtype = torch.get_autocast_dtype(dev_type)
            except TypeError:
                if dev_type == "cuda" and torch.is_autocast_enabled():
                    mask_dtype = torch.get_autocast_gpu_dtype()
        if mask_dtype is None:
            ref_param = next(self.base_encoder.backbone.parameters(), None)
            mask_dtype = ref_param.dtype if ref_param is not None else torch.float32
        mask_dict = build_prefix_causal_modernbert_masks(
            attention_mask,
            prefix_lens,
            local_attention_size=self.local_attention_size,
            dtype=mask_dtype,
        )
        out = self.base_encoder.backbone(input_ids=input_ids, attention_mask=mask_dict)
        return out.last_hidden_state
