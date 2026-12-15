"""v4.1 Prefix-Causal 4D attention masks matching Rust `kv_cache.rs`."""

from __future__ import annotations

from typing import Dict, Sequence

import torch

__all__ = [
    "build_prefix_causal_attention_mask",
    "build_prefix_causal_modernbert_masks",
]


def build_prefix_causal_attention_mask(
    attention_mask: torch.Tensor,
    prefix_lens: Sequence[int] | torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    mask_value: float = -1e4,
) -> torch.Tensor:
    """Build `(B, 1, L, L)` block-causal additive mask matching Rust `kv_cache.rs`.

    For each sample `b` with prefix length `P = prefix_lens[b]`:
    - Prefix queries `0..P` attend only to valid keys in `0..P` (blocked from `P..L`).
    - Suffix queries `P..L` attend to all valid keys in `0..L`.
    """
    if attention_mask.dim() != 2:
        raise ValueError(
            f"Expected 2D attention_mask (B, L), got shape {tuple(attention_mask.shape)}"
        )
    b, seq_len = int(attention_mask.shape[0]), int(attention_mask.shape[1])
    device = attention_mask.device

    p_vec = (
        prefix_lens.to(device=device, dtype=torch.long)
        if isinstance(prefix_lens, torch.Tensor)
        else torch.tensor(list(prefix_lens), device=device, dtype=torch.long)
    )
    if p_vec.shape != (b,):
        raise ValueError(f"prefix_lens shape {tuple(p_vec.shape)} != ({b},)")

    pos = torch.arange(seq_len, device=device, dtype=torch.long)
    q_is_prefix = pos.view(1, seq_len, 1) < p_vec.view(b, 1, 1)
    k_is_suffix = pos.view(1, 1, seq_len) >= p_vec.view(b, 1, 1)
    block_masked = q_is_prefix & k_is_suffix  # (B, L, L)

    key_pad = (attention_mask == 0).view(b, 1, seq_len)
    combined_masked = block_masked | key_pad

    out = torch.zeros((b, 1, seq_len, seq_len), device=device, dtype=dtype)
    return out.masked_fill(combined_masked.unsqueeze(1), float(mask_value))


def build_prefix_causal_modernbert_masks(
    attention_mask: torch.Tensor,
    prefix_lens: Sequence[int] | torch.Tensor,
    *,
    local_attention_size: int = 128,
    dtype: torch.dtype = torch.float32,
    mask_value: float = -1e4,
) -> Dict[str, torch.Tensor]:
    """Build exact `{"full_attention": ..., "sliding_attention": ...}` dict for HuggingFace `ModernBertModel`."""
    full_mask = build_prefix_causal_attention_mask(
        attention_mask, prefix_lens, dtype=dtype, mask_value=mask_value
    )
    seq_len = int(attention_mask.shape[1])
    radius = max(1, int(local_attention_size) // 2)
    pos = torch.arange(seq_len, device=attention_mask.device, dtype=torch.long)
    outside_window = (pos.view(seq_len, 1) - pos.view(1, seq_len)).abs() > radius
    sliding_mask = full_mask.masked_fill(
        outside_window.view(1, 1, seq_len, seq_len), float(mask_value)
    )
    return {
        "full_attention": full_mask,
        "sliding_attention": sliding_mask,
    }
