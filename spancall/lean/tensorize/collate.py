"""Batch collator for Lean SpanCall tensor dicts."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch

# The one and only "absent / padded" sentinel for integer index tensors.
# ``0`` is a *real* index (the first candidate span, the ``<|cls|>`` token,
# candidate 0 of the tool packet), so it must never double as padding —
# otherwise a pad silently becomes a supervision target. Exported so
# ``spancall/lean/loss.py`` can use the same value as ``ignore_index``.
PAD_INDEX: int = -1

# Keys whose padding value is ``PAD_INDEX``. This is an EXPLICIT set, not a
# substring test on the key name: a substring test (``"cand_" in k``) silently
# mis-pads any future key that merely contains one of those words, which is
# exactly how a padding bug becomes invisible instead of loud.
PAD_INDEX_KEYS = frozenset(
    {
        "cand_starts",
        "cand_ends",
        # J2: one tool index per supervised call, and one owning-call index per
        # param anchor. Both are index tensors, so a pad must be PAD_INDEX (-1)
        # -- padding with 0 would claim "call 0 / tool 0 owns the anchor" on a
        # row that has neither.
        "call_param_index",
        "call_tool_targets",
        "pos_indices",
        "pointer_positives",
        "param_positions",
        "tool_positions",
        "tool_targets",
    }
)


class LeanBatchCollate:
    """Collates and pads Lean training sample dicts into batch tensors."""

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not batch:
            return {}
        # Union of keys (not batch[0]'s keys): tool_positions/tool_targets can be
        # present on only some rows (e.g. rows whose GT tool failed to render),
        # and taking batch[0] would silently drop H1 supervision for the batch.
        keys: List[str] = []
        for b in batch:
            for k in b:
                if not k.startswith("_") and k not in keys:
                    keys.append(k)
        out: Dict[str, torch.Tensor] = {}
        # PAD_INDEX (-1) is the "absent/padded" sentinel for every index tensor,
        # INCLUDING tool_targets: padding it with 0 would inject a fake "tool 0
        # is correct" supervision signal, and the trainer's validity mask is
        # ``tt >= 0``. Membership is tested against an explicit key set, not a
        # substring of the key name.
        for k in keys:
            vals = [b.get(k) for b in batch]
            pad_val = PAD_INDEX if k in PAD_INDEX_KEYS else 0
            # A row missing this tensor is pad-filled, not dropped.
            if any(v is None for v in vals):
                ref = next(v for v in vals if isinstance(v, torch.Tensor))
                filled: List[torch.Tensor] = []
                for v in vals:
                    if isinstance(v, torch.Tensor):
                        filled.append(v)
                    else:
                        filled.append(
                            torch.full(
                                ref.shape,
                                pad_val,
                                dtype=ref.dtype,
                            )
                        )
                vals = filled
            if not isinstance(vals[0], torch.Tensor):
                continue
            if vals[0].dim() == 0:
                out[k] = torch.stack([v.long() for v in vals], dim=0)
            elif vals[0].dim() == 1:
                out[k] = torch.nn.utils.rnn.pad_sequence(
                    vals, batch_first=True, padding_value=pad_val
                )
            elif vals[0].dim() == 2:
                B = len(vals)
                max_k = max(v.size(0) for v in vals)
                max_c = max(v.size(1) for v in vals)
                padded = torch.full((B, max_k, max_c), pad_val, dtype=vals[0].dtype)
                for i, v in enumerate(vals):
                    padded[i, : v.size(0), : v.size(1)] = v
                out[k] = padded
            else:
                out[k] = torch.stack(vals, dim=0)

        if "pos_indices" in out:
            out["pointer_positives"] = out["pos_indices"]
        if any(b.get("_lean_converted") for b in batch):
            out["_lean_converted"] = True  # type: ignore[assignment]

        return out
