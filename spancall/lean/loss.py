"""Lean Loss Container for SpanCall without abstain machinery.

Provides:
- compute_lean_pointer_loss: multi-positive softmax cross-entropy directly over
  candidate spans (B, K, C) without abstain columns or abstain weighting.
- compute_lean_tool_loss: softmax cross-entropy (or set-marginal) over the
  rendered ``<|tool|>`` anchors -- the canonical H1 objective.
- LeanLossContainer: computes joint (tool_loss + pointer_loss).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Shared sentinel with the tensorizer/collator. Kept as a literal fallback so
# this module has no import cycle with ``tensorize``.
PAD_INDEX: int = -1


def compute_lean_tool_loss(
    tool_logits: torch.Tensor,
    tool_targets: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Set-valued H1 loss: any of the row's GT tools is a correct answer.

    Accepts two target shapes, and the shape decides the objective:

    - ``(B,)`` -- exactly one correct tool per row (the legacy contract). This
      path calls :func:`torch.nn.functional.cross_entropy` verbatim, so its
      value is **identical** to the pre-R0.4 implementation, not merely
      mathematically equivalent.
    - ``(B, P)`` -- up to ``P`` correct tools per row (one per supervised call,
      ``PAD_INDEX`` padded). The negative log marginal likelihood of the target
      SET is ``logsumexp(all tool logits) - logsumexp(target logits)``: any
      member of the set earns full credit, and the gradient still pushes the
      non-chosen GT tools up rather than treating them as negatives.

    Returns ``None`` when no row in the batch has a usable target. Callers must
    then SKIP the tool term entirely instead of adding a zero loss: a batch with
    no H1 supervision must not look like a batch with perfect H1 predictions.
    """
    if tool_logits.dim() != 2 or tool_logits.numel() == 0:
        return None
    C = int(tool_logits.size(-1))
    T = tool_targets
    if not isinstance(T, torch.Tensor) or T.numel() == 0:
        return None

    if T.dim() <= 1:
        flat = T.reshape(-1)
        if int(flat.size(0)) != int(tool_logits.size(0)):
            return None
        has = (flat >= 0) & (flat < C)
        if not bool(has.any()):
            return None
        return F.cross_entropy(tool_logits, flat, ignore_index=PAD_INDEX)

    if T.dim() != 2 or int(T.size(0)) != int(tool_logits.size(0)):
        return None
    valid = (T >= 0) & (T < C)
    has_row = valid.any(-1)
    if not bool(has_row.any()):
        return None

    tgt = tool_logits.gather(-1, T.clamp(min=0, max=max(C - 1, 0)))
    tgt = tgt.masked_fill(~valid, float("-inf"))
    # Rows with no target would make logsumexp(-inf, ...) = -inf and produce
    # NaN in the subtraction; zeroing those slots keeps the row finite and the
    # ``has_row`` factor below excludes it from the mean contribution.
    num = torch.logsumexp(tgt.masked_fill(~has_row.unsqueeze(-1), 0.0), dim=-1)
    den = torch.logsumexp(tool_logits, dim=-1)
    per_row = den - num
    return (per_row * has_row).sum() / has_row.sum().clamp(min=1)


def _lean_tool_supervision_count(
    tool_logits: torch.Tensor,
    tool_targets: torch.Tensor,
) -> torch.Tensor:
    """Number of rows that actually carry H1 supervision (the loss denominator).

    Mirrors the masking rules of :func:`compute_lean_tool_loss` exactly, so
    ``loss × count`` reconstructs the batch SUM that was averaged into ``loss``.
    Returning the count as a tensor keeps it device-local and differentiable-free.
    """
    C = int(tool_logits.size(-1)) if tool_logits.dim() == 2 else 0
    if tool_logits.dim() != 2 or C == 0 or tool_targets.numel() == 0:
        return torch.zeros((), device=tool_logits.device, dtype=torch.float32)
    if tool_targets.dim() <= 1:
        flat = tool_targets.reshape(-1)
        if int(flat.size(0)) != int(tool_logits.size(0)):
            return torch.zeros((), device=tool_logits.device, dtype=torch.float32)
        has = (flat >= 0) & (flat < C)
        return has.sum().float()
    if int(tool_targets.size(0)) != int(tool_logits.size(0)):
        return torch.zeros((), device=tool_logits.device, dtype=torch.float32)
    valid = (tool_targets >= 0) & (tool_targets < C)
    return valid.any(-1).sum().float()


def compute_lean_pointer_loss(
    candidate_logits: torch.Tensor,
    positive_indices: torch.Tensor,
) -> torch.Tensor:
    """Multi-positive softmax cross-entropy over candidate span logits.

    Args:
        candidate_logits: (B, K, C) span logits M(k, c) for c in 0..C-1.
            Invalid/padded candidates should already be masked to -1e4.
        positive_indices: (B, K, P) long tensor with indices in [0, C).
            Slots with value < 0 or >= C are ignored.

    Returns:
        Per-(b, k) loss tensor of shape (B, K). Slots where n_pos == 0
        contribute 0.
    """
    z = candidate_logits
    B, K, C = z.shape
    if K == 0 or C == 0:
        return z.new_zeros((B, K))

    P = positive_indices
    valid = (P >= 0) & (P < C)  # (B, K, P)
    safe = P.clamp(min=0, max=max(C - 1, 0))

    pos_logits = torch.gather(z, -1, safe)  # (B, K, P)
    n_pos = valid.sum(-1)  # (B, K)
    has_pos = (n_pos > 0).unsqueeze(-1)

    # For positions that have positives, mask invalid positive slots to -inf.
    # If a row has no positives at all, keep zeros to avoid NaN in logsumexp.
    pos_logits = torch.where(
        valid,
        pos_logits,
        torch.where(
            has_pos,
            torch.full_like(pos_logits, float("-inf")),
            torch.zeros_like(pos_logits),
        ),
    )

    # A-1 (multi-span lists): rows with a SINGLE positive keep the exact
    # marginal-likelihood semantics (logsumexp over positives == the positive
    # logit). Rows with MULTIPLE positives -- i.e. array-param element spans
    # since tensorize stopped clamping them to max_pos=1 -- use a UNIFORM
    # cross-entropy over the positives instead. The marginal form
    # ``logsumexp(z) - logsumexp(pos)`` hits its minimum when mass sits on ANY
    # subset of the positives, so the model could satisfy the loss while
    # pointing at only one or two list elements; the uniform form
    # ``logsumexp(z) - mean(pos_logits)`` keeps a positive gradient until every
    # element span carries mass, which is what the list decoder needs.
    n_valid = valid.sum(-1).clamp(min=1)  # (B, K), avoid div-by-0 on empty rows
    multi = (n_pos > 1).unsqueeze(-1)  # (B, K, 1)
    # zero (NOT -inf) on invalid slots before summing: -inf * 0 = NaN.
    mean_pos = (
        torch.where(valid, pos_logits, torch.zeros_like(pos_logits)).sum(-1) / n_valid
    )  # (B, K)
    # On no-positive rows pos_logits is all zeros and mean is 0; the final
    # masking below zeroes those rows anyway.
    marginal = torch.logsumexp(pos_logits, dim=-1)  # (B, K)
    numerator = torch.where(multi.squeeze(-1), mean_pos, marginal)
    denominator = torch.logsumexp(z, dim=-1)  # (B, K)
    losses = denominator - numerator  # (B, K)

    # Zero out rows with no positive groundings
    losses = torch.where(n_pos > 0, losses, torch.zeros_like(losses))
    return losses


class LeanLossContainer(nn.Module):
    """Loss module for the Lean flow: H1 Tool Head + H3 Pointer Head."""

    def __init__(
        self,
        lambda_pointer: float = 1.0,
        lambda_tool: float = 1.0,
        lambda_abstain: float = 0.5,
        pointer_focal_gamma: float = 0.0,
        multi_pos_slot_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_pointer = lambda_pointer
        self.lambda_tool = lambda_tool
        self.lambda_abstain = float(lambda_abstain)
        self.pointer_focal_gamma = float(pointer_focal_gamma)
        self.multi_pos_slot_weight = float(multi_pos_slot_weight)

    def forward(
        self,
        predictions: Dict[str, Any],
        targets: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compute the weighted joint loss.

        Args:
            predictions: dict with:
                - "span_logits": (B, K, C)
                - "tool_logits": optional (B, num_tools)
            targets: dict with:
                - "pointer_positives": (B, K, P) long, 0-indexed into 0..C-1
                - "pointer_mask": optional (B, K) float mask
                - "tool_targets": optional (B,) long

        Returns:
            dict containing "loss" and detached scalar components.
        """
        out: Dict[str, Any] = {}
        total_loss = torch.tensor(
            0.0, device=predictions["span_logits"].device if "span_logits" in predictions else "cpu"
        )

        # NOTE on the reported `*_sum` / `*_count` pairs below.
        #
        # `pointer` and `tool` are per-BATCH means (each term is divided by the
        # count inside its own batch). Averaging those means across batches is a
        # mean-of-ratios, so it depends on how rows happen to be bucketed: one
        # long 1-row batch carries the same weight as a full 8-row batch. That is
        # why the trainer's `mean_loss` and `eval_loss` were not on a common scale
        # (docs: train fell 17x while dev rose 32% purely from overfitting, but the
        # absolute gap was partly an accounting artifact).
        #
        # The raw `sum` and `count` are therefore exposed so the trainer can
        # accumulate `sum(sum) / sum(count)` -- a slot-weighted (micro) average
        # that is invariant to batch composition and identical for train and eval.
        # Gradients are unaffected: `ptr_loss` / `t_loss` still normalise per
        # batch, exactly as before.
        if "span_logits" in predictions and "pointer_positives" in targets:
            span_logits = predictions["span_logits"]
            positives = targets["pointer_positives"]
            ptr_per_param = compute_lean_pointer_loss(span_logits, positives)

            if "pointer_mask" in targets:
                ptr_per_param = ptr_per_param * targets["pointer_mask"].float()
                n_active_raw = targets["pointer_mask"].sum()
            else:
                n_pos = (positives >= 0) & (positives < span_logits.size(-1))
                n_active_raw = (n_pos.sum(-1) > 0).sum()

            # `clamp` guards the divisor only; the TRUE count is what gets
            # reported, so a batch with no supervised slots contributes 0 to both
            # the numerator and the denominator of the micro average.
            n_active = n_active_raw.clamp(min=1.0)

            ptr_loss = ptr_per_param.sum() / n_active
            out["pointer"] = ptr_loss.detach()
            out["pointer_sum"] = ptr_per_param.sum().detach()
            out["pointer_count"] = n_active_raw.detach()

            if self.pointer_focal_gamma > 0.0 or self.multi_pos_slot_weight != 1.0:
                weight = torch.ones_like(ptr_per_param)
                if self.pointer_focal_gamma > 0.0:
                    p_pos = torch.exp(-ptr_per_param.detach()).clamp(0.0, 1.0)
                    weight = weight * ((1.0 - p_pos) ** self.pointer_focal_gamma)
                if self.multi_pos_slot_weight != 1.0:
                    n_pos_slots = ((positives >= 0) & (positives < span_logits.size(-1))).sum(-1)
                    weight = weight * torch.where(
                        n_pos_slots > 1,
                        torch.full_like(weight, self.multi_pos_slot_weight),
                        torch.ones_like(weight),
                    )
                grad_ptr_loss = (ptr_per_param * weight).sum() / n_active
            else:
                grad_ptr_loss = ptr_loss
            total_loss = total_loss + self.lambda_pointer * grad_ptr_loss

        # 2. Tool loss (H1)
        #
        # ``call_tool_targets`` (B, n_calls) is the R0.4 multi-call form and
        # takes precedence when present; ``tool_targets`` (B,) is the legacy
        # single-tool form and is what every pre-existing caller still passes.
        if "tool_logits" in predictions:
            tool_logits = predictions["tool_logits"]
            tool_targets = targets.get("call_tool_targets")
            if tool_targets is None:
                tool_targets = targets.get("tool_targets")
            # PAD_INDEX (-1) is the "no supervised tool" sentinel (rows whose H1
            # anchors the collator padded out, or rows whose GT tool failed to
            # render). ``compute_lean_tool_loss`` masks it; when EVERY row is
            # masked it returns None and the term is skipped rather than added
            # as a zero -- a batch with no H1 supervision must not report a
            # perfect tool loss.
            if tool_targets is not None:
                t_loss = compute_lean_tool_loss(tool_logits, tool_targets)
                if t_loss is not None:
                    out["tool"] = t_loss.detach()
                    n_tool_sup = _lean_tool_supervision_count(tool_logits, tool_targets)
                    out["tool_sum"] = t_loss.detach() * n_tool_sup
                    out["tool_count"] = n_tool_sup
                    total_loss = total_loss + self.lambda_tool * t_loss
                else:
                    out["tool"] = torch.zeros((), device=tool_logits.device)

            # 3. Abstain supervision on natural no-tool turns (abstain_mask == True):
            # push H1 toward a uniform (low-confidence / low-margin) distribution across
            # live candidate tools so confidence gating cleanly abstains on no-tool turns.
            abstain_mask = targets.get("abstain_mask")
            if self.lambda_abstain > 0.0 and abstain_mask is not None and abstain_mask.any():
                ab_logits = tool_logits[abstain_mask]
                live = ab_logits > -1e3
                n_live = live.sum(dim=-1)
                valid_ab = n_live > 1
                if valid_ab.any():
                    ab_l = ab_logits[valid_ab]
                    ab_live = live[valid_ab]
                    log_p = F.log_softmax(ab_l, dim=-1)
                    # Cross-entropy against uniform target 1 / n_live over live tools
                    unif_ce = -(log_p.masked_fill(~ab_live, 0.0).sum(dim=-1) / ab_live.sum(dim=-1).float())
                    ab_loss = unif_ce.mean()
                    out["abstain"] = ab_loss.detach()
                    total_loss = total_loss + self.lambda_abstain * ab_loss

        out["loss"] = total_loss
        return out
