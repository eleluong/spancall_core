"""SpanCall v6 contrastive losses, step-based lambda ramp, and ModelEMA.

Implements the post-review v6 objectives from ``docs/spec/v6_plan.html``:
- B1 / L3: Gate-aligned hard-negative margin (on tool top1-top2 / prob margin,
  not logsumexp; keeps ``distractor_f`` positive and masks pointer loss on abstain).
- C1 / L9: Minimal-pair logit-flip margin + ``[CLS]`` feature repulsion.
- A1 / L9: Same-type span-matched symmetric slot<->span InfoNCE (conditional on S0).
- D1 / D2 / L5: ``shuffle_f`` invariance KL and ``swap_f`` tool-invariance +
  swapped-span equivariance.
- Trainer prerequisites: ``LambdaRampSchedule`` (0 -> target over first 20% steps)
  and ``ModelEMA``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from spancall.lean.loss import LeanLossContainer


@dataclass
class V6ContrastiveLossConfig:
    """Hyperparameters for v6 contrastive training objectives."""

    lambda_pointer: float = 1.5
    lambda_tool: float = 1.0
    lambda_abstain: float = 0.0
    pointer_focal_gamma: float = 1.0
    multi_pos_slot_weight: float = 1.0

    # B1 / L3: real-gate hard-negative margin
    lambda_gate_margin: float = 0.0
    gate_margin: float = 1.5

    # C1 / L9: minimal-pair decision-flip margin + [CLS] repulsion
    lambda_min_pair: float = 0.0
    min_pair_margin: float = 1.5
    lambda_cls_repel: float = 0.1
    cls_repel_rho: float = 0.5

    # A1 / L9: same-type span-matched slot<->span InfoNCE (conditional on S0 >= 5%)
    lambda_sym_slot: float = 0.0
    sym_slot_temp: float = 1.0

    # D1 / D2 / L5: shuffle_f invariance KL & swap_f equivariance
    lambda_shuffle_kl: float = 0.0
    lambda_swap_equiv: float = 0.0

    # Step-based ramp over first `ramp_fraction` of steps (scoped to new v6 terms only)
    ramp_fraction: float = 0.20


class LambdaRampSchedule:
    """Linearly ramps new v6 loss weights from 0.0 -> 1.0 over the first ``ramp_fraction`` steps."""

    def __init__(self, total_steps: int, ramp_fraction: float = 0.20) -> None:
        self.total_steps = max(int(total_steps), 1)
        self.ramp_fraction = max(0.0, min(1.0, float(ramp_fraction)))
        self.ramp_steps = int(round(self.total_steps * self.ramp_fraction))

    def factor(self, step: int) -> float:
        if self.ramp_steps <= 0:
            return 1.0
        s = max(0, int(step))
        if s >= self.ramp_steps:
            return 1.0
        return float(s) / float(self.ramp_steps)


class ModelEMA:
    """Exponential moving average of model weights (training-only, zero inference cost)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
                continue
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Swap EMA weights into ``model`` and return a backup of the live state_dict."""
        backup = deepcopy(model.state_dict())
        model.load_state_dict(self.shadow, strict=False)
        return backup

    @staticmethod
    def restore(model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        model.load_state_dict(backup, strict=False)


def _tool_top1_top2_margin(tool_logits: torch.Tensor) -> torch.Tensor:
    """Compute top1 - top2 margin over live tool logits (B, T) -> (B,).

    Unlike ``logsumexp(z_tool)``, this quantity does not scale monotonically with
    the number of tools ``T`` and aligns directly with the resolver's margin gate.
    """
    if tool_logits.dim() != 2 or tool_logits.size(-1) < 2:
        return tool_logits.new_zeros((tool_logits.size(0),))
    top2 = torch.topk(tool_logits, k=2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def compute_gate_margin_loss(
    tool_logits: torch.Tensor,
    callable_mask: torch.Tensor,
    abstain_mask: torch.Tensor,
    *,
    margin: float = 1.5,
) -> Optional[torch.Tensor]:
    """B1 / L3: Contrastive margin on real resolver gate signal (top1 - top2 margin).

    ``callable_mask`` marks callable Stratum F rows (including ``distractor_f``).
    ``abstain_mask`` marks must-abstain negatives (``abstention_a``, ``ambiguous_a``,
    ``adversarial_r7``, filtered drop-gold, and G4 synthetic negatives).
    """
    if tool_logits.dim() != 2 or tool_logits.size(-1) < 2:
        return None
    pos_idx = callable_mask.bool() & (~abstain_mask.bool())
    neg_idx = abstain_mask.bool()
    if not bool(pos_idx.any()) or not bool(neg_idx.any()):
        return None

    margins = _tool_top1_top2_margin(tool_logits)
    pos_m = margins[pos_idx]  # (P,)
    neg_m = margins[neg_idx]  # (N,)
    # All-pairs softplus margin between positive and negative rows in the micro-batch
    diff = pos_m.unsqueeze(1) - neg_m.unsqueeze(0)  # (P, N)
    return F.softplus(float(margin) - diff).mean()


def compute_minimal_pair_loss(
    tool_logits: torch.Tensor,
    tool_targets: torch.Tensor,
    pair_indices: Sequence[Tuple[int, int]],
    *,
    cls_embeddings: Optional[torch.Tensor] = None,
    margin: float = 1.5,
    lambda_cls_repel: float = 0.1,
    cls_repel_rho: float = 0.5,
) -> Optional[torch.Tensor]:
    """C1 / L9: Minimal-pair decision-flip margin + optional [CLS] cosine repulsion.

    ``pair_indices`` lists ``(i, j)`` row indices within the micro-batch sharing
    the same schema with different gold tool indices ``t_i != t_j``.
    """
    if not pair_indices or tool_logits.dim() != 2:
        return None
    T = int(tool_logits.size(-1))
    losses: List[torch.Tensor] = []
    for i, j in pair_indices:
        if i == j or i < 0 or j < 0 or i >= tool_logits.size(0) or j >= tool_logits.size(0):
            continue
        ti = int(tool_targets[i].item())
        tj = int(tool_targets[j].item())
        if ti < 0 or tj < 0 or ti >= T or tj >= T or ti == tj:
            continue
        l_flip = F.softplus(float(margin) - (tool_logits[i, ti] - tool_logits[i, tj])) + F.softplus(
            float(margin) - (tool_logits[j, tj] - tool_logits[j, ti])
        )
        term = 0.5 * l_flip
        if cls_embeddings is not None and lambda_cls_repel > 0.0:
            cos_sim = F.cosine_similarity(
                cls_embeddings[i : i + 1], cls_embeddings[j : j + 1], dim=-1
            ).squeeze(0)
            term = term + float(lambda_cls_repel) * F.relu(cos_sim - float(cls_repel_rho))
        losses.append(term)
    if not losses:
        return None
    return torch.stack(losses).mean()


def compute_same_type_slot_span_loss(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    cand_starts: torch.Tensor,
    cand_ends: torch.Tensor,
    positive_indices: torch.Tensor,
    slot_type_ids: torch.Tensor,
    *,
    width_bias: Optional[nn.Embedding] = None,
    max_span_width: int = 16,
    temperature: float = 1.0,
) -> Optional[torch.Tensor]:
    """A1 / L9: Same-type span-matched column-wise InfoNCE over H3 boundary logits.

    Because candidate lists are per-slot and type-filtered, we evaluate each
    uniquely owned gold span ``(s_k, e_k)`` across all live slots ``k'`` that
    share ``slot_type_ids[b, k'] == slot_type_ids[b, k]`` using the raw boundary
    logits ``start_logits[b, k', s_k] + end_logits[b, k', e_k] + r(e_k - s_k)``.
    """
    B, K, L = start_logits.shape
    if K < 2 or L == 0 or cand_starts.size(-1) == 0:
        return None
    temp = max(float(temperature), 1e-4)
    losses: List[torch.Tensor] = []

    for b in range(B):
        # Collect uniquely owned gold (start, end) per slot
        gold_spans: Dict[int, Tuple[int, int]] = {}
        span_owners: Dict[Tuple[int, int], List[int]] = {}
        for k in range(K):
            if int(slot_type_ids[b, k].item()) < 0:
                continue
            pos_row = positive_indices[b, k]
            valid_pos = pos_row[(pos_row >= 0) & (pos_row < cand_starts.size(-1))]
            if valid_pos.numel() != 1:
                continue
            c_idx = int(valid_pos[0].item())
            s = int(cand_starts[b, k, c_idx].item())
            e = int(cand_ends[b, k, c_idx].item())
            if s < 0 or e < 0 or s >= L or e >= L:
                continue
            gold_spans[k] = (s, e)
            span_owners.setdefault((s, e), []).append(k)

        for k, (s, e) in gold_spans.items():
            # Skip shared-value spans legitimately owned by >1 slot
            if len(span_owners[(s, e)]) != 1:
                continue
            t_id = int(slot_type_ids[b, k].item())
            same_type_slots = [
                kp
                for kp in range(K)
                if int(slot_type_ids[b, kp].item()) == t_id
            ]
            if len(same_type_slots) < 2:
                continue
            idx_t = torch.tensor(same_type_slots, device=start_logits.device, dtype=torch.long)
            scores = start_logits[b, idx_t, s] + end_logits[b, idx_t, e]
            if width_bias is not None:
                w = min(max(e - s, 0), max_span_width)
                r_val = width_bias(
                    torch.tensor(w, device=start_logits.device, dtype=torch.long)
                ).squeeze(-1)
                scores = scores + r_val
            target_pos = same_type_slots.index(k)
            logits_scaled = scores / temp
            losses.append(torch.logsumexp(logits_scaled, dim=0) - logits_scaled[target_pos])

    if not losses:
        return None
    return torch.stack(losses).mean()


def _symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence between two categorical logit vectors."""
    log_p = F.log_softmax(logits_a, dim=-1)
    log_q = F.log_softmax(logits_b, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    kl_pq = F.kl_div(log_q, p, reduction="batchmean")
    kl_qp = F.kl_div(log_p, q, reduction="batchmean")
    return 0.5 * (kl_pq + kl_qp)


def compute_shuffle_invariance_kl(
    tool_logits: torch.Tensor,
    shuffle_pairs: Sequence[Tuple[int, int, Optional[Sequence[int]]]],
) -> Optional[torch.Tensor]:
    """D1 / L5: Label-preserving ``shuffle_f`` invariance KL on tool logits.

    ``shuffle_pairs`` contains ``(orig_idx, shuf_idx, inv_perm)`` where ``inv_perm``
    (if provided) maps shuffled tool positions back to canonical order.
    """
    if not shuffle_pairs or tool_logits.dim() != 2:
        return None
    losses: List[torch.Tensor] = []
    for orig_i, shuf_j, inv_perm in shuffle_pairs:
        if orig_i >= tool_logits.size(0) or shuf_j >= tool_logits.size(0):
            continue
        z_a = tool_logits[orig_i : orig_i + 1]
        z_b = tool_logits[shuf_j : shuf_j + 1]
        if inv_perm is not None:
            perm_t = torch.tensor(list(inv_perm), device=tool_logits.device, dtype=torch.long)
            z_b = z_b.index_select(-1, perm_t)
        losses.append(_symmetric_kl(z_a, z_b))
    if not losses:
        return None
    return torch.stack(losses).mean()


def compute_swap_equivariance_loss(
    tool_logits: torch.Tensor,
    swap_pairs: Sequence[Tuple[int, int]],
) -> Optional[torch.Tensor]:
    """D2 / L5: Tool-logit invariance for ``swap_f`` pairs.

    Per code review §3.1, ``swap_f`` changes the gold argument values (different
    gold call), so span distributions MUST NOT use label-invariant KL; instead
    each row's spans are supervised against its own swapped gold targets via H3
    CE, while tool selection remains invariant across the swapped pair.
    """
    if not swap_pairs or tool_logits.dim() != 2:
        return None
    losses: List[torch.Tensor] = []
    for i, j in swap_pairs:
        if i >= tool_logits.size(0) or j >= tool_logits.size(0):
            continue
        losses.append(_symmetric_kl(tool_logits[i : i + 1], tool_logits[j : j + 1]))
    if not losses:
        return None
    return torch.stack(losses).mean()


class V6ContrastiveLossContainer(nn.Module):
    """Joint v5 base loss + ramped v6 contrastive terms."""

    def __init__(
        self,
        cfg: Optional[V6ContrastiveLossConfig] = None,
        *,
        total_steps: int = 1000,
    ) -> None:
        super().__init__()
        self.cfg = cfg or V6ContrastiveLossConfig()
        self.base = LeanLossContainer(
            lambda_pointer=self.cfg.lambda_pointer,
            lambda_tool=self.cfg.lambda_tool,
            lambda_abstain=self.cfg.lambda_abstain,
            pointer_focal_gamma=self.cfg.pointer_focal_gamma,
            multi_pos_slot_weight=self.cfg.multi_pos_slot_weight,
        )
        self.ramp = LambdaRampSchedule(total_steps=total_steps, ramp_fraction=self.cfg.ramp_fraction)

    @property
    def lambda_pointer(self) -> float:
        return float(self.base.lambda_pointer)

    @property
    def lambda_tool(self) -> float:
        return float(self.base.lambda_tool)

    def reset_ramp(self, total_steps: int) -> None:
        """Reset step-based ramp schedule once the trainer knows exact stage steps."""
        self.ramp = LambdaRampSchedule(
            total_steps=max(int(total_steps), 1),
            ramp_fraction=self.cfg.ramp_fraction,
        )

    def forward(
        self,
        predictions: Dict[str, Any],
        targets: Dict[str, Any],
        *,
        step: int = 0,
        width_bias: Optional[nn.Embedding] = None,
    ) -> Dict[str, Any]:
        # Mask H3 pointer loss on must-abstain rows so hard negatives never corrupt span logits
        abstain_mask = targets.get("abstain_mask")
        base_targets = dict(targets)
        if abstain_mask is not None and "pointer_mask" in base_targets:
            base_targets["pointer_mask"] = base_targets["pointer_mask"] * (
                ~abstain_mask.bool()
            ).unsqueeze(-1).float()

        out = self.base(predictions, base_targets)
        total_loss = out["loss"]
        ramp_scale = self.ramp.factor(step)
        out["v6_ramp_scale"] = torch.tensor(ramp_scale, device=total_loss.device)

        tool_logits = predictions.get("tool_logits")
        # 1. B1 / L3: Gate-aligned hard-negative margin
        if (
            self.cfg.lambda_gate_margin > 0.0
            and tool_logits is not None
            and abstain_mask is not None
        ):
            callable_mask = targets.get("callable_mask")
            if callable_mask is None:
                callable_mask = ~abstain_mask.bool()
            l_gate = compute_gate_margin_loss(
                tool_logits,
                callable_mask=callable_mask,
                abstain_mask=abstain_mask,
                margin=self.cfg.gate_margin,
            )
            if l_gate is not None:
                out["v6_gate_margin"] = l_gate.detach()
                total_loss = total_loss + (self.cfg.lambda_gate_margin * ramp_scale) * l_gate

        # 2. C1 / L9: Minimal-pair margin + [CLS] repulsion
        pair_indices = targets.get("min_pair_indices") or []
        if (
            self.cfg.lambda_min_pair > 0.0
            and tool_logits is not None
            and pair_indices
            and targets.get("tool_targets") is not None
        ):
            l_pair = compute_minimal_pair_loss(
                tool_logits,
                targets["tool_targets"],
                pair_indices,
                cls_embeddings=predictions.get("cls_embedding"),
                margin=self.cfg.min_pair_margin,
                lambda_cls_repel=self.cfg.lambda_cls_repel,
                cls_repel_rho=self.cfg.cls_repel_rho,
            )
            if l_pair is not None:
                out["v6_min_pair"] = l_pair.detach()
                total_loss = total_loss + (self.cfg.lambda_min_pair * ramp_scale) * l_pair

        # 3. A1 / L9: Same-type span-matched slot<->span InfoNCE
        if (
            self.cfg.lambda_sym_slot > 0.0
            and "start_logits" in predictions
            and "end_logits" in predictions
            and "cand_starts" in targets
            and "cand_ends" in targets
            and "pointer_positives" in targets
            and "slot_type_ids" in targets
        ):
            l_sym = compute_same_type_slot_span_loss(
                predictions["start_logits"],
                predictions["end_logits"],
                targets["cand_starts"],
                targets["cand_ends"],
                targets["pointer_positives"],
                targets["slot_type_ids"],
                width_bias=width_bias,
                temperature=self.cfg.sym_slot_temp,
            )
            if l_sym is not None:
                out["v6_sym_slot"] = l_sym.detach()
                total_loss = total_loss + (self.cfg.lambda_sym_slot * ramp_scale) * l_sym

        # 4. D1 / L5: shuffle_f invariance KL
        shuffle_pairs = targets.get("shuffle_pairs") or []
        if self.cfg.lambda_shuffle_kl > 0.0 and tool_logits is not None and shuffle_pairs:
            l_shuf = compute_shuffle_invariance_kl(tool_logits, shuffle_pairs)
            if l_shuf is not None:
                out["v6_shuffle_kl"] = l_shuf.detach()
                total_loss = total_loss + (self.cfg.lambda_shuffle_kl * ramp_scale) * l_shuf

        # 5. D2 / L5: swap_f equivariance (tool invariance only; spans supervised by own swapped gold)
        swap_pairs = targets.get("swap_pairs") or []
        if self.cfg.lambda_swap_equiv > 0.0 and tool_logits is not None and swap_pairs:
            l_swap = compute_swap_equivariance_loss(tool_logits, swap_pairs)
            if l_swap is not None:
                out["v6_swap_equiv"] = l_swap.detach()
                total_loss = total_loss + (self.cfg.lambda_swap_equiv * ramp_scale) * l_swap

        out["loss"] = total_loss
        return out
