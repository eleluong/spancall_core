"""Evaluation loop extracted from :class:`spancall.lean.trainer.LeanTrainer`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Iterable, Optional, Sequence, Union

import torch

from spancall.lean.trainer.optim import _log_loss, _MicroLossAccumulator

if TYPE_CHECKING:
    from spancall.lean.trainer.core import LeanTrainer


def _empty_eval_metrics() -> Dict[str, float]:
    """Return NaN-filled metrics so an empty split never masquerades as 0.0."""
    nan = float("nan")
    return {
        "eval_loss": nan,
        "eval_loss_batchmean": nan,
        "eval_pointer_loss": nan,
        "eval_pointer_loss_micro": nan,
        "eval_tool_loss_micro": nan,
        "eval_n_pointer_slots": 0.0,
        "eval_n_tool_rows": 0.0,
        "eval_span_acc": nan,
        "span_acc": nan,
        "exact_call": nan,
        "exact_payload_match": nan,
        "tool_acc": nan,
        "n_tool": 0.0,
        "mean_n_candidates": nan,
        "n": 0.0,
    }


def evaluate_trainer(
    trainer: "LeanTrainer",
    split_or_batches: Union[str, Sequence[Dict[str, torch.Tensor]]] = "dev",
    limit: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate ``trainer.model`` on a named split or an iterable of batch dicts."""
    trainer.model.eval()

    if isinstance(split_or_batches, str):
        rows = trainer.load_rows(split_or_batches)
        if not rows:
            return _empty_eval_metrics()
        if limit is not None and len(rows) > limit:
            rows = rows[:limit]
        rows = trainer.tensorize_rows(rows)
        bs = (
            getattr(getattr(trainer.config, "optimization", None), "batch_size", 8)
            if trainer.config
            else 8
        )
        batches: Iterable[Dict[str, torch.Tensor]] = (
            trainer.collate(bl) for bl in trainer.make_batches(rows, bs, shuffle=False)
        )
        split_label = split_or_batches
    else:
        batches = split_or_batches
        split_label = "batches"

    micro = _MicroLossAccumulator()
    total_loss = 0.0
    total_ptr_loss = 0.0
    n_batches = 0
    n_span_batches = 0
    span_hits = 0.0
    n_span = 0
    span_hits_ctx = 0.0
    n_span_ctx = 0
    span_hits_non_ctx = 0.0
    n_span_non_ctx = 0
    ctx_recent_tok_id: Optional[int] = None
    if trainer.tokenizer is not None and hasattr(trainer.tokenizer, "convert_tokens_to_ids"):
        _cid = trainer.tokenizer.convert_tokens_to_ids("<|ctx_recent|>")
        _unk = getattr(trainer.tokenizer, "unk_token_id", None)
        if isinstance(_cid, int) and _cid >= 0 and _cid != _unk:
            ctx_recent_tok_id = _cid
    tool_hits = 0
    n_tool = 0
    tool_hits_multi = 0
    n_tool_multi = 0
    tool_cand_sum = 0.0
    tool_cand_rows = 0
    exact_hits = 0.0
    params_exact_hits = 0.0
    n_exact = 0
    exact_hits_t1 = 0.0
    n_exact_t1 = 0
    exact_hits_multi = 0.0
    n_exact_multi = 0

    with torch.no_grad():
        for batch in batches:
            b = {
                k: v.to(trainer.device, non_blocking=True)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }

            with trainer._amp():
                H = trainer.model.backbone(
                    b["input_ids"], b["attention_mask"], b.get("token_type_ids")
                )
                cls_h = H[:, 0]
                max_tok_idx = max(H.size(1) - 1, 0)
                safe_param_pos = b["param_positions"].clamp(min=0, max=max_tok_idx)
                param_h = H.gather(1, safe_param_pos.unsqueeze(-1).expand(-1, -1, H.size(-1)))
                K = param_h.size(1)

                preds: Dict[str, torch.Tensor] = {}
                targs: Dict[str, torch.Tensor] = {}

                if "cand_starts" in b and K > 0:
                    ptr_out = trainer.model.pointer_head(
                        param_h,
                        H,
                        candidate_masks={"starts": b["cand_starts"], "ends": b["cand_ends"]},
                    )
                    preds["span_logits"] = ptr_out["span_logits"]
                    t_pos = b["pos_indices"]
                    if "param_positions" in b and (b["param_positions"] < 0).any():
                        t_pos = t_pos.clone()
                        t_pos[b["param_positions"] < 0] = -1
                    targs["pointer_positives"] = t_pos

                if "tool_positions" in b and b["tool_positions"].numel():
                    safe_tool_pos = b["tool_positions"].clamp(min=0, max=max_tok_idx)
                    tool_h = H.gather(1, safe_tool_pos.unsqueeze(-1).expand(-1, -1, H.size(-1)))
                    tl = trainer.model.tool_head(tool_h, cls_h)
                    tl = tl.masked_fill(b["tool_positions"] < 0, -1e4)
                    preds["tool_logits"] = tl
                    targs["tool_targets"] = b.get(
                        "tool_targets",
                        torch.full((H.size(0),), -1, dtype=torch.long, device=trainer.device),
                    )
                    if "is_abstain" in b:
                        targs["abstain_mask"] = b["is_abstain"].bool()

            fp32_preds = {
                k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in preds.items()
            }
            loss_out = trainer.loss_container(fp32_preds, targs)
            total_loss += _log_loss(loss_out["loss"].item())
            micro.add(loss_out)
            if "pointer" in loss_out:
                total_ptr_loss += _log_loss(loss_out["pointer"].item())

            row_ok = torch.ones(int(H.size(0)), dtype=torch.bool, device=H.device)
            params_ok = torch.ones(int(H.size(0)), dtype=torch.bool, device=H.device)
            exact_eligible = torch.ones(int(H.size(0)), dtype=torch.bool, device=H.device)

            if "span_logits" in fp32_preds and "pos_indices" in b:
                _, acc_t, valid = trainer.exact_span_match(
                    fp32_preds["span_logits"], b["pos_indices"]
                )
                span_hits += float((acc_t * valid).sum().item())
                n_span += int(valid.sum().item())
                n_span_batches += 1
                if ctx_recent_tok_id is not None and "cand_starts" in b and "input_ids" in b:
                    ids_b = b["input_ids"]
                    has_ctx = ids_b == ctx_recent_tok_id
                    first_ctx = torch.where(
                        has_ctx.any(-1),
                        has_ctx.int().argmax(-1),
                        torch.full(
                            (ids_b.size(0),),
                            ids_b.size(1),
                            dtype=torch.long,
                            device=ids_b.device,
                        ),
                    )
                    pos_raw = b["pos_indices"]
                    pos0 = pos_raw[..., 0] if pos_raw.dim() == 3 else pos_raw
                    cs_b = b["cand_starts"]
                    safe_pos0 = pos0.clamp(min=0, max=max(cs_b.size(-1) - 1, 0))
                    if cs_b.dim() == 3:
                        pos_start = cs_b.gather(-1, safe_pos0.unsqueeze(-1)).squeeze(-1)
                    else:
                        pos_start = cs_b.gather(-1, safe_pos0)
                    is_ctx = valid & (pos_start >= first_ctx.unsqueeze(-1))
                    is_non_ctx = valid & ~is_ctx
                    span_hits_ctx += float((acc_t * is_ctx).sum().item())
                    n_span_ctx += int(is_ctx.sum().item())
                    span_hits_non_ctx += float((acc_t * is_non_ctx).sum().item())
                    n_span_non_ctx += int(is_non_ctx.sum().item())
                exact_eligible = exact_eligible & valid.any(-1)
                params_ok = ((acc_t >= 0.5) | ~valid).all(-1)
                row_ok = row_ok & params_ok

            live_t_counts = (
                (b["tool_positions"] >= 0).sum(-1)
                if "tool_positions" in b and b["tool_positions"].numel()
                else None
            )

            if "tool_logits" in fp32_preds and "tool_targets" in b:
                pred_tools = fp32_preds["tool_logits"].argmax(-1)
                tt = b["tool_targets"]
                valid_tool = (tt >= 0) & (tt < fp32_preds["tool_logits"].size(-1))
                if valid_tool.any():
                    tool_hits += int(((pred_tools == tt) & valid_tool).sum().item())
                    n_tool += int(valid_tool.sum().item())
                    if live_t_counts is not None:
                        valid_multi = valid_tool & (live_t_counts >= 2)
                        if valid_multi.any():
                            tool_hits_multi += int(((pred_tools == tt) & valid_multi).sum().item())
                            n_tool_multi += int(valid_multi.sum().item())
                row_ok = row_ok & ((pred_tools == tt) | ~valid_tool)
                n_cand_b = trainer._live_candidate_counts(b)
                if n_cand_b is not None:
                    tool_cand_sum += float(n_cand_b.sum().item())
                    tool_cand_rows += int(n_cand_b.numel())

            exact_hits += float((row_ok & exact_eligible).sum().item())
            params_exact_hits += float((params_ok & exact_eligible).sum().item())
            n_exact += int(exact_eligible.sum().item())
            if live_t_counts is not None:
                t1_elig = exact_eligible & (live_t_counts == 1)
                multi_elig = exact_eligible & (live_t_counts >= 2)
                exact_hits_t1 += float((row_ok & t1_elig).sum().item())
                n_exact_t1 += int(t1_elig.sum().item())
                exact_hits_multi += float((row_ok & multi_elig).sum().item())
                n_exact_multi += int(multi_elig.sum().item())
            n_batches += 1

    if n_batches == 0:
        return _empty_eval_metrics()

    overall_span_acc = span_hits / max(n_span, 1)
    overall_exact = exact_hits / max(n_exact, 1)
    micro_loss = micro.combined(
        trainer.loss_container.lambda_pointer,
        trainer.loss_container.lambda_tool,
    )
    res: Dict[str, float] = {
        "eval_loss": micro_loss if math.isfinite(micro_loss) else total_loss / n_batches,
        "eval_loss_batchmean": total_loss / n_batches,
        "eval_pointer_loss_micro": micro.value("pointer"),
        "eval_tool_loss_micro": micro.value("tool"),
        "eval_n_pointer_slots": float(micro._counts.get("pointer", 0.0)),
        "eval_n_tool_rows": float(micro._counts.get("tool", 0.0)),
        "eval_pointer_loss": total_ptr_loss / max(n_span_batches, 1),
        "eval_span_acc": overall_span_acc,
        "span_acc": overall_span_acc,
        "exact_call": overall_exact,
        "exact_payload_match": overall_exact,
        "exact_params_only": params_exact_hits / max(n_exact, 1),
        "n": float(n_span),
        "n_span": float(n_span),
    }
    if n_span_ctx > 0:
        res["span_acc_ctx_recent"] = span_hits_ctx / n_span_ctx
        res["n_span_ctx_recent"] = float(n_span_ctx)
    if n_span_non_ctx > 0:
        res["span_acc_non_ctx"] = span_hits_non_ctx / n_span_non_ctx
        res["n_span_non_ctx"] = float(n_span_non_ctx)
    if n_exact_t1 > 0:
        res["exact_call_t1"] = exact_hits_t1 / n_exact_t1
        res["n_exact_t1"] = float(n_exact_t1)
    if n_exact_multi > 0:
        res["exact_call_multi"] = exact_hits_multi / n_exact_multi
        res["n_exact_multi"] = float(n_exact_multi)
    if n_tool > 0:
        res["tool_acc"] = tool_hits / n_tool
        res["n_tool"] = float(n_tool)
    if n_tool_multi > 0:
        res["tool_acc_multi"] = tool_hits_multi / n_tool_multi
        res["n_tool_multi"] = float(n_tool_multi)
    if tool_cand_rows > 0:
        res["mean_n_candidates"] = tool_cand_sum / tool_cand_rows

    if isinstance(split_or_batches, str):
        trainer._log_event(
            {
                "event": "eval",
                "split": split_label,
                "stage": trainer.stage,
                "step": trainer.global_step,
                **res,
            }
        )
        tool_str = ""
        if n_tool > 0:
            tool_str = f" tool_acc={res['tool_acc']:.4f} (n={n_tool})"
            mean_c = res.get("mean_n_candidates")
            if mean_c is not None:
                tool_str += f" candidates/row={mean_c:.2f}"
                if mean_c < 1.5:
                    tool_str += " [!vacuous: single-candidate H1]"
        ptr_str = ""
        if math.isfinite(res["eval_pointer_loss_micro"]):
            ptr_str = f" ptr={res['eval_pointer_loss_micro']:.4f}"
        if math.isfinite(res["eval_tool_loss_micro"]):
            ptr_str += f" tool={res['eval_tool_loss_micro']:.4f}"
        seg_str = ""
        if n_span_ctx > 0 or n_span_non_ctx > 0:
            _ctx_s = (
                f"{res['span_acc_ctx_recent']:.4f}(n={n_span_ctx})" if n_span_ctx > 0 else "n/a"
            )
            _utt_s = (
                f"{res['span_acc_non_ctx']:.4f}(n={n_span_non_ctx})"
                if n_span_non_ctx > 0
                else "n/a"
            )
            seg_str = f" ctx_span={_ctx_s} non_ctx_span={_utt_s}"
        print(
            f"[lean-eval:{split_label}] span_acc={overall_span_acc:.4f} (n={n_span}){seg_str} "
            f"loss={res['eval_loss']:.4f} (batchmean={res['eval_loss_batchmean']:.4f})"
            f"{ptr_str}{tool_str}",
            flush=True,
        )

    return res


__all__ = ["evaluate_trainer"]
