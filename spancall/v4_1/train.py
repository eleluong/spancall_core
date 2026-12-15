"""Isolated v4.1 Prefix-Causal continual-finetuning loop (ModernBERT only)."""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.hub import _resolve_file
from spancall.lean.loss import compute_lean_pointer_loss, compute_lean_tool_loss
from spancall.lean.model import LeanSpanCallModel
from spancall.model.encoder import SpanCallTransformerEncoder
from spancall.v4_1.encoder import ModernBertPrefixCausalEncoder
from spancall.v4_1.tensorize import collate_prefix_causal

__all__ = [
    "load_v4_for_prefix_causal_finetune",
    "make_token_budget_batches",
    "prefix_causal_forward_and_loss",
    "evaluate_prefix_causal_dev",
    "train_v4_1_prefix_causal",
]


def make_token_budget_batches(
    rows: Sequence[Dict[str, Any]],
    *,
    batch_size: int = 4,
    max_tokens_per_batch: Optional[int] = None,
    shuffle: bool = False,
    rng: Optional[random.Random] = None,
) -> Iterable[List[Dict[str, Any]]]:
    """Length-bucketed megabatch packing with ``max_tokens_per_batch`` cap (matches v4 ``LeanTrainer``).

    Prevents VRAM spikes (e.g. 5 GB -> 16 GB -> 5 GB) caused by pairing one long
    4096-token row with three short rows and padding all 4 to 4096.
    """
    bs = max(int(batch_size), 1)
    token_cap = int(max_tokens_per_batch or (bs * 1024))

    def _seq_len(i: int) -> int:
        ids = rows[i].get("input_ids")
        return int(ids.numel() if isinstance(ids, torch.Tensor) else len(ids or ()))

    def _pack_sorted(indices: List[int]) -> List[List[int]]:
        packed: List[List[int]] = []
        cur: List[int] = []
        cur_max = 0
        for i in indices:
            seq_l = _seq_len(i)
            new_max = max(cur_max, seq_l)
            if cur and (len(cur) >= bs or (len(cur) + 1) * new_max > token_cap):
                packed.append(cur)
                cur = [i]
                cur_max = seq_l
            else:
                cur.append(i)
                cur_max = new_max
        if cur:
            packed.append(cur)
        return packed

    if shuffle:
        r = rng if rng is not None else random.Random(42)
        idx = list(range(len(rows)))
        r.shuffle(idx)
        pool_sz = max(bs * 16, 32)
        batches: List[List[int]] = []
        for start in range(0, len(idx), pool_sz):
            megabatch = sorted(idx[start : start + pool_sz], key=_seq_len)
            batches.extend(_pack_sorted(megabatch))
        r.shuffle(batches)
        for b_idx in batches:
            yield [rows[i] for i in b_idx]
    else:
        sorted_idx = sorted(range(len(rows)), key=_seq_len)
        for b_idx in _pack_sorted(sorted_idx):
            yield [rows[i] for i in b_idx]


def load_v4_for_prefix_causal_finetune(
    checkpoint_source: str,
    *,
    device: str = "cpu",
    token: Optional[str] = None,
    attn_implementation: str = "sdpa",
) -> Tuple[LeanSpanCallModel, ModernBertPrefixCausalEncoder, Any, Dict[str, Any]]:
    """Load an existing v4 ModernBERT-large checkpoint for v4.1 continual finetuning."""
    with open(
        _resolve_file(checkpoint_source, "resolve_config.json", token), encoding="utf-8"
    ) as fh:
        cfg = json.load(fh)

    backbone_name = cfg.get("backbone_name") or cfg.get("backbone")
    trust = bool(cfg.get("trust_remote_code", False))
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_source, token=token, trust_remote_code=trust
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            backbone_name, use_fast=True, trust_remote_code=trust
        )

    bb_cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=trust)
    if hasattr(bb_cfg, "reference_compile"):
        bb_cfg.reference_compile = False
    bb_cfg._attn_implementation = attn_implementation
    hf_backbone = AutoModel.from_config(bb_cfg, trust_remote_code=trust)

    base_encoder = SpanCallTransformerEncoder(
        model_name_or_path=backbone_name,
        tokenizer=tokenizer,
        backbone=hf_backbone,
        attn_implementation=attn_implementation,
        trust_remote_code=trust,
    )
    base_encoder.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))

    kv_encoder = ModernBertPrefixCausalEncoder(base_encoder)
    model = LeanSpanCallModel(
        encoder=base_encoder,
        head_dim=int(cfg["head_dim"]),
        max_span_width=int(cfg.get("max_span_width", 16)),
        hidden_dim=base_encoder.hidden_dim,
    )
    state = torch.load(
        _resolve_file(checkpoint_source, "model.pt", token), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    kv_encoder.to(device)
    return model, kv_encoder, tokenizer, cfg


def _gather_token_embeddings(
    h: torch.Tensor, positions: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather ``h[b, pos]`` safely for `-1`-padded index tensor ``(B, N)``."""
    b, seq_len, d = h.shape
    valid = (positions >= 0) & (positions < seq_len)
    safe = positions.clamp(min=0, max=max(seq_len - 1, 0))
    idx = safe.unsqueeze(-1).expand(b, positions.size(1), d)
    return torch.gather(h, 1, idx), valid


def prefix_causal_forward_and_loss(
    model: LeanSpanCallModel,
    kv_encoder: ModernBertPrefixCausalEncoder,
    batch: Dict[str, torch.Tensor],
    *,
    lambda_tool: float = 1.0,
    lambda_pointer: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one 4D prefix-causal forward pass and compute ``tool_loss + pointer_loss``."""
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    prefix_lens = batch["prefix_lens"]
    device_type = input_ids.device.type

    ctx = (
        torch.autocast(device_type=device_type, dtype=amp_dtype)
        if amp_dtype is not None and device_type in ("cuda", "mps")
        else nullcontext()
    )
    with ctx:
        h = kv_encoder(input_ids=input_ids, attention_mask=attention_mask, prefix_lens=prefix_lens)

    h_fp32 = h.float()
    losses: List[torch.Tensor] = []
    metrics: Dict[str, float] = {}

    if "tool_positions" in batch and "tool_targets" in batch:
        t_pos = batch["tool_positions"]
        t_emb, t_valid = _gather_token_embeddings(h_fp32, t_pos)
        cls_emb = h_fp32[:, 0, :]
        t_logits = model.tool_head(t_emb, cls_embedding=cls_emb)
        t_logits = t_logits.masked_fill(~t_valid, -1e4)
        l_tool = compute_lean_tool_loss(t_logits, batch["tool_targets"])
        if l_tool is not None:
            losses.append(lambda_tool * l_tool)
            metrics["tool_loss"] = float(l_tool.detach().item())

    if "param_positions" in batch and "cand_starts" in batch and "pointer_positives" in batch:
        p_pos = batch["param_positions"]
        p_emb, p_valid = _gather_token_embeddings(h_fp32, p_pos)
        out = model.pointer_head(
            p_emb,
            h_fp32,
            candidate_masks={"starts": batch["cand_starts"], "ends": batch["cand_ends"]},
        )
        span_logits = out["span_logits"]
        per_k = compute_lean_pointer_loss(span_logits, batch["pointer_positives"])
        pos_mask = ((batch["pointer_positives"] >= 0).any(-1)) & p_valid
        if bool(pos_mask.any()):
            l_ptr = per_k[pos_mask].mean()
            losses.append(lambda_pointer * l_ptr)
            metrics["pointer_loss"] = float(l_ptr.detach().item())

    if not losses:
        zero = h_fp32.sum() * 0.0
        metrics["loss"] = 0.0
        return zero, metrics

    total = sum(losses[1:], losses[0])
    metrics["loss"] = float(total.detach().item())
    return total, metrics


@torch.no_grad()
def evaluate_prefix_causal_dev(
    model: LeanSpanCallModel,
    kv_encoder: ModernBertPrefixCausalEncoder,
    rows: List[Dict[str, Any]],
    *,
    batch_size: int = 8,
    max_tokens_per_batch: Optional[int] = None,
    pad_token_id: int = 0,
    device: str = "cpu",
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    if not rows:
        return {"loss": 0.0, "tool_loss": 0.0, "pointer_loss": 0.0, "h1_acc": 0.0, "h3_acc": 0.0}
    model.eval()
    sum_loss = 0.0
    sum_tool = 0.0
    sum_ptr = 0.0
    n_batches = 0
    tool_ok = 0
    tool_tot = 0
    ptr_ok = 0
    ptr_tot = 0
    dev_type = (
        "cuda"
        if str(device).startswith("cuda")
        else ("mps" if str(device).startswith("mps") else "cpu")
    )
    ctx = (
        torch.autocast(device_type=dev_type, dtype=amp_dtype)
        if amp_dtype is not None and dev_type in ("cuda", "mps")
        else nullcontext()
    )
    for chunk in make_token_budget_batches(
        rows, batch_size=batch_size, max_tokens_per_batch=max_tokens_per_batch, shuffle=False
    ):
        batch = collate_prefix_causal(chunk, pad_token_id=pad_token_id)
        batch_dev = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
        }
        with ctx:
            h = kv_encoder(
                input_ids=batch_dev["input_ids"],
                attention_mask=batch_dev["attention_mask"],
                prefix_lens=batch_dev["prefix_lens"],
            )
        h_fp32 = h.float()
        batch_losses: List[torch.Tensor] = []

        if "tool_positions" in batch_dev and "tool_targets" in batch_dev:
            t_pos = batch_dev["tool_positions"]
            t_emb, t_valid = _gather_token_embeddings(h_fp32, t_pos)
            t_logits = model.tool_head(t_emb, cls_embedding=h_fp32[:, 0, :]).masked_fill(
                ~t_valid, -1e4
            )
            l_tool = compute_lean_tool_loss(t_logits, batch_dev["tool_targets"])
            if l_tool is not None:
                batch_losses.append(l_tool)
                sum_tool += float(l_tool.item())
            tt = batch_dev["tool_targets"]
            m_t = tt >= 0
            tool_ok += int((t_logits.argmax(-1)[m_t] == tt[m_t]).sum().item())
            tool_tot += int(m_t.sum().item())

        if (
            "param_positions" in batch_dev
            and "cand_starts" in batch_dev
            and "pointer_positives" in batch_dev
        ):
            p_pos = batch_dev["param_positions"]
            p_emb, p_valid = _gather_token_embeddings(h_fp32, p_pos)
            s_logits = model.pointer_head(
                p_emb,
                h_fp32,
                candidate_masks={
                    "starts": batch_dev["cand_starts"],
                    "ends": batch_dev["cand_ends"],
                },
            )["span_logits"]
            per_k = compute_lean_pointer_loss(s_logits, batch_dev["pointer_positives"])
            pos = batch_dev["pointer_positives"]
            pos_mask = ((pos >= 0).any(-1)) & p_valid
            if bool(pos_mask.any()):
                l_ptr = per_k[pos_mask].mean()
                batch_losses.append(l_ptr)
                sum_ptr += float(l_ptr.item())
                pred_c = s_logits.argmax(-1)
                matched = (pos == pred_c.unsqueeze(-1)).any(-1)
                ptr_ok += int((matched & pos_mask).sum().item())
                ptr_tot += int(pos_mask.sum().item())

        if batch_losses:
            sum_loss += float(sum(batch_losses[1:], batch_losses[0]).item())
        n_batches += 1
    model.train()
    denom = max(1, n_batches)
    return {
        "loss": sum_loss / denom,
        "tool_loss": sum_tool / denom,
        "pointer_loss": sum_ptr / denom,
        "h1_acc": tool_ok / max(1, tool_tot),
        "h3_acc": ptr_ok / max(1, ptr_tot),
    }


def _resolve_amp_dtype(
    eff_dev: str,
    *,
    amp_dtype: Optional[str] = "auto",
    use_bf16: bool = True,
) -> Optional[torch.dtype]:
    """Resolve autocast dtype safely for T4 (FP16) vs Ampere+ (BF16) vs CPU (None)."""
    if not eff_dev.startswith("cuda"):
        return None
    mode = (amp_dtype or "auto").strip().lower()
    if mode in ("none", "fp32", "float32", "off", "false"):
        return None
    if mode in ("fp16", "float16"):
        return torch.float16
    if mode in ("bf16", "bfloat16"):
        if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            return torch.bfloat16
        return torch.float16
    # mode == "auto"
    if use_bf16 and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return torch.bfloat16
    return torch.float16


def train_v4_1_prefix_causal(
    *,
    checkpoint_source: str,
    train_rows: List[Dict[str, Any]],
    dev_rows: Optional[List[Dict[str, Any]]] = None,
    output_dir: str | Path = "results/v4_1_modernbert_kv",
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_tokens_per_batch: Optional[int] = None,
    eval_max_tokens_per_batch: Optional[int] = None,
    backbone_lr: float = 2e-5,
    head_lr: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.05,
    max_grad_norm: float = 1.0,
    eval_every_steps: int = 200,
    eval_batch_size: Optional[int] = None,
    log_every_steps: int = 25,
    device: Optional[str] = None,
    use_bf16: bool = True,
    amp_dtype: Optional[str] = "auto",
    gradient_checkpointing: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Continual-finetune v4 ModernBERT into v4.1 Prefix-Causal KV mode."""
    torch.manual_seed(seed)
    eff_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    resolved_amp_dtype = _resolve_amp_dtype(eff_dev, amp_dtype=amp_dtype, use_bf16=use_bf16)
    use_grad_scaler = resolved_amp_dtype == torch.float16 and eff_dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    eff_eval_bs = int(eval_batch_size or batch_size)
    eff_tok_cap = int(max_tokens_per_batch or (batch_size * 1024))
    eff_eval_tok_cap = int(eval_max_tokens_per_batch or max(eff_tok_cap, eff_eval_bs * 1024))

    model, kv_encoder, tokenizer, orig_cfg = load_v4_for_prefix_causal_finetune(
        checkpoint_source, device=eff_dev
    )
    if gradient_checkpointing:
        hf_bb = getattr(model.backbone, "backbone", None)
        if hf_bb is not None and hasattr(hf_bb, "gradient_checkpointing_enable"):
            try:
                hf_bb.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                hf_bb.gradient_checkpointing_enable()
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or orig_cfg.get("pad_token_id", 0) or 0)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    def _log_event(rec: Dict[str, Any]) -> None:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), **rec}) + "\n")

    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [
        p
        for p in list(model.tool_head.parameters()) + list(model.pointer_head.parameters())
        if p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )

    est_batches_per_ep = max(
        1,
        len(
            list(
                make_token_budget_batches(
                    train_rows,
                    batch_size=batch_size,
                    max_tokens_per_batch=eff_tok_cap,
                    shuffle=True,
                    rng=random.Random(seed),
                )
            )
        ),
    )
    total_micro_steps = est_batches_per_ep * epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / max(1, grad_accum)))
    warmup_steps = int(total_opt_steps * warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_dev = float("inf")
    global_opt_step = 0
    global_micro_step = 0
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    rng = random.Random(seed)
    start_info = {
        "event": "train_start",
        "device": eff_dev,
        "amp": str(resolved_amp_dtype),
        "grad_scaler": use_grad_scaler,
        "grad_ckpt": gradient_checkpointing,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_tokens_per_batch": eff_tok_cap,
        "eval_max_tokens_per_batch": eff_eval_tok_cap,
        "est_micro_steps": total_micro_steps,
        "est_opt_steps": total_opt_steps,
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows or []),
    }
    _log_event(start_info)
    tqdm.write(
        f"[v4.1 train] device={eff_dev} amp={resolved_amp_dtype} scaler={use_grad_scaler} "
        f"grad_ckpt={gradient_checkpointing} bs<={batch_size}x{grad_accum} "
        f"tok_cap={eff_tok_cap} opt_steps~{total_opt_steps} "
        f"train_rows={len(train_rows)} dev_rows={len(dev_rows or [])}"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=total_micro_steps, desc="v4.1-kv-train", dynamic_ncols=True, leave=True)
    for ep in range(1, epochs + 1):
        ep_batches = list(
            make_token_budget_batches(
                train_rows,
                batch_size=batch_size,
                max_tokens_per_batch=eff_tok_cap,
                shuffle=True,
                rng=rng,
            )
        )
        ep_loss = 0.0
        ep_tool = 0.0
        ep_ptr = 0.0
        win_loss = 0.0
        win_tool = 0.0
        win_ptr = 0.0
        win_n = 0
        for step_idx, chunk in enumerate(ep_batches, start=1):
            batch = collate_prefix_causal(chunk, pad_token_id=pad_id)
            cur_bs, cur_len = int(batch["input_ids"].shape[0]), int(batch["input_ids"].shape[1])
            batch_dev = {
                k: (v.to(eff_dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }
            loss, m = prefix_causal_forward_and_loss(
                model, kv_encoder, batch_dev, amp_dtype=resolved_amp_dtype
            )
            scaled_loss = loss / max(1, grad_accum)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            loss_val = float(loss.item())
            tool_val = float(m.get("tool_loss", 0.0))
            ptr_val = float(m.get("pointer_loss", 0.0))
            ep_loss += loss_val
            ep_tool += tool_val
            ep_ptr += ptr_val
            win_loss += loss_val
            win_tool += tool_val
            win_ptr += ptr_val
            win_n += 1
            global_micro_step += 1

            pbar.update(1)
            pbar.set_postfix(
                ep=f"{ep}/{epochs}",
                loss=f"{loss_val:.4f}",
                ptr=f"{ptr_val:.4f}",
                tool=f"{tool_val:.4f}",
                shape=f"{cur_bs}x{cur_len}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

            if step_idx % grad_accum == 0 or step_idx == len(ep_batches):
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if log_every_steps > 0 and (
                    global_opt_step == 1
                    or global_opt_step % log_every_steps == 0
                    or global_opt_step == total_opt_steps
                ):
                    avg_l = win_loss / max(1, win_n)
                    avg_t = win_tool / max(1, win_n)
                    avg_p = win_ptr / max(1, win_n)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed_s = time.perf_counter() - t_start
                    vram_str = ""
                    cur_vram_gb = 0.0
                    peak_vram_gb = 0.0
                    if eff_dev.startswith("cuda") and torch.cuda.is_available():
                        cur_vram_gb = torch.cuda.memory_allocated() / (1024**3)
                        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
                        vram_str = f" vram={cur_vram_gb:.1f}/{peak_vram_gb:.1f}GB"
                    tqdm.write(
                        f"[v4.1] ep={ep}/{epochs} opt={global_opt_step:4d}/{total_opt_steps} "
                        f"loss={avg_l:.4f} (tool={avg_t:.4f} ptr={avg_p:.4f}) "
                        f"lr={lr_now:.2e} last={cur_bs}x{cur_len}({cur_bs * cur_len}tok){vram_str} "
                        f"elapsed={elapsed_s:.0f}s"
                    )
                    _log_event(
                        {
                            "event": "train_step",
                            "epoch": ep,
                            "opt_step": global_opt_step,
                            "micro_step": global_micro_step,
                            "loss": avg_l,
                            "tool_loss": avg_t,
                            "pointer_loss": avg_p,
                            "lr": lr_now,
                            "last_bs": cur_bs,
                            "last_len": cur_len,
                            "vram_gb": cur_vram_gb,
                            "peak_vram_gb": peak_vram_gb,
                            "elapsed_s": elapsed_s,
                        }
                    )
                    win_loss = win_tool = win_ptr = 0.0
                    win_n = 0

                if dev_rows and eval_every_steps > 0 and global_opt_step % eval_every_steps == 0:
                    if eff_dev.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    dev_m = evaluate_prefix_causal_dev(
                        model,
                        kv_encoder,
                        dev_rows,
                        batch_size=eff_eval_bs,
                        max_tokens_per_batch=eff_eval_tok_cap,
                        pad_token_id=pad_id,
                        device=eff_dev,
                        amp_dtype=resolved_amp_dtype,
                    )
                    rec = {
                        "step": global_opt_step,
                        "epoch": ep,
                        **{f"dev_{k}": v for k, v in dev_m.items()},
                    }
                    history.append(rec)
                    _log_event({"event": "dev_eval", **rec})
                    best_tag = ""
                    if dev_m["loss"] < best_dev:
                        best_dev = dev_m["loss"]
                        _save_v4_1_checkpoint(model, tokenizer, orig_cfg, out_dir, pad_id)
                        best_tag = " [NEW BEST]"
                        _log_event(
                            {
                                "event": "new_best",
                                "step": global_opt_step,
                                "epoch": ep,
                                "best_dev_loss": best_dev,
                            }
                        )
                    tqdm.write(
                        f"  [dev @ opt {global_opt_step}] loss={dev_m['loss']:.4f} "
                        f"(tool={dev_m['tool_loss']:.4f} ptr={dev_m['pointer_loss']:.4f}) "
                        f"H1={dev_m['h1_acc'] * 100:.2f}% H3={dev_m['h3_acc'] * 100:.2f}% "
                        f"best={best_dev:.4f}{best_tag}"
                    )

        if eff_dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev_end = (
            evaluate_prefix_causal_dev(
                model,
                kv_encoder,
                dev_rows,
                batch_size=eff_eval_bs,
                max_tokens_per_batch=eff_eval_tok_cap,
                pad_token_id=pad_id,
                device=eff_dev,
                amp_dtype=resolved_amp_dtype,
            )
            if dev_rows
            else {
                "loss": ep_loss / max(1, len(ep_batches)),
                "tool_loss": ep_tool / max(1, len(ep_batches)),
                "pointer_loss": ep_ptr / max(1, len(ep_batches)),
                "h1_acc": 0.0,
                "h3_acc": 0.0,
            }
        )
        ep_rec = {
            "epoch": ep,
            "step": global_opt_step,
            "train_loss": ep_loss / max(1, len(ep_batches)),
            "train_tool_loss": ep_tool / max(1, len(ep_batches)),
            "train_pointer_loss": ep_ptr / max(1, len(ep_batches)),
            **{f"dev_{k}": v for k, v in dev_end.items()},
        }
        history.append(ep_rec)
        _log_event({"event": "epoch_end", **ep_rec})
        best_tag = ""
        if dev_end["loss"] <= best_dev:
            best_dev = dev_end["loss"]
            _save_v4_1_checkpoint(model, tokenizer, orig_cfg, out_dir, pad_id)
            best_tag = " [NEW BEST]"
        tqdm.write(
            f"[v4.1 epoch {ep}/{epochs} done] "
            f"train_loss={ep_rec['train_loss']:.4f} (tool={ep_rec['train_tool_loss']:.4f} ptr={ep_rec['train_pointer_loss']:.4f}) | "
            f"dev_loss={dev_end['loss']:.4f} H1={dev_end['h1_acc'] * 100:.2f}% H3={dev_end['h3_acc'] * 100:.2f}% "
            f"best={best_dev:.4f}{best_tag}"
        )

    pbar.close()
    return {
        "output_dir": str(out_dir),
        "best_dev_loss": best_dev,
        "elapsed_s": time.perf_counter() - t_start,
        "amp_dtype": str(resolved_amp_dtype),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "max_tokens_per_batch": eff_tok_cap,
        "log_path": str(log_path),
        "history": history,
    }


def _save_v4_1_checkpoint(
    model: LeanSpanCallModel,
    tokenizer: Any,
    orig_cfg: Dict[str, Any],
    out_dir: Path,
    pad_id: int,
) -> None:
    torch.save(model.state_dict(), out_dir / "model.pt")
    tokenizer.save_pretrained(str(out_dir))
    new_cfg = dict(orig_cfg)
    new_cfg["template_mode"] = "prefix_causal"
    new_cfg["resolve_mode"] = "single_pass"
    new_cfg["pad_token_id"] = pad_id
    with open(out_dir / "resolve_config.json", "w", encoding="utf-8") as fh:
        json.dump(new_cfg, fh, indent=2)
