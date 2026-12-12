"""Isolated v4.1 Prefix-Causal continual-finetuning loop (ModernBERT only)."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

from spancall.hub import _resolve_file
from spancall.lean.loss import compute_lean_pointer_loss, compute_lean_tool_loss
from spancall.lean.model import LeanSpanCallModel
from spancall.model.encoder import SpanCallTransformerEncoder
from spancall.v4_1.encoder import ModernBertPrefixCausalEncoder
from spancall.v4_1.tensorize import PrefixCausalDataset, collate_prefix_causal
from span_template.sanitize import SPECIAL_MARKER_TOKENS

__all__ = [
    "load_v4_for_prefix_causal_finetune",
    "prefix_causal_forward_and_loss",
    "evaluate_prefix_causal_dev",
    "train_v4_1_prefix_causal",
]


def load_v4_for_prefix_causal_finetune(
    checkpoint_source: str,
    *,
    device: str = "cpu",
    token: Optional[str] = None,
    attn_implementation: str = "sdpa",
) -> Tuple[LeanSpanCallModel, ModernBertPrefixCausalEncoder, Any, Dict[str, Any]]:
    """Load an existing v4 ModernBERT-large checkpoint for v4.1 continual finetuning."""
    with open(_resolve_file(checkpoint_source, "resolve_config.json", token), encoding="utf-8") as fh:
        cfg = json.load(fh)

    backbone_name = cfg.get("backbone_name") or cfg.get("backbone")
    trust = bool(cfg.get("trust_remote_code", False))
    try:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_source, token=token, trust_remote_code=trust)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(backbone_name, use_fast=True, trust_remote_code=trust)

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


def _gather_token_embeddings(h: torch.Tensor, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    pad_token_id: int = 0,
    device: str = "cpu",
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    if not rows:
        return {"loss": 0.0}
    model.eval()
    loader = DataLoader(
        PrefixCausalDataset(rows),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_prefix_causal(b, pad_token_id=pad_token_id),
    )
    sum_loss = 0.0
    n_batches = 0
    for batch in loader:
        batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        loss, _ = prefix_causal_forward_and_loss(
            model, kv_encoder, batch_dev, amp_dtype=amp_dtype
        )
        sum_loss += float(loss.item())
        n_batches += 1
    model.train()
    return {"loss": sum_loss / max(1, n_batches)}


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

    model, kv_encoder, tokenizer, orig_cfg = load_v4_for_prefix_causal_finetune(
        checkpoint_source, device=eff_dev
    )
    if gradient_checkpointing:
        hf_bb = getattr(model.backbone, "backbone", None)
        if hf_bb is not None and hasattr(hf_bb, "gradient_checkpointing_enable"):
            try:
                hf_bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                hf_bb.gradient_checkpointing_enable()
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or orig_cfg.get("pad_token_id", 0) or 0)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    loader = DataLoader(
        PrefixCausalDataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_prefix_causal(b, pad_token_id=pad_id),
    )
    total_opt_steps = max(1, math.ceil(len(loader) * epochs / max(1, grad_accum)))
    warmup_steps = int(total_opt_steps * warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    best_dev = float("inf")
    global_opt_step = 0
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    print(
        f"[v4.1 train] device={eff_dev} amp={resolved_amp_dtype} grad_scaler={use_grad_scaler} "
        f"grad_ckpt={gradient_checkpointing} bs={batch_size}x{grad_accum} "
        f"opt_steps={total_opt_steps} train_rows={len(train_rows)} dev_rows={len(dev_rows or [])}"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        window_loss = 0.0
        window_n = 0
        for step_idx, batch in enumerate(loader, start=1):
            batch_dev = {
                k: (v.to(eff_dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }
            loss, _m = prefix_causal_forward_and_loss(
                model, kv_encoder, batch_dev, amp_dtype=resolved_amp_dtype
            )
            scaled_loss = loss / max(1, grad_accum)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            loss_val = float(loss.item())
            ep_loss += loss_val
            window_loss += loss_val
            window_n += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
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
                    vram_str = ""
                    if eff_dev.startswith("cuda") and torch.cuda.is_available():
                        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                        vram_str = f" peak_vram={peak_gb:.2f}GB"
                    print(
                        f"  step {global_opt_step:4d}/{total_opt_steps} (ep {ep}/{epochs}) | "
                        f"loss={window_loss / max(1, window_n):.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"elapsed={time.perf_counter() - t_start:.0f}s{vram_str}"
                    )
                    window_loss = 0.0
                    window_n = 0

                if dev_rows and eval_every_steps > 0 and global_opt_step % eval_every_steps == 0:
                    if eff_dev.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    dev_m = evaluate_prefix_causal_dev(
                        model,
                        kv_encoder,
                        dev_rows,
                        batch_size=eff_eval_bs,
                        pad_token_id=pad_id,
                        device=eff_dev,
                        amp_dtype=resolved_amp_dtype,
                    )
                    history.append({"step": global_opt_step, "epoch": ep, "dev_loss": dev_m["loss"]})
                    if dev_m["loss"] < best_dev:
                        best_dev = dev_m["loss"]
                        _save_v4_1_checkpoint(model, tokenizer, orig_cfg, out_dir, pad_id)
                    print(
                        f"  [dev @ step {global_opt_step}] dev_loss={dev_m['loss']:.4f} "
                        f"best_dev={best_dev:.4f}"
                    )

        if eff_dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev_end = (
            evaluate_prefix_causal_dev(
                model,
                kv_encoder,
                dev_rows,
                batch_size=eff_eval_bs,
                pad_token_id=pad_id,
                device=eff_dev,
                amp_dtype=resolved_amp_dtype,
            )
            if dev_rows
            else {"loss": ep_loss / max(1, len(loader))}
        )
        history.append(
            {
                "epoch": ep,
                "step": global_opt_step,
                "train_loss": ep_loss / max(1, len(loader)),
                "dev_loss": dev_end["loss"],
            }
        )
        if dev_end["loss"] <= best_dev:
            best_dev = dev_end["loss"]
            _save_v4_1_checkpoint(model, tokenizer, orig_cfg, out_dir, pad_id)
        print(
            f"[v4.1 epoch {ep}/{epochs}] train_loss={ep_loss / max(1, len(loader)):.4f} "
            f"dev_loss={dev_end['loss']:.4f} best_dev={best_dev:.4f}"
        )

    return {
        "output_dir": str(out_dir),
        "best_dev_loss": best_dev,
        "elapsed_s": time.perf_counter() - t_start,
        "amp_dtype": str(resolved_amp_dtype),
        "gradient_checkpointing": bool(gradient_checkpointing),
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
