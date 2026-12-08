"""Dedicated PyTorch/XLA TPU Trainer for SpanCall Lean v4.

Kept separate from :mod:`spancall.lean.trainer` so GPU/CPU/MPS training paths
remain untouched while TPU-specific concerns stay isolated and easy to maintain:

- **Static-shape bucketing** (:class:`TPUBatchCollate`): snaps dynamic tensor
  dimensions ``(B, L, K, C, T)`` to a small set of fixed buckets so XLA compiles
  only a bounded handful of graphs instead of recompiling on every batch.
- **XLA execution boundaries** (:class:`LeanTPUTrainer`): flushes lazy XLA
  graphs via ``xla_mark_step()`` after gradient-accumulation micro-steps and
  eval batches, and steps the optimizer via ``xm.optimizer_step(..., barrier=True)``
  (supporting both single-chip Colab v5e-1/v6e-1 and multi-core v2-8/v3-8 TPUs).
- **Native TPU bf16 autocast**: uses ``torch.amp.autocast("xla", dtype=torch.bfloat16)``
  without a CUDA ``GradScaler``.
- **CPU-staged checkpoint I/O**: detaches and moves ``state_dict`` tensors to
  CPU before ``torch.save`` (master-only when multi-core) and loads via
  ``map_location="cpu"`` so ``restore_best_on_exit`` works cleanly on XLA.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import AdamW

from spancall.lean.loss import LeanLossContainer
from spancall.lean.model import LeanSpanCallModel
from spancall.lean.tensorize import LeanBatchCollate, PAD_INDEX, PAD_INDEX_KEYS
from spancall.lean.trainer import LeanTrainer, build_lean_optimizer_groups


# --------------------------------------------------------------------------- #
# PyTorch/XLA runtime helpers (lazy import so CPU/GPU installs need no XLA)
# --------------------------------------------------------------------------- #


def _import_xla() -> Tuple[Any, Any]:
    """Lazily import ``torch_xla`` and ``torch_xla.core.xla_model``."""
    try:
        import torch_xla  # type: ignore[import-not-found]
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        return torch_xla, xm
    except Exception:
        return None, None


def is_xla_available() -> bool:
    """Return True if ``torch_xla`` is installed and an XLA/TPU device is usable."""
    torch_xla, xm = _import_xla()
    if torch_xla is None and xm is None:
        return False
    try:
        dev = get_xla_device()
        return str(dev).startswith("xla")
    except Exception:
        return False


def get_xla_device() -> torch.device:
    """Return the active XLA device (supports both modern and legacy torch_xla)."""
    torch_xla, xm = _import_xla()
    if torch_xla is not None and hasattr(torch_xla, "device"):
        return torch_xla.device()
    if xm is not None and hasattr(xm, "xla_device"):
        return xm.xla_device()
    raise RuntimeError(
        "torch_xla is not installed or no TPU/XLA device is available. "
        "On Google Colab, select Runtime -> Change runtime type -> TPU."
    )


def xla_mark_step() -> None:
    """Flush the pending lazy XLA graph."""
    torch_xla, xm = _import_xla()
    if torch_xla is not None and hasattr(torch_xla, "sync"):
        torch_xla.sync()
    elif xm is not None and hasattr(xm, "mark_step"):
        xm.mark_step()


def xla_optimizer_step(optimizer: torch.optim.Optimizer, barrier: bool = True) -> None:
    """Run ``xm.optimizer_step`` (all-reduces grads across TPU cores + syncs)."""
    _torch_xla, xm = _import_xla()
    if xm is not None and hasattr(xm, "optimizer_step"):
        xm.optimizer_step(optimizer, barrier=barrier)
    else:
        optimizer.step()
        if barrier:
            xla_mark_step()


def xla_world_size() -> int:
    """Return total number of XLA processes/cores (1 for single-chip TPU)."""
    torch_xla, xm = _import_xla()
    try:
        if torch_xla is not None and hasattr(torch_xla, "runtime"):
            return int(torch_xla.runtime.world_size())
        if xm is not None and hasattr(xm, "xrt_world_size"):
            return int(xm.xrt_world_size())
    except Exception:
        pass
    return 1


def xla_ordinal() -> int:
    """Return this process's global XLA ordinal (0 for single-chip TPU)."""
    torch_xla, xm = _import_xla()
    try:
        if torch_xla is not None and hasattr(torch_xla, "runtime"):
            return int(torch_xla.runtime.global_ordinal())
        if xm is not None and hasattr(xm, "get_ordinal"):
            return int(xm.get_ordinal())
    except Exception:
        pass
    return 0


def xla_is_master() -> bool:
    """Return True on ordinal 0 (or when running without XLA)."""
    return xla_ordinal() == 0


def xla_rendezvous(tag: str) -> None:
    """Synchronize all XLA workers when running multi-core."""
    if xla_world_size() <= 1:
        return
    _torch_xla, xm = _import_xla()
    if xm is not None and hasattr(xm, "rendezvous"):
        xm.rendezvous(tag)


# --------------------------------------------------------------------------- #
# Static-shape bucketing for XLA
# --------------------------------------------------------------------------- #


def default_seq_buckets(max_seq_len: int = 8192) -> Tuple[int, ...]:
    """Build power-of-2 sequence length buckets up to ``max_seq_len``."""
    cap = max(int(max_seq_len or 8192), 512)
    buckets: List[int] = []
    cur = 512
    while cur < cap:
        buckets.append(cur)
        cur *= 2
    if not buckets or buckets[-1] != cap:
        buckets.append(cap)
    return tuple(buckets)


def snap_to_bucket(value: int, buckets: Sequence[int]) -> int:
    """Return the smallest bucket ``>= value``.

    Raises:
        ValueError: when ``buckets`` is empty or ``value`` exceeds the largest
            bucket. Padding a tensor UP to a bucket is the entire point of
            static-shape bucketing, so a value above the last bucket cannot be
            bucketed without inventing a brand-new shape -- and every distinct
            invented shape forces XLA to recompile the graph, which is exactly
            the stall this class exists to prevent. Failing loudly (naming the
            offending value and the configured buckets) is strictly better than
            silently degrading into per-batch compilation.
    """
    v = max(int(value), 1)
    clean = tuple(int(b) for b in buckets if int(b) > 0)
    if not clean:
        raise ValueError("snap_to_bucket requires at least one positive bucket")
    for b in clean:
        if v <= b:
            return int(b)
    raise ValueError(
        f"snap_to_bucket: value {v} exceeds the largest configured bucket "
        f"{clean[-1]} (buckets={clean}). Raise the matching *-buckets setting "
        "(or model.max_seq_len for sequence length) so every runtime shape is "
        "covered; falling back to an ad-hoc shape defeats static-shape bucketing "
        "and forces an XLA recompile per batch."
    )


def _pad_tensor_right(
    tensor: torch.Tensor,
    target_shape: Tuple[int, ...],
    pad_value: Union[int, float],
) -> torch.Tensor:
    """Pad ``tensor`` on the right along every dimension to ``target_shape``."""
    if tuple(tensor.shape) == target_shape:
        return tensor
    out = torch.full(target_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
    slices = tuple(slice(0, s) for s in tensor.shape)
    out[slices] = tensor
    return out


class TPUBatchCollate:
    """Static-shape bucketed collator wrapping :class:`LeanBatchCollate`.

    Every dynamic axis (sequence length ``L``, parameter count ``K``, candidate
    span count ``C``, tool count ``T``, positive-index count ``P``, and
    optionally batch size ``B``) is snapped up to a fixed bucket size using the
    exact same padding sentinels as :class:`LeanBatchCollate` (``PAD_INDEX=-1``
    for index/target tensors, ``0`` for masks/abstain flags, ``pad_token_id``
    for ``input_ids``).

    Padded rows and padded slots carry zero supervision and contribute zero
    gradient in :class:`LeanLossContainer`.
    """

    def __init__(
        self,
        seq_buckets: Sequence[int] = (512, 1024, 2048, 4096, 8192),
        param_buckets: Sequence[int] = (8, 16, 32, 64),
        cand_buckets: Sequence[int] = (128, 256, 512, 1024),
        tool_buckets: Sequence[int] = (12, 16),
        pos_buckets: Sequence[int] = (4, 8, 16),
        pad_batch_size: Optional[int] = None,
        pad_token_id: int = 0,
    ) -> None:
        self.base_collator = LeanBatchCollate()
        self.seq_buckets = tuple(sorted(set(int(x) for x in seq_buckets if int(x) > 0)))
        self.param_buckets = tuple(sorted(set(int(x) for x in param_buckets if int(x) > 0)))
        self.cand_buckets = tuple(sorted(set(int(x) for x in cand_buckets if int(x) > 0)))
        self.tool_buckets = tuple(sorted(set(int(x) for x in tool_buckets if int(x) > 0)))
        self.pos_buckets = tuple(sorted(set(int(x) for x in pos_buckets if int(x) > 0)))
        self.pad_batch_size = int(pad_batch_size) if pad_batch_size else None
        self.pad_token_id = int(pad_token_id)
        self.observed_shapes: Counter = Counter()
        # Runtime buckets that grew past the configured ceiling (see
        # ``_snap_axis``). Surfaced in ``summary.json``/provenance so a config
        # that under-specifies its buckets is visible instead of silent.
        self.bucket_overflows: Counter = Counter()

    def _snap_axis(
        self,
        value: int,
        buckets: Sequence[int],
        axis: str,
        *,
        record_overflow: bool = True,
    ) -> int:
        """Snap ``value`` to its bucket, growing the ceiling instead of raising.

        :func:`snap_to_bucket` raises above the largest bucket, which is right
        for a pure helper but wrong here: ``pack_tools`` is a FLOOR, not a cap
        (:meth:`ToolPool.candidates_for` keeps every native tool a row shipped,
        so ``T`` can legitimately exceed ``max(tool_buckets)``). Aborting
        training on valid data would be worse than the recompile it costs. Each
        distinct overflow is recorded once per batch in :attr:`bucket_overflows`
        so the cost is attributable rather than mysterious.
        """
        try:
            return snap_to_bucket(int(value), buckets)
        except ValueError:
            v = max(int(value), 1)
            grown = ((v + 63) // 64) * 64
            if record_overflow:
                self.bucket_overflows[(axis, grown)] += 1
            return grown

    def _pad_val_for(self, key: str) -> int:
        if key == "input_ids":
            return self.pad_token_id
        if key in PAD_INDEX_KEYS:
            return PAD_INDEX
        return 0

    def __call__(
        self,
        batch: Sequence[Dict[str, Any]],
        *,
        target_batch_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        if not batch:
            return {}

        # Allow bucketed batch producers to attach a per-batch target B without
        # mutating the caller's sample dicts.
        inferred_b = target_batch_size
        if inferred_b is None:
            for item in batch:
                tb = item.get("_tpu_target_bs")
                if tb is not None:
                    inferred_b = int(tb)
                    break
        if inferred_b is None:
            inferred_b = self.pad_batch_size

        out = self.base_collator(batch)
        if not out:
            return out

        cur_b = int(out["input_ids"].size(0)) if "input_ids" in out else len(batch)
        target_b = max(cur_b, int(inferred_b)) if inferred_b else cur_b

        target_l = (
            self._snap_axis(int(out["input_ids"].size(1)), self.seq_buckets, "L")
            if "input_ids" in out and out["input_ids"].dim() == 2
            else 0
        )
        target_k = 0
        if "param_positions" in out and out["param_positions"].dim() == 2:
            target_k = self._snap_axis(
                max(int(out["param_positions"].size(1)), 1), self.param_buckets, "K"
            )
        elif "cand_starts" in out and out["cand_starts"].dim() == 3:
            target_k = self._snap_axis(
                max(int(out["cand_starts"].size(1)), 1), self.param_buckets, "K"
            )

        target_c = (
            self._snap_axis(max(int(out["cand_starts"].size(2)), 1), self.cand_buckets, "C")
            if "cand_starts" in out and out["cand_starts"].dim() == 3
            else 0
        )
        target_t = (
            self._snap_axis(max(int(out["tool_positions"].size(1)), 1), self.tool_buckets, "T")
            if "tool_positions" in out and out["tool_positions"].dim() == 2
            else 0
        )
        target_p = (
            self._snap_axis(max(int(out["pos_indices"].size(2)), 1), self.pos_buckets, "P")
            if "pos_indices" in out and out["pos_indices"].dim() == 3
            else 0
        )

        padded: Dict[str, torch.Tensor] = {}
        for k, v in out.items():
            if not isinstance(v, torch.Tensor):
                padded[k] = v  # type: ignore[assignment]
                continue
            pv = self._pad_val_for(k)
            if k in ("input_ids", "attention_mask", "token_type_ids") and v.dim() == 2:
                padded[k] = _pad_tensor_right(v, (target_b, target_l), pv)
            elif k == "param_positions" and v.dim() == 2:
                padded[k] = _pad_tensor_right(v, (target_b, target_k), pv)
            elif k == "tool_positions" and v.dim() == 2:
                padded[k] = _pad_tensor_right(v, (target_b, target_t), pv)
            elif k in ("cand_starts", "cand_ends") and v.dim() == 3:
                padded[k] = _pad_tensor_right(v, (target_b, target_k, target_c), pv)
            elif k in ("pos_indices", "pointer_positives") and v.dim() == 3:
                padded[k] = _pad_tensor_right(v, (target_b, target_k, target_p), pv)
            elif k in ("call_tool_targets", "call_param_index") and v.dim() == 2:
                tp = self._snap_axis(max(int(v.size(1)), 1), self.pos_buckets, "P")
                padded[k] = _pad_tensor_right(v, (target_b, tp), pv)
            elif v.dim() == 1 and int(v.size(0)) == cur_b:
                padded[k] = _pad_tensor_right(v, (target_b,), pv)
            elif v.dim() >= 2 and int(v.size(0)) == cur_b:
                padded[k] = _pad_tensor_right(v, (target_b, *v.shape[1:]), pv)
            else:
                padded[k] = v

        self.observed_shapes[(target_b, target_l, target_k, target_c, target_t)] += 1
        return padded


# --------------------------------------------------------------------------- #
# LeanTPUTrainer
# --------------------------------------------------------------------------- #


class LeanTPUTrainer(LeanTrainer):
    """PyTorch/XLA TPU trainer for SpanCall Lean v4.

    Reuses :class:`LeanTrainer`'s loss computation, optimizer grouping,
    cosine-warmup scheduler, W&B/JSONL telemetry, and macro-averaged early
    stopping while replacing device placement, autocast, collation, batching,
    step execution, and checkpoint I/O with TPU/XLA-safe implementations.
    """

    def __init__(
        self,
        model: LeanSpanCallModel,
        config: Optional[Any] = None,
        loss_container: Optional[LeanLossContainer] = None,
        lr_encoder: Optional[float] = None,
        lr_head: Optional[float] = None,
        weight_decay: Optional[float] = None,
        layer_decay: float = 0.85,
        max_grad_norm: float = 1.0,
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
        mixed_precision: Optional[str] = None,
        tokenizer: Optional[Any] = None,
        seq_buckets: Optional[Sequence[int]] = None,
        param_buckets: Sequence[int] = (8, 16, 32, 64),
        cand_buckets: Sequence[int] = (128, 256, 512, 1024),
        tool_buckets: Sequence[int] = (12, 16),
        pad_to_bucket_batch_size: bool = True,
    ) -> None:
        # Resolve target device before initializing base trainer.
        # We pass device="cpu" + use_amp=False to super().__init__ so CUDA-only
        # checks (and string `.startswith("cuda")` calls) are bypassed cleanly,
        # then move to XLA and rebuild the optimizer on XLA parameters.
        req_dev = str(device).lower() if device is not None else None
        if req_dev in (None, "auto", "tpu", "xla") and is_xla_available():
            resolved_device: Union[str, torch.device] = get_xla_device()
            self._is_xla = True
        elif isinstance(device, torch.device) and str(device).startswith("xla"):
            resolved_device = device
            self._is_xla = True
        elif req_dev is not None and req_dev.startswith("xla"):
            resolved_device = get_xla_device()
            self._is_xla = True
        else:
            resolved_device = device if device is not None else "cpu"
            self._is_xla = False

        super().__init__(
            model=model,
            config=config,
            loss_container=loss_container,
            lr_encoder=lr_encoder,
            lr_head=lr_head,
            weight_decay=weight_decay,
            layer_decay=layer_decay,
            max_grad_norm=max_grad_norm,
            device="cpu",
            use_amp=False,
            mixed_precision=mixed_precision,
            tokenizer=tokenizer,
        )

        self.device = resolved_device  # type: ignore[assignment]
        opt_cfg = getattr(config, "optimization", None) if config is not None else None
        cfg_mp = getattr(opt_cfg, "mixed_precision", "bf16") if opt_cfg is not None else "bf16"
        self.mixed_precision = mixed_precision or (cfg_mp if use_amp else "fp32")
        # TPUs natively accelerate bfloat16 on MXUs; fp16 GradScaler is CUDA-only.
        self.use_amp = bool(use_amp and self._is_xla and self.mixed_precision == "bf16")
        self.scaler = None

        if self._is_xla or str(self.device) != "cpu":
            self.model.to(self.device)
            groups = build_lean_optimizer_groups(
                self.model,
                lr_encoder=self.lr_encoder,
                lr_head=self.lr_head,
                weight_decay=self.weight_decay,
                layer_decay=self.layer_decay,
                lora_lr=(
                    float(getattr(config, "lora_lr", 1e-3)) if self.lora_enabled else None
                ),
            )
            self.optimizer = self._build_optimizer(groups)

        # Static-shape bucketing configuration.
        max_seq_len = int(
            getattr(getattr(config, "model", None), "max_seq_len", 8192) or 8192
        )
        self.seq_buckets = (
            tuple(sorted(set(int(x) for x in seq_buckets)))
            if seq_buckets
            else default_seq_buckets(max_seq_len)
        )
        self.pad_to_bucket_batch_size = bool(pad_to_bucket_batch_size)
        pad_tok_id = int(getattr(tokenizer, "pad_token_id", 0) or 0) if tokenizer is not None else 0
        self.collator = TPUBatchCollate(  # type: ignore[assignment]
            seq_buckets=self.seq_buckets,
            param_buckets=param_buckets,
            cand_buckets=cand_buckets,
            tool_buckets=tool_buckets,
            pad_token_id=pad_tok_id,
        )

    # ------------------------------------------------------------------ #
    # Telemetry (Master-Only on Multi-Core XLA)
    # ------------------------------------------------------------------ #

    def _init_wandb(self) -> Any:
        """Skip ``wandb.init`` entirely on non-master XLA ranks."""
        if getattr(self, "_is_xla", False) and xla_world_size() > 1 and not xla_is_master():
            return None
        return super()._init_wandb()

    def _log_event(self, rec: Dict[str, Any]) -> None:
        """Write ``train_log.jsonl`` from the master rank only on multi-core XLA."""
        if getattr(self, "_is_xla", False) and xla_world_size() > 1 and not xla_is_master():
            return
        super()._log_event(rec)

    def _steps_per_epoch(self, rows: Sequence[Dict[str, Any]], batch_size: int) -> int:
        """Per-rank micro-batches per epoch (keeps LR schedule accurate on multi-core TPU)."""
        total_batches = len(list(self.make_batches(rows, batch_size, shuffle=False)))
        world = xla_world_size() if self._is_xla else 1
        if world > 1:
            return max(total_batches // world, 1)
        return max(total_batches, 1)

    # ------------------------------------------------------------------ #
    # Optimizer & Autocast
    # ------------------------------------------------------------------ #

    def _build_optimizer(self, groups: List[Dict[str, Any]]) -> torch.optim.Optimizer:
        """Always build standard AdamW (CUDA fused=True is unsupported on XLA)."""
        opt_name = "adamw"
        if self.config is not None:
            opt_name = str(
                getattr(getattr(self.config, "optimization", None), "optimizer", "adamw") or "adamw"
            ).lower()
        if opt_name in ("adamw", "adam_w", "adam"):
            return AdamW(groups)
        raise ValueError(
            f"LeanTPUTrainer supports optimization.optimizer='adamw' (got {opt_name!r})."
        )

    def _amp(self) -> Any:
        """Native XLA bfloat16 autocast on TPU; no-op on CPU."""
        if self.use_amp and self._is_xla and self.mixed_precision == "bf16":
            return torch.amp.autocast(device_type="xla", dtype=torch.bfloat16)
        return nullcontext()

    # ------------------------------------------------------------------ #
    # Static-Shape Bucketed Batching (with Multi-Core TPU Sharding)
    # ------------------------------------------------------------------ #

    def make_batches(
        self,
        rows: Sequence[Dict[str, Any]],
        batch_size: int,
        shuffle: bool = False,
        rng: Optional[Any] = None,
        max_tokens_per_batch: Optional[int] = None,
    ) -> Iterable[Sequence[Dict[str, Any]]]:
        """Group rows by sequence-length bucket for minimal XLA graph count.

        Each bucket ``L_bucket`` uses a single fixed target batch size
        ``b_sz = min(batch_size, token_cap // L_bucket)``. When
        ``pad_to_bucket_batch_size=True``, short trailing batches are tagged
        with ``_tpu_target_bs = b_sz`` so :class:`TPUBatchCollate` pads them to
        the exact same ``(b_sz, L_bucket)`` shape as full batches in that
        bucket.

        Multi-core data-parallel sharding applies to the ``shuffle=True``
        (training) stream ONLY. Evaluation (``shuffle=False``) deliberately
        yields the FULL row set on every rank so that each rank computes an
        identical dev metric; ranks that scored different slices could disagree
        on the early-stopping / best-checkpoint decision and then hang at the
        next all-reduce or rendezvous barrier.
        """
        bs = max(int(batch_size), 1)
        opt_cfg = getattr(self.config, "optimization", None) if self.config else None
        cfg_cap = getattr(self.config, "max_tokens_per_batch", None) if self.config else None
        if cfg_cap is None and opt_cfg is not None:
            cfg_cap = getattr(opt_cfg, "max_tokens_per_batch", None)
        token_cap = int(max_tokens_per_batch or cfg_cap or (bs * 1024))

        def _seq_len(i: int) -> int:
            ids = rows[i].get("input_ids")
            return int(ids.numel() if isinstance(ids, torch.Tensor) else len(ids or ()))

        bucket_indices: Dict[int, List[int]] = {}
        for i in range(len(rows)):
            lb = self.collator._snap_axis(_seq_len(i), self.seq_buckets, "L", record_overflow=False)
            bucket_indices.setdefault(lb, []).append(i)

        r = rng if rng is not None else self._rng
        batches: List[Tuple[int, List[int]]] = []
        for lb in sorted(bucket_indices.keys()):
            idxs = bucket_indices[lb]
            if shuffle:
                r.shuffle(idxs)
            b_sz = min(bs, max(1, token_cap // lb))
            for start in range(0, len(idxs), b_sz):
                batches.append((b_sz, idxs[start : start + b_sz]))

        if shuffle:
            r.shuffle(batches)

        # Multi-core TPU data-parallel sharding (no-op on single-chip v5e-1/v6e-1).
        # Gated on ``shuffle`` so the eval stream stays identical on every rank:
        # sharding eval would give each rank a different 1/world slice of dev,
        # making ``exact_call`` rank-dependent and letting ranks disagree about
        # whether to stop early (which deadlocks the next barrier).
        world = xla_world_size() if (self._is_xla and shuffle) else 1
        if world > 1:
            rank = xla_ordinal()
            # Truncate to a multiple of world_size during training so every core
            # hits the exact same number of all-reduce barriers.
            usable = (len(batches) // world) * world
            batches = batches[:usable]
            batches = batches[rank::world]

        for b_sz, b_idx in batches:
            if self.pad_to_bucket_batch_size and len(b_idx) < b_sz:
                yield [{**rows[i], "_tpu_target_bs": b_sz} for i in b_idx]
            else:
                yield [rows[i] for i in b_idx]

    # ------------------------------------------------------------------ #
    # XLA Step & Eval Execution
    # ------------------------------------------------------------------ #

    def _optimizer_step(self) -> None:
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if self._is_xla:
            xla_optimizer_step(self.optimizer, barrier=True)
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        self._accum_i = 0

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Run one micro-batch and flush the XLA graph before reading scalars."""
        metrics = super().train_step(batch)
        # If this micro-batch did not hit an optimizer-step barrier, flush the
        # lazy XLA graph now so memory does not accumulate across micro-steps.
        if self._is_xla and self._accum_i != 0:
            xla_mark_step()
        return metrics

    def evaluate(
        self,
        split_or_batches: Union[str, Sequence[Dict[str, torch.Tensor]]] = "dev",
        limit: Optional[int] = None,
    ) -> Dict[str, float]:
        """Evaluate on TPU/XLA with per-batch graph flushes."""
        if not self._is_xla:
            return super().evaluate(split_or_batches, limit=limit)

        if isinstance(split_or_batches, str):
            rows = self.load_rows(split_or_batches)
            if not rows:
                return super().evaluate(split_or_batches, limit=limit)
            if limit is not None and len(rows) > limit:
                rows = rows[:limit]
            rows = self.tensorize_rows(rows)
            bs = getattr(getattr(self.config, "optimization", None), "batch_size", 8) if self.config else 8

            def _iter_xla_batches() -> Iterable[Dict[str, torch.Tensor]]:
                for bl in self.make_batches(rows, bs, shuffle=False):
                    yield self.collate(bl)
                    xla_mark_step()

            res = super().evaluate(_iter_xla_batches(), limit=None)
            xla_mark_step()
            if xla_is_master():
                self._log_event(
                    {"event": "eval", "split": split_or_batches, "stage": self.stage, "step": self.global_step, **res}
                )
            return res

        def _wrap_batches() -> Iterable[Dict[str, torch.Tensor]]:
            for b in split_or_batches:
                yield b
                xla_mark_step()

        res = super().evaluate(_wrap_batches(), limit=limit)
        xla_mark_step()
        return res

    # ------------------------------------------------------------------ #
    # CPU-Staged Checkpointing (XLA-Safe)
    # ------------------------------------------------------------------ #

    def save_checkpoint(self, output_dir: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Save model weights via CPU staging (master-only on multi-core TPU)."""
        out_p = Path(output_dir)
        model_path = out_p / "model.pt"

        if self._is_xla:
            xla_mark_step()
            xla_rendezvous("pre_save_checkpoint")

        if not self._is_xla or xla_is_master():
            out_p.mkdir(parents=True, exist_ok=True)
            cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            torch.save(cpu_state, model_path)

            meta = {
                "flow": "lean",
                "trainer": "tpu_xla" if self._is_xla else "tpu_cpu_dryrun",
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "step": self.step,
                "lr_encoder": self.lr_encoder,
                "lr_head": self.lr_head,
                "use_lora": bool(getattr(self, "lora_enabled", False)),
                "lora_param_count": int(getattr(self, "lora_param_count", 0)),
                "seq_buckets": list(self.seq_buckets),
                "unique_compiled_shapes": len(getattr(self.collator, "observed_shapes", {})),
                # Non-empty => the config under-specified a bucket ceiling and
                # the collator grew it (one extra XLA graph per entry).
                "bucket_overflows": {
                    f"{axis}:{size}": int(n)
                    for (axis, size), n in sorted(
                        getattr(self.collator, "bucket_overflows", {}).items()
                    )
                },
                **(metadata or {}),
            }
            with open(out_p / "provenance.json", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)

        if self._is_xla:
            xla_rendezvous("post_save_checkpoint")
        return str(model_path)

    def load_checkpoint(self, path: str) -> None:
        """Restore weights via CPU map_location so XLA loads cleanly.

        ``weights_only=True`` because these checkpoints are plain state dicts of
        tensors; restricting the unpickler removes the arbitrary-code-execution
        vector for checkpoints pulled from the Hub or an archive.
        """
        p = Path(path)
        state_path = (p / "model.pt") if p.is_dir() else p
        if not state_path.exists():
            raise FileNotFoundError(f"checkpoint weights not found: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        if self._is_xla:
            xla_mark_step()
