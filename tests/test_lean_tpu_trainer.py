"""Unit tests for the dedicated TPU trainer (spancall/lean/tpu_trainer.py)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from spancall.lean.loss import LeanLossContainer
from spancall.lean.model import LeanSpanCallModel
from spancall.lean.tensorize import LeanBatchCollate, PAD_INDEX
from spancall.lean.tpu_trainer import (
    LeanTPUTrainer,
    TPUBatchCollate,
    default_seq_buckets,
    snap_to_bucket,
)


class TinyDummyEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.emb = nn.Embedding(512, hidden_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.emb(input_ids)


def _make_sample(
    seq_len: int = 40,
    n_params: int = 2,
    n_cands: int = 6,
    n_tools: int = 4,
    is_abstain: int = 0,
) -> dict:
    input_ids = torch.randint(1, 200, (seq_len,), dtype=torch.long)
    attention_mask = torch.ones((seq_len,), dtype=torch.long)
    param_positions = torch.arange(1, 1 + n_params, dtype=torch.long)
    tool_positions = torch.arange(1 + n_params, 1 + n_params + n_tools, dtype=torch.long)
    cand_starts = torch.randint(10, max(seq_len - 5, 11), (n_params, n_cands), dtype=torch.long)
    cand_ends = (cand_starts + 1).clamp(max=seq_len - 1)
    if is_abstain:
        pos_indices = torch.full((n_params, 2), PAD_INDEX, dtype=torch.long)
        tool_target = torch.tensor(PAD_INDEX, dtype=torch.long)
    else:
        pos_indices = torch.zeros((n_params, 2), dtype=torch.long)
        pos_indices[:, 1] = PAD_INDEX
        tool_target = torch.tensor(1 % n_tools, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "param_positions": param_positions,
        "tool_positions": tool_positions,
        "cand_starts": cand_starts,
        "cand_ends": cand_ends,
        "pos_indices": pos_indices,
        "tool_targets": tool_target,
        "is_abstain": torch.tensor(is_abstain, dtype=torch.long),
    }


def test_bucket_helpers() -> None:
    assert default_seq_buckets(8192) == (512, 1024, 2048, 4096, 8192)
    assert default_seq_buckets(16384) == (512, 1024, 2048, 4096, 8192, 16384)
    assert snap_to_bucket(300, (512, 1024)) == 512
    assert snap_to_bucket(512, (512, 1024)) == 512
    assert snap_to_bucket(513, (512, 1024)) == 1024


def test_snap_to_bucket_overflow_raises() -> None:
    """A value above the largest bucket must raise, not invent a new shape.

    An ad-hoc rounded shape would be a fresh XLA graph per distinct value --
    the exact recompilation storm static bucketing exists to prevent.
    """
    with pytest.raises(ValueError, match="exceeds the largest configured bucket"):
        snap_to_bucket(1030, (512, 1024))
    with pytest.raises(ValueError):
        snap_to_bucket(1025, (1024,))
    with pytest.raises(ValueError, match="at least one positive bucket"):
        snap_to_bucket(10, ())
    # Exactly on the largest bucket is still valid.
    assert snap_to_bucket(1024, (512, 1024)) == 1024


def test_tpu_batch_collate_static_shapes() -> None:
    collator = TPUBatchCollate(
        seq_buckets=(64, 128),
        param_buckets=(4, 8),
        cand_buckets=(16, 32),
        tool_buckets=(8, 16),
        pos_buckets=(4,),
        pad_batch_size=4,
    )
    rows = [_make_sample(seq_len=37, n_params=2, n_cands=9, n_tools=5), _make_sample(seq_len=52, n_params=3, n_cands=11, n_tools=4)]
    batch = collator(rows)

    assert tuple(batch["input_ids"].shape) == (4, 64)
    assert tuple(batch["attention_mask"].shape) == (4, 64)
    assert tuple(batch["param_positions"].shape) == (4, 4)
    assert tuple(batch["tool_positions"].shape) == (4, 8)
    assert tuple(batch["cand_starts"].shape) == (4, 4, 16)
    assert tuple(batch["cand_ends"].shape) == (4, 4, 16)
    assert tuple(batch["pos_indices"].shape) == (4, 4, 4)
    assert tuple(batch["tool_targets"].shape) == (4,)
    assert tuple(batch["is_abstain"].shape) == (4,)

    # Padded rows carry PAD_INDEX (-1) for targets/positions and 0 for attention/abstain.
    assert (batch["attention_mask"][2:] == 0).all()
    assert (batch["param_positions"][2:] == PAD_INDEX).all()
    assert (batch["tool_positions"][2:] == PAD_INDEX).all()
    assert (batch["tool_targets"][2:] == PAD_INDEX).all()
    assert (batch["is_abstain"][2:] == 0).all()
    assert collator.observed_shapes[(4, 64, 4, 16, 8)] == 1


def test_padded_tpu_batch_loss_matches_unpadded() -> None:
    """Padding B, L, K, C, T must not alter the training loss."""
    torch.manual_seed(0)
    enc = TinyDummyEncoder(hidden_dim=32)
    model = LeanSpanCallModel(encoder=enc, head_dim=16, max_span_width=8, hidden_dim=32)
    model.eval()

    rows = [
        _make_sample(seq_len=35, n_params=2, n_cands=6, n_tools=4, is_abstain=0),
        _make_sample(seq_len=45, n_params=3, n_cands=8, n_tools=5, is_abstain=1),
    ]
    base_batch = LeanBatchCollate()(rows)
    tpu_batch = TPUBatchCollate(
        seq_buckets=(64, 128),
        param_buckets=(8,),
        cand_buckets=(16,),
        tool_buckets=(8, 12),
        pos_buckets=(4,),
        pad_batch_size=4,
    )(rows)

    loss_fn = LeanLossContainer(
        lambda_pointer=2.0,
        lambda_tool=0.2,
    )

    def _compute(b: dict) -> float:
        H = model.backbone(b["input_ids"], b["attention_mask"])
        cls_h = H[:, 0]
        max_tok = max(H.size(1) - 1, 0)
        p_pos = b["param_positions"].clamp(min=0, max=max_tok)
        param_h = H.gather(1, p_pos.unsqueeze(-1).expand(-1, -1, H.size(-1)))
        ptr = model.pointer_head(param_h, H, candidate_masks={"starts": b["cand_starts"], "ends": b["cand_ends"]})
        t_pos = b["pos_indices"].clone()
        t_pos[b["param_positions"] < 0] = -1

        t_pos_idx = b["tool_positions"].clamp(min=0, max=max_tok)
        tool_h = H.gather(1, t_pos_idx.unsqueeze(-1).expand(-1, -1, H.size(-1)))
        tl = model.tool_head(tool_h, cls_h).masked_fill(b["tool_positions"] < 0, -1e4)
        preds = {"span_logits": ptr["span_logits"], "tool_logits": tl}
        targs = {
            "pointer_positives": t_pos,
            "tool_targets": b["tool_targets"],
            "abstain_mask": b["is_abstain"].bool(),
        }
        return float(loss_fn(preds, targs)["loss"].item())

    with torch.no_grad():
        l_base = _compute(base_batch)
        l_tpu = _compute(tpu_batch)

    assert l_tpu == pytest.approx(l_base, rel=1e-5, abs=1e-5)


def test_lean_tpu_trainer_end_to_end_cpu_dryrun(tmp_path: Path) -> None:
    torch.manual_seed(42)
    enc = TinyDummyEncoder(hidden_dim=32)
    model = LeanSpanCallModel(encoder=enc, head_dim=16, max_span_width=8, hidden_dim=32)

    cfg = SimpleNamespace(
        experiment_name="tpu_unit",
        seed=42,
        output_dir=str(tmp_path / "out"),
        data_dir=str(tmp_path / "data"),
        gradient_accumulation_steps=2,
        gradient_checkpointing=False,
        eval_splits=[],
        eval_limit=100,
        use_lora=False,
        model=SimpleNamespace(max_seq_len=128),
        optimization=SimpleNamespace(
            learning_rate_encoder=1e-3,
            learning_rate_head=1e-3,
            weight_decay=0.01,
            batch_size=4,
            effective_batch_size=8,
            max_tokens_per_batch=256,
            optimizer="adamw",
            scheduler="cosine_warmup",
            min_lr_ratio=0.1,
            num_epochs=1,
            mixed_precision="bf16",
            lambda_pointer=2.0,
            lambda_tool=0.2,
            restore_best_on_exit=True,
        ),
    )

    trainer = LeanTPUTrainer(
        model=model,
        config=cfg,
        device="cpu",
        seq_buckets=(64, 128),
        param_buckets=(4,),
        cand_buckets=(16,),
        tool_buckets=(8,),
        pad_to_bucket_batch_size=True,
    )

    # Mix of short (<=64) and longer (<=128) rows.
    rows = [
        _make_sample(seq_len=40, n_params=2, n_cands=8, n_tools=4) for _ in range(5)
    ] + [
        _make_sample(seq_len=90, n_params=3, n_cands=10, n_tools=5) for _ in range(3)
    ]

    summary = trainer.run_stage("T2", rows, num_epochs=1)
    assert summary["steps"] > 0
    # Only 2 static (B, L, K, C, T) shapes should have been emitted: (4, 64, ...) and (2, 128, ...).
    assert len(trainer.collator.observed_shapes) <= 2

    ev = trainer.evaluate([trainer.collate(b) for b in trainer.make_batches(rows, 4, shuffle=False)])
    assert ev["eval_loss"] >= 0.0

    cp_dir = tmp_path / "out" / "cp_test"
    cp_path = trainer.save_checkpoint(str(cp_dir))
    assert Path(cp_path).is_file()
    prov = json.loads((cp_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["trainer"] == "tpu_cpu_dryrun"
    assert prov["seq_buckets"] == [64, 128]
    trainer.load_checkpoint(str(cp_dir))


def test_lean_tpu_trainer_xla_hooks_called() -> None:
    """Verify mark_step and optimizer_step are invoked when _is_xla=True."""
    torch.manual_seed(0)
    enc = TinyDummyEncoder(hidden_dim=32)
    model = LeanSpanCallModel(encoder=enc, head_dim=16, max_span_width=8, hidden_dim=32)

    cfg = SimpleNamespace(
        experiment_name="xla_hooks",
        seed=42,
        output_dir="/tmp",
        gradient_accumulation_steps=2,
        gradient_checkpointing=False,
        use_lora=False,
        model=SimpleNamespace(max_seq_len=128),
        optimization=SimpleNamespace(
            batch_size=2,
            effective_batch_size=4,
            max_tokens_per_batch=256,
            optimizer="adamw",
            mixed_precision="fp32",
        ),
    )

    trainer = LeanTPUTrainer(
        model=model,
        config=cfg,
        device="cpu",
        seq_buckets=(64,),
        param_buckets=(4,),
        cand_buckets=(16,),
        tool_buckets=(8,),
    )
    # Simulate XLA execution on CPU tensors by flipping _is_xla and mocking XLA calls.
    trainer._is_xla = True
    batch = trainer.collate([_make_sample(seq_len=40), _make_sample(seq_len=42)])

    with (
        patch("spancall.lean.tpu_trainer.xla_mark_step") as mock_mark,
        patch("spancall.lean.tpu_trainer.xla_optimizer_step", side_effect=lambda opt, barrier=True: opt.step()) as mock_opt_step,
    ):
        # Micro-step 1 (accum 1/2): should call xla_mark_step, NOT xla_optimizer_step.
        trainer.train_step(batch)
        assert mock_mark.call_count == 1
        assert mock_opt_step.call_count == 0

        # Micro-step 2 (accum 2/2): should call xla_optimizer_step(barrier=True).
        trainer.train_step(batch)
        assert mock_opt_step.call_count == 1


def _make_rankable_trainer(tmp_path: Path) -> LeanTPUTrainer:
    """Trainer wired for simulated multi-core XLA (CPU tensors, _is_xla=True)."""
    torch.manual_seed(0)
    enc = TinyDummyEncoder(hidden_dim=32)
    model = LeanSpanCallModel(encoder=enc, head_dim=16, max_span_width=8, hidden_dim=32)
    cfg = SimpleNamespace(
        experiment_name="shard_unit",
        seed=42,
        output_dir=str(tmp_path / "out"),
        gradient_accumulation_steps=1,
        gradient_checkpointing=False,
        use_lora=False,
        model=SimpleNamespace(max_seq_len=128),
        optimization=SimpleNamespace(
            batch_size=4,
            effective_batch_size=4,
            max_tokens_per_batch=4096,
            optimizer="adamw",
            mixed_precision="fp32",
        ),
    )
    trainer = LeanTPUTrainer(
        model=model,
        config=cfg,
        device="cpu",
        seq_buckets=(64, 128),
        param_buckets=(4,),
        cand_buckets=(16,),
        tool_buckets=(8,),
    )
    trainer._is_xla = True
    return trainer


def _tag_rows(rows):
    """Attach a unique, copy-safe marker to each row so identity is observable."""
    for i, r in enumerate(rows):
        r["_uid"] = i
    return rows


def _row_ids(batch_list) -> list:
    return [int(r["_uid"]) for r in batch_list]


def test_make_batches_does_not_shard_eval(tmp_path: Path) -> None:
    """shuffle=False (eval) must yield the FULL row set on every rank.

    Ranks that scored different slices of dev would compute different
    ``exact_call`` values and could disagree about early stopping, which then
    hangs the next all-reduce / rendezvous barrier.
    """
    trainer = _make_rankable_trainer(tmp_path)
    rows = _tag_rows([_make_sample(seq_len=40) for _ in range(8)])

    full = [b for b in trainer.make_batches(rows, 4, shuffle=False)]
    assert sum(len(b) for b in full) == len(rows)
    expected = _row_ids([r for b in full for r in b])

    for rank in (0, 3, 7):
        with (
            patch("spancall.lean.tpu_trainer.xla_world_size", return_value=8),
            patch("spancall.lean.tpu_trainer.xla_ordinal", return_value=rank),
        ):
            rank_batches = [b for b in trainer.make_batches(rows, 4, shuffle=False)]
        assert sum(len(b) for b in rank_batches) == len(rows)
        assert _row_ids([r for b in rank_batches for r in b]) == expected


def test_make_batches_shards_training_across_ranks(tmp_path: Path) -> None:
    """shuffle=True (train) partitions batches evenly and disjointly across ranks."""
    rows = _tag_rows([_make_sample(seq_len=40) for _ in range(16)])

    seen_per_rank = {}
    for rank in range(4):
        # A fresh trainer per rank mirrors the real setup: each XLA process
        # builds its own trainer from the same seed, so every rank derives the
        # SAME permutation and only the batch SLICE differs.
        trainer = _make_rankable_trainer(tmp_path)
        with (
            patch("spancall.lean.tpu_trainer.xla_world_size", return_value=4),
            patch("spancall.lean.tpu_trainer.xla_ordinal", return_value=rank),
        ):
            flat = [r for b in trainer.make_batches(rows, 4, shuffle=True) for r in b]
        seen_per_rank[rank] = _row_ids(flat)

    # No rank may duplicate another's rows: sharding must partition the data.
    all_ids = [i for ids in seen_per_rank.values() for i in ids]
    assert len(all_ids) == len(set(all_ids))
    # 16 rows / bs=4 => 4 batches, truncated to a multiple of world=4 => 1 batch
    # per rank, so each rank sees exactly the micro-batch it will accumulate on.
    assert all(len(ids) == 4 for ids in seen_per_rank.values())


def test_collate_grows_bucket_and_records_overflow(tmp_path: Path) -> None:
    """A shape above the ceiling grows ONE deterministic bucket, and is logged.

    ``pack_tools`` is a floor, not a cap (``ToolPool.candidates_for`` keeps every
    native tool a row shipped), so a real row can legitimately offer more tools
    than ``max(tool_buckets)``. Aborting the run would be worse than the single
    extra XLA graph, but the cost must be attributable via ``bucket_overflows``.
    """
    trainer = _make_rankable_trainer(tmp_path)
    oversized = [_make_sample(seq_len=40, n_cands=32)]

    batch = trainer.collate(oversized)
    assert tuple(batch["cand_starts"].shape)[-1] == 64  # grown 32 -> 64
    assert trainer.collator.bucket_overflows[("C", 64)] == 1

    # Deterministic: the same overflow reuses the SAME grown bucket, so it can
    # never multiply into a new graph per batch.
    trainer.collate([_make_sample(seq_len=40, n_cands=40)])
    assert tuple(trainer.collate([_make_sample(seq_len=40, n_cands=50)])["cand_starts"].shape)[-1] == 64
    assert trainer.collator.bucket_overflows[("C", 64)] == 3
    assert len(trainer.collator.observed_shapes) == 1


def test_save_and_load_checkpoint_weights_only(tmp_path: Path) -> None:
    """Checkpoints must round-trip through the restricted unpickler."""
    trainer = _make_rankable_trainer(tmp_path)
    cp_dir = tmp_path / "out" / "cp_safe"
    trainer.save_checkpoint(str(cp_dir))

    # Scramble the live weights so a successful load is observable, not vacuous.
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.zero_()
    trainer.load_checkpoint(str(cp_dir))
    assert any(bool(p.abs().sum().item() > 0) for p in trainer.model.parameters())


def test_steps_per_epoch_accounts_for_multicore_sharding(tmp_path: Path) -> None:
    """LR schedule step count must match per-rank sharded batches on multi-core TPU."""
    trainer = _make_rankable_trainer(tmp_path)
    rows = [_make_sample(seq_len=40) for _ in range(16)]  # 4 batches of bs=4

    with patch("spancall.lean.tpu_trainer.xla_world_size", return_value=1):
        assert trainer._steps_per_epoch(rows, 4) == 4
    with patch("spancall.lean.tpu_trainer.xla_world_size", return_value=4):
        assert trainer._steps_per_epoch(rows, 4) == 1


def test_make_batches_does_not_double_count_seq_overflow(tmp_path: Path) -> None:
    """Only TPUBatchCollate.__call__ (per batch) should increment bucket_overflows."""
    trainer = _make_rankable_trainer(tmp_path)
    rows = [_make_sample(seq_len=150) for _ in range(4)]  # exceeds max seq_bucket=128

    batches = list(trainer.make_batches(rows, 4, shuffle=False))
    assert len(trainer.collator.bucket_overflows) == 0

    trainer.collate(batches[0])
    assert trainer.collator.bucket_overflows[("L", 192)] == 1


def test_non_master_rank_skips_log_event(tmp_path: Path) -> None:
    """Only master ordinal writes train_log.jsonl on multi-core TPU."""
    trainer = _make_rankable_trainer(tmp_path)
    log_file = tmp_path / "out" / "shard_unit_seed42" / "train_log.jsonl"

    with (
        patch("spancall.lean.tpu_trainer.xla_world_size", return_value=8),
        patch("spancall.lean.tpu_trainer.xla_ordinal", return_value=3),
    ):
        trainer._log_event({"event": "train", "step": 1})
    assert not log_file.exists()

    with (
        patch("spancall.lean.tpu_trainer.xla_world_size", return_value=8),
        patch("spancall.lean.tpu_trainer.xla_ordinal", return_value=0),
    ):
        trainer._log_event({"event": "train", "step": 1})
    assert log_file.is_file()
