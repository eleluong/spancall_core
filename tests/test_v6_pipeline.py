"""Unit tests for SpanCall v6 contrastive losses, paired sampler, offline synthetic engine, S0 & S1."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pytest
import torch
import torch.nn as nn

from scripts.data.generate_v6_synthetic import run_generation
from scripts.eval.v6_s0_error_taxonomy import analyze_error_taxonomy, classify_error_row
from spancall.data.contamination import DECIDEBENCH_CANARY_GUID, ContaminationError
from spancall.data.schema import GroundTruthCall, ParameterSchema, ToolDefinition, UnifiedSample
from spancall.v6.accept_gate import (
    AcceptGateRow,
    LearnedAcceptGate,
    evaluate_inner_cv_vs_tau_acc_opt,
)
from spancall.v6.losses import (
    LambdaRampSchedule,
    ModelEMA,
    V6ContrastiveLossConfig,
    V6ContrastiveLossContainer,
    compute_gate_margin_loss,
    compute_minimal_pair_loss,
    compute_same_type_slot_span_loss,
    compute_shuffle_invariance_kl,
    compute_swap_equivariance_loss,
)
from spancall.v6.sampler import PairedMicroBatchSampler
from spancall.v6.synthetic import verify_v6_synthetic_no_contamination


# --------------------------------------------------------------------------- #
# 1. Losses, Lambda Ramp & ModelEMA
# --------------------------------------------------------------------------- #
def test_lambda_ramp_schedule() -> None:
    sched = LambdaRampSchedule(total_steps=100, ramp_fraction=0.20)
    assert sched.factor(0) == 0.0
    assert sched.factor(10) == pytest.approx(0.5)
    assert sched.factor(20) == 1.0
    assert sched.factor(99) == 1.0


def test_v6_loss_container_backward_and_abstain_masking() -> None:
    torch.manual_seed(0)
    B, T, K, L, C, D = 4, 4, 3, 12, 5, 16
    tool_logits = torch.randn(B, T, requires_grad=True)
    cls_emb = torch.randn(B, D, requires_grad=True)
    start_logits = torch.randn(B, K, L, requires_grad=True)
    end_logits = torch.randn(B, K, L, requires_grad=True)
    span_logits = torch.randn(B, K, C, requires_grad=True)

    cand_starts = torch.tensor(
        [[[1, 3, 5, 7, -1], [1, 3, 5, 7, -1], [8, 9, -1, -1, -1]]] * B, dtype=torch.long
    )
    cand_ends = torch.tensor(
        [[[2, 4, 6, 8, -1], [2, 4, 6, 8, -1], [9, 10, -1, -1, -1]]] * B, dtype=torch.long
    )
    pointer_positives = torch.tensor(
        [[[0, -1], [1, -1], [0, -1]]] * B, dtype=torch.long
    )
    slot_type_ids = torch.tensor([[0, 0, 1]] * B, dtype=torch.long)  # slots 0 & 1 share type 0

    cfg = V6ContrastiveLossConfig(
        lambda_gate_margin=0.5,
        lambda_min_pair=0.5,
        lambda_sym_slot=0.5,
        lambda_shuffle_kl=0.2,
        lambda_swap_equiv=0.2,
        ramp_fraction=0.2,
    )
    container = V6ContrastiveLossContainer(cfg, total_steps=100)

    preds = {
        "tool_logits": tool_logits,
        "cls_embedding": cls_emb,
        "start_logits": start_logits,
        "end_logits": end_logits,
        "span_logits": span_logits,
    }
    targets = {
        "tool_targets": torch.tensor([0, 1, 0, -1], dtype=torch.long),
        "pointer_positives": pointer_positives,
        "pointer_mask": torch.ones(B, K),
        "cand_starts": cand_starts,
        "cand_ends": cand_ends,
        "slot_type_ids": slot_type_ids,
        "callable_mask": torch.tensor([True, True, True, False]),
        "abstain_mask": torch.tensor([False, False, False, True]),
        "min_pair_indices": [(0, 1)],
        "shuffle_pairs": [(0, 2, [0, 1, 2, 3])],
        "swap_pairs": [(0, 2)],
    }

    out = container(preds, targets, step=50)
    assert out["v6_ramp_scale"].item() == 1.0
    for key in ("v6_gate_margin", "v6_min_pair", "v6_sym_slot", "v6_shuffle_kl", "v6_swap_equiv"):
        assert key in out and torch.isfinite(out[key])

    out["loss"].backward()
    assert tool_logits.grad is not None and torch.isfinite(tool_logits.grad).all()
    assert start_logits.grad is not None and torch.isfinite(start_logits.grad).all()
    assert cls_emb.grad is not None and torch.isfinite(cls_emb.grad).all()


def test_model_ema_update_apply_restore() -> None:
    lin = nn.Linear(4, 2)
    ema = ModelEMA(lin, decay=0.5)
    orig_w = lin.weight.detach().clone()
    with torch.no_grad():
        lin.weight.add_(2.0)
    ema.update(lin)
    backup = ema.apply_to(lin)
    assert torch.allclose(lin.weight, orig_w + 1.0)
    ema.restore(lin, backup)
    assert torch.allclose(lin.weight, orig_w + 2.0)


# --------------------------------------------------------------------------- #
# 2. Paired Micro-Batch Sampler (batch_size = 4)
# --------------------------------------------------------------------------- #
def test_paired_micro_batch_sampler_keeps_pairs_and_twins_together() -> None:
    dataset = [
        {"sample_id": "p1_a", "metadata": {"pair_id": "pair_1"}},
        {"sample_id": "p1_b", "metadata": {"pair_id": "pair_1"}},
        {"sample_id": "r1", "metadata": {"root_sample_id": "r1"}},
        {"sample_id": "r1::shuf", "metadata": {"root_sample_id": "r1", "aug_type": "shuffle_f"}},
        {"sample_id": "r2", "metadata": {"root_sample_id": "r2"}},
        {"sample_id": "r2::swap", "metadata": {"root_sample_id": "r2", "aug_type": "swap_f"}},
        {"sample_id": "s1", "metadata": {}},
        {"sample_id": "s2", "metadata": {}},
    ]
    sampler = PairedMicroBatchSampler(dataset, batch_size=4, seed=7)
    batches = list(sampler)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(dataset)))
    assert all(len(b) <= 4 for b in batches)

    # Check every pair (0,1), (2,3), (4,5) sits inside the SAME micro-batch
    for a, b_idx in ((0, 1), (2, 3), (4, 5)):
        assert any((a in batch and b_idx in batch) for batch in batches)


# --------------------------------------------------------------------------- #
# 3. Offline Synthetic Engine & v6_synthetic_manifest.json
# --------------------------------------------------------------------------- #
def test_offline_synthetic_dry_run_and_manifest(tmp_path: Path) -> None:
    out_dir = tmp_path / "v6_synth_pilot"
    summary = run_generation(
        mode="pilot",
        output_dir=str(out_dir),
        seed=42,
        dry_run=True,
        max_per_slice=4,
    )
    assert summary["gate"] == "PASS"
    assert summary["train_count"] > 0
    assert summary["audit_count"] > 0

    manifest_path = out_dir / "v6_synthetic_manifest.json"
    assert manifest_path.is_file()
    # Must NEVER touch or emit v5_manifest.json
    assert not (out_dir / "v5_manifest.json").exists()

    manifest = json.loads(manifest_path.read_text())
    assert manifest["spec_version"] == "v6_synthetic"
    assert manifest["pilot_yield_gate_pass"] is True
    assert "train" in manifest["files"] and "dev_audit" in manifest["files"]


def test_v6_contamination_gate_blocks_canary_and_eval_overlap() -> None:
    td = ToolDefinition(name="shared_eval_tool", description="desc", parameters=[])
    s_clean = UnifiedSample(
        sample_id="s1",
        source_dataset="v6_synthetic",
        utterance="unique synthetic request one two three four five six seven eight",
        tools=[td],
        ground_truth_calls=[],
    )
    s_eval = UnifiedSample(
        sample_id="e1",
        source_dataset="hermes",
        utterance="different eval utterance",
        tools=[td],
        ground_truth_calls=[],
    )
    with pytest.raises(ContaminationError, match="tool name overlap"):
        verify_v6_synthetic_no_contamination([s_clean], eval_samples=[s_eval])

    s_canary = UnifiedSample(
        sample_id="s2",
        source_dataset="v6_synthetic",
        utterance=f"Leak {DECIDEBENCH_CANARY_GUID}",
        tools=[ToolDefinition(name="unique_tool", description="d", parameters=[])],
        ground_truth_calls=[],
    )
    with pytest.raises(ContaminationError, match="canary"):
        verify_v6_synthetic_no_contamination([s_canary])


# --------------------------------------------------------------------------- #
# 4. S0 Error Taxonomy
# --------------------------------------------------------------------------- #
def test_s0_error_taxonomy_and_verdict() -> None:
    rows = [
        {"exact_payload_match": True, "stratum": "F", "hit": True},
        {
            "exact_payload_match": False,
            "stratum": "F",
            "hit": True,
            "gt_tool": "book_flight",
            "pred_tool": "cancel_flight",
        },
        {
            "exact_payload_match": False,
            "stratum": "F",
            "hit": True,
            "gt_tool": "book_flight",
            "pred_tool": "book_flight",
            "gt_args": {"origin": "NYC", "dest": "LAX"},
            "pred_args": {"origin": "NYC", "dest": "NYC"},
        },
        {
            "exact_payload_match": False,
            "stratum": "F",
            "hit": True,
            "gt_tool": "search",
            "pred_tool": "search",
            "gt_args": {"query": "red running shoes"},
            "pred_args": {"query": "red running"},
        },
        {
            "exact_payload_match": False,
            "stratum": "A",
            "hit": True,
        },
    ]
    assert classify_error_row(rows[1]) == "wrong_tool"
    assert classify_error_row(rows[2]) == "same_type_slot_collision"
    assert classify_error_row(rows[3]) == "near_boundary_offset"
    assert classify_error_row(rows[4]) == "stratum_a_false_hit"

    report = analyze_error_taxonomy(rows, train_error_rate=0.05)
    assert report["n_errors"] == 4
    assert report["s0_verdict"]["skip_L6_near_boundary"] is False
    assert report["s0_verdict"]["skip_A1_same_type_slot_span"] is False
    assert report["s0_verdict"]["L4_mode"] == "oof_error_mining"


# --------------------------------------------------------------------------- #
# 5. S1 Learned Accept Gate (Inner CV vs tau_acc_opt)
# --------------------------------------------------------------------------- #
def test_s1_learned_accept_gate_beats_tau_acc_opt_and_roundtrips() -> None:
    rng = random.Random(123)
    rows = []
    for _ in range(100):
        # Construct realistic calibration rows where joint_margin & min_span_prob
        # separate true exact calls better than overall_conf alone
        is_exact = rng.random() < 0.55
        if is_exact:
            jm = rng.uniform(2.0, 4.5)
            msp = rng.uniform(0.85, 0.99)
            conf = rng.uniform(0.88, 0.98)
            has_c = False
        else:
            jm = rng.uniform(0.0, 1.2)
            msp = rng.uniform(0.30, 0.70)
            # Overconfident false positives that fool single-threshold tau_acc_opt
            conf = rng.uniform(0.90, 0.97)
            has_c = rng.random() < 0.5
        rows.append(
            AcceptGateRow(
                joint_margin=jm,
                tool_prob=conf,
                tool_margin=jm,
                min_span_prob=msp,
                n_tools=6,
                n_params=2,
                has_complex_param=has_c,
                overall_conf=conf,
                is_exact=is_exact,
            )
        )

    res = evaluate_inner_cv_vs_tau_acc_opt(rows, tau_acc_opt=0.92, n_folds=5)
    assert res["s1_gate_pass"] is True
    assert res["delta_precision_pp"] >= 1.0

    gate = LearnedAcceptGate().fit(rows)
    rt = LearnedAcceptGate.from_dict(gate.to_dict())
    assert rt.predict_proba(rows[:5]) == pytest.approx(gate.predict_proba(rows[:5]))


# --------------------------------------------------------------------------- #
# 6. End-to-End LeanTrainer v6 Wiring (Config + Collate + PairedSampler + EMA)
# --------------------------------------------------------------------------- #
def test_lean_trainer_wires_v6_contrastive_sampler_ema_and_resolve_config(tmp_path) -> None:
    import json
    import torch.nn as nn
    from spancall.lean.model import LeanSpanCallModel
    from spancall.lean.tensorize.collate import LeanBatchCollate, PAD_INDEX
    from spancall.lean.trainer import LeanTrainer
    from spancall.model.encoder import BaseEncoder
    from spancall.train.config import TrainingConfig

    class _StubEncoder(BaseEncoder, nn.Module):
        def __init__(self, hidden_dim: int = 32, vocab_size: int = 128) -> None:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.emb = nn.Embedding(vocab_size, hidden_dim)
            self.proj = nn.Linear(hidden_dim, hidden_dim)

        def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids=None):
            return self.proj(self.emb(input_ids))

        def add_marker_tokens(self, tokens):
            return 0

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids=None):
            return self.encode(input_ids, attention_mask, token_type_ids)

    # 1. Config YAML round-trip parses v6_contrastive
    yaml_path = tmp_path / "v6_test.yaml"
    yaml_path.write_text(
        """
experiment:
  name: v6_wiring_test
  seed: 42
  output_dir: {out}
  data_dir: {data}
model:
  backbone_name: answerdotai/ModernBERT-large
  head_dim: 16
  max_seq_len: 128
  max_span_width: 8
optimization:
  batch_size: 4
  effective_batch_size: 4
  num_epochs: 1
  learning_rate_encoder: 1.0e-3
  learning_rate_head: 1.0e-3
  lambda_pointer: 1.5
  lambda_tool: 1.0
v6_contrastive:
  lambda_gate_margin: 0.5
  gate_margin: 1.5
  lambda_min_pair: 0.5
  min_pair_margin: 1.5
  lambda_cls_repel: 0.1
  cls_repel_rho: 0.5
  ramp_fraction: 0.0
  use_paired_sampler: true
  use_ema: true
  ema_decay: 0.9
""".format(out=tmp_path / "out", data=tmp_path / "data")
    )
    cfg = TrainingConfig.from_yaml(yaml_path)
    assert cfg.v6_contrastive.is_active() is True
    assert cfg.v6_contrastive.use_paired_sampler is True
    assert cfg.v6_contrastive.use_ema is True

    # 2. Write a tiny t2.jsonl containing: a pair_id minimal pair + a callable row + an abstain row
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "attention_mask": [1] * 8,
            "param_positions": [3],
            "call_param_index": [0],
            "n_calls": 1,
            "utt_starts": [5],
            "utt_ends": [7],
            "cand_starts": [[5, 6]],
            "cand_ends": [[5, 6]],
            "pos_indices": [[0]],
            "tool_positions": [1, 2],
            "tool_targets": 0,
            "call_tool_targets": [0],
            "is_abstain": 0,
            "_sample_id": "pair_a",
            "_v6_meta": {"pair_id": "mp_1"},
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "attention_mask": [1] * 8,
            "param_positions": [3],
            "call_param_index": [0],
            "n_calls": 1,
            "utt_starts": [5],
            "utt_ends": [7],
            "cand_starts": [[5, 6]],
            "cand_ends": [[5, 6]],
            "pos_indices": [[1]],
            "tool_positions": [1, 2],
            "tool_targets": 1,
            "call_tool_targets": [1],
            "is_abstain": 0,
            "_sample_id": "pair_b",
            "_v6_meta": {"pair_id": "mp_1"},
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "attention_mask": [1] * 8,
            "param_positions": [PAD_INDEX],
            "call_param_index": [PAD_INDEX],
            "n_calls": 0,
            "utt_starts": [5],
            "utt_ends": [7],
            "cand_starts": [[PAD_INDEX]],
            "cand_ends": [[PAD_INDEX]],
            "pos_indices": [[PAD_INDEX]],
            "tool_positions": [1, 2],
            "tool_targets": PAD_INDEX,
            "call_tool_targets": [PAD_INDEX],
            "is_abstain": 1,
            "_sample_id": "abstain_1",
            "_v6_meta": {"v6_slice": "G3_hard_irrel"},
        },
        {
            "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "attention_mask": [1] * 8,
            "param_positions": [3],
            "call_param_index": [0],
            "n_calls": 1,
            "utt_starts": [5],
            "utt_ends": [7],
            "cand_starts": [[5, 6]],
            "cand_ends": [[5, 6]],
            "pos_indices": [[0]],
            "tool_positions": [1, 2],
            "tool_targets": 0,
            "call_tool_targets": [0],
            "is_abstain": 0,
            "_sample_id": "single_1",
        },
    ]
    (data_dir / "t2.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    enc = _StubEncoder(hidden_dim=32)
    model = LeanSpanCallModel(encoder=enc, head_dim=16, max_span_width=8, hidden_dim=32)
    trainer = LeanTrainer(model=model, config=cfg, device="cpu", use_amp=False)

    assert isinstance(trainer.loss_container, V6ContrastiveLossContainer)
    assert trainer.ema is not None

    # 3. load_rows must keep is_abstain=1 row when filter_empty_positives=True
    loaded = trainer.load_rows("t2", filter_empty_positives=True)
    assert len(loaded) == 4
    assert any(r.get("is_abstain") == 1 for r in loaded)

    # 4. Collate extracts _v6_min_pair_indices
    t_rows = trainer.tensorize_rows(loaded)
    collated = LeanBatchCollate()(t_rows)
    assert collated.get("_v6_min_pair_indices") == [(0, 1)]

    # 5. run_stage executes V6ContrastiveLossContainer, logs v6 metrics, and updates EMA
    trainer.train(stages=("T2",))
    run_dir = tmp_path / "out" / "v6_wiring_test_seed42"
    tlog = run_dir / "train_log.jsonl"
    assert tlog.is_file()
    train_events = [
        json.loads(line)
        for line in tlog.read_text().splitlines()
        if line.strip() and json.loads(line).get("event") == "train"
    ]
    assert train_events
    assert "v6_ramp_scale" in train_events[0]
    assert "v6_gate_margin" in train_events[0]
    assert "v6_min_pair" in train_events[0]

    # 6. save_checkpoint writes EMA model.pt, model_raw.pt, provenance.json, and resolve_config.json
    ckpt_dir = run_dir / "T2" / "checkpoints"
    assert (ckpt_dir / "model.pt").is_file()
    assert (ckpt_dir / "model_raw.pt").is_file()
    assert (ckpt_dir / "resolve_config.json").is_file()
    prov = json.loads((ckpt_dir / "provenance.json").read_text())
    assert prov["v6_contrastive_active"] is True
    assert prov["use_ema"] is True
    rc = json.loads((ckpt_dir / "resolve_config.json").read_text())
    assert rc["version"] == "v6"
    assert rc["backbone_name"] == "answerdotai/ModernBERT-large"

    # 7. _serialize_row preserves _v6_meta and _sample_id (while stripping other _ keys)
    from spancall.workflows.tensorize import _serialize_row

    ser = _serialize_row(
        {
            "input_ids": torch.tensor([1, 2]),
            "_v6_meta": {"pair_id": "mp_9"},
            "_sample_id": "s9",
            "_lean_converted": True,
            "_n_tool_candidates": 2,
        }
    )
    assert ser["_v6_meta"] == {"pair_id": "mp_9"}
    assert ser["_sample_id"] == "s9"
    assert "_lean_converted" not in ser
    assert "_n_tool_candidates" not in ser

    # 8. Paired make_batches respects max_tokens_per_batch without splitting a pair_id
    long_rows = [
        {"input_ids": torch.zeros(100, dtype=torch.long), "_v6_meta": {"pair_id": "p_long"}},
        {"input_ids": torch.zeros(100, dtype=torch.long), "_v6_meta": {"pair_id": "p_long"}},
        {"input_ids": torch.zeros(100, dtype=torch.long)},
        {"input_ids": torch.zeros(100, dtype=torch.long)},
    ]
    epoch_before = trainer._paired_sampler_epoch
    _ = list(trainer.make_batches(long_rows, batch_size=4, shuffle=True, rng=random.Random(0), max_tokens_per_batch=250))
    # Probe RNG must not mutate live epoch counter
    assert trainer._paired_sampler_epoch == epoch_before
    sub_batches = list(trainer.make_batches(long_rows, batch_size=4, shuffle=True, max_tokens_per_batch=250))
    assert len(sub_batches) >= 2
    assert any(
        sum(1 for r in b if (r.get("_v6_meta") or {}).get("pair_id") == "p_long") == 2
        for b in sub_batches
    )

    # 9. mask_synthetic_pointer=True loads from v6_t5gemma2_1b.yaml and masks H3 on synthetic rows
    t5_cfg = TrainingConfig.from_yaml("configs/v6_t5gemma2_1b.yaml")
    assert t5_cfg.v6_contrastive.mask_synthetic_pointer is True
    assert t5_cfg.v6_contrastive.replay_share == pytest.approx(0.50)
    assert t5_cfg.v6_contrastive.ema_decay == pytest.approx(0.99)
    assert t5_cfg.optimization.batch_size == 8
    assert t5_cfg.optimization.max_tokens_per_batch == 16384
    synth_batch = LeanBatchCollate()(
        [
            {"input_ids": torch.tensor([1, 2]), "_v6_meta": {"v6_slice": "G1_normal_pos"}},
            {"input_ids": torch.tensor([1, 2])},
        ]
    )
    assert synth_batch["_v6_synthetic_mask"].tolist() == [True, False]



