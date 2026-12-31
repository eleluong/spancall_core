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
