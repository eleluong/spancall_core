#!/usr/bin/env python3
"""Local end-to-end v6 test run on the real 1K offline synthetic pilot.

Verifies without needing a GPU:
1. ``v6_synthetic_manifest.json`` integrity & SHA-256 checksums.
2. Loading all 890 ``v6_synth_train.jsonl`` + 50 ``v6_synth_dev_audit.jsonl`` rows
   into ``UnifiedSample`` objects.
3. ``PairedMicroBatchSampler`` (``batch_size=4``) co-batching 100% of ``pair_id``
   minimal pairs from ``G4_decision_hard_neg`` into the same micro-batch.
4. Forward + backward + ``V6ContrastiveLossContainer`` (with ``LambdaRampSchedule``
   and ``ModelEMA``) on a real ``LeanSpanCallModel`` (mock lightweight encoder
   with identical head shapes) over batches drawn from the pilot sampler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, List

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spancall.data.schema import Stratum, UnifiedSample
from spancall.lean.model import LeanSpanCallModel
from spancall.model.encoder import BaseEncoder
from spancall.v6.losses import (
    ModelEMA,
    V6ContrastiveLossConfig,
    V6ContrastiveLossContainer,
)
from spancall.v6.sampler import PairedMicroBatchSampler


class _TinyEncoder(BaseEncoder, nn.Module):
    """Lightweight BaseEncoder stub for fast CPU/MPS v6 pipeline verification."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # pragma: no cover
        return self.proj(torch.randn(input_ids.size(0), input_ids.size(1), self.hidden_dim))

    def add_marker_tokens(self, tokens):  # pragma: no cover
        return 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_smoke_test(pilot_dir: Path, steps: int = 10) -> Dict[str, object]:
    manifest_path = pilot_dir / "v6_synthetic_manifest.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["spec_version"] == "v6_synthetic"
    assert manifest["contamination_gate"]["status"] == "PASS"

    # 1. Verify SHA-256 of every listed file
    for key, finfo in manifest["files"].items():
        fpath = pilot_dir / finfo["path"]
        assert fpath.is_file(), f"Missing file {fpath}"
        assert _sha256(fpath) == finfo["sha256"], f"SHA-256 mismatch for {key}"

    # 2. Load train & audit UnifiedSamples
    train_rows = [
        UnifiedSample.from_dict(json.loads(line))
        for line in (pilot_dir / "v6_synth_train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    audit_rows = [
        UnifiedSample.from_dict(json.loads(line))
        for line in (pilot_dir / "v6_synth_dev_audit.jsonl").read_text().splitlines()
        if line.strip()
    ]

    # 3. Verify PairedMicroBatchSampler keeps 100% of pair_id minimal pairs together at batch_size=4
    sampler = PairedMicroBatchSampler(train_rows, batch_size=4, seed=42)
    batches = list(sampler)
    pair_groups: Dict[str, List[int]] = {}
    for idx, s in enumerate(train_rows):
        pid = s.metadata.get("pair_id")
        if pid:
            pair_groups.setdefault(str(pid), []).append(idx)

    paired_together = 0
    for pid, idxs in pair_groups.items():
        if len(idxs) == 2 and any(idxs[0] in b and idxs[1] in b for b in batches):
            paired_together += 1
    assert paired_together == len(pair_groups), (
        f"Only {paired_together}/{len(pair_groups)} pair_id pairs were co-batched!"
    )

    # 4. Run real LeanSpanCallModel + V6ContrastiveLossContainer + ModelEMA steps
    torch.manual_seed(42)
    d = 64
    enc = _TinyEncoder(hidden_dim=d)
    model = LeanSpanCallModel(encoder=enc, head_dim=32, max_span_width=16, hidden_dim=d)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_cfg = V6ContrastiveLossConfig(
        lambda_pointer=1.5,
        lambda_tool=1.0,
        lambda_gate_margin=0.5,
        lambda_min_pair=0.5,
        lambda_sym_slot=0.25,
        ramp_fraction=0.2,
    )
    loss_fn = V6ContrastiveLossContainer(loss_cfg, total_steps=steps)

    losses: List[float] = []
    for step_idx, batch_idxs in enumerate(batches[:steps]):
        batch_samples = [train_rows[i] for i in batch_idxs]
        B = len(batch_samples)
        T = max(2, max(len(s.tools) for s in batch_samples))
        K, L, C = 2, 16, 4

        h_tools = enc(torch.randn(B, T, d))
        h_cls = enc(torch.randn(B, d))
        h_params = enc(torch.randn(B, K, d))
        h_seq = enc(torch.randn(B, L, d))

        tool_logits = model.tool_head(h_tools, h_cls)
        cand_starts = torch.tensor([[[1, 3, 5, 7], [1, 3, 5, 7]]] * B, dtype=torch.long)
        cand_ends = torch.tensor([[[2, 4, 6, 8], [2, 4, 6, 8]]] * B, dtype=torch.long)
        ptr_out = model.pointer_head(
            h_params,
            h_seq,
            candidate_masks={"starts": cand_starts, "ends": cand_ends},
        )

        # Build targets matching real batch strata & pair_id links
        tool_targets = torch.full((B,), -1, dtype=torch.long)
        abstain_mask = torch.zeros(B, dtype=torch.bool)
        for bi, s in enumerate(batch_samples):
            if s.stratum == Stratum.A or not s.ground_truth_calls:
                abstain_mask[bi] = True
            else:
                gt_name = s.ground_truth_calls[0].tool_name
                t_idx = next((ti for ti, td in enumerate(s.tools) if td.name == gt_name), 0)
                tool_targets[bi] = t_idx

        min_pairs = []
        seen_pid: Dict[str, int] = {}
        for bi, s in enumerate(batch_samples):
            pid = s.metadata.get("pair_id")
            if pid:
                if str(pid) in seen_pid:
                    min_pairs.append((seen_pid[str(pid)], bi))
                else:
                    seen_pid[str(pid)] = bi

        preds = {
            "tool_logits": tool_logits,
            "cls_embedding": h_cls,
            "start_logits": ptr_out["start_logits"],
            "end_logits": ptr_out["end_logits"],
            "span_logits": ptr_out["span_logits"],
        }
        targets = {
            "tool_targets": tool_targets,
            "pointer_positives": torch.tensor([[[0, -1], [1, -1]]] * B, dtype=torch.long),
            "pointer_mask": torch.ones(B, K),
            "cand_starts": cand_starts,
            "cand_ends": cand_ends,
            "slot_type_ids": torch.tensor([[0, 0]] * B, dtype=torch.long),
            "callable_mask": ~abstain_mask,
            "abstain_mask": abstain_mask,
            "min_pair_indices": min_pairs,
        }

        opt.zero_grad()
        out = loss_fn(preds, targets, step=step_idx + 1, width_bias=model.pointer_head.width_bias)
        out["loss"].backward()
        opt.step()
        ema.update(model)
        val = float(out["loss"].detach().item())
        assert torch.isfinite(out["loss"]), f"Non-finite loss at step {step_idx}"
        losses.append(round(val, 4))

    return {
        "status": "PASS",
        "train_rows": len(train_rows),
        "audit_rows": len(audit_rows),
        "total_batches": len(batches),
        "minimal_pairs_co_batched": f"{paired_together}/{len(pair_groups)}",
        "steps_run": len(losses),
        "first_loss": losses[0],
        "last_loss": losses[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SpanCall v6 local smoke test on 1K pilot")
    parser.add_argument("--pilot-dir", default="data/v6_synthetic_pilot")
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    res = run_smoke_test(Path(args.pilot_dir), steps=args.steps)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
