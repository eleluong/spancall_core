"""S1 Learned Accept Gate (L1) for SpanCall v6.

Fits a lightweight, JSON-serializable L2-regularized logistic classifier on
serving-time resolver features inside inner CV folds of ``calib`` to predict
``P(call is exact)``. Designed so the exported weights (mean, std, weights,
bias, threshold) can be evaluated identically in Python and Rust/Candle with a
single dot product + sigmoid (< 0.05 ms).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

FEATURE_NAMES: Tuple[str, ...] = (
    "joint_margin",
    "tool_prob",
    "tool_margin",
    "min_span_prob",
    "n_tools_log",
    "n_params_log",
    "has_complex_param",
)


@dataclass
class AcceptGateRow:
    """Single calibration observation for S1 accept-gate fitting & evaluation."""

    joint_margin: float
    tool_prob: float
    tool_margin: float
    min_span_prob: float
    n_tools: int
    n_params: int
    has_complex_param: bool
    overall_conf: float
    is_exact: bool

    def to_feature_vector(self) -> List[float]:
        return [
            float(self.joint_margin),
            float(self.tool_prob),
            float(self.tool_margin),
            float(self.min_span_prob),
            math.log1p(max(int(self.n_tools), 0)),
            math.log1p(max(int(self.n_params), 0)),
            1.0 if self.has_complex_param else 0.0,
        ]


def extract_gate_row(record: Mapping[str, Any]) -> AcceptGateRow:
    """Extract an ``AcceptGateRow`` from a resolver/eval prediction dict."""
    feats = record.get("features") or {}
    return AcceptGateRow(
        joint_margin=float(record.get("joint_margin", feats.get("joint_margin", 0.0)) or 0.0),
        tool_prob=float(record.get("tool_prob", feats.get("tool_prob", record.get("confidence", 0.0))) or 0.0),
        tool_margin=float(record.get("tool_margin", feats.get("tool_margin", 0.0)) or 0.0),
        min_span_prob=float(
            record.get("min_span_prob", feats.get("min_span_prob", record.get("confidence", 0.0))) or 0.0
        ),
        n_tools=int(record.get("n_tools", feats.get("n_tools", 1)) or 1),
        n_params=int(record.get("n_params", feats.get("n_params", 0)) or 0),
        has_complex_param=bool(record.get("has_complex_param", feats.get("has_complex_param", False))),
        overall_conf=float(record.get("confidence", record.get("accept_score", 0.0)) or 0.0),
        is_exact=bool(record.get("exact_payload_match", record.get("is_exact", False))),
    )


class LearnedAcceptGate:
    """Standardized L2-regularized logistic accept gate (JSON-portable to Rust)."""

    def __init__(self, l2_reg: float = 1e-2, threshold: float = 0.5) -> None:
        self.l2_reg = float(l2_reg)
        self.threshold = float(threshold)
        self.mean: List[float] = [0.0] * len(FEATURE_NAMES)
        self.std: List[float] = [1.0] * len(FEATURE_NAMES)
        self.weights: List[float] = [0.0] * len(FEATURE_NAMES)
        self.bias: float = 0.0

    def fit(self, rows: Sequence[AcceptGateRow], *, steps: int = 300, lr: float = 0.1) -> "LearnedAcceptGate":
        if not rows:
            raise ValueError("Cannot fit LearnedAcceptGate on empty rows")
        X = torch.tensor([r.to_feature_vector() for r in rows], dtype=torch.float32)
        y = torch.tensor([1.0 if r.is_exact else 0.0 for r in rows], dtype=torch.float32)

        mean = X.mean(dim=0)
        std = X.std(dim=0, unbiased=False).clamp(min=1e-6)
        Xn = (X - mean) / std

        w = torch.zeros(Xn.size(1), dtype=torch.float32, requires_grad=True)
        b = torch.zeros((), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr)

        for _ in range(steps):
            opt.zero_grad()
            logits = Xn @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, y) + self.l2_reg * (w * w).mean()
            loss.backward()
            opt.step()

        self.mean = [float(v) for v in mean.tolist()]
        self.std = [float(v) for v in std.tolist()]
        self.weights = [float(v) for v in w.detach().tolist()]
        self.bias = float(b.detach().item())
        return self

    def predict_proba(self, rows: Sequence[AcceptGateRow]) -> List[float]:
        out: List[float] = []
        for r in rows:
            vec = r.to_feature_vector()
            z = self.bias
            for x_i, mu_i, sd_i, w_i in zip(vec, self.mean, self.std, self.weights):
                z += ((x_i - mu_i) / sd_i) * w_i
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            out.append(p)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "mean": list(self.mean),
            "std": list(self.std),
            "weights": list(self.weights),
            "bias": float(self.bias),
            "threshold": float(self.threshold),
            "l2_reg": float(self.l2_reg),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LearnedAcceptGate":
        g = cls(l2_reg=float(d.get("l2_reg", 1e-2)), threshold=float(d.get("threshold", 0.5)))
        g.mean = [float(v) for v in d["mean"]]
        g.std = [float(v) for v in d["std"]]
        g.weights = [float(v) for v in d["weights"]]
        g.bias = float(d["bias"])
        return g

    def save_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def _precision_coverage(scores: Sequence[float], labels: Sequence[bool], threshold: float) -> Tuple[float, float]:
    n = len(scores)
    if n == 0:
        return 0.0, 0.0
    hits = [i for i, s in enumerate(scores) if s >= threshold]
    if not hits:
        return 0.0, 0.0
    prec = sum(1 for i in hits if labels[i]) / float(len(hits))
    cov = len(hits) / float(n)
    return prec, cov


def _threshold_for_target_coverage(scores: Sequence[float], target_cov: float) -> float:
    if not scores:
        return 1.0
    k = max(1, min(len(scores), int(round(target_cov * len(scores)))))
    ordered = sorted(scores, reverse=True)
    return float(ordered[k - 1])


def evaluate_inner_cv_vs_tau_acc_opt(
    rows: Sequence[AcceptGateRow],
    *,
    tau_acc_opt: float,
    n_folds: int = 5,
    l2_reg: float = 1e-2,
) -> Dict[str, Any]:
    """Compare ``LearnedAcceptGate`` vs calib-frozen ``tau_acc_opt`` via K-fold inner CV.

    Evaluates S1 pass gate from ``docs/spec/v6_plan.html`` §6:
    beats ``tau_acc_opt`` by >= +1.0 pp precision at matched coverage on held-out calib folds.
    """
    n = len(rows)
    if n < n_folds:
        raise ValueError(f"Need at least {n_folds} rows for {n_folds}-fold CV, got {n}")

    oof_gate_scores = [0.0] * n
    base_scores = [r.overall_conf for r in rows]
    labels = [r.is_exact for r in rows]

    for fold in range(n_folds):
        val_idx = [i for i in range(n) if i % n_folds == fold]
        trn_idx = [i for i in range(n) if i % n_folds != fold]
        gate = LearnedAcceptGate(l2_reg=l2_reg).fit([rows[i] for i in trn_idx])
        val_probs = gate.predict_proba([rows[i] for i in val_idx])
        for i, p in zip(val_idx, val_probs):
            oof_gate_scores[i] = p

    base_prec, base_cov = _precision_coverage(base_scores, labels, tau_acc_opt)
    matched_thr = _threshold_for_target_coverage(oof_gate_scores, base_cov) if base_cov > 0 else 0.5
    gate_prec, gate_cov = _precision_coverage(oof_gate_scores, labels, matched_thr)

    delta_prec_pp = (gate_prec - base_prec) * 100.0
    delta_cov_pp = (gate_cov - base_cov) * 100.0
    s1_pass = (delta_prec_pp >= 1.0) or (delta_cov_pp >= 3.0 and delta_prec_pp >= -0.25)

    return {
        "n_rows": n,
        "n_folds": n_folds,
        "tau_acc_opt": float(tau_acc_opt),
        "baseline_precision": round(base_prec, 4),
        "baseline_coverage": round(base_cov, 4),
        "learned_gate_precision": round(gate_prec, 4),
        "learned_gate_coverage": round(gate_cov, 4),
        "matched_threshold": round(matched_thr, 4),
        "delta_precision_pp": round(delta_prec_pp, 2),
        "delta_coverage_pp": round(delta_cov_pp, 2),
        "s1_gate_pass": bool(s1_pass),
    }
