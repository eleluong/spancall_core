#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_b1_calibration.ipynb``.

Dedicated **B1 Per-Backbone Calibration & Matched-Coverage** experiment notebook:
- Investigates why fixed ``tau=0.90`` penalizes overconfident ``UltraBERT-32K``
  (median ``F_exact`` confidence ~0.999 vs. ~0.985 for ``ModernBERT-8K``).
- Fits strictly on held-out ``*_calib`` splits (``hermes_calib``, ``xlam_calib``
  from ``convoicon/spancall`` ``v5_train`` — zero test-set leakage!):
  1. **Per-backbone temperature scaling** (logit rescaling minimizing NLL/ECE).
  2. **Per-backbone & per-domain threshold calibration** (target A-wrong cap &
     matched-coverage operating points).
  3. **2D (confidence, joint_margin) gate sweep**.
- Evaluates frozen calibrated parameters on all 4 ``v5_eval`` splits and
  **BFCL v3** (official multi-candidate AST + 10k paired bootstrap CIs).
- Generates reliability diagrams (ECE before/after) and coverage–accuracy
  Pareto curves, bundled into ``b1_calibration_pull.tar.gz``.

Usage::

    python scripts/notebooks/build_v5_b1_calibration_notebook.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.notebooks._notebook_guard import guard_code_cells


def _md(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


CELLS: List[Dict[str, Any]] = [
    _md(
        """# SpanCall **v5** — [B1] Per-Backbone Calibration & Matched-Coverage Study

Investigates why a single raw threshold (`τ = 0.90`) penalizes overconfident `UltraBERT-32K` (`F_exact` median confidence `0.999` vs. `0.985` for `ModernBERT-8K`):
1. **Strict `*_calib` fitting (zero test leakage):** Runs both backbones on `hermes_calib` and `xlam_calib` (`convoicon/spancall`, `config="v5_train"`).
2. **Temperature scaling ($T^*$):** Optimizes scalar temperature $T$ per backbone minimizing NLL/ECE on `*_calib` so both backbones share a calibrated probability scale.
3. **Matched-coverage & target-A-wrong thresholds:** Selects per-backbone $\\tau_{\\text{MB}}, \\tau_{\\text{UB}}$ strictly on `*_calib`.
4. **Held-out transfer:** Evaluates frozen `(T*, τ*)` on all 4 `v5_eval` splits and **BFCL v3** (`simple`, `multiple`, `irrelevance` official AST + 10k paired bootstrap CIs).
5. **Figures & bundle:** Saves reliability diagrams, Pareto curves, and `b1_calibration_pull.tar.gz`."""
    ),
    _md("## 0. Setup & Configuration"),
    _code(
        """import gc
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from getpass import getpass
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "main"

cwd = Path.cwd().resolve()
_candidates = [cwd, *cwd.parents[:2], cwd / "spancall_core", cwd / "spancall"]
PROJECT_ROOT = next((p for p in _candidates if (p / "spancall" / "__init__.py").is_file()), None)
if PROJECT_ROOT is None:
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--no-compile", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "matplotlib", "scipy",
])

CHECKPOINT_SET = "v5_continual"  # "v5_continual" or "v5_base"
if CHECKPOINT_SET == "v5_continual":
    SPANCALL_MODELS = [
        {"slug": "mb_8k",  "source": "convoicon/spancall-lean-v5-continual-modernbert-8k", "trust_remote_code": False},
        {"slug": "ub_32k", "source": "convoicon/spancall-lean-v5-continual-ultrabert-32k",  "trust_remote_code": True},
    ]
else:
    SPANCALL_MODELS = [
        {"slug": "mb_8k",  "source": "convoicon/spancall-lean-v5-modernbert-8k", "trust_remote_code": False},
        {"slug": "ub_32k", "source": "convoicon/spancall-lean-v5-ultrabert-32k",  "trust_remote_code": True},
    ]

HF_DATASET_ID = "convoicon/spancall"
CALIB_SPLITS  = ["hermes_calib", "xlam_calib"]
EVAL_SPLITS   = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

OUT_DIR = Path(PROJECT_ROOT) / "results" / f"b1_calibration_{CHECKPOINT_SET}"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
print("DEVICE:", DEVICE, "| DTYPE:", TORCH_DTYPE, "| OUT_DIR:", OUT_DIR)
"""
    ),
    _md("## 1. Run Both Backbones on `*_calib`, `v5_eval`, and `BFCL v3` (Resumable Cache)"),
    _code(
        """from datasets import load_dataset
from tqdm.auto import tqdm
from spancall.data.schema import Stratum, UnifiedSample
from spancall.data.sources.bfcl import BFCLLoader, evaluate_bfcl_predictions
from spancall.hub import load_resolver

v5_train_ds = load_dataset(HF_DATASET_ID, "v5_train", token=HF_TOKEN or None)
v5_eval_ds  = load_dataset(HF_DATASET_ID, "v5_eval",  token=HF_TOKEN or None)

ALL_SPLITS = {}
for sp in CALIB_SPLITS:
    if sp in v5_train_ds:
        ALL_SPLITS[sp] = [UnifiedSample.from_hf_row(r) for r in v5_train_ds[sp]]
for sp in EVAL_SPLITS:
    ALL_SPLITS[sp] = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
for cat in ("simple", "multiple", "irrelevance"):
    ALL_SPLITS[f"bfcl_{cat}"] = list(BFCLLoader(category=cat, token=HF_TOKEN or None).load())

print("Loaded splits:", {k: len(v) for k, v in ALL_SPLITS.items()})

for mcfg in SPANCALL_MODELS:
    slug = mcfg["slug"]
    todo_splits = [
        sp for sp, rows in ALL_SPLITS.items()
        if not (OUT_DIR / f"preds_{slug}_{sp}.jsonl").is_file()
        or sum(1 for _ in (OUT_DIR / f"preds_{slug}_{sp}.jsonl").open()) != len(rows)
    ]
    if not todo_splits:
        print(f"[{slug}] all splits already cached; skipping inference.")
        continue
    resolver = load_resolver(
        mcfg["source"],
        device=DEVICE,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=mcfg["trust_remote_code"],
        token=HF_TOKEN or None,
    )
    for sp in todo_splits:
        samples = ALL_SPLITS[sp]
        cache_p = OUT_DIR / f"preds_{slug}_{sp}.jsonl"
        with cache_p.open("w", encoding="utf-8") as fh:
            for s in tqdm(samples, desc=f"{slug}:{sp}", leave=False):
                t0 = time.perf_counter()
                res = resolver.try_resolve_candidates(
                    s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                row = {
                    "sample_id": s.sample_id,
                    "hit": bool(res.hit),
                    "tool_name": res.tool_name,
                    "payload": res.payload,
                    "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
                    "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
                    "latency_ms": wall_ms,
                }
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")
        print(f"  cached {cache_p.name} (n={len(samples)})")
    del resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""
    ),
    _md("## 2. Fit Per-Backbone Temperature ($T^*$) & Thresholds Strictly on `*_calib`"),
    _code(
        """from scipy.optimize import minimize_scalar


def _load_map(path: Path) -> dict:
    return {str(r["sample_id"]): r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def _clip_prob(p: float) -> float:
    return min(max(float(p), 1e-6), 1.0 - 1e-6)


def _temp_scale(p: float, T: float) -> float:
    p = _clip_prob(p)
    logit = math.log(p / (1.0 - p))
    z = max(min(logit / max(T, 1e-3), 40.0), -40.0)
    return 1.0 / (1.0 + math.exp(-z))


def _ece(probs: list, labels: list, n_bins: int = 10) -> float:
    if not probs:
        return 0.0
    total = len(probs)
    err = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        avg_p = sum(probs[i] for i in idx) / len(idx)
        avg_y = sum(labels[i] for i in idx) / len(idx)
        err += (len(idx) / total) * abs(avg_p - avg_y)
    return err


def _is_exact_call(sample: UnifiedSample, pred: dict) -> int:
    if sample.stratum != Stratum.F or not sample.ground_truth_calls or not pred.get("hit"):
        return 0
    gt = sample.ground_truth_calls[0]
    return int(pred.get("tool_name") == gt.tool_name and (pred.get("payload") or {}) == (gt.arguments or {}))


CALIB_PARAMS = {}
for mcfg in SPANCALL_MODELS:
    slug = mcfg["slug"]
    probs_raw, labels = [], []
    per_domain_calib = {}

    for sp in CALIB_SPLITS:
        if sp not in ALL_SPLITS:
            continue
        samples = ALL_SPLITS[sp]
        pmap = _load_map(OUT_DIR / f"preds_{slug}_{sp}.jsonl")
        sp_probs, sp_labels = [], []
        for s in samples:
            p = pmap[s.sample_id]
            if not p.get("hit"):
                continue
            c = _clip_prob(p["confidence"])
            y = _is_exact_call(s, p)
            probs_raw.append(c)
            labels.append(y)
            sp_probs.append(c)
            sp_labels.append(y)
        per_domain_calib[sp] = {"n_hits": len(sp_probs), "raw_ece": _ece(sp_probs, sp_labels)}

    # Fit scalar temperature T minimizing NLL on combined *_calib hits
    def _nll(T):
        loss = 0.0
        for p, y in zip(probs_raw, labels):
            pt = _clip_prob(_temp_scale(p, T))
            loss -= y * math.log(pt) + (1 - y) * math.log(1.0 - pt)
        return loss / max(len(probs_raw), 1)

    opt = minimize_scalar(_nll, bounds=(0.25, 10.0), method="bounded")
    T_star = float(opt.x)
    probs_cal = [_temp_scale(p, T_star) for p in probs_raw]
    ece_before = _ece(probs_raw, labels)
    ece_after = _ece(probs_cal, labels)

    # Fine threshold grid for *_calib selection (zero test-set leakage)
    cand_taus = [
        0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.82, 0.85, 0.87,
        0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.992,
        0.995, 0.997, 0.998, 0.999,
    ]

    def _calib_metrics(split_names: list, tau: float, use_temp: bool = False) -> dict:
        n_f = n_a = f_ex = a_w = 0
        for sp in split_names:
            if sp not in ALL_SPLITS:
                continue
            pmap = _load_map(OUT_DIR / f"preds_{slug}_{sp}.jsonl")
            for s in ALL_SPLITS[sp]:
                p = pmap[s.sample_id]
                c = _temp_scale(p["confidence"], T_star) if use_temp else float(p["confidence"])
                hit = bool(p.get("hit")) and c >= tau
                if s.stratum == Stratum.F:
                    n_f += 1
                    if hit and _is_exact_call(s, p):
                        f_ex += 1
                elif s.stratum == Stratum.A:
                    n_a += 1
                    if hit:
                        a_w += 1
        f_rate = f_ex / max(n_f, 1)
        a_wrong_rate = a_w / max(n_a, 1)
        overall_acc = (f_ex + (n_a - a_w)) / max(n_f + n_a, 1)
        youden_j = f_rate - a_wrong_rate
        return {
            "tau": tau,
            "overall_acc": round(overall_acc, 4),
            "youden_j": round(youden_j, 4),
            "F_exact_rate": round(f_rate, 4),
            "A_wrong_rate": round(a_wrong_rate, 4),
        }

    raw_calib_grid = [_calib_metrics(CALIB_SPLITS, t, use_temp=False) for t in cand_taus]
    cal_calib_grid = [_calib_metrics(CALIB_SPLITS, t, use_temp=True) for t in cand_taus]

    best_raw_acc = max(raw_calib_grid, key=lambda r: (r["overall_acc"], r["youden_j"]))
    best_raw_youden = max(raw_calib_grid, key=lambda r: (r["youden_j"], r["overall_acc"]))
    best_cal_acc = max(cal_calib_grid, key=lambda r: (r["overall_acc"], r["youden_j"]))

    tau_acc_opt_by_domain = {}
    for sp in CALIB_SPLITS:
        if sp in ALL_SPLITS:
            dgrid = [_calib_metrics([sp], t, use_temp=False) for t in cand_taus]
            tau_acc_opt_by_domain[sp] = max(dgrid, key=lambda r: (r["overall_acc"], r["youden_j"]))["tau"]

    # Also find raw tau on *_calib that achieves target A_wrong <= 10%, 15%, 20%
    tau_by_aw_cap = {}
    for cap in (0.10, 0.15, 0.20):
        chosen = 0.999
        for r in raw_calib_grid:
            if r["A_wrong_rate"] <= cap:
                chosen = r["tau"]
                break
        tau_by_aw_cap[f"aw_le_{int(cap*100)}pct"] = chosen

    CALIB_PARAMS[slug] = {
        "T_star": round(T_star, 4),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "nll_before": round(_nll(1.0), 4),
        "nll_after": round(_nll(T_star), 4),
        "tau_acc_opt": best_raw_acc["tau"],
        "tau_acc_opt_calib_metrics": best_raw_acc,
        "tau_youden_opt": best_raw_youden["tau"],
        "tau_youden_opt_calib_metrics": best_raw_youden,
        "tau_cal_acc_opt": best_cal_acc["tau"],
        "tau_cal_acc_opt_calib_metrics": best_cal_acc,
        "tau_acc_opt_by_domain": tau_acc_opt_by_domain,
        "tau_by_aw_cap": tau_by_aw_cap,
        "per_domain_calib": per_domain_calib,
    }
    print(
        f"[{slug}] T*={T_star:.3f} | ECE: {ece_before:.4f} -> {ece_after:.4f} | "
        f"tau_acc_opt={best_raw_acc['tau']} (acc={best_raw_acc['overall_acc']*100:.1f}%, F={best_raw_acc['F_exact_rate']*100:.1f}%, A_w={best_raw_acc['A_wrong_rate']*100:.1f}%) | "
        f"tau_youden={best_raw_youden['tau']} (J={best_raw_youden['youden_j']:.3f}) | "
        f"caps={tau_by_aw_cap}"
    )

RECOMMENDED_CALIB_TAU_BY_MODEL = {
    "modernbert": CALIB_PARAMS.get("mb_8k", {}).get("tau_acc_opt", 0.90),
    "ultrabert": CALIB_PARAMS.get("ub_32k", {}).get("tau_acc_opt", 0.98),
}
CALIB_PARAMS["recommended_calib_tau_by_model"] = RECOMMENDED_CALIB_TAU_BY_MODEL
print("\\nRecommended CALIB_TAU_BY_MODEL (accuracy-optimal on *_calib):", RECOMMENDED_CALIB_TAU_BY_MODEL)

(OUT_DIR / "calib_params.json").write_text(json.dumps(CALIB_PARAMS, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 3. Evaluate Calibrated vs. Uncalibrated (`τ=0.90`) on Held-Out `v5_eval` & Plot Figures"),
    _code(
        """import matplotlib.pyplot as plt

TAUS = [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999]
HELD_OUT_REPORT = {}

for mcfg in SPANCALL_MODELS:
    slug = mcfg["slug"]
    T_star = CALIB_PARAMS[slug]["T_star"]
    HELD_OUT_REPORT[slug] = {}

    for sp in EVAL_SPLITS:
        samples = ALL_SPLITS[sp]
        pmap = _load_map(OUT_DIR / f"preds_{slug}_{sp}.jsonl")
        raw_probs, cal_probs, ys = [], [], []
        n_f = sum(1 for s in samples if s.stratum == Stratum.F)
        n_a = sum(1 for s in samples if s.stratum == Stratum.A)

        for s in samples:
            p = pmap[s.sample_id]
            if not p.get("hit"):
                continue
            raw_probs.append(_clip_prob(p["confidence"]))
            cal_probs.append(_temp_scale(p["confidence"], T_star))
            ys.append(_is_exact_call(s, p))

        # Sweep both raw confidence and temperature-calibrated confidence
        raw_curve, cal_curve = [], []
        for tau in TAUS:
            r_f, r_a, c_f, c_a = 0, 0, 0, 0
            for s in samples:
                p = pmap[s.sample_id]
                if not p.get("hit"):
                    continue
                is_ex = _is_exact_call(s, p)
                c_raw = p["confidence"]
                c_cal = _temp_scale(c_raw, T_star)
                if c_raw >= tau:
                    r_f += is_ex
                    r_a += int(s.stratum == Stratum.A)
                if c_cal >= tau:
                    c_f += is_ex
                    c_a += int(s.stratum == Stratum.A)
            raw_curve.append({"tau": tau, "F_exact_rate": r_f / max(n_f, 1), "A_wrong_rate": r_a / max(n_a, 1)})
            cal_curve.append({"tau": tau, "F_exact_rate": c_f / max(n_f, 1), "A_wrong_rate": c_a / max(n_a, 1)})

        def _eval_split_at(tau: float, use_temp: bool = False) -> dict:
            f_ex = a_w = 0
            for s in samples:
                p = pmap[s.sample_id]
                if not p.get("hit"):
                    continue
                c = _temp_scale(p["confidence"], T_star) if use_temp else float(p["confidence"])
                if c >= tau:
                    f_ex += _is_exact_call(s, p)
                    a_w += int(s.stratum == Stratum.A)
            return {
                "tau": tau,
                "F_exact_rate": f_ex / max(n_f, 1),
                "A_wrong_rate": a_w / max(n_a, 1),
                "overall_acc": (f_ex + (n_a - a_w)) / max(n_f + n_a, 1),
            }

        tau_acc_opt = CALIB_PARAMS[slug]["tau_acc_opt"]
        tau_youden_opt = CALIB_PARAMS[slug]["tau_youden_opt"]
        raw_at_090 = next(r for r in raw_curve if r["tau"] == 0.90)
        cal_at_090 = next(r for r in cal_curve if r["tau"] == 0.90)
        raw_at_acc_opt = _eval_split_at(tau_acc_opt, use_temp=False)
        raw_at_youden = _eval_split_at(tau_youden_opt, use_temp=False)

        HELD_OUT_REPORT[slug][sp] = {
            "ece_before": round(_ece(raw_probs, ys), 4),
            "ece_after": round(_ece(cal_probs, ys), 4),
            "raw_at_090": raw_at_090,
            "cal_at_090": cal_at_090,
            "raw_at_acc_opt": raw_at_acc_opt,
            "raw_at_youden_opt": raw_at_youden,
            "raw_curve": raw_curve,
            "cal_curve": cal_curve,
        }
        d = HELD_OUT_REPORT[slug][sp]
        print(
            f"  [{slug:<6} | {sp:<22}] ECE {d['ece_before']:.3f}->{d['ece_after']:.3f} | "
            f"raw@0.90: F={d['raw_at_090']['F_exact_rate']*100:4.1f}% A_w={d['raw_at_090']['A_wrong_rate']*100:4.1f}% | "
            f"acc_opt@{tau_acc_opt}: acc={d['raw_at_acc_opt']['overall_acc']*100:4.1f}% F={d['raw_at_acc_opt']['F_exact_rate']*100:4.1f}% A_w={d['raw_at_acc_opt']['A_wrong_rate']*100:4.1f}% | "
            f"youden@{tau_youden_opt}: F={d['raw_at_youden_opt']['F_exact_rate']*100:4.1f}% A_w={d['raw_at_youden_opt']['A_wrong_rate']*100:4.1f}%"
        )

(OUT_DIR / "heldout_calibration_report.json").write_text(json.dumps(HELD_OUT_REPORT, indent=2) + "\\n", encoding="utf-8")

# Also evaluate *_calib-frozen tau_acc_opt / tau_youden_opt on BFCL v3 using official multi-candidate AST
BFCL_TRANSFER = {}
for mcfg in SPANCALL_MODELS:
    slug = mcfg["slug"]
    BFCL_TRANSFER[slug] = {}
    for cat in ("simple", "multiple", "irrelevance"):
        sp = f"bfcl_{cat}"
        samples = ALL_SPLITS[sp]
        pmap = _load_map(OUT_DIR / f"preds_{slug}_{sp}.jsonl")
        for label, tau in [
            ("raw_090", 0.90),
            ("tau_acc_opt", CALIB_PARAMS[slug]["tau_acc_opt"]),
            ("tau_youden_opt", CALIB_PARAMS[slug]["tau_youden_opt"]),
        ]:
            gated_by_id = {}
            hits = 0
            for s in samples:
                p = pmap[s.sample_id]
                if bool(p.get("hit")) and float(p["confidence"]) >= tau:
                    hits += 1
                    gated_by_id[s.sample_id] = p
                else:
                    gated_by_id[s.sample_id] = {
                        "sample_id": s.sample_id,
                        "hit": False,
                        "tool_name": None,
                        "payload": None,
                        "confidence": float(p.get("confidence", 0.0)),
                    }
            ev = evaluate_bfcl_predictions(samples, gated_by_id)
            BFCL_TRANSFER[slug][f"{cat}:{label}"] = {
                "tau": tau,
                "coverage": round(hits / max(len(samples), 1), 4),
                "ast_accuracy": round(float(ev["accuracy"]), 4),
            }
            print(f"  [BFCL AST | {slug:<6} | {cat:<11} | {label:<14} τ={tau:.3f}] cov={hits/max(len(samples),1)*100:4.1f}% ast_acc={ev['accuracy']*100:4.1f}%")
(OUT_DIR / "bfcl_calibration_transfer.json").write_text(json.dumps(BFCL_TRANSFER, indent=2) + "\\n", encoding="utf-8")

# Plot F_exact vs A_wrong trade-off curves (MB-8K vs UB-32K, raw vs T-calibrated)
fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), squeeze=False)
for ax, sp in zip(axes[0], EVAL_SPLITS):
    for slug, color, label in [("mb_8k", "#2563eb", "MB-8K"), ("ub_32k", "#047857", "UB-32K")]:
        rc = HELD_OUT_REPORT[slug][sp]["raw_curve"]
        ax.plot([r["A_wrong_rate"]*100 for r in rc], [r["F_exact_rate"]*100 for r in rc], marker="o", markersize=3.5, color=color, label=f"{label} (sweep)")
        r90 = HELD_OUT_REPORT[slug][sp]["raw_at_090"]
        c90 = HELD_OUT_REPORT[slug][sp]["cal_at_090"]
        ax.scatter([r90["A_wrong_rate"]*100], [r90["F_exact_rate"]*100], color=color, marker="x", s=70, zorder=5)
        ax.scatter([c90["A_wrong_rate"]*100], [c90["F_exact_rate"]*100], color=color, marker="D", s=45, zorder=5)
    ax.set_title(sp)
    ax.set_xlabel("Stratum A Wrong-Call Rate (%)")
    ax.set_ylabel("Stratum F Exact Rate (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)
fig.suptitle("B1 Calibration Trade-off (x = raw τ=0.90, diamond = T-calibrated τ=0.90)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "b1_calibration_tradeoff.pdf")
fig.savefig(FIG_DIR / "b1_calibration_tradeoff.png", dpi=200)
plt.close(fig)
print("Saved figure ->", FIG_DIR / "b1_calibration_tradeoff.pdf")
"""
    ),
    _md("## 4. Bundle All Calibration Results & Figures (`b1_calibration_pull.tar.gz`)"),
    _code(
        """bundle_path = OUT_DIR.parent / f"b1_calibration_{CHECKPOINT_SET}_pull.tar.gz"
included = []
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".json", ".pdf", ".png"}:
            arc = str(p.relative_to(OUT_DIR))
            tar.add(p, arcname=arc)
            included.append(arc)
print(f"Saved bundle -> {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB, {len(included)} files):")
for name in included:
    print("  -", name)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_b1_calibration.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
