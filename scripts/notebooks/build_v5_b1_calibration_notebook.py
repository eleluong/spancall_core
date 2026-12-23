#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_b1_calibration.ipynb``.

Dedicated **B1 Per-Backbone Calibration & Matched-Coverage** experiment notebook
for **all 4 SpanCall v5 models** (``v5_base`` MB-8K & UB-32K + ``v5_continual``
MB-8K & UB-32K) under an identical zero-leakage ``*_calib`` protocol:

- Investigates why fixed ``tau=0.90`` penalizes overconfident ``UltraBERT-32K``
  (median ``F_exact`` confidence ~0.999 vs. ~0.985 for ``ModernBERT-8K``), and
  ensures both ``v5_base`` and ``v5_continual`` get their own dedicated
  ``results/b1_calibration_{v5_base|v5_continual}/calib_params.json`` without
  cross-fallback.
- Fits strictly on held-out ``*_calib`` splits (``hermes_calib``, ``xlam_calib``
  from ``convoicon/spancall`` ``v5_train`` — zero test-set leakage!) using
  **50/50 macro-averaged domain weighting** (preventing ``xlam_calib``'s 3x
  sample count from drowning out ``hermes_calib``):
  1. **Per-backbone temperature scaling** (logit rescaling minimizing NLL/ECE).
  2. **Per-backbone & per-domain threshold calibration**: macro-averaged
     ``tau_acc_opt``, ``tau_youden_opt``, router-aware ``tau_router_est_opt``,
     and target A-wrong caps (``aw_le_10pct``, ``aw_le_15pct``, ``aw_le_20pct``).
  3. **Pooled (unweighted) reference** kept alongside macro-averaged metrics.
- Evaluates frozen calibrated parameters on all 4 ``v5_eval`` splits and
  **BFCL v3** (official multi-candidate AST).
- Generates per-set reliability / Pareto figures and bundles both
  ``b1_calibration_v5_base/`` and ``b1_calibration_v5_continual/`` into
  ``results/b1_calibration_all_pull.tar.gz``.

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
        """# SpanCall **v5** — [B1] 4-Model Per-Backbone Calibration & Matched-Coverage Study

Runs identical zero-leakage calibration for **all 4 SpanCall v5 checkpoints** in one pass so `v5_base` and `v5_continual` each get their own dedicated `calib_params.json` (zero cross-fallback):
- `v5_base`: `convoicon/spancall-lean-v5-modernbert-8k` (`mb_8k`) and `convoicon/spancall-lean-v5-ultrabert-32k` (`ub_32k`)
- `v5_continual`: `convoicon/spancall-lean-v5-continual-modernbert-8k` (`mb_8k`) and `convoicon/spancall-lean-v5-continual-ultrabert-32k` (`ub_32k`)

Protocol:
1. **Strict `*_calib` fitting (zero test leakage):** Runs all 4 models on `hermes_calib` and `xlam_calib` (`convoicon/spancall`, `config="v5_train"`), with resumable per-model JSONL caches.
2. **50/50 Macro-Averaged Domain Weighting:** Weights `hermes_calib` (n=480) and `xlam_calib` (n=1,339) equally so xLAM does not dominate threshold selection 3:1 (pooled unweighted metrics are also logged).
3. **Multiple Calibration Objectives:** Computes per-backbone `T*`, `tau_acc_opt` (macro), `tau_youden_opt` (macro), router-aware `tau_router_est_opt` (penalizing Stratum A false hits more heavily than Stratum F abstentions that fall back to the LLM), and target A-wrong caps (`<=10%`, `<=15%`, `<=20%`).
4. **Held-out transfer:** Evaluates frozen `(T*, τ*)` on all 4 `v5_eval` splits and **BFCL v3** (`simple`, `multiple`, `irrelevance` official AST).
5. **Figures & bundle:** Saves per-set outputs under `results/b1_calibration_{v5_base|v5_continual}/` and packages both into `results/b1_calibration_all_pull.tar.gz`."""
    ),
    _md("## 0. Setup & Configuration (All 4 Models)"),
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

# Run both checkpoint sets (4 models total) so v5_base and v5_continual each get
# strictly their own b1_calibration_{set}/calib_params.json.
CHECKPOINT_SETS = ["v5_base", "v5_continual"]
MODELS_BY_SET = {
    "v5_base": [
        {"slug": "mb_8k",  "source": "convoicon/spancall-lean-v5-modernbert-8k", "trust_remote_code": False},
        {"slug": "ub_32k", "source": "convoicon/spancall-lean-v5-ultrabert-32k",  "trust_remote_code": True},
    ],
    "v5_continual": [
        {"slug": "mb_8k",  "source": "convoicon/spancall-lean-v5-continual-modernbert-8k", "trust_remote_code": False},
        {"slug": "ub_32k", "source": "convoicon/spancall-lean-v5-continual-ultrabert-32k",  "trust_remote_code": True},
    ],
}

HF_DATASET_ID = "convoicon/spancall"
CALIB_SPLITS  = ["hermes_calib", "xlam_calib"]
EVAL_SPLITS   = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

# Router-aware objective assumes abstained turns fall back to an LLM with ~85% F-exact and ~85% A-no-call
# (so a local Stratum A false hit costs ~0.85 vs. LLM, while a local Stratum F miss costs ~0.15 vs. LLM).
ROUTER_FALLBACK_F_ACC = 0.85
ROUTER_FALLBACK_A_ACC = 0.85

RESULTS_ROOT = Path(PROJECT_ROOT) / "results"
OUT_DIRS = {}
FIG_DIRS = {}
for cset in CHECKPOINT_SETS:
    od = RESULTS_ROOT / f"b1_calibration_{cset}"
    fd = od / "figures"
    od.mkdir(parents=True, exist_ok=True)
    fd.mkdir(parents=True, exist_ok=True)
    OUT_DIRS[cset] = od
    FIG_DIRS[cset] = fd

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# Batched inference settings (5-15x faster than B=1; multi-threaded tokenization + GPU batching)
INFER_BATCH_SIZE      = 32
INFER_MAX_TOKENS      = 65536
INFER_CHUNK_SIZE      = 256
INFER_NUM_WORKERS     = min(4, os.cpu_count() or 2)

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
TORCH_DTYPE = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
print(
    "DEVICE:", DEVICE, "| N_GPUS:", N_GPUS, "| DTYPE:", TORCH_DTYPE,
    "| BATCH:", INFER_BATCH_SIZE, "| WORKERS:", INFER_NUM_WORKERS, "| SETS:", CHECKPOINT_SETS,
)
"""
    ),
    _md("## 1. Run All 4 Models on `*_calib`, `v5_eval`, and `BFCL v3` (Resumable Cache)"),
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


def _run_model_splits_batched(cset: str, mcfg: dict, todo_splits: list, device: str) -> None:
    out_dir = OUT_DIRS[cset]
    slug = mcfg["slug"]
    print(f"[{cset}/{slug}] loading {mcfg['source']} on {device} for {len(todo_splits)} splits...")
    resolver = load_resolver(
        mcfg["source"],
        device=device,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=mcfg["trust_remote_code"],
        token=HF_TOKEN or None,
    )
    for sp in todo_splits:
        samples = ALL_SPLITS[sp]
        cache_p = out_dir / f"preds_{slug}_{sp}.jsonl"
        with cache_p.open("w", encoding="utf-8") as fh:
            for start in tqdm(range(0, len(samples), INFER_CHUNK_SIZE), desc=f"{cset}/{slug}:{sp}", leave=False):
                chunk = samples[start : start + INFER_CHUNK_SIZE]
                items = [
                    {
                        "candidate_schemas": s.tools,
                        "utterance": s.utterance,
                        "recent_context": s.recent_context,
                        "now": s.current_time_iso,
                    }
                    for s in chunk
                ]
                t0 = time.perf_counter()
                results = resolver.resolve_candidates_batch(
                    items,
                    batch_size=INFER_BATCH_SIZE,
                    num_workers=INFER_NUM_WORKERS,
                    max_tokens_per_batch=INFER_MAX_TOKENS,
                )
                chunk_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)
                for s, res in zip(chunk, results):
                    row = {
                        "sample_id": s.sample_id,
                        "hit": bool(res.hit),
                        "tool_name": res.tool_name,
                        "payload": res.payload,
                        "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
                        "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
                        "latency_ms": float(getattr(res, "latency_ms", None) or chunk_ms),
                    }
                    fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")
        print(f"  [{cset}/{slug}] cached {cache_p.name} (n={len(samples)})")
    del resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Collect uncached (cset, mcfg, todo_splits) jobs
JOBS = []
for cset in CHECKPOINT_SETS:
    out_dir = OUT_DIRS[cset]
    for mcfg in MODELS_BY_SET[cset]:
        slug = mcfg["slug"]
        todo_splits = [
            sp for sp, rows in ALL_SPLITS.items()
            if not (out_dir / f"preds_{slug}_{sp}.jsonl").is_file()
            or sum(1 for _ in (out_dir / f"preds_{slug}_{sp}.jsonl").open()) != len(rows)
        ]
        if not todo_splits:
            print(f"[{cset}/{slug}] all splits already cached; skipping inference.")
        else:
            JOBS.append((cset, mcfg, todo_splits))

if len(JOBS) > 1 and N_GPUS > 1:
    # Multi-GPU dispatch: 1 subprocess per GPU (avoids Jupyter spawn pickling issues)
    print(f"Dispatching {len(JOBS)} model jobs across {min(len(JOBS), N_GPUS)} GPUs in parallel...")
    _worker_script = RESULTS_ROOT / "_b1_infer_worker.py"
    _worker_script.write_text(
        '''import gc, json, os, sys, time
from pathlib import Path
import torch
from datasets import load_dataset
from spancall.data.schema import UnifiedSample
from spancall.data.sources.bfcl import BFCLLoader
from spancall.hub import load_resolver

cfg = json.loads(sys.argv[1])
token = os.environ.get("HF_TOKEN") or None
v5_train = load_dataset(cfg["hf_dataset_id"], "v5_train", token=token)
v5_eval  = load_dataset(cfg["hf_dataset_id"], "v5_eval",  token=token)
splits = {}
for sp in cfg["todo_splits"]:
    if sp.startswith("bfcl_"):
        splits[sp] = list(BFCLLoader(category=sp.split("_", 1)[1], token=token).load())
    elif sp in v5_train:
        splits[sp] = [UnifiedSample.from_hf_row(r) for r in v5_train[sp]]
    else:
        splits[sp] = [UnifiedSample.from_hf_row(r) for r in v5_eval[sp]]

resolver = load_resolver(
    cfg["source"], device="cuda:0", torch_dtype=cfg["torch_dtype"],
    trust_remote_code=cfg["trust_remote_code"], token=token,
)
out_dir = Path(cfg["out_dir"])
for sp in cfg["todo_splits"]:
    samples = splits[sp]
    cache_p = out_dir / f"preds_{cfg['slug']}_{sp}.jsonl"
    with cache_p.open("w", encoding="utf-8") as fh:
        for start in range(0, len(samples), cfg["chunk_size"]):
            chunk = samples[start : start + cfg["chunk_size"]]
            items = [
                {"candidate_schemas": s.tools, "utterance": s.utterance, "recent_context": s.recent_context, "now": s.current_time_iso}
                for s in chunk
            ]
            t0 = time.perf_counter()
            results = resolver.resolve_candidates_batch(
                items, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], max_tokens_per_batch=cfg["max_tokens"],
            )
            chunk_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)
            for s, res in zip(chunk, results):
                fh.write(json.dumps({
                    "sample_id": s.sample_id, "hit": bool(res.hit), "tool_name": res.tool_name,
                    "payload": res.payload, "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
                    "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
                    "latency_ms": float(getattr(res, "latency_ms", None) or chunk_ms),
                }, ensure_ascii=False, default=str) + "\\n")
    print(f"  [GPU {cfg['gpu_id']} | {cfg['cset']}/{cfg['slug']}] cached {cache_p.name} (n={len(samples)})", flush=True)
''',
        encoding="utf-8",
    )
    active = []
    pending = list(JOBS)
    free_gpus = list(range(N_GPUS))
    while pending or active:
        while pending and free_gpus:
            gpu_id = free_gpus.pop(0)
            cset, mcfg, todo_splits = pending.pop(0)
            payload = {
                "gpu_id": gpu_id,
                "cset": cset,
                "slug": mcfg["slug"],
                "source": mcfg["source"],
                "trust_remote_code": mcfg["trust_remote_code"],
                "out_dir": str(OUT_DIRS[cset]),
                "todo_splits": todo_splits,
                "hf_dataset_id": HF_DATASET_ID,
                "torch_dtype": TORCH_DTYPE,
                "batch_size": INFER_BATCH_SIZE,
                "max_tokens": INFER_MAX_TOKENS,
                "chunk_size": INFER_CHUNK_SIZE,
                "num_workers": INFER_NUM_WORKERS,
            }
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["PYTHONPATH"] = str(PROJECT_ROOT)
            proc = subprocess.Popen([sys.executable, str(_worker_script), json.dumps(payload)], env=env)
            active.append((gpu_id, cset, mcfg["slug"], proc))
        time.sleep(1.0)
        still_active = []
        for gpu_id, cset, slug, proc in active:
            rc = proc.poll()
            if rc is None:
                still_active.append((gpu_id, cset, slug, proc))
            else:
                if rc != 0:
                    raise RuntimeError(f"Worker failed for {cset}/{slug} on GPU {gpu_id} (exit={rc})")
                free_gpus.append(gpu_id)
        active = still_active
    _worker_script.unlink(missing_ok=True)
else:
    for cset, mcfg, todo_splits in JOBS:
        _run_model_splits_batched(cset, mcfg, todo_splits, DEVICE)
"""
    ),
    _md("## 2. Fit Per-Model Temperature ($T^*$) & Thresholds Strictly on `*_calib` (50/50 Macro-Averaged)"),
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


CAND_TAUS = [
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.82, 0.85, 0.87,
    0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.992,
    0.995, 0.997, 0.998, 0.999,
]

ALL_CALIB_PARAMS = {}

for cset in CHECKPOINT_SETS:
    out_dir = OUT_DIRS[cset]
    calib_params = {"checkpoint_set": cset, "weighting": "macro_50_50_hermes_xlam"}
    print(f"\\n================ B1 Calibration: {cset} ================")

    for mcfg in MODELS_BY_SET[cset]:
        slug = mcfg["slug"]
        probs_raw, labels = [], []
        per_domain_calib = {}
        pred_maps = {}

        for sp in CALIB_SPLITS:
            if sp not in ALL_SPLITS:
                continue
            samples = ALL_SPLITS[sp]
            pmap = _load_map(out_dir / f"preds_{slug}_{sp}.jsonl")
            pred_maps[sp] = pmap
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
            per_domain_calib[sp] = {"n_hits": len(sp_probs), "raw_ece": round(_ece(sp_probs, sp_labels), 4)}

        # Fit scalar temperature T minimizing NLL on combined *_calib hits (expanded upper bound)
        def _nll(T):
            loss = 0.0
            for p, y in zip(probs_raw, labels):
                pt = _clip_prob(_temp_scale(p, T))
                loss -= y * math.log(pt) + (1 - y) * math.log(1.0 - pt)
            return loss / max(len(probs_raw), 1)

        opt = minimize_scalar(_nll, bounds=(0.25, 25.0), method="bounded")
        T_star = float(opt.x)
        probs_cal = [_temp_scale(p, T_star) for p in probs_raw]
        ece_before = _ece(probs_raw, labels)
        ece_after = _ece(probs_cal, labels)

        def _split_metrics(sp: str, tau: float, use_temp: bool = False) -> dict:
            n_f = n_a = f_ex = f_hit = a_w = 0
            pmap = pred_maps[sp]
            for s in ALL_SPLITS[sp]:
                p = pmap[s.sample_id]
                c = _temp_scale(p["confidence"], T_star) if use_temp else float(p["confidence"])
                hit = bool(p.get("hit")) and c >= tau
                if s.stratum == Stratum.F:
                    n_f += 1
                    if hit:
                        f_hit += 1
                        if _is_exact_call(s, p):
                            f_ex += 1
                elif s.stratum == Stratum.A:
                    n_a += 1
                    if hit:
                        a_w += 1
            f_rate = f_ex / max(n_f, 1)
            a_wrong_rate = a_w / max(n_a, 1)
            overall_acc = (f_ex + (n_a - a_w)) / max(n_f + n_a, 1)
            youden_j = f_rate - a_wrong_rate
            # Expected router accuracy assuming abstained turns fall back to LLM
            router_f_acc = (f_ex + (n_f - f_hit) * ROUTER_FALLBACK_F_ACC) / max(n_f, 1)
            router_a_acc = ((n_a - a_w) * ROUTER_FALLBACK_A_ACC) / max(n_a, 1)
            router_est_acc = (router_f_acc * n_f + router_a_acc * n_a) / max(n_f + n_a, 1)
            return {
                "tau": tau,
                "n_f": n_f,
                "n_a": n_a,
                "f_ex": f_ex,
                "f_hit": f_hit,
                "a_w": a_w,
                "overall_acc": overall_acc,
                "youden_j": youden_j,
                "router_est_acc": router_est_acc,
                "F_exact_rate": f_rate,
                "A_wrong_rate": a_wrong_rate,
            }

        def _macro_metrics(tau: float, use_temp: bool = False) -> dict:
            ms = [_split_metrics(sp, tau, use_temp=use_temp) for sp in CALIB_SPLITS if sp in pred_maps]
            k = max(len(ms), 1)
            return {
                "tau": tau,
                "overall_acc": round(sum(m["overall_acc"] for m in ms) / k, 4),
                "youden_j": round(sum(m["youden_j"] for m in ms) / k, 4),
                "router_est_acc": round(sum(m["router_est_acc"] for m in ms) / k, 4),
                "F_exact_rate": round(sum(m["F_exact_rate"] for m in ms) / k, 4),
                "A_wrong_rate": round(sum(m["A_wrong_rate"] for m in ms) / k, 4),
            }

        def _pooled_metrics(tau: float, use_temp: bool = False) -> dict:
            ms = [_split_metrics(sp, tau, use_temp=use_temp) for sp in CALIB_SPLITS if sp in pred_maps]
            n_f = sum(m["n_f"] for m in ms)
            n_a = sum(m["n_a"] for m in ms)
            f_ex = sum(m["f_ex"] for m in ms)
            a_w = sum(m["a_w"] for m in ms)
            f_rate = f_ex / max(n_f, 1)
            a_wrong = a_w / max(n_a, 1)
            return {
                "tau": tau,
                "overall_acc": round((f_ex + (n_a - a_w)) / max(n_f + n_a, 1), 4),
                "youden_j": round(f_rate - a_wrong, 4),
                "F_exact_rate": round(f_rate, 4),
                "A_wrong_rate": round(a_wrong, 4),
            }

        raw_macro_grid = [_macro_metrics(t, use_temp=False) for t in CAND_TAUS]
        raw_pooled_grid = [_pooled_metrics(t, use_temp=False) for t in CAND_TAUS]
        cal_macro_grid = [_macro_metrics(t, use_temp=True) for t in CAND_TAUS]

        best_macro_acc = max(raw_macro_grid, key=lambda r: (r["overall_acc"], r["youden_j"]))
        best_pooled_acc = max(raw_pooled_grid, key=lambda r: (r["overall_acc"], r["youden_j"]))
        best_macro_youden = max(raw_macro_grid, key=lambda r: (r["youden_j"], r["overall_acc"]))
        best_macro_router = max(raw_macro_grid, key=lambda r: (r["router_est_acc"], r["youden_j"]))
        best_cal_acc = max(cal_macro_grid, key=lambda r: (r["overall_acc"], r["youden_j"]))

        tau_acc_opt_by_domain = {}
        for sp in CALIB_SPLITS:
            if sp in pred_maps:
                dgrid = [_split_metrics(sp, t, use_temp=False) for t in CAND_TAUS]
                tau_acc_opt_by_domain[sp] = max(dgrid, key=lambda r: (r["overall_acc"], r["youden_j"]))["tau"]

        # Macro-averaged A_wrong caps (<=10%, 15%, 20%)
        tau_by_aw_cap = {}
        for cap in (0.10, 0.15, 0.20):
            chosen = 0.999
            for r in raw_macro_grid:
                if r["A_wrong_rate"] <= cap:
                    chosen = r["tau"]
                    break
            tau_by_aw_cap[f"aw_le_{int(cap*100)}pct"] = chosen

        calib_params[slug] = {
            "source": mcfg["source"],
            "T_star": round(T_star, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "nll_before": round(_nll(1.0), 4),
            "nll_after": round(_nll(T_star), 4),
            "tau_acc_opt": best_macro_acc["tau"],
            "tau_acc_opt_calib_metrics": best_macro_acc,
            "tau_acc_opt_pooled": best_pooled_acc["tau"],
            "tau_acc_opt_pooled_metrics": best_pooled_acc,
            "tau_youden_opt": best_macro_youden["tau"],
            "tau_youden_opt_calib_metrics": best_macro_youden,
            "tau_router_est_opt": best_macro_router["tau"],
            "tau_router_est_opt_calib_metrics": best_macro_router,
            "tau_cal_acc_opt": best_cal_acc["tau"],
            "tau_cal_acc_opt_calib_metrics": best_cal_acc,
            "tau_acc_opt_by_domain": tau_acc_opt_by_domain,
            "tau_by_aw_cap": tau_by_aw_cap,
            "per_domain_calib": per_domain_calib,
        }
        print(
            f"  [{cset}/{slug:<6}] T*={T_star:5.2f} | ECE {ece_before:.3f}->{ece_after:.3f} | "
            f"macro_acc={best_macro_acc['tau']} (pooled={best_pooled_acc['tau']}) | "
            f"youden={best_macro_youden['tau']} (J={best_macro_youden['youden_j']:.3f}) | "
            f"router_est={best_macro_router['tau']} | caps={tau_by_aw_cap}"
        )

    calib_params["recommended_calib_tau_by_model"] = {
        "modernbert": calib_params.get("mb_8k", {}).get("tau_acc_opt", 0.90),
        "ultrabert": calib_params.get("ub_32k", {}).get("tau_acc_opt", 0.98),
    }
    (out_dir / "calib_params.json").write_text(json.dumps(calib_params, indent=2) + "\\n", encoding="utf-8")
    ALL_CALIB_PARAMS[cset] = calib_params

all_out = RESULTS_ROOT / "b1_calibration_all"
all_out.mkdir(parents=True, exist_ok=True)
(all_out / "calib_params_all.json").write_text(json.dumps(ALL_CALIB_PARAMS, indent=2) + "\\n", encoding="utf-8")

print("\\n=== Summary: Per-Set Recommended CALIB_TAU_BY_MODEL ===")
for cset, cp in ALL_CALIB_PARAMS.items():
    print(f"  {cset:<14} macro tau_acc_opt : {cp['recommended_calib_tau_by_model']}")
    print(
        f"  {cset:<14} macro tau_youden  : "
        f"{{'modernbert': {cp['mb_8k']['tau_youden_opt']}, 'ultrabert': {cp['ub_32k']['tau_youden_opt']}}}"
    )
    print(
        f"  {cset:<14} macro router_est  : "
        f"{{'modernbert': {cp['mb_8k']['tau_router_est_opt']}, 'ultrabert': {cp['ub_32k']['tau_router_est_opt']}}}"
    )
"""
    ),
    _md("## 3. Evaluate Calibrated vs. Uncalibrated (`τ=0.90`) on Held-Out `v5_eval` & `BFCL v3` + Plot Figures"),
    _code(
        """import matplotlib.pyplot as plt

TAUS = [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999]

for cset in CHECKPOINT_SETS:
    out_dir = OUT_DIRS[cset]
    fig_dir = FIG_DIRS[cset]
    calib_params = ALL_CALIB_PARAMS[cset]
    held_out_report = {}
    print(f"\\n================ Held-Out Transfer: {cset} ================")

    for mcfg in MODELS_BY_SET[cset]:
        slug = mcfg["slug"]
        T_star = calib_params[slug]["T_star"]
        held_out_report[slug] = {}

        for sp in EVAL_SPLITS:
            samples = ALL_SPLITS[sp]
            pmap = _load_map(out_dir / f"preds_{slug}_{sp}.jsonl")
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

            tau_acc_opt = calib_params[slug]["tau_acc_opt"]
            tau_youden_opt = calib_params[slug]["tau_youden_opt"]
            tau_router_opt = calib_params[slug]["tau_router_est_opt"]
            tau_cal_opt = calib_params[slug]["tau_cal_acc_opt"]
            raw_at_090 = next(r for r in raw_curve if r["tau"] == 0.90)
            cal_at_opt = _eval_split_at(tau_cal_opt, use_temp=True)
            raw_at_acc_opt = _eval_split_at(tau_acc_opt, use_temp=False)
            raw_at_youden = _eval_split_at(tau_youden_opt, use_temp=False)
            raw_at_router = _eval_split_at(tau_router_opt, use_temp=False)

            held_out_report[slug][sp] = {
                "ece_before": round(_ece(raw_probs, ys), 4),
                "ece_after": round(_ece(cal_probs, ys), 4),
                "raw_at_090": raw_at_090,
                "cal_at_opt": cal_at_opt,
                "raw_at_acc_opt": raw_at_acc_opt,
                "raw_at_youden_opt": raw_at_youden,
                "raw_at_router_est_opt": raw_at_router,
                "raw_curve": raw_curve,
                "cal_curve": cal_curve,
            }
            d = held_out_report[slug][sp]
            print(
                f"  [{cset}/{slug:<6} | {sp:<22}] ECE {d['ece_before']:.3f}->{d['ece_after']:.3f} | "
                f"raw@0.90: F={d['raw_at_090']['F_exact_rate']*100:4.1f}% A_w={d['raw_at_090']['A_wrong_rate']*100:4.1f}% | "
                f"acc_opt@{tau_acc_opt}: F={d['raw_at_acc_opt']['F_exact_rate']*100:4.1f}% A_w={d['raw_at_acc_opt']['A_wrong_rate']*100:4.1f}% | "
                f"router@{tau_router_opt}: F={d['raw_at_router_est_opt']['F_exact_rate']*100:4.1f}% A_w={d['raw_at_router_est_opt']['A_wrong_rate']*100:4.1f}%"
            )

    (out_dir / "heldout_calibration_report.json").write_text(json.dumps(held_out_report, indent=2) + "\\n", encoding="utf-8")

    # BFCL v3 official multi-candidate AST transfer
    bfcl_transfer = {}
    for mcfg in MODELS_BY_SET[cset]:
        slug = mcfg["slug"]
        bfcl_transfer[slug] = {}
        for cat in ("simple", "multiple", "irrelevance"):
            sp = f"bfcl_{cat}"
            samples = ALL_SPLITS[sp]
            pmap = _load_map(out_dir / f"preds_{slug}_{sp}.jsonl")
            for label, tau in [
                ("raw_090", 0.90),
                ("tau_acc_opt", calib_params[slug]["tau_acc_opt"]),
                ("tau_youden_opt", calib_params[slug]["tau_youden_opt"]),
                ("tau_router_est_opt", calib_params[slug]["tau_router_est_opt"]),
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
                bfcl_transfer[slug][f"{cat}:{label}"] = {
                    "tau": tau,
                    "coverage": round(hits / max(len(samples), 1), 4),
                    "ast_accuracy": round(float(ev["accuracy"]), 4),
                }
    (out_dir / "bfcl_calibration_transfer.json").write_text(json.dumps(bfcl_transfer, indent=2) + "\\n", encoding="utf-8")

    # Plot F_exact vs A_wrong trade-off curves (MB-8K vs UB-32K)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), squeeze=False)
    for ax, sp in zip(axes[0], EVAL_SPLITS):
        for slug, color, label in [("mb_8k", "#2563eb", "MB-8K"), ("ub_32k", "#047857", "UB-32K")]:
            rc = held_out_report[slug][sp]["raw_curve"]
            ax.plot([r["A_wrong_rate"]*100 for r in rc], [r["F_exact_rate"]*100 for r in rc], marker="o", markersize=3.5, color=color, label=f"{label} (sweep)")
            r90 = held_out_report[slug][sp]["raw_at_090"]
            ropt = held_out_report[slug][sp]["raw_at_acc_opt"]
            ax.scatter([r90["A_wrong_rate"]*100], [r90["F_exact_rate"]*100], color=color, marker="x", s=70, zorder=5)
            ax.scatter([ropt["A_wrong_rate"]*100], [ropt["F_exact_rate"]*100], color=color, marker="D", s=45, zorder=5)
        ax.set_title(sp)
        ax.set_xlabel("Stratum A Wrong-Call Rate (%)")
        ax.set_ylabel("Stratum F Exact Rate (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle(f"B1 Calibration Trade-off [{cset}] (x = raw τ=0.90, diamond = *_calib macro tau_acc_opt)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "b1_calibration_tradeoff.pdf")
    fig.savefig(fig_dir / "b1_calibration_tradeoff.png", dpi=200)
    plt.close(fig)
    print(f"Saved figure -> {fig_dir / 'b1_calibration_tradeoff.pdf'}")
"""
    ),
    _md("## 4. Bundle All 4-Model Calibration Results & Figures (`b1_calibration_all_pull.tar.gz`)"),
    _code(
        """bundle_path = RESULTS_ROOT / "b1_calibration_all_pull.tar.gz"
included = []
with tarfile.open(bundle_path, "w:gz") as tar:
    for cset in CHECKPOINT_SETS:
        od = OUT_DIRS[cset]
        for p in sorted(od.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".json", ".pdf", ".png"}:
                arc = str(p.relative_to(RESULTS_ROOT))
                tar.add(p, arcname=arc)
                included.append(arc)
    all_json = RESULTS_ROOT / "b1_calibration_all" / "calib_params_all.json"
    if all_json.is_file():
        arc = str(all_json.relative_to(RESULTS_ROOT))
        tar.add(all_json, arcname=arc)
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
