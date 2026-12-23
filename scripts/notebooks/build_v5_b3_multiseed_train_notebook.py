#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_b3_multiseed_train.ipynb``.

Category 3 **B3** notebook from ``research_paper/ACCEPT_PLAN.md``:
- Trains 3 random seeds (``42``, ``1337``, ``2025``) on one SpanCall v5
  backbone (default ``ModernBERT-large``, configurable to ``UltraBERT-32K``)
  using the exact v5 training recipe.
- Evaluates each seed on all 4 frozen ``v5_eval`` splits (standalone +
  ``Router+Schema`` paired with cached LLM predictions).
- Reports **mean ± std** across seeds for Stratum F EM, Stratum A wrong-call
  rate, and All EM.

Usage::

    python scripts/notebooks/build_v5_b3_multiseed_train_notebook.py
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
        """# SpanCall **v5** — [B3] 3-Seed Training Stability & Variance (`mean ± std`)

Closes **W6** in `research_paper/ACCEPT_PLAN.md`:
- Runs 3 independent training seeds (`42`, `1337`, `2025`) on one backbone (`ModernBERT-large` by default) using the exact v5 training pool (`convoicon/spancall`, `v5_train`).
- Evaluates every seed on all 4 frozen `v5_eval` splits (standalone + `Router+Schema` paired with cached `gemma-4-26b`).
- Aggregates **mean ± std** across seeds for Stratum F EM, Stratum A wrong-call rate, and All EM."""
    ),
    _md("## 0. Setup & Configuration"),
    _code(
        """import gc
import json
import os
import statistics
import subprocess
import sys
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
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "pyyaml",
])

BACKBONE_KEY       = "modernbert_8k"  # "modernbert_8k" or "ultrabert_32k"
SEEDS              = [42, 1337, 2025]
CALIB_TAU_BY_MODEL = {"modernbert": 0.94, "ultrabert": 0.997}  # *_calib macro tau_acc_opt from b1_calibration_v5_base
CALIB_TAU          = CALIB_TAU_BY_MODEL["modernbert"] if "modernbert" in BACKBONE_KEY else CALIB_TAU_BY_MODEL["ultrabert"]
EVAL_SPLITS  = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

OUT_DIR          = Path(PROJECT_ROOT) / "results" / f"b3_multiseed_{BACKBONE_KEY}"
EXISTING_LLM_DIR = Path(PROJECT_ROOT) / "results" / "v5_continual_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

import torch
assert torch.cuda.is_available(), "B3 multi-seed training requires a CUDA GPU."
DEVICE = "cuda"
TORCH_DTYPE = "bf16" if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else "fp16"
print("GPU:", torch.cuda.get_device_name(0), "| seeds:", SEEDS, "| OUT_DIR:", OUT_DIR)
"""
    ),
    _md("## 1. Train 3 Seeds via `scripts.train.train_lean` (Resumable per Seed)"),
    _code(
        """import glob
import yaml
from transformers import AutoTokenizer
from span_template.sanitize import SPECIAL_MARKER_TOKENS
from scripts.train.train_lean import main as train_lean_main

# Point TENSOR_DIR to the pre-tensorized v5_train directory produced by
# notebooks/train/spancall_v5_train.ipynb (Cells 2-3), so all 3 seeds share
# identical tensorized data without repeating tensorization.
TENSOR_DIR = Path(PROJECT_ROOT) / "data" / f"tensors_v5_{BACKBONE_KEY}"
BASE_CONFIG = Path(PROJECT_ROOT) / "configs" / f"v4_{BACKBONE_KEY}.yaml"
assert BASE_CONFIG.is_file(), f"Missing base config: {BASE_CONFIG}"
assert (TENSOR_DIR / "t2.jsonl").is_file(), (
    f"Missing tensorized training data at {TENSOR_DIR / 't2.jsonl'}. "
    "Run Cells 0-3 of spancall_v5_train.ipynb once to build TENSOR_DIR."
)

base_cfg = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
BACKBONE_NAME = base_cfg["model"]["backbone"]
TRUST_REMOTE = BACKBONE_KEY == "ultrabert_32k"
tok = AutoTokenizer.from_pretrained(BACKBONE_NAME, use_fast=True, trust_remote_code=TRUST_REMOTE)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})

SEED_CKPT_DIRS = {}
for seed in SEEDS:
    exp_name = f"v5_{BACKBONE_KEY}_b3"
    exp_root = OUT_DIR / f"{exp_name}_seed{seed}"
    best_cp = exp_root / "best_checkpoint"
    if not (best_cp / "model.pt").is_file():
        cfg = json.loads(json.dumps(base_cfg))
        cfg["experiment"]["name"] = exp_name
        cfg["experiment"]["seed"] = seed
        cfg["experiment"]["output_dir"] = str(OUT_DIR)
        cfg["experiment"]["data_dir"] = str(TENSOR_DIR)
        cfg["optimization"]["mixed_precision"] = TORCH_DTYPE if TORCH_DTYPE in ("bf16", "fp16") else "fp32"
        cfg_path = OUT_DIR / f"cfg_seed_{seed}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"\\n=== [B3] Training {BACKBONE_KEY} seed={seed} ===")
        train_lean_main([
            "--config", str(cfg_path),
            "--experiment_name", exp_name,
            "--output_dir", str(OUT_DIR),
            "--data_dir", str(TENSOR_DIR),
            "--stages", "T2",
            "--device", DEVICE,
            "--seed", str(seed),
        ])
    else:
        print(f"[B3] seed={seed} already trained at {best_cp}; skipping.")

    if not (best_cp / "model.pt").is_file():
        cps = sorted(glob.glob(str(exp_root / "**" / "model.pt"), recursive=True))
        assert cps, f"No model.pt found under {exp_root}"
        best_cp = Path(cps[-1]).parent

    if not (best_cp / "resolve_config.json").is_file():
        rcfg = {
            "version": "v5",
            "backbone_name": BACKBONE_NAME,
            "trust_remote_code": bool(TRUST_REMOTE),
            "head_dim": int(base_cfg["model"]["head_dim"]),
            "max_seq_len": int(base_cfg["model"].get("max_seq_len", 8192)),
            "max_span_width": int(base_cfg["model"].get("max_span_width", 16)),
            "resolve_mode": "two_step",
            "min_joint_margin": 0.02,
            "collapse_guard": True,
            "prevent_param_collapse": True,
        }
        (best_cp / "resolve_config.json").write_text(json.dumps(rcfg, indent=2) + "\\n", encoding="utf-8")
        tok.save_pretrained(str(best_cp))
    SEED_CKPT_DIRS[seed] = best_cp
"""
    ),
    _md("## 2. Evaluate All 3 Seeds on Frozen `v5_eval` & Compute `mean ± std`"),
    _code(
        """from datasets import load_dataset
from tqdm.auto import tqdm
from spancall.data.schema import UnifiedSample
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.hub import load_resolver

v5_eval_ds = load_dataset("convoicon/spancall", "v5_eval", token=HF_TOKEN or None)
SAMPLES = {sp: [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]] for sp in EVAL_SPLITS}
ev = ToolCallEvaluator()


def _is_complex_tool(sample: UnifiedSample, tool_name: str | None) -> bool:
    if not tool_name:
        return False
    for t in sample.tools or []:
        if t.name == tool_name:
            return any(getattr(p, "param_type", "") in ("array", "object") for p in (t.parameters or []))
    return False


def _find_llm_map(sp: str, lslug: str = "gemma4_26b_nr") -> dict | None:
    for p in [
        EXISTING_LLM_DIR / "llm" / lslug / f"{sp}_preds.jsonl",
        EXISTING_LLM_DIR / f"llm_{lslug}" / f"{sp}.jsonl",
        EXISTING_LLM_DIR / f"{sp}__{lslug}.jsonl",
    ]:
        if p.is_file():
            return {str(r["sample_id"]): r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())}
    return None


PER_SEED = {sp: {"standalone": [], "router_schema": []} for sp in EVAL_SPLITS}

for seed in SEEDS:
    ckpt_dir = SEED_CKPT_DIRS[seed]
    load_dir = ckpt_dir / "best" if (ckpt_dir / "best").is_dir() else ckpt_dir
    resolver = load_resolver(str(load_dir), device=DEVICE, torch_dtype=TORCH_DTYPE, trust_remote_code=(BACKBONE_KEY == "ultrabert_32k"))

    for sp in EVAL_SPLITS:
        samples = SAMPLES[sp]
        pred_path = OUT_DIR / f"{sp}__seed_{seed}.jsonl"
        preds = []
        with pred_path.open("w", encoding="utf-8") as fh:
            for s in tqdm(samples, desc=f"B3:seed={seed}:{sp}", leave=False):
                res = resolver.try_resolve_candidates(s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso)
                rec = {
                    "sample_id": s.sample_id,
                    "hit": bool(res.hit),
                    "tool_name": res.tool_name,
                    "payload": res.payload,
                    "confidence": float(getattr(res, "confidence", 0.0)),
                }
                preds.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\\n")

        m_sc = ev.evaluate(samples, preds)
        PER_SEED[sp]["standalone"].append({
            "seed": seed,
            "exact_F": m_sc.metrics_by_stratum["F"]["exact_payload_match"],
            "A_wrong": m_sc.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
            "exact_all": m_sc.metrics_by_stratum["all"]["exact_payload_match"],
        })

        llm_map = _find_llm_map(sp)
        if llm_map is not None:
            routed = []
            for s, p_sc in zip(samples, preds):
                use_local = bool(p_sc["hit"]) and p_sc["confidence"] >= CALIB_TAU and not _is_complex_tool(s, p_sc["tool_name"])
                routed.append(p_sc if use_local else llm_map[s.sample_id])
            m_rs = ev.evaluate(samples, routed)
            PER_SEED[sp]["router_schema"].append({
                "seed": seed,
                "exact_F": m_rs.metrics_by_stratum["F"]["exact_payload_match"],
                "A_wrong": m_rs.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                "exact_all": m_rs.metrics_by_stratum["all"]["exact_payload_match"],
            })

    del resolver
    gc.collect()
    torch.cuda.empty_cache()

AGG = {}
for sp in EVAL_SPLITS:
    AGG[sp] = {}
    for mode in ("standalone", "router_schema"):
        rows = PER_SEED[sp][mode]
        if not rows:
            continue
        AGG[sp][mode] = {
            k: {
                "mean": statistics.mean(r[k] for r in rows),
                "std": statistics.stdev(r[k] for r in rows) if len(rows) > 1 else 0.0,
            }
            for k in ("exact_F", "A_wrong", "exact_all")
        }
        a = AGG[sp][mode]
        print(
            f"  [B3 | {sp:<22} | {mode:<13}] "
            f"F={a['exact_F']['mean']*100:.2f}±{a['exact_F']['std']*100:.2f}% | "
            f"A_wrong={a['A_wrong']['mean']*100:.2f}±{a['A_wrong']['std']*100:.2f}% | "
            f"All={a['exact_all']['mean']*100:.2f}±{a['exact_all']['std']*100:.2f}%"
        )

(OUT_DIR / "b3_multiseed_summary.json").write_text(json.dumps({"per_seed": PER_SEED, "aggregate": AGG}, indent=2) + "\\n", encoding="utf-8")
print("Saved B3 multi-seed summary ->", OUT_DIR / "b3_multiseed_summary.json")
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_b3_multiseed_train.ipynb"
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
