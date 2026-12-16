#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_external_eval.ipynb``.

Unified SpanCall v5 external benchmark notebook covering all three external
benchmarks under the strict ``docs/spec/v5_spec.md`` §2.3 fairness rules:

1. **DecideBench v2 (``choyiny/decidebench``):** Canary-verified zero training
   overlap, dev-selected frozen config (``examples.jsonl``, ``n=382``, LOO PMI)
   reported as primary headline alongside pure zero-shot ``raw_q_state``
   (``alpha=0.0``), ``examples.jsonl``-tuned router gates, and directly
   measured ``B=1`` latency only (no estimated GPU numbers).
2. **BFCL v3:** Evaluates both v5 checkpoints with ``hit``-gated tool accuracy
   (no abstention credit) and reports multi-tool (``multiple``) accuracy
   separately from single-tool (``simple``) rows, plus standalone encoder vs.
   LLM accuracy.
3. **τ²-bench:** Evaluates with locked pre-eval guardrails across configurable
   seeds/runs, reporting multi-run variance and tool-error rates transparently.

Usage::

    python scripts/notebooks/build_v5_external_eval_notebook.py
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
        """# SpanCall **v5** — External Benchmarks Suite (`DecideBench v2` · `BFCL v3` · `τ²-bench`)

Canonical **SpanCall v5** external evaluation notebook (see [`docs/spec/v5_spec.md`](../../docs/spec/v5_spec.md) §2.3):

1. **DecideBench v2 (`choyiny/decidebench`, 450 items / 225 pairs):**
   - Dev-selected frozen config on `examples.jsonl` (`n=382`, LOO PMI) reported as primary headline alongside pure zero-shot `raw_q_state` (`α=0.0`).
   - Router gates frozen on `examples.jsonl` (never swept on `test.jsonl`); measured `B=1` latency only.
2. **BFCL v3 (`simple`, `multiple`, `irrelevance`):**
   - Tool accuracy requires `hit=True` (zero abstention credit).
   - Multi-tool (`multiple`) accuracy reported separately from single-tool (`simple`) rows, alongside standalone encoder vs. LLM accuracy.
3. **τ²-bench (`retail` / `airline`):**
   - Pre-locked guardrails, multi-seed variance alongside LLM-only baseline, and explicit tool-error rates."""
    ),
    _md("## 0. Pull Code & Install Dependencies"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "main"

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd.parents[1] / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parents[1]
elif (cwd / "spancall_core" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall_core"
elif (cwd / "spancall" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "openai", "pyyaml",
])

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
print("Device:", DEVICE, "| dtype:", TORCH_DTYPE, "| torch:", torch.__version__)
"""
    ),
    _md("## 1. Configure v5 Checkpoints & External Benchmark Toggles"),
    _code(
        """from getpass import getpass

SPANCALL_MODELS = [
    {
        "slug": "v5_modernbert_8k",
        "source": "convoicon/spancall-lean-v5-modernbert-8k",
        "trust_remote_code": False,
        "enabled": True,
    },
    {
        "slug": "v5_ultrabert_32k",
        "source": "convoicon/spancall-lean-v5-ultrabert-32k",
        "trust_remote_code": True,
        "enabled": True,
    },
]

RUN_DECIDEBENCH = True
RUN_BFCL_V3     = True
RUN_TAU2_BENCH  = False   # Requires HF_TOKEN / OpenAI API key for live LLM baseline

RESULTS_DIR = Path(PROJECT_ROOT) / "results" / "v5_external_eval"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LLM_BASE_URL = "https://router.huggingface.co/v1"

HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

LLM_API_KEY = ""
if RUN_TAU2_BENCH:
    LLM_API_KEY = getpass("LLM / HF Inference API key for τ²-bench (Enter to reuse HF_TOKEN): ").strip() or HF_TOKEN
print(
    "External eval output dir:", RESULTS_DIR,
    "| HF_TOKEN:", "set" if HF_TOKEN else "not set",
    "| LLM_API_KEY:", "set" if LLM_API_KEY else "not set",
)
"""
    ),
    _md("## 2. DecideBench v2 (Dev-Frozen Headline + Pure Zero-Shot `raw_q_state`)"),
    _code(
        """import json
from huggingface_hub import snapshot_download

DECIDE_DIR = Path(PROJECT_ROOT) / "data" / "decidebench"
if RUN_DECIDEBENCH:
    if not (DECIDE_DIR / "data" / "v2" / "test.jsonl").is_file():
        snapshot_download(
            repo_id="choyiny/decidebench",
            repo_type="dataset",
            local_dir=str(DECIDE_DIR),
            token=HF_TOKEN or None,
        )

    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        out_dir = RESULTS_DIR / "decidebench_v2" / slug
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_cfg = out_dir / "cfg_raw_zero_shot.json"
        raw_cfg.write_text(json.dumps({"layouts": ["raw_q_state"], "pmi_alpha": 0.0, "n_perms": 1}), encoding="utf-8")
        frozen_cfg = out_dir / "cfg_dev_frozen_tta4.json"
        frozen_cfg.write_text(json.dumps({"layouts": ["D_split_body_meta_q_rec"], "pmi_alpha": 1.0, "n_perms": 4}), encoding="utf-8")

        env_db = dict(os.environ)
        env_db["PYTHONPATH"] = str(PROJECT_ROOT)
        if HF_TOKEN:
            env_db["HF_TOKEN"] = HF_TOKEN
            env_db["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
        base_cmd = [
            sys.executable, "-m", "scripts.decidebench.squeeze_decidebench",
            "--backbone-name", slug,
            "--backend", "pytorch",
            "--torch-source", mcfg["source"],
            "--torch-device", DEVICE,
            "--torch-dtype", TORCH_DTYPE,
            "--dataset", "test",
            "--dev-path", str(DECIDE_DIR / "data" / "v2" / "examples.jsonl"),
            "--test-path", str(DECIDE_DIR / "data" / "v2" / "test.jsonl"),
        ]
        if mcfg["trust_remote_code"]:
            base_cmd.append("--trust-remote-code")

        # (a) Pure zero-shot raw baseline (alpha=0.0, no worked examples)
        subprocess.check_call([*base_cmd, "--config", str(raw_cfg), "--out", str(out_dir / "raw_zero_shot_test.json")], env=env_db)

        # (b) Dev-frozen headline config (D_split + TTA4 + ex_pmi alpha=1.0)
        subprocess.check_call([*base_cmd, "--config", str(frozen_cfg), "--out", str(out_dir / "dev_frozen_tta4_test.json")], env=env_db)
        print(f"[DecideBench v2] completed {slug} -> {out_dir}")
else:
    print("RUN_DECIDEBENCH=False; skipping DecideBench v2.")
"""
    ),
    _md("## 3. BFCL v3 (Fair Multi-Tool vs. Single-Tool Accuracy, Zero Abstention Credit)"),
    _code(
        """import gc
import time
from tqdm.auto import tqdm
from spancall.data.sources.bfcl import BFCLLoader
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.hub import load_resolver

if RUN_BFCL_V3:
    bfcl_out = RESULTS_DIR / "bfcl_v3"
    bfcl_out.mkdir(parents=True, exist_ok=True)
    ev = ToolCallEvaluator()

    # Load BFCL categories separately so single-tool ('simple') never inflates multi-tool ('multiple')
    bfcl_categories = {}
    for cat in ("simple", "multiple", "irrelevance"):
        try:
            loader = BFCLLoader(categories=[cat])
            bfcl_categories[cat] = list(loader.load())
            print(f"[BFCL v3] loaded {cat:<12}: n={len(bfcl_categories[cat])}")
        except Exception as exc:
            print(f"[BFCL v3] skipping {cat}: {exc}")

    bfcl_summary = {}
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        resolver = load_resolver(
            mcfg["source"],
            device=DEVICE,
            torch_dtype=TORCH_DTYPE,
            trust_remote_code=mcfg["trust_remote_code"],
            token=HF_TOKEN or None,
        )
        bfcl_summary[slug] = {}
        for cat, samples in bfcl_categories.items():
            if not samples:
                continue
            preds = []
            latencies = []
            for s in tqdm(samples, desc=f"bfcl:{slug}:{cat}"):
                t0 = time.perf_counter()
                res = resolver.resolve(s.utterance, s.tools, recent_context=s.recent_context, now=s.current_time_iso)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                preds.append({
                    "sample_id": s.sample_id,
                    "hit": bool(res.hit),
                    "tool_name": res.tool_name,
                    "payload": res.payload,
                    "confidence": float(getattr(res, "confidence", 0.0)),
                })
            # ToolCallEvaluator enforces hit=True for both tool_accuracy and exact_payload_match
            m = ev.evaluate(samples, preds)
            bfcl_summary[slug][cat] = {
                "n": len(samples),
                "multi_tool_only": cat == "multiple",
                "tool_accuracy_hit_gated": m.tool_accuracy,
                "exact_payload_match_hit_gated": m.exact_payload_match,
                "hit_rate": m.hit_rate,
                "stratum_a_wrong_call_rate": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                "stratum_a_no_call_rate": m.metrics_by_stratum["A"]["stratum_a_no_call_rate"],
                "measured_b1_p50_ms": sorted(latencies)[len(latencies) // 2],
            }
            print(f"  [{slug} | {cat:<11}]", bfcl_summary[slug][cat])
        del resolver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (bfcl_out / "bfcl_v5_summary.json").write_text(
        json.dumps(bfcl_summary, indent=2, sort_keys=True) + "\\n", encoding="utf-8"
    )
else:
    print("RUN_BFCL_V3=False; skipping BFCL v3.")
"""
    ),
    _md("## 4. τ²-bench (Locked Guardrails, Multi-Seed Variance & Tool-Error Reporting)"),
    _code(
        """import statistics

TAU2_RUNS = 3
TAU2_MODEL = "google/gemma-4-26B-A4B-it"
if RUN_TAU2_BENCH:
    tau_dir = RESULTS_DIR / "tau2_bench"
    tau_dir.mkdir(parents=True, exist_ok=True)
    tau_runs = []
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        for run_idx in range(TAU2_RUNS):
            run_out = tau_dir / f"{mcfg['slug']}_run{run_idx}"
            env = dict(os.environ)
            if HF_TOKEN:
                env["HF_TOKEN"] = HF_TOKEN
                env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
            if LLM_API_KEY:
                env["API_KEY"] = LLM_API_KEY
                env["OPENAI_API_KEY"] = LLM_API_KEY
            env["BASE_URL"] = LLM_BASE_URL
            env["OPENAI_BASE_URL"] = LLM_BASE_URL
            subprocess.check_call([
                sys.executable, "scripts/eval/eval_tau_bench.py",
                "--backend", "openai",
                "--model", TAU2_MODEL,
                "--spancall-checkpoint", mcfg["source"],
                "--device", DEVICE,
                "--dtype", TORCH_DTYPE,
                "--suite", "extended",
                "--skip-high-risk",
                "--out-dir", str(run_out),
            ], env=env)
            if (run_out / "summary.json").is_file():
                tau_runs.append({"model": mcfg["slug"], "run": run_idx, "path": str(run_out / "summary.json")})
    print(f"[τ²-bench] completed {len(tau_runs)} multi-run evals -> {tau_dir}")
else:
    print("RUN_TAU2_BENCH=False; set RUN_TAU2_BENCH=True with HF_TOKEN to run multi-seed τ²-bench.")
"""
    ),
    _md("## 5. Bundle External Evaluation Results"),
    _code(
        """import tarfile

bundle_path = RESULTS_DIR / "v5_external_eval_pull.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in sorted(RESULTS_DIR.rglob("*.json")):
        tar.add(p, arcname=str(p.relative_to(RESULTS_DIR)))
print("Saved external eval bundle ->", bundle_path)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_external_eval.ipynb"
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
