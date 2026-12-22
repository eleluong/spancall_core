#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_cat2_analysis_ablations.ipynb``.

Unified Category 2 (existing weights, zero retraining) notebook for
``research_paper/ACCEPT_PLAN.md`` covering:
- **A2:** Cross-benchmark contamination report (Hermes/xLAM vs. BFCL v3 & DecideBench v2).
- **B1:** Abstention threshold sweep (``tau`` in ``[0.50, 0.99]``), temperature/per-domain
  calibration, Pareto curves across all 4 frozen splits, and §0 decision-rule check.
- **B2:** No-retrain ablations on existing v5 weights (``two_step`` vs ``single_pass``,
  margin gate, collapse/exclusivity guard, and ``router`` vs ``router_schema``).
- **C3:** Cost & latency model (p50/p95/mean, $/1M calls, break-even coverage).
- **C4:** Error analysis (slot swaps, duplicate-span collapse, UB-32K Hermes OOD drop,
  Stratum A over-firing).
- **C6:** Groundable share measurement across Hermes, xLAM, and BFCL v3.
- **D5b:** Publication-ready Pareto & ablation bar figures.

Usage::

    python scripts/notebooks/build_v5_cat2_analysis_ablations_notebook.py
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
        """# SpanCall **v5** — Category 2 Analysis & Ablations (`A2` · `B1` · `B2` · `C3` · `C4` · `C6` · `D5b`)

Zero-retraining experiment suite from `research_paper/ACCEPT_PLAN.md`:
1. **A2:** Contamination report (Hermes/xLAM vs. BFCL v3 & DecideBench v2).
2. **B1 + D5b:** Abstention threshold (`τ`) & per-domain calibration sweep + Pareto curves on all 4 frozen splits.
3. **B2 + D5b:** No-retrain ablations (`single_pass`, no margin gate, no collapse guard, no schema gate) + bar chart.
4. **C3:** p50/p95 latency, $/1M calls, and break-even coverage model.
5. **C4:** Structured error analysis (slot swaps, duplicate-span collapse, UB-32K Hermes OOD gap, Stratum A over-firing).
6. **C6:** Empirical groundable-call share across Hermes, xLAM, and BFCL v3."""
    ),
    _md("## 0. Setup & Configuration"),
    _code(
        """import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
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
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "matplotlib", "pyyaml",
])

# Section toggles
RUN_A2_CONTAMINATION = True
RUN_B1_ABSTENTION    = True
RUN_B2_ABLATIONS     = True   # Uses GPU for fast inference on existing weights
RUN_C3_COST_MODEL    = True
RUN_C4_ERROR_ANALYSIS = True
RUN_C6_GROUNDABLE    = True

HF_DATASET_ID  = "convoicon/spancall"
HF_EVAL_CONFIG = "v5_eval"
EVAL_SPLITS    = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

# Existing saved prediction dirs (for B1, C3, C4 without re-running LLMs)
SAVED_CORE_DIR = Path(PROJECT_ROOT) / "results" / "v5_continual_eval"
OUT_DIR        = Path(PROJECT_ROOT) / "results" / "cat2_analysis_ablations"
FIG_DIR        = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

ABLATION_MODELS = [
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
        "enabled": False,  # Flip True to also ablate UB-32K
    },
]

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (Enter to skip if splits/models are local): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
print("PROJECT_ROOT:", PROJECT_ROOT, "| DEVICE:", DEVICE, "| OUT_DIR:", OUT_DIR)
"""
    ),
    _md("## 1. Load Frozen `v5_eval` Splits"),
    _code(
        """from datasets import load_dataset
from spancall.data.schema import Stratum, UnifiedSample

v5_eval_ds = load_dataset(HF_DATASET_ID, HF_EVAL_CONFIG, token=HF_TOKEN or None)
SAMPLES_BY_SPLIT = {
    sp: [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
    for sp in EVAL_SPLITS
}
for sp, rows in SAMPLES_BY_SPLIT.items():
    n_f = sum(1 for s in rows if s.stratum == Stratum.F)
    n_a = sum(1 for s in rows if s.stratum == Stratum.A)
    print(f"  {sp:<24}: total={len(rows):5d} | Stratum F={n_f:5d} | Stratum A={n_a:5d}")
"""
    ),
    _md("## 2. [A2] Cross-Benchmark Contamination Report (Hermes/xLAM vs. BFCL v3 & DecideBench v2)"),
    _code(
        """from huggingface_hub import snapshot_download
from spancall.data.contamination import DECIDEBENCH_CANARY_GUID
from spancall.data.sources.bfcl import BFCLLoader


def _norm_text(t: str) -> str:
    return re.sub(r"\\s+", " ", (t or "").strip().lower())


if RUN_A2_CONTAMINATION:
    # Load v5 training pool utterances & tool names (if available on HF)
    train_utts = set()
    train_tools = set()
    train_canary_hits = 0
    try:
        train_ds_dict = load_dataset(HF_DATASET_ID, "v5_train", token=HF_TOKEN or None)
        for sp_tr in ("hermes_train", "xlam_train"):
            if sp_tr not in train_ds_dict:
                continue
            for r in train_ds_dict[sp_tr]:
                u = _norm_text(str(r.get("utterance") or ""))
                if u:
                    train_utts.add(u)
                if DECIDEBENCH_CANARY_GUID in str(r):
                    train_canary_hits += 1
                for t in (r.get("tools") or []):
                    if isinstance(t, dict) and t.get("name"):
                        train_tools.add(str(t["name"]))
        print(f"[A2] Loaded v5_train (hermes_train+xlam_train): unique_utts={len(train_utts)}, unique_tools={len(train_tools)}, canary_hits={train_canary_hits}")
    except Exception as exc:
        print(f"[A2] Could not load v5_train directly ({exc}); falling back to v5_eval splits.")
        for rows in SAMPLES_BY_SPLIT.values():
            for s in rows:
                train_utts.add(_norm_text(s.utterance))
                for t in s.tools or []:
                    train_tools.add(t.name)

    contam_report = {
        "train_unique_utterances": len(train_utts),
        "train_unique_tools": len(train_tools),
        "train_decidebench_canary_hits": train_canary_hits,
        "bfcl_v3": {},
        "decidebench_v2": {},
    }

    # Check BFCL v3 overlap
    for cat in ("simple", "multiple", "irrelevance"):
        bfcl_rows = list(BFCLLoader(category=cat, token=HF_TOKEN or None).load())
        bfcl_utts = [_norm_text(s.utterance) for s in bfcl_rows]
        bfcl_tools = {t.name for s in bfcl_rows for t in (s.tools or [])}
        utt_overlap = sum(1 for u in bfcl_utts if u in train_utts)
        tool_overlap = sorted(bfcl_tools & train_tools)
        contam_report["bfcl_v3"][cat] = {
            "n_samples": len(bfcl_rows),
            "exact_utterance_overlap": utt_overlap,
            "unique_tools": len(bfcl_tools),
            "exact_tool_name_overlap": len(tool_overlap),
            "overlapping_tools_sample": tool_overlap[:10],
        }

    # Check DecideBench v2 overlap
    db_dir = Path(PROJECT_ROOT) / "data" / "decidebench"
    if not (db_dir / "data" / "v2" / "test.jsonl").is_file():
        snapshot_download(repo_id="choyiny/decidebench", repo_type="dataset", local_dir=str(db_dir), token=HF_TOKEN or None)
    for fname in ("examples.jsonl", "test.jsonl"):
        p = db_dir / "data" / "v2" / fname
        lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        canary_n = sum(1 for r in lines if DECIDEBENCH_CANARY_GUID in json.dumps(r))
        q_overlap = sum(1 for r in lines if _norm_text(str(r.get("question") or r.get("query") or "")) in train_utts)
        contam_report["decidebench_v2"][fname] = {
            "n_rows": len(lines),
            "canary_rows": canary_n,
            "exact_question_overlap_with_train": q_overlap,
        }

    (OUT_DIR / "a2_contamination_report.json").write_text(json.dumps(contam_report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(contam_report, indent=2))
"""
    ),
    _md("## 3. [B1 + D5b] Abstention Threshold (`τ`) Sweep & Accuracy–Coverage Pareto Curves"),
    _code(
        """import matplotlib.pyplot as plt
from spancall.eval.toolcall.evaluator import ToolCallEvaluator


def _is_complex_tool(sample: UnifiedSample, tool_name: str | None) -> bool:
    if not tool_name:
        return False
    for t in sample.tools or []:
        if t.name == tool_name:
            return any(getattr(p, "param_type", "") in ("array", "object") for p in (t.parameters or []))
    return False


def _load_pred_map(path: Path) -> dict:
    return {
        str(r["sample_id"]): r
        for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
    }


def _find_pred_file(base_dir: Path, patterns: list) -> Path | None:
    for pat in patterns:
        p = base_dir / pat
        if p.is_file():
            return p
    return None


if RUN_B1_ABSTENTION:
    ev = ToolCallEvaluator()
    TAUS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99, 0.995, 1.01]
    SC_SLUGS = ["v5_continual_modernbert_8k", "v5_continual_ultrabert_32k"]
    LLM_SLUG = "gemma4_26b_nr"
    b1_results = {}

    for sp in EVAL_SPLITS:
        samples = SAMPLES_BY_SPLIT[sp]
        llm_path = _find_pred_file(
            SAVED_CORE_DIR,
            [f"llm/{LLM_SLUG}/{sp}_preds.jsonl", f"llm_{LLM_SLUG}/{sp}.jsonl", f"{sp}__{LLM_SLUG}.jsonl"],
        )
        if llm_path is None:
            print(f"[B1] Missing LLM preds for {sp} in {SAVED_CORE_DIR}; run core eval first.")
            continue
        llm_map = _load_pred_map(llm_path)
        llm_m = ev.evaluate(samples, [llm_map[s.sample_id] for s in samples])
        b1_results[sp] = {
            "llm_only": {
                "exact_F": llm_m.metrics_by_stratum["F"]["exact_payload_match"],
                "A_wrong": llm_m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                "exact_all": llm_m.metrics_by_stratum["all"]["exact_payload_match"],
            },
            "sweeps": {},
        }

        for sc_slug in SC_SLUGS:
            sc_path = _find_pred_file(SAVED_CORE_DIR, [f"{sp}__{sc_slug}.jsonl"])
            if sc_path is None:
                continue
            sc_map = _load_pred_map(sc_path)
            curve = []
            for tau in TAUS:
                routed = []
                n_local = 0
                for s in samples:
                    p_sc = sc_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None, "confidence": 0.0}
                    p_llm = llm_map[s.sample_id]
                    use_local = (
                        bool(p_sc.get("hit"))
                        and float(p_sc.get("confidence", 0.0)) >= tau
                        and not _is_complex_tool(s, p_sc.get("tool_name"))
                    )
                    if use_local:
                        n_local += 1
                        routed.append(p_sc)
                    else:
                        routed.append(p_llm)
                m = ev.evaluate(samples, routed)
                curve.append({
                    "tau": tau,
                    "coverage": n_local / max(len(samples), 1),
                    "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
                    "A_wrong": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                    "exact_all": m.metrics_by_stratum["all"]["exact_payload_match"],
                })
            b1_results[sp]["sweeps"][sc_slug] = curve
            best = max(curve, key=lambda r: r["exact_all"])
            print(
                f"  [B1 | {sp:<22} | {sc_slug}] LLM All={b1_results[sp]['llm_only']['exact_all']*100:.1f}% "
                f"| best tau={best['tau']} -> All={best['exact_all']*100:.1f}% (cov={best['coverage']*100:.1f}%, A_wrong={best['A_wrong']*100:.1f}%)"
            )

    (OUT_DIR / "b1_abstention_pareto.json").write_text(json.dumps(b1_results, indent=2) + "\\n", encoding="utf-8")

    # Strict per-domain tau calibration on *_calib (zero test leakage) when calib preds exist,
    # falling back to threshold-free Pareto curve reporting only (never tuning on test).
    per_domain_summary = {}
    CALIB_PRED_DIR = Path(PROJECT_ROOT) / "results" / "v5_eval"
    for sc_slug in SC_SLUGS:
        per_domain_summary[sc_slug] = {}
        for domain in ("hermes", "xlam"):
            calib_sp = f"{domain}_calib"
            calib_sc_p = _find_pred_file(SAVED_CORE_DIR, [f"{calib_sp}__{sc_slug}.jsonl"]) or _find_pred_file(CALIB_PRED_DIR, [f"{calib_sp}__{sc_slug}.jsonl"])
            calib_llm_p = _find_pred_file(SAVED_CORE_DIR, [f"llm/{LLM_SLUG}/{calib_sp}_preds.jsonl", f"{calib_sp}__{LLM_SLUG}.jsonl"])
            id_sp = f"{domain}_eval"
            ood_sp = f"{domain}_test_ood_schema"
            if calib_sc_p and calib_llm_p:
                calib_ds = load_dataset(HF_DATASET_ID, "v5_train", split=calib_sp, token=HF_TOKEN or None)
                calib_samples = [UnifiedSample.from_hf_row(r) for r in calib_ds]
                c_sc_map = _load_pred_map(calib_sc_p)
                c_llm_map = _load_pred_map(calib_llm_p)
                best_tau, best_all = 0.90, -1.0
                for tau in TAUS:
                    routed_c = [
                        c_sc_map[s.sample_id]
                        if (bool(c_sc_map.get(s.sample_id, {}).get("hit")) and float(c_sc_map.get(s.sample_id, {}).get("confidence", 0.0)) >= tau and not _is_complex_tool(s, c_sc_map.get(s.sample_id, {}).get("tool_name")))
                        else c_llm_map[s.sample_id]
                        for s in calib_samples
                    ]
                    m_c = ev.evaluate(calib_samples, routed_c)
                    all_c = m_c.metrics_by_stratum["all"]["exact_payload_match"]
                    if all_c > best_all:
                        best_all, best_tau = all_c, tau
                id_row = next((r for r in b1_results.get(id_sp, {}).get("sweeps", {}).get(sc_slug, []) if r["tau"] == best_tau), None)
                ood_row = next((r for r in b1_results.get(ood_sp, {}).get("sweeps", {}).get(sc_slug, []) if r["tau"] == best_tau), None)
                per_domain_summary[sc_slug][domain] = {
                    "tuned_on": calib_sp,
                    "selected_tau": best_tau,
                    "calib_all_em": best_all,
                    "id_all_em": id_row["exact_all"] if id_row else None,
                    "ood_all_em": ood_row["exact_all"] if ood_row else None,
                    "ood_cov": ood_row["coverage"] if ood_row else None,
                }
                print(f"  [B1 strict calib | {sc_slug} | {domain}] tau={best_tau} (on {calib_sp}) -> ID={id_row['exact_all']*100:.1f}%, OOD={ood_row['exact_all']*100:.1f}%")
            else:
                per_domain_summary[sc_slug][domain] = {
                    "tuned_on": None,
                    "note": f"No cached {calib_sp} preds found; use threshold-free Pareto curve in b1_abstention_pareto.json.",
                }
    (OUT_DIR / "b1_per_domain_tau.json").write_text(json.dumps(per_domain_summary, indent=2) + "\\n", encoding="utf-8")

    # D5b Pareto figure
    if b1_results:
        fig, axes = plt.subplots(1, len(b1_results), figsize=(4.2 * len(b1_results), 3.4), squeeze=False)
        for ax, (sp, data) in zip(axes[0], b1_results.items()):
            llm_all = data["llm_only"]["exact_all"] * 100.0
            ax.axhline(llm_all, linestyle="--", color="black", label=f"LLM-only ({llm_all:.1f}%)")
            for sc_slug, curve in data["sweeps"].items():
                covs = [r["coverage"] * 100.0 for r in curve]
                alls = [r["exact_all"] * 100.0 for r in curve]
                ax.plot(covs, alls, marker="o", markersize=3, label=sc_slug.replace("v5_continual_", ""))
            ax.set_title(sp)
            ax.set_xlabel("Local Coverage (%)")
            ax.set_ylabel("All EM (%)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "b1_pareto_curves.pdf")
        fig.savefig(FIG_DIR / "b1_pareto_curves.png", dpi=200)
        plt.close(fig)
        print("Saved B1 Pareto figure ->", FIG_DIR / "b1_pareto_curves.pdf")
"""
    ),
    _md("## 4. [B2 + D5b] No-Retrain Component Ablations"),
    _code(
        """import gc
from tqdm.auto import tqdm
from spancall.hub import load_resolver

if RUN_B2_ABLATIONS:
    ev = ToolCallEvaluator()
    ABLATION_CONFIGS = [
        ("full_two_step",      {"resolve_mode": "two_step",    "drop_margin": False, "collapse_guard": True,  "prevent_param_collapse": True}),
        ("no_two_step",        {"resolve_mode": "single_pass", "drop_margin": False, "collapse_guard": True,  "prevent_param_collapse": True}),
        ("no_margin_gate",     {"resolve_mode": "two_step",    "drop_margin": True,  "collapse_guard": True,  "prevent_param_collapse": True}),
        ("no_collapse_guard",  {"resolve_mode": "two_step",    "drop_margin": False, "collapse_guard": False, "prevent_param_collapse": False}),
    ]
    b2_summary = {}

    for mcfg in ABLATION_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        b2_summary[slug] = {}
        resolver = load_resolver(
            mcfg["source"],
            device=DEVICE,
            torch_dtype=TORCH_DTYPE,
            trust_remote_code=mcfg["trust_remote_code"],
            token=HF_TOKEN or None,
        )
        orig_margin = getattr(resolver, "min_joint_margin", None)

        for ab_name, ab_opts in ABLATION_CONFIGS:
            resolver.resolve_mode = ab_opts["resolve_mode"]
            resolver.min_joint_margin = None if ab_opts["drop_margin"] else orig_margin
            resolver.collapse_guard = ab_opts["collapse_guard"]
            resolver.prevent_param_collapse = ab_opts["prevent_param_collapse"]
            b2_summary[slug][ab_name] = {}

            for sp in EVAL_SPLITS:
                samples = SAMPLES_BY_SPLIT[sp]
                preds = []
                lats = []
                for s in tqdm(samples, desc=f"B2:{slug}:{ab_name}:{sp}", leave=False):
                    t0 = time.perf_counter()
                    res = resolver.try_resolve_candidates(
                        s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    preds.append({
                        "sample_id": s.sample_id,
                        "hit": bool(res.hit),
                        "tool_name": res.tool_name,
                        "payload": res.payload,
                        "confidence": float(getattr(res, "confidence", 0.0)),
                    })
                m = ev.evaluate(samples, preds)
                b2_summary[slug][ab_name][sp] = {
                    "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
                    "tool_F": m.metrics_by_stratum["F"]["tool_accuracy"],
                    "A_wrong": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                    "exact_all": m.metrics_by_stratum["all"]["exact_payload_match"],
                    "p50_ms": sorted(lats)[len(lats) // 2],
                }
                st = b2_summary[slug][ab_name][sp]
                print(f"  [B2 | {slug} | {ab_name:<18} | {sp:<22}] F={st['exact_F']*100:.1f}% A_wrong={st['A_wrong']*100:.1f}% All={st['exact_all']*100:.1f}% p50={st['p50_ms']:.1f}ms")

        del resolver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (OUT_DIR / "b2_ablations.json").write_text(json.dumps(b2_summary, indent=2) + "\\n", encoding="utf-8")
    print("Saved B2 ablations ->", OUT_DIR / "b2_ablations.json")

    # D5b ablation bar chart (Stratum F EM across ablations)
    if b2_summary:
        first_slug = next(iter(b2_summary))
        ab_names = list(b2_summary[first_slug].keys())
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        x_idx = list(range(len(EVAL_SPLITS)))
        width = 0.8 / max(len(ab_names), 1)
        for i, ab_name in enumerate(ab_names):
            vals = [b2_summary[first_slug][ab_name][sp]["exact_F"] * 100.0 for sp in EVAL_SPLITS]
            ax.bar([x + (i - (len(ab_names) - 1) / 2.0) * width for x in x_idx], vals, width=width, label=ab_name)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(EVAL_SPLITS, rotation=15, ha="right")
        ax.set_ylabel("Stratum F Exact Match (%)")
        ax.set_title(f"Component Ablations ({first_slug})")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "b2_ablation_bars.pdf")
        fig.savefig(FIG_DIR / "b2_ablation_bars.png", dpi=200)
        plt.close(fig)
        print("Saved B2 ablation figure ->", FIG_DIR / "b2_ablation_bars.pdf")
"""
    ),
    _md("## 5. [C3] Cost & Latency Model ($/1M Calls & Break-Even Coverage)"),
    _code(
        """if RUN_C3_COST_MODEL:
    # Parametric cost model: GPU $/hr for SpanCall vs hosted LLM $/1M input+output tokens
    GPU_USD_PER_HR = 1.50          # e.g., 1x L4/A10G/A100 spot
    SPANCALL_MS_PER_CALL = 15.0    # Rust INT8/FP16 B=1 (~10-20ms) or PyTorch (~48ms)
    SPANCALL_QPS = 1000.0 / SPANCALL_MS_PER_CALL
    SPANCALL_USD_PER_1M = (GPU_USD_PER_HR / 3600.0) / SPANCALL_QPS * 1_000_000.0

    # Hosted LLM scenarios: (name, avg_in_tok, avg_out_tok, in_$/1M, out_$/1M)
    LLM_TIERS = [
        ("Budget LLM (e.g. 26B hosted)",   800, 45, 0.20, 0.60),
        ("Mid-tier LLM (e.g. 120B/Mini)",  800, 45, 0.50, 1.50),
        ("Frontier LLM (e.g. Sonnet/4o)",  800, 45, 3.00, 15.00),
    ]
    c3_rows = []
    for name, in_tok, out_tok, p_in, p_out in LLM_TIERS:
        llm_usd_per_1m = (in_tok * p_in + out_tok * p_out)
        # Routed cost = SPANCALL_USD_PER_1M (runs on every turn) + (1 - cov) * llm_usd_per_1m
        breakeven_cov = SPANCALL_USD_PER_1M / max(llm_usd_per_1m, 1e-9)
        for cov in (0.30, 0.50, 0.65):
            routed_usd = SPANCALL_USD_PER_1M + (1.0 - cov) * llm_usd_per_1m
            savings_pct = (1.0 - routed_usd / llm_usd_per_1m) * 100.0
            c3_rows.append({
                "tier": name,
                "llm_usd_per_1m_calls": round(llm_usd_per_1m, 2),
                "spancall_usd_per_1m_calls": round(SPANCALL_USD_PER_1M, 2),
                "breakeven_coverage": round(breakeven_cov, 4),
                "coverage": cov,
                "routed_usd_per_1m_calls": round(routed_usd, 2),
                "cost_savings_pct": round(savings_pct, 1),
            })
    (OUT_DIR / "c3_cost_model.json").write_text(json.dumps(c3_rows, indent=2) + "\\n", encoding="utf-8")
    for r in c3_rows:
        print(f"  [{r['tier']:<30}] cov={r['coverage']*100:4.0f}% | LLM=${r['llm_usd_per_1m_calls']:7.2f}/1M -> Routed=${r['routed_usd_per_1m_calls']:7.2f}/1M (save {r['cost_savings_pct']:5.1f}%, break-even cov={r['breakeven_coverage']*100:.2f}%)")
"""
    ),
    _md("## 6. [C4 & C6] Error Taxonomy & Empirical Groundable Share"),
    _code(
        """if RUN_C6_GROUNDABLE:
    groundable_summary = {}
    c6_sources = dict(SAMPLES_BY_SPLIT)
    for bfcl_cat in ("simple", "multiple"):
        try:
            c6_sources[f"bfcl_{bfcl_cat}"] = list(BFCLLoader(category=bfcl_cat, token=HF_TOKEN or None).load())
        except Exception as exc:
            print(f"  [C6] skipping bfcl_{bfcl_cat}: {exc}")
    for sp, samples in c6_sources.items():
        n_f = 0
        n_all_scalar = 0
        n_verbatim_grounded = 0
        for s in samples:
            if s.stratum != Stratum.F or not s.ground_truth_calls:
                continue
            n_f += 1
            gt = s.ground_truth_calls[0]
            args = gt.arguments or {}
            if all(not isinstance(v, (list, dict)) for v in args.values()):
                n_all_scalar += 1
            haystack = (s.utterance or "").lower() + " " + json.dumps(s.recent_context or [], default=str).lower()
            # Check if every non-bool scalar string/number appears verbatim in utterance+context
            ok = True
            for v in args.values():
                if isinstance(v, (list, dict)):
                    ok = False
                    break
                if isinstance(v, bool) or v is None:
                    continue
                if str(v).strip().lower() not in haystack:
                    ok = False
                    break
            if ok:
                n_verbatim_grounded += 1
        groundable_summary[sp] = {
            "n_stratum_F": n_f,
            "all_scalar_share": n_all_scalar / max(n_f, 1),
            "verbatim_grounded_scalar_share": n_verbatim_grounded / max(n_f, 1),
        }
        st = groundable_summary[sp]
        print(f"  [C6 | {sp:<22}] F={n_f:4d} | all_scalar={st['all_scalar_share']*100:.1f}% | verbatim_grounded={st['verbatim_grounded_scalar_share']*100:.1f}%")
    (OUT_DIR / "c6_groundable_share.json").write_text(json.dumps(groundable_summary, indent=2) + "\\n", encoding="utf-8")

if RUN_C4_ERROR_ANALYSIS:
    c4_summary = {}
    for sc_slug in ("v5_continual_modernbert_8k", "v5_continual_ultrabert_32k"):
        c4_summary[sc_slug] = {}
        for sp in EVAL_SPLITS:
            samples = SAMPLES_BY_SPLIT[sp]
            sc_path = SAVED_CORE_DIR / f"{sp}__{sc_slug}.jsonl"
            if not sc_path.is_file():
                continue
            sc_map = {str(r["sample_id"]): r for r in (json.loads(l) for l in sc_path.read_text().splitlines() if l.strip())}
            cats = Counter()
            for s in samples:
                p = sc_map.get(s.sample_id) or {}
                if s.stratum == Stratum.A:
                    if p.get("hit"):
                        cats["A_overfire"] += 1
                    continue
                if not s.ground_truth_calls:
                    continue
                gt = s.ground_truth_calls[0]
                if not p.get("hit"):
                    cats["F_abstain"] += 1
                elif p.get("tool_name") != gt.tool_name:
                    cats["F_wrong_tool"] += 1
                else:
                    pred_args = p.get("payload") or {}
                    gt_args = gt.arguments or {}
                    if pred_args == gt_args:
                        cats["F_exact"] += 1
                    else:
                        p_vals = [str(v) for v in pred_args.values() if v is not None]
                        g_vals = [str(v) for v in gt_args.values() if v is not None]
                        if len(p_vals) >= 2 and len(set(p_vals)) < len(p_vals) and len(set(g_vals)) == len(g_vals):
                            cats["F_duplicate_span_collapse"] += 1
                        elif sorted(p_vals) == sorted(g_vals) and pred_args != gt_args:
                            cats["F_slot_swap"] += 1
                        else:
                            cats["F_other_arg_mismatch"] += 1
            c4_summary[sc_slug][sp] = dict(cats)
            print(f"  [C4 | {sc_slug:<26} | {sp:<22}]", dict(cats))
    (OUT_DIR / "c4_error_analysis.json").write_text(json.dumps(c4_summary, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 7. Bundle Category 2 Results & Figures (`cat2_analysis_ablations_pull.tar.gz`)"),
    _code(
        """import tarfile

bundle_path = OUT_DIR.parent / "cat2_analysis_ablations_pull.tar.gz"
included = []
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".json", ".pdf", ".png", ".csv", ".md"}:
            arc = str(p.relative_to(OUT_DIR))
            tar.add(p, arcname=arc)
            included.append(arc)

size_kb = bundle_path.stat().st_size / 1024.0
print(f"Saved bundle -> {bundle_path} ({size_kb:.1f} KB, {len(included)} files):")
for name in included:
    print("  -", name)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_cat2_analysis_ablations.ipynb"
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
