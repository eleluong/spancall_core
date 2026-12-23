#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_external_eval.ipynb``.

Unified SpanCall v5 external benchmark notebook covering all three external
benchmarks under the strict ``docs/spec/v5_spec.md`` §2.3 fairness rules:

1. **DecideBench v2 (``choyiny/decidebench``):** Canary-verified zero training
   overlap, dev-selected frozen config (``examples.jsonl``, ``n=382``, LOO PMI)
   reported as primary headline alongside pure zero-shot ``raw_q_state``
   (``alpha=0.0``), ``examples.jsonl``-tuned router gates, and directly
   measured ``B=1`` latency only (no estimated GPU numbers).
2. **BFCL v3:** Evaluates both v5 checkpoints with official multi-candidate BFCL
   AST scoring (``spancall.data.sources.bfcl.evaluate_bfcl_predictions``),
   reporting ``simple_python``, ``multiple``, and Non-Live ``irrelevance``
   separately across standalone encoders, LLM baselines, and combined
   ``router`` / ``router_schema``.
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
2. **BFCL v3 (`simple_python`, `multiple`, Non-Live `irrelevance`):**
   - Scored with official multi-candidate BFCL AST (`spancall.data.sources.bfcl.evaluate_bfcl_predictions`) for direct comparison with the Berkeley Function Calling Leaderboard (`data_non_live.csv`).
   - Reports `simple_python` (400), `multiple` (200), and Non-Live `irrelevance` (240) separately across standalone encoders, cached LLM baselines, and combined `router` / `router_schema`.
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
_candidates = [cwd, *cwd.parents[:2], cwd / "spancall_core", cwd / "spancall"]
PROJECT_ROOT = next((p for p in _candidates if (p / "spancall" / "__init__.py").is_file()), None)
if PROJECT_ROOT is None:
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--no-compile", "-e", ".[model,data,agent]",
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

RUN_DECIDEBENCH = False   # Already complete; set True to re-run DecideBench v2
RUN_BFCL_V3     = True    # Official multi-candidate BFCL AST (evaluate_bfcl_predictions)
RUN_TAU2_BENCH  = False   # Already complete; set True with HF_INFERENCE_TOKEN to re-run τ²-bench

RESULTS_DIR = Path(PROJECT_ROOT) / "results" / "v5_external_eval"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LLM_BASE_URL = "https://router.huggingface.co/v1"

# 1) Hub downloads only (datasets & checkpoints)
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# 2) Upstream LLM inference only (never mixed with HF_TOKEN)
HF_INFERENCE_TOKEN = ""
if RUN_TAU2_BENCH:
    HF_INFERENCE_TOKEN = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
    if not HF_INFERENCE_TOKEN:
        HF_INFERENCE_TOKEN = getpass(
            "Hugging Face Inference token (HF_INFERENCE_TOKEN, for τ²-bench): "
        ).strip()
    if HF_INFERENCE_TOKEN:
        os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN

# Keep alias for downstream cells (strictly HF_INFERENCE_TOKEN, never HF_TOKEN)
LLM_API_KEY = HF_INFERENCE_TOKEN

print(
    "External eval output dir:", RESULTS_DIR,
    "| HF_TOKEN:", "set" if HF_TOKEN else "not set",
    "| HF_INFERENCE_TOKEN:", "set" if HF_INFERENCE_TOKEN else "not set",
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
    _md("## 3. BFCL v3 (Official Multi-Candidate AST via `evaluate_bfcl_predictions`, Standalone LLMs & Combined Router)"),
    _code(
        """import concurrent.futures
import gc
import json
import time
from getpass import getpass
import torch
from openai import OpenAI
from tqdm.auto import tqdm

from spancall.data.sources.bfcl import BFCLLoader, evaluate_bfcl_predictions
from spancall.eval.llm_parity import call_openai_sdk, llm_pred_row, messages_for, openai_tools
from spancall.hub import load_resolver

# Configure standalone LLM baselines for BFCL v3 (v5_spec.md §2.3)
BFCL_LLM_MODELS = [
    {"slug": "gemma4_26b_nr", "model": "google/gemma-4-26B-A4B-it", "reasoning": False, "enabled": True},
    {"slug": "gptoss_120b_r", "model": "openai/gpt-oss-120b",       "reasoning": True,  "enabled": True},
]
RUN_BFCL_LLMS = True
BFCL_LLM_WORKERS = 8

if RUN_BFCL_V3:
    bfcl_out = RESULTS_DIR / "bfcl_v3"
    bfcl_out.mkdir(parents=True, exist_ok=True)
    summary_path = bfcl_out / "bfcl_v5_summary.json"
    bfcl_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    # Load BFCL categories separately so single-tool ('simple') never inflates multi-tool ('multiple')
    bfcl_categories = {}
    for cat in ("simple", "multiple", "irrelevance"):
        try:
            loader = BFCLLoader(category=cat, token=HF_TOKEN or None)
            bfcl_categories[cat] = list(loader.load())
            print(f"[BFCL v3] loaded {cat:<12}: n={len(bfcl_categories[cat])}")
        except Exception as exc:
            print(f"[BFCL v3] skipping {cat}: {exc}")

    if not bfcl_categories:
        raise RuntimeError("No BFCL v3 categories could be loaded; check network / HF_TOKEN.")

    def _summarize(cat, samples, preds, latencies, n_errors=0):
        # Official multi-candidate BFCL AST scoring (evaluate_bfcl_predictions)
        preds_by_id = {str(p["sample_id"]): p for p in preds}
        ev = evaluate_bfcl_predictions(samples, preds_by_id)
        ev.pop("per_row", None)
        ev["multi_tool_only"] = cat == "multiple"
        if n_errors:
            ev["n_errors"] = n_errors
        return ev

    # 1) SpanCall v5 encoders (resumable per-sample JSONL cache + summary)
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        bfcl_summary.setdefault(slug, {})
        missing_cats = [
            c for c in bfcl_categories
            if "accuracy" not in bfcl_summary[slug].get(c, {})
            or not (bfcl_out / f"preds_{slug}_{c}.jsonl").is_file()
        ]
        if not missing_cats:
            print(f"[BFCL v3] {slug} already complete in {summary_path.name}; skipping.")
            continue
        need_infer = [
            c for c in missing_cats
            if not (bfcl_out / f"preds_{slug}_{c}.jsonl").is_file()
        ]
        resolver = (
            load_resolver(
                mcfg["source"],
                device=DEVICE,
                torch_dtype=TORCH_DTYPE,
                trust_remote_code=mcfg["trust_remote_code"],
                token=HF_TOKEN or None,
            )
            if need_infer
            else None
        )
        for cat in missing_cats:
            samples = bfcl_categories[cat]
            cache_p = bfcl_out / f"preds_{slug}_{cat}.jsonl"
            if cache_p.is_file():
                preds = [json.loads(l) for l in cache_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                latencies = [float(p.get("latency_ms", 0.0)) for p in preds]
            else:
                preds, latencies = [], []
                with cache_p.open("w", encoding="utf-8") as fh:
                    for s in tqdm(samples, desc=f"bfcl:{slug}:{cat}"):
                        t0 = time.perf_counter()
                        res = resolver.try_resolve_candidates(
                            s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso
                        )
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        latencies.append(wall_ms)
                        row = {
                            "sample_id": s.sample_id,
                            "hit": bool(res.hit),
                            "tool_name": res.tool_name,
                            "payload": res.payload,
                            "confidence": float(getattr(res, "confidence", 0.0)),
                            "latency_ms": wall_ms,
                        }
                        preds.append(row)
                        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")
            bfcl_summary[slug][cat] = _summarize(cat, samples, preds, latencies)
            print(f"  [{slug} | {cat:<11}]", bfcl_summary[slug][cat])
        if resolver is not None:
            del resolver
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 2) Standalone LLM baselines on the exact same BFCL categories (reuses any cached external_eval LLM preds)
    if RUN_BFCL_LLMS:
        import shutil
        _ext_cache_dirs = sorted(
            (d / "bfcl_v3" for d in (Path(PROJECT_ROOT) / "results").glob("*external_eval") if (d / "bfcl_v3").is_dir()),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        client = None

        for lcfg in BFCL_LLM_MODELS:
            if not lcfg["enabled"]:
                continue
            slug = lcfg["slug"]
            bfcl_summary.setdefault(slug, {})
            extra_body = None if lcfg["reasoning"] else {"reasoning_effort": "none"}

            for cat, samples in bfcl_categories.items():
                cache_path = bfcl_out / f"preds_{slug}_{cat}.jsonl"
                if not cache_path.is_file():
                    for _cdir in _ext_cache_dirs:
                        _cand = _cdir / f"preds_{slug}_{cat}.jsonl"
                        if _cand.is_file() and _cand.resolve() != cache_path.resolve():
                            shutil.copy2(_cand, cache_path)
                            print(f"[BFCL v3] reused cached LLM preds from {_cand} -> {cache_path.name}")
                            break
                cached = {}
                if cache_path.is_file():
                    for line in cache_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if not (row.get("features") or {}).get("llm_error"):
                            cached[str(row["sample_id"])] = row

                todo = [s for s in samples if s.sample_id not in cached]
                if todo:
                    if client is None:
                        api_key = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
                        if not api_key:
                            api_key = getpass("HF Inference token (HF_INFERENCE_TOKEN): ").strip()
                        if not api_key:
                            raise RuntimeError("HF_INFERENCE_TOKEN is required to run uncached BFCL LLM baselines.")
                        os.environ["HF_INFERENCE_TOKEN"] = api_key
                        client = OpenAI(base_url=LLM_BASE_URL, api_key=api_key)
                    def _run_one(s):
                        resp = call_openai_sdk(
                            client,
                            lcfg["model"],
                            messages_for(s),
                            openai_tools(s),
                            temperature=0.0,
                            extra_body=extra_body,
                        )
                        return llm_pred_row(s.sample_id, resp, model=lcfg["model"])

                    with cache_path.open("a", encoding="utf-8") as fh:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=BFCL_LLM_WORKERS) as ex:
                            for row in tqdm(ex.map(_run_one, todo), total=len(todo), desc=f"bfcl:{slug}:{cat}"):
                                cached[str(row["sample_id"])] = row
                                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")
                                fh.flush()

                preds = [cached[s.sample_id] for s in samples]
                latencies = [float(p.get("latency_ms", 0.0)) for p in preds]
                n_errors = sum(1 for p in preds if (p.get("features") or {}).get("llm_error"))
                bfcl_summary[slug][cat] = _summarize(cat, samples, preds, latencies, n_errors=n_errors)
                print(f"  [{slug} | {cat:<11}]", bfcl_summary[slug][cat])

    summary_path.write_text(json.dumps(bfcl_summary, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("Saved BFCL v3 summary ->", summary_path)
else:
    print("RUN_BFCL_V3=False; skipping BFCL v3.")
"""
    ),
    _md("## 3b. BFCL v3 Combined `router` & `router_schema` (0 Extra API Calls)"),
    _code(
        """# Per-backbone calibrated thresholds (UB-32K logits are sharper: median 0.999 vs 0.985 for MB-8K).
# Auto-loads *_calib optimal accuracy thresholds from spancall_v5_b1_calibration.ipynb if present.
CALIB_TAU_OBJECTIVE = "tau_acc_opt"  # "tau_acc_opt" | "tau_youden_opt" | "tau_router_est_opt" | "aw_le_10pct" | "aw_le_15pct"
CALIB_TAU_BY_MODEL = {"modernbert": 0.94, "ultrabert": 0.997}
CALIB_TAU = 0.94  # Fallback default (same as spancall_v5_eval.ipynb)
_CALIB_SET = "v5_base"
_cp = Path(PROJECT_ROOT) / "results" / f"b1_calibration_{_CALIB_SET}" / "calib_params.json"
_cp_all = Path(PROJECT_ROOT) / "results" / "b1_calibration_all" / "calib_params_all.json"
_cjson = None
if _cp.is_file():
    _cjson = json.loads(_cp.read_text(encoding="utf-8"))
    _cp_src = _cp
elif _cp_all.is_file():
    _cjson = json.loads(_cp_all.read_text(encoding="utf-8")).get(_CALIB_SET)
    _cp_src = _cp_all
if _cjson:
    for _key, _slug in (("modernbert", "mb_8k"), ("ultrabert", "ub_32k")):
        _entry = _cjson.get(_slug, {})
        if CALIB_TAU_OBJECTIVE in _entry:
            CALIB_TAU_BY_MODEL[_key] = float(_entry[CALIB_TAU_OBJECTIVE])
        elif CALIB_TAU_OBJECTIVE in _entry.get("tau_by_aw_cap", {}):
            CALIB_TAU_BY_MODEL[_key] = float(_entry["tau_by_aw_cap"][CALIB_TAU_OBJECTIVE])
    print(f"Loaded {_CALIB_SET} {CALIB_TAU_OBJECTIVE} from {_cp_src}:", CALIB_TAU_BY_MODEL)
else:
    print(f"WARNING: {_cp} not found; using fallback CALIB_TAU_BY_MODEL (run spancall_v5_b1_calibration.ipynb):", CALIB_TAU_BY_MODEL)

if RUN_BFCL_V3:
    bfcl_out = RESULTS_DIR / "bfcl_v3"

    def _is_complex_tool(sample, tool_name):
        if not tool_name:
            return False
        for t in sample.tools or []:
            if t.name == tool_name:
                return any(getattr(p, "param_type", "") in ("array", "object") for p in (t.parameters or []))
        return False

    sc_preds_by_model = {}
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        sc_preds_by_model[slug] = {}
        for cat in bfcl_categories:
            cache_p = bfcl_out / f"preds_{slug}_{cat}.jsonl"
            if cache_p.is_file():
                rows = [json.loads(l) for l in cache_p.read_text(encoding="utf-8").splitlines() if l.strip()]
                sc_preds_by_model[slug][cat] = {str(r["sample_id"]): r for r in rows}

    llm_preds_by_model = {}
    for lcfg in BFCL_LLM_MODELS:
        if not lcfg["enabled"]:
            continue
        lslug = lcfg["slug"]
        llm_preds_by_model[lslug] = {}
        for cat in bfcl_categories:
            p = bfcl_out / f"preds_{lslug}_{cat}.jsonl"
            if p.is_file():
                rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
                llm_preds_by_model[lslug][cat] = {str(r["sample_id"]): r for r in rows}

    def _tau_for(sc_slug: str) -> float:
        low = sc_slug.lower()
        for key, val in CALIB_TAU_BY_MODEL.items():
            if key in low:
                return float(val)
        return float(CALIB_TAU)

    router_summary = {}
    for sc_slug, sc_cats in sc_preds_by_model.items():
        sc_tau = _tau_for(sc_slug)
        for lslug, llm_cats in llm_preds_by_model.items():
            for mode in ("router", "router_schema"):
                key = f"{mode}:{sc_slug}+{lslug}"
                router_summary[key] = {}
                for cat, samples in bfcl_categories.items():
                    if cat not in sc_cats or cat not in llm_cats:
                        continue
                    routed_by_id = {}
                    n_local = 0
                    for s in samples:
                        p_sc = sc_cats[cat][s.sample_id]
                        p_llm = llm_cats[cat][s.sample_id]
                        use_local = bool(p_sc.get("hit")) and float(p_sc.get("confidence", 0.0)) >= sc_tau
                        if mode == "router_schema" and use_local and _is_complex_tool(s, p_sc.get("tool_name")):
                            use_local = False
                        if use_local:
                            n_local += 1
                            routed_by_id[s.sample_id] = dict(p_sc)
                        else:
                            merged = dict(p_llm)
                            merged["latency_ms"] = float(p_sc.get("latency_ms", 0.0)) + float(p_llm.get("latency_ms", 0.0))
                            routed_by_id[s.sample_id] = merged
                    ev = evaluate_bfcl_predictions(samples, routed_by_id)
                    ev.pop("per_row", None)
                    ev["local_coverage"] = n_local / max(len(samples), 1)
                    ev["calib_tau"] = sc_tau
                    router_summary[key][cat] = ev
                    print(
                        f"  [{key:<46} | {cat:<11}] cov={ev['local_coverage']*100:.1f}% "
                        f"AST={ev['accuracy']*100:.1f}% tool={ev['tool_accuracy']*100:.1f}% "
                        f"mean={ev['mean_latency_ms']:.0f}ms p50={ev['p50_latency_ms']:.0f}ms"
                    )

    out_path = bfcl_out / "bfcl_v5_router_summary.json"
    out_path.write_text(json.dumps(router_summary, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("Saved ->", out_path)
"""
    ),
    _md("## 4. τ²-bench (Locked Guardrails, Multi-Seed Variance & Tool-Error Reporting)"),
    _code(
        """import statistics
from collections import defaultdict
from getpass import getpass

TAU2_RUNS = 3
TAU2_MODEL = "google/gemma-4-26B-A4B-it"
TAU2_SUITE = "extended"   # "extended" (16 tasks) or "simple" (10 tasks)
TAU2_LIMIT = 0            # 0 = all tasks in suite
TAU2_MODES = ["llm_only", "router_schema", "prefetch_router"]

if RUN_TAU2_BENCH:
    HF_INFERENCE_TOKEN = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
    if not HF_INFERENCE_TOKEN:
        HF_INFERENCE_TOKEN = getpass(
            "Hugging Face Inference token (HF_INFERENCE_TOKEN, for τ²-bench): "
        ).strip()

    if not HF_INFERENCE_TOKEN:
        print("HF_INFERENCE_TOKEN not provided; skipping multi-seed τ²-bench.")
    else:
        os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN
        tau_dir = RESULTS_DIR / "tau2_bench"
        tau_dir.mkdir(parents=True, exist_ok=True)
        tau_runs = []
        agg = defaultdict(lambda: defaultdict(list))

        for mcfg in SPANCALL_MODELS:
            if not mcfg["enabled"]:
                continue
            for run_idx in range(TAU2_RUNS):
                run_out = tau_dir / f"{mcfg['slug']}_{TAU2_SUITE}_run{run_idx}"
                env = dict(os.environ)
                # Hub checkpoint downloads only
                if HF_TOKEN:
                    env["HF_TOKEN"] = HF_TOKEN
                    env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
                # Upstream LLM inference only (OpenAIAPIBackend.from_env reads these)
                env["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN
                env["API_KEY"] = HF_INFERENCE_TOKEN
                env["OPENAI_API_KEY"] = HF_INFERENCE_TOKEN
                env["BASE_URL"] = LLM_BASE_URL
                env["OPENAI_BASE_URL"] = LLM_BASE_URL

                print(
                    f"\\n=== [τ²-bench] {mcfg['slug']} | run {run_idx + 1}/{TAU2_RUNS} | "
                    f"suite={TAU2_SUITE} limit={TAU2_LIMIT or 'all'} | modes={TAU2_MODES} ==="
                )
                subprocess.check_call([
                    sys.executable, "scripts/eval/eval_tau_bench.py",
                    "--backend", "openai",
                    "--model", TAU2_MODEL,
                    "--spancall-checkpoint", mcfg["source"],
                    "--device", DEVICE,
                    "--dtype", TORCH_DTYPE,
                    "--suite", TAU2_SUITE,
                    "--limit", str(TAU2_LIMIT),
                    "--modes", *TAU2_MODES,
                    "--skip-high-risk",
                    "--out-dir", str(run_out),
                ], env=env)

                summary_path = run_out / "summary.json"
                if summary_path.is_file():
                    tau_runs.append({"model": mcfg["slug"], "run": run_idx, "path": str(summary_path)})
                    for row in json.loads(summary_path.read_text(encoding="utf-8")):
                        agg[(mcfg["slug"], row["mode"])]["success_rate"].append(float(row["success_rate"]))
                        agg[(mcfg["slug"], row["mode"])]["total_llm_calls"].append(float(row["total_llm_calls"]))
                        agg[(mcfg["slug"], row["mode"])]["total_spancall_hits"].append(float(row["total_spancall_hits"]))
                        agg[(mcfg["slug"], row["mode"])]["mean_task_latency_ms"].append(float(row["mean_task_latency_ms"]))
                        agg[(mcfg["slug"], row["mode"])]["prefetch_hits"].append(
                            float((row.get("diagnostic_buckets") or {}).get("prefetch_hits", 0))
                        )

        print(f"\\n[τ²-bench] completed {len(tau_runs)} multi-run evals -> {tau_dir}")
        print("\\n=== Multi-Run Summary (mean ± std) ===")
        for (slug, mode), metrics in sorted(agg.items()):
            def _fmt(vals):
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return f"{mu:.3f}±{sd:.3f}" if mu <= 1.0 else f"{mu:.1f}±{sd:.1f}"
            print(
                f"  {slug:<18} | {mode:<16} | "
                f"success={_fmt(metrics['success_rate'])} | "
                f"llm_calls={_fmt(metrics['total_llm_calls'])} | "
                f"sc_hits={_fmt(metrics['total_spancall_hits'])} | "
                f"pf_hits={_fmt(metrics['prefetch_hits'])} | "
                f"lat_ms={_fmt(metrics['mean_task_latency_ms'])}"
            )
else:
    print("RUN_TAU2_BENCH=False; set RUN_TAU2_BENCH=True with HF_INFERENCE_TOKEN to run multi-seed τ²-bench.")
"""
    ),
    _md("## 5. Bundle External Evaluation Results"),
    _code(
        """import tarfile

bundle_path = RESULTS_DIR / "v5_external_eval_pull.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in sorted(RESULTS_DIR.rglob("*.json")):
        tar.add(p, arcname=str(p.relative_to(RESULTS_DIR)))
    bfcl_dir = RESULTS_DIR / "bfcl_v3"
    if bfcl_dir.is_dir():
        for p in sorted(bfcl_dir.glob("preds_*.jsonl")):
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
