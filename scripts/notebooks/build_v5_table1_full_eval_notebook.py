#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_table1_full_eval.ipynb``.

Unified, symmetric, same-session evaluation notebook that re-runs **every**
Table 1 combination across all 4 frozen core splits (``hermes_eval``,
``hermes_test_ood_schema``, ``xlam_eval``, ``xlam_test_ood_schema``):

- All 4 SpanCall v5 checkpoints (base & continual, ``ModernBERT-8K`` & ``UltraBERT-32K``)
- Both full-split HF Inference LLM baselines (``gemma-4-26B-A4B-it`` & ``gpt-oss-120b``)
- All 16 symmetric ``Router`` and ``Router+Schema`` combinations (``tau = 0.90``)
  with exact end-to-end ``mean_ms`` and ``p50_ms`` latency (including LLM fallbacks)
  and exact local coverage
- Full 10,000-resample cluster-paired bootstrap 95% CIs + two-sided p-values for
  both base and continual checkpoints against **both** LLM baselines
- Auto-generated complete LaTeX Table 1 + lightweight pull archive

Usage::

    python scripts/notebooks/build_v5_table1_full_eval_notebook.py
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
        """# SpanCall **v5** — Complete & Symmetric Table 1 Re-Evaluation Suite

Single-session, apples-to-apples evaluation notebook that runs **every** Table 1 system on all 4 frozen, contamination-gated core splits (`hermes_eval`, `hermes_test_ood_schema`, `xlam_eval`, `xlam_test_ood_schema`):

1. **All 4 SpanCall Checkpoints (`B=1` measured wall-clock latency):**
   - `v5_modernbert_8k` (`convoicon/spancall-lean-v5-modernbert-8k`)
   - `v5_ultrabert_32k` (`convoicon/spancall-lean-v5-ultrabert-32k`)
   - `v5_continual_modernbert_8k` (`convoicon/spancall-lean-v5-continual-modernbert-8k`)
   - `v5_continual_ultrabert_32k` (`convoicon/spancall-lean-v5-continual-ultrabert-32k`)
2. **Both Full-Split LLM Baselines (same session):** `google/gemma-4-26B-A4B-it` (`reasoning=False`) and `openai/gpt-oss-120b` (`reasoning=True`) evaluated on every row of all 4 splits (resumable JSONLs).
3. **All 16 Symmetric Router Combinations (`tau = 0.90`):** `{base, continual} × {MB-8K, UB-32K} × {gemma4, gptoss} × {router, router_schema}` with exact **local coverage**, **end-to-end `mean_ms`** (charging `sc_ms + llm_ms` on fallback/schema-routed rows and `sc_ms` on local hits), and **`p50_ms`**.
4. **10,000-Resample Cluster-Paired Bootstrap CIs (Base + Continual):** Runs `export_v5_results.py` against **both** `gemma4_26b_nr` and `gptoss_120b_r` and verifies all artifacts with `verify_paper_claims.py`.
5. **Auto-Generated LaTeX Table 1 + Pull Archive:** Exports `table1_full.tex` and `v5_table1_full_pull.tar.gz`."""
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
GIT_BRANCH   = "feat/v5_continual_decide_agent"
INSTALL_FLASH_ATTN = True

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
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "openai", "pyyaml",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"], check=False)
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable; falling back to SDPA")

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, "| GPU:", GPU_NAME, "| dtype:", TORCH_DTYPE, "| torch:", torch.__version__)
"""
    ),
    _md("## 1. Configure All 4 Checkpoints, Both LLM Baselines & Splits"),
    _code(
        """from getpass import getpass

HF_DATASET_ID  = "convoicon/spancall"
HF_EVAL_CONFIG = "v5_eval"
EVAL_SPLITS    = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

SPANCALL_MODELS = [
    {
        "slug": "v5_modernbert_8k",
        "label": "MB",
        "version": "base",
        "source": "convoicon/spancall-lean-v5-modernbert-8k",
        "trust_remote_code": False,
        "enabled": True,
    },
    {
        "slug": "v5_ultrabert_32k",
        "label": "UB",
        "version": "base",
        "source": "convoicon/spancall-lean-v5-ultrabert-32k",
        "trust_remote_code": True,
        "enabled": True,
    },
    {
        "slug": "v5_continual_modernbert_8k",
        "label": "cont. MB",
        "version": "continual",
        "source": "convoicon/spancall-lean-v5-continual-modernbert-8k",
        "trust_remote_code": False,
        "enabled": True,
    },
    {
        "slug": "v5_continual_ultrabert_32k",
        "label": "cont. UB",
        "version": "continual",
        "source": "convoicon/spancall-lean-v5-continual-ultrabert-32k",
        "trust_remote_code": True,
        "enabled": True,
    },
]

LLM_MODELS = [
    {"slug": "gemma4_26b_nr", "short": "gemma4", "model": "google/gemma-4-26B-A4B-it", "reasoning": False, "enabled": True},
    {"slug": "gptoss_120b_r", "short": "gptoss", "model": "openai/gpt-oss-120b",       "reasoning": True,  "enabled": True},
]

RUN_LLMS          = True    # Full-split LLM baselines in the same session for apples-to-apples latency & CIs
LLM_TEMPERATURE   = 0.0     # Greedy decoding for deterministic, consistent LLM outputs
FORCE_RERUN_LLMS  = False   # Set True to wipe cached LLM JSONLs and re-run from scratch
RETRY_LLM_ERRORS  = True    # Automatically re-run any cached LLM rows that previously errored
CALIB_TAU         = 0.90    # Frozen from calib_thresholds.json (never tuned on test)
BOOTSTRAP_N       = 10000
SEED              = 42
EVAL_DATA_DIR = Path(PROJECT_ROOT) / "data" / "eval_v5_hf"
RESULTS_DIR   = Path(PROJECT_ROOT) / "results" / "v5_table1_full_eval"
EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LLM_BASE_URL  = "https://router.huggingface.co/v1"

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

HF_INFERENCE_TOKEN = ""
if RUN_LLMS:
    HF_INFERENCE_TOKEN = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
    if not HF_INFERENCE_TOKEN:
        HF_INFERENCE_TOKEN = getpass("Hugging Face Inference token (HF_INFERENCE_TOKEN): ").strip()
    if HF_INFERENCE_TOKEN:
        os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN

print(
    "Splits:", EVAL_SPLITS,
    "| Encoders:", [m["slug"] for m in SPANCALL_MODELS if m["enabled"]],
    "| LLMs:", [m["slug"] for m in LLM_MODELS if m["enabled"]],
    "| LLM temp:", LLM_TEMPERATURE,
    "| force_rerun:", FORCE_RERUN_LLMS,
    "| retry_errors:", RETRY_LLM_ERRORS,
    "| Results:", RESULTS_DIR,
)
"""
    ),
    _md("## 2. Materialize `convoicon/spancall` (`v5_eval`) & Verify Contamination Gates"),
    _code(
        """import hashlib
import json
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.eval.v5_stats import assert_unique_sample_ids

manifest_dl = hf_hub_download(
    repo_id=HF_DATASET_ID,
    filename=f"{HF_EVAL_CONFIG}/v5_manifest.json",
    repo_type="dataset",
    token=HF_TOKEN or None,
)
MANIFEST_PATH = EVAL_DATA_DIR / "v5_manifest.json"
MANIFEST_PATH.write_bytes(Path(manifest_dl).read_bytes())
manifest_obj = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
assert manifest_obj.get("spec_version") == "v5"
for src, gate in (manifest_obj.get("contamination_gate") or {}).items():
    assert gate.get("status") == "PASS", f"Contamination gate failed for {src}"

v5_eval_ds = load_dataset(HF_DATASET_ID, HF_EVAL_CONFIG, token=HF_TOKEN or None)
SPLIT_PATHS = {}
MANIFEST_SPLITS = {}
for sp in EVAL_SPLITS:
    out_p = EVAL_DATA_DIR / f"{sp}.jsonl"
    samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
    assert_unique_sample_ids(samples, label=sp)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in v5_eval_ds[sp]:
            fh.write(json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) + "\\n")
    SPLIT_PATHS[sp] = out_p
    MANIFEST_SPLITS[sp] = {
        "filename": out_p.name,
        "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
    }
    print(f"  materialized {sp:<24}: n={len(samples):5d} -> {out_p.name}")

(EVAL_DATA_DIR / "manifest.json").write_text(
    json.dumps({"version": "v5", "splits": MANIFEST_SPLITS}, indent=2) + "\\n",
    encoding="utf-8",
)
"""
    ),
    _md("## 3. Evaluate All 4 SpanCall Checkpoints (`B=1` Wall-Clock Latency, Resumable)"),
    _code(
        """import gc
import time
from tqdm.auto import tqdm
from spancall.hub import load_resolver

SPANCALL_PREDS = {sp: {} for sp in EVAL_SPLITS}

for mcfg in SPANCALL_MODELS:
    if not mcfg["enabled"]:
        continue
    slug = mcfg["slug"]
    print(f"\\n=== Evaluating {slug} ({mcfg['source']}) ===")
    resolver = load_resolver(
        mcfg["source"],
        device=DEVICE,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=mcfg["trust_remote_code"],
        token=HF_TOKEN or None,
    )
    for sp in EVAL_SPLITS:
        pred_path = RESULTS_DIR / f"{sp}__{slug}.jsonl"
        SPANCALL_PREDS[sp][slug] = pred_path
        expected_n = len(v5_eval_ds[sp])
        if pred_path.is_file() and sum(1 for _ in pred_path.open(encoding="utf-8")) == expected_n:
            print(f"  [resume] {pred_path.name} already complete ({expected_n} rows)")
            continue
        samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
        # Warmup 3 samples on GPU before timing
        for ws in samples[:3]:
            resolver.try_resolve_candidates(ws.tools, ws.utterance, recent_context=ws.recent_context, now=ws.current_time_iso)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        with pred_path.open("w", encoding="utf-8") as fh:
            for s in tqdm(samples, desc=f"{slug}:{sp}"):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = resolver.try_resolve_candidates(
                    s.tools,
                    s.utterance,
                    recent_context=s.recent_context,
                    now=s.current_time_iso,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                rec = {
                    "sample_id": s.sample_id,
                    "hit": bool(res.hit),
                    "tool_name": res.tool_name,
                    "payload": res.payload,
                    "confidence": float(getattr(res, "confidence", 0.0)),
                    "latency_ms": wall_ms,
                }
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\\n")
    del resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""
    ),
    _md("## 4. Evaluate Both Full-Split LLM Baselines (Same Session, Resumable)"),
    _code(
        """LLM_PREDS = {sp: {} for sp in EVAL_SPLITS}

if RUN_LLMS:
    if not HF_INFERENCE_TOKEN:
        raise RuntimeError("HF_INFERENCE_TOKEN is required when RUN_LLMS=True.")
    for lcfg in LLM_MODELS:
        if not lcfg["enabled"]:
            continue
        lslug = lcfg["slug"]
        if FORCE_RERUN_LLMS:
            for sp in EVAL_SPLITS:
                for stale in (
                    RESULTS_DIR / "llm" / lslug / f"{sp}_preds.jsonl",
                    RESULTS_DIR / f"llm_{lslug}" / f"{sp}.jsonl",
                    RESULTS_DIR / lslug / f"{sp}.jsonl",
                ):
                    if stale.is_file():
                        stale.unlink()
                        print(f"  [force_rerun] removed cached {stale}")
        print(f"\\n=== Evaluating LLM baseline: {lslug} ({lcfg['model']}, temp={LLM_TEMPERATURE}) ===")
        cmd = [
            sys.executable, "scripts/eval/eval_llm_local.py",
            "--eval-dir", str(EVAL_DATA_DIR),
            "--results-dir", str(RESULTS_DIR),
            "--splits", *EVAL_SPLITS,
            "--model", lcfg["model"],
            "--slug", lslug,
            "--base-url", LLM_BASE_URL,
            "--api-key-env", "HF_INFERENCE_TOKEN",
            "--temperature", str(LLM_TEMPERATURE),
        ]
        if RETRY_LLM_ERRORS:
            cmd.append("--retry-errors")
        if not lcfg["reasoning"]:
            cmd.extend(["--reasoning-effort", "none"])
        env = dict(os.environ)
        env["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN
        subprocess.check_call(cmd, env=env)
        for sp in EVAL_SPLITS:
            candidates = [
                RESULTS_DIR / "llm" / lslug / f"{sp}_preds.jsonl",
                RESULTS_DIR / f"llm_{lslug}" / f"{sp}.jsonl",
                RESULTS_DIR / lslug / f"{sp}.jsonl",
            ]
            LLM_PREDS[sp][lslug] = next((p for p in candidates if p.is_file()), candidates[0])
            assert LLM_PREDS[sp][lslug].is_file(), f"Missing LLM predictions: {LLM_PREDS[sp][lslug]}"
            rows = [json.loads(l) for l in LLM_PREDS[sp][lslug].read_text(encoding="utf-8").splitlines() if l.strip()]
            n_err = sum(1 for r in rows if (r.get("features") or {}).get("llm_error"))
            print(f"  [{lslug} | {sp}] n={len(rows)} errors={n_err} -> {LLM_PREDS[sp][lslug].name}")
            if n_err > 0:
                print(f"  WARNING: {n_err} LLM error(s) in {lslug}/{sp}; re-run cell with RETRY_LLM_ERRORS=True.")
else:
    print("RUN_LLMS=False; skipping live LLM API calls.")
"""
    ),
    _md("## 5. Simulate All 16 Symmetric Router Combinations (Exact End-to-End `Mean` & `p50` Latency)"),
    _code(
        """import statistics
from spancall.eval.toolcall.evaluator import ToolCallEvaluator

def _is_complex_tool(sample: UnifiedSample, tool_name: str | None) -> bool:
    if not tool_name:
        return False
    for t in sample.tools or []:
        if t.name == tool_name:
            return any(getattr(p, "param_type", "") in ("array", "object") for p in (t.parameters or []))
    return False

def _load_pred_map(path: Path) -> dict[str, dict]:
    return {
        str(r["sample_id"]): r
        for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

def _latency_stats(values: list[float]) -> dict[str, float]:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0}
    return {
        "mean_ms": sum(clean) / len(clean),
        "p50_ms": statistics.median(clean),
        "p90_ms": clean[int(0.90 * (len(clean) - 1))],
    }

ROUTER_SUMMARY = {}
STANDALONE_LATENCY = {sp: {} for sp in EVAL_SPLITS}
_ev = ToolCallEvaluator()

for sp in EVAL_SPLITS:
    samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
    ROUTER_SUMMARY[sp] = {}

    # Log standalone latency stats for LLMs and SpanCall encoders
    for lslug, lpath in LLM_PREDS[sp].items():
        lmap = _load_pred_map(lpath)
        lats = [float(lmap[s.sample_id]["latency_ms"]) for s in samples if s.sample_id in lmap and lmap[s.sample_id].get("latency_ms") is not None]
        STANDALONE_LATENCY[sp][lslug] = _latency_stats(lats)
    for sc_slug, sc_path in SPANCALL_PREDS[sp].items():
        smap = _load_pred_map(sc_path)
        lats = [float(smap[s.sample_id]["latency_ms"]) for s in samples if s.sample_id in smap and smap[s.sample_id].get("latency_ms") is not None]
        STANDALONE_LATENCY[sp][sc_slug] = _latency_stats(lats)

    if not LLM_PREDS[sp] or not SPANCALL_PREDS[sp]:
        continue

    for sc_slug, sc_path in SPANCALL_PREDS[sp].items():
        sc_map = _load_pred_map(sc_path)
        for llm_slug, llm_path in LLM_PREDS[sp].items():
            llm_map = _load_pred_map(llm_path)
            for mode in ("router", "router_schema"):
                routed_preds = []
                e2e_lats = []
                n_local = 0
                for s in samples:
                    p_sc = sc_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None, "confidence": 0.0, "latency_ms": 0.0}
                    p_llm = llm_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None, "latency_ms": 0.0}
                    sc_ms = float(p_sc.get("latency_ms") or 0.0)
                    llm_ms = float(p_llm.get("latency_ms") or 0.0)
                    use_local = bool(p_sc.get("hit")) and float(p_sc.get("confidence", 0.0)) >= CALIB_TAU
                    if mode == "router_schema" and use_local and _is_complex_tool(s, p_sc.get("tool_name")):
                        use_local = False
                    if use_local:
                        n_local += 1
                        lat = sc_ms
                        rp = dict(p_sc)
                    else:
                        # Conservative upper bound: charge SpanCall pass + LLM fallback latency
                        lat = sc_ms + llm_ms
                        rp = dict(p_llm)
                    rp["e2e_latency_ms"] = lat
                    rp["served_local"] = use_local
                    e2e_lats.append(lat)
                    routed_preds.append(rp)

                out_p = RESULTS_DIR / f"{sp}__{mode}__{sc_slug}__{llm_slug}.jsonl"
                with out_p.open("w", encoding="utf-8") as fh:
                    for rp in routed_preds:
                        fh.write(json.dumps(rp, ensure_ascii=False) + "\\n")

                m = _ev.evaluate(samples, routed_preds)
                lstats = _latency_stats(e2e_lats)
                key = f"{mode}:{sc_slug}+{llm_slug}"
                ROUTER_SUMMARY[sp][key] = {
                    "calib_tau": CALIB_TAU,
                    "local_coverage": n_local / max(len(samples), 1),
                    "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
                    "stratum_a_wrong_call_rate": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                    "exact_all_mixed": m.metrics_by_stratum["all"]["exact_payload_match"],
                    "mean_ms": lstats["mean_ms"],
                    "p50_ms": lstats["p50_ms"],
                    "p90_ms": lstats["p90_ms"],
                    "pred_path": str(out_p),
                }
                if mode == "router_schema":
                    r = ROUTER_SUMMARY[sp][key]
                    print(
                        f"  [{sp:<22} | {key:<55}] "
                        f"F={r['exact_F']*100:5.1f} A_w={r['stratum_a_wrong_call_rate']*100:5.1f} "
                        f"All={r['exact_all_mixed']*100:5.1f} Cov={r['local_coverage']*100:5.1f}% "
                        f"Mean={r['mean_ms']:6.0f}ms (p50={r['p50_ms']:5.0f}ms)"
                    )

(RESULTS_DIR / "router_v5_summary.json").write_text(json.dumps(ROUTER_SUMMARY, indent=2) + "\\n", encoding="utf-8")
(RESULTS_DIR / "standalone_latency.json").write_text(json.dumps(STANDALONE_LATENCY, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 6. Audited Export + 10k Cluster-Paired Bootstrap CIs Against **Both** LLMs"),
    _code(
        """from scripts.eval.export_v5_results import main as export_v5_main
from scripts.eval.verify_paper_claims import verify_results_export

SUMMARY_FILES = {}
for sp in EVAL_SPLITS:
    routed_paths = {
        k: Path(v["pred_path"])
        for k, v in (ROUTER_SUMMARY.get(sp) or {}).items()
        if Path(v["pred_path"]).is_file()
    }
    all_systems = {**SPANCALL_PREDS[sp], **LLM_PREDS[sp], **routed_paths}
    pred_args = []
    for name, p in all_systems.items():
        if p.is_file():
            pred_args.extend(["--pred", f"{name}={p}"])

    SUMMARY_FILES[sp] = {}
    baselines = [l["slug"] for l in LLM_MODELS if l["enabled"] and l["slug"] in LLM_PREDS[sp]]
    if not baselines:
        baselines = [next(iter(SPANCALL_PREDS[sp].keys()))]

    for bslug in baselines:
        out_json = RESULTS_DIR / f"{sp}__vs_{bslug}__v5_summary.json"
        cli_args = [
            "--gold", str(SPLIT_PATHS[sp]),
            *pred_args,
            "--baseline", bslug,
            "--n-boot", str(BOOTSTRAP_N),
            "--seed", str(SEED),
            "--out", str(out_json),
        ]
        export_v5_main(cli_args)
        errs = verify_results_export(out_json)
        assert not errs, f"verify_results_export failed for {sp} vs {bslug}: {errs}"
        SUMMARY_FILES[sp][bslug] = out_json

        data = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"\\n=== {sp} vs {bslug} (n={data['n_samples']}) ===")
        for cname, cres in sorted(data["comparisons"].items()):
            if "router_schema:" in cname:
                print(
                    f"  {cname:<72} {cres['diff']*100:+6.2f} pp "
                    f"[{cres['ci_lo']*100:+6.2f}, {cres['ci_hi']*100:+6.2f}] p={cres['p_two_sided']:.4f}"
                )
"""
    ),
    _md("## 7. Generate Complete Symmetric LaTeX Table 1 & Pull Archive"),
    _code(
        """import tarfile

SPLIT_TITLES = {
    "hermes_eval": "Hermes ID",
    "hermes_test_ood_schema": "Hermes OOD-Schema",
    "xlam_eval": "xLAM ID",
    "xlam_test_ood_schema": "xLAM OOD-Schema",
}

tex_lines = [
    r"\\begin{table*}[t]",
    r"\\centering",
    r"\\scriptsize",
    r"\\setlength{\\tabcolsep}{4pt}",
    r"\\begin{tabular}{@{}lcccrr@{}}",
    r"\\toprule",
    r"\\textbf{System} & \\textbf{F EM}$\\uparrow$ & \\textbf{A wrong}$\\downarrow$ & \\textbf{All EM}$\\uparrow$ & \\textbf{Cov} & \\textbf{Mean (ms)} \\\\",
]

for sp in EVAL_SPLITS:
    primary_bs = next(iter(SUMMARY_FILES[sp].keys()))
    data = json.loads(SUMMARY_FILES[sp][primary_bs].read_text(encoding="utf-8"))
    n_sp = data["n_samples"]
    tex_lines.append(r"\\midrule")
    tex_lines.append(f"\\\\multicolumn{{6}}{{@{{}}l}}{{\\\\textit{{{SPLIT_TITLES[sp]} ({n_sp:,})}}}} \\\\\\\\")

    # Standalone LLMs
    for lcfg in LLM_MODELS:
        if not lcfg["enabled"] or lcfg["slug"] not in data["systems"]:
            continue
        ms = data["systems"][lcfg["slug"]]["metrics_by_stratum"]
        lat = STANDALONE_LATENCY[sp].get(lcfg["slug"], {}).get("mean_ms", 0.0)
        tex_lines.append(
            f"\\\\texttt{{{lcfg['short']}}} (LLM) & "
            f"{ms['F']['exact_payload_match']*100:.1f} & "
            f"{ms['A']['stratum_a_wrong_call_rate']*100:.1f} & "
            f"{ms['all']['exact_payload_match']*100:.1f} & --- & {lat:,.0f} \\\\\\\\"
        )

    # All 8 Router+Schema combinations (base + continual, MB + UB, gemma4 + gptoss)
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        for lcfg in LLM_MODELS:
            if not lcfg["enabled"]:
                continue
            rkey = f"router_schema:{mcfg['slug']}+{lcfg['slug']}"
            if rkey not in ROUTER_SUMMARY.get(sp, {}):
                continue
            r = ROUTER_SUMMARY[sp][rkey]
            tex_lines.append(
                f"rs:{mcfg['label']}+{lcfg['short']} & "
                f"{r['exact_F']*100:.1f} & "
                f"{r['stratum_a_wrong_call_rate']*100:.1f} & "
                f"{r['exact_all_mixed']*100:.1f} & "
                f"{r['local_coverage']*100:.1f}\\\\% & "
                f"{r['mean_ms']:,.0f} \\\\\\\\"
            )

tex_lines.extend([
    r"\\bottomrule",
    r"\\end{tabular}",
    r"\\caption{Complete frozen core splits (F EM, A wrong-call rate, All~EM, \\%, local coverage, and end-to-end mean latency in ms). All base, continual, and LLM baselines were evaluated in the same session.}",
    r"\\label{tab:headline_full}",
    r"\\end{table*}",
])

TABLE_TEX_PATH = RESULTS_DIR / "table1_full.tex"
TABLE_TEX_PATH.write_text("\\n".join(tex_lines) + "\\n", encoding="utf-8")
print(TABLE_TEX_PATH.read_text(encoding="utf-8"))

bundle_path = RESULTS_DIR / "v5_table1_full_pull.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    tar.add(MANIFEST_PATH, arcname="v5_manifest.json")
    tar.add(RESULTS_DIR / "router_v5_summary.json", arcname="router_v5_summary.json")
    tar.add(RESULTS_DIR / "standalone_latency.json", arcname="standalone_latency.json")
    tar.add(TABLE_TEX_PATH, arcname="table1_full.tex")
    for sp, bmap in SUMMARY_FILES.items():
        for bslug, p in bmap.items():
            tar.add(p, arcname=p.name)
print("\\nSaved complete Table 1 pull archive ->", bundle_path)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_table1_full_eval.ipynb"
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
