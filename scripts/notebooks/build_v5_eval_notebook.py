#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_eval.ipynb``.

Clean SpanCall v5 evaluation notebook evaluating both v5 checkpoints
(``ModernBERT-8K`` & ``UltraBERT-32K``) and configurable HF Inference LLM
baselines strictly on ``convoicon/spancall`` config ``v5_eval``
(``hermes_eval``, ``hermes_test_ood_schema``, ``xlam_eval``,
``xlam_test_ood_schema``), plus ``Router`` / ``Router+Schema`` with
``calib``-frozen thresholds, ``export_v5_results.py`` (10k cluster-bootstrap
95% CIs + two-sided p-values + arg-count breakdown + 3-way Stratum A),
``verify_paper_claims.py``, and optional DecideBench v2 zero-shot OOD eval.

Usage::

    python scripts/notebooks/build_v5_eval_notebook.py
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
        """# SpanCall **v5** — Fair Evaluation & LLM Comparison Suite

Canonical **SpanCall v5** evaluation notebook (see [`docs/spec/v5_spec.md`](../../docs/spec/v5_spec.md)):

1. **Zero-Contamination Held-Out Splits (`convoicon/spancall`, `config="v5_eval"`):** Evaluates strictly on the 4 unaugmented held-out splits (`hermes_eval`, `hermes_test_ood_schema`, `xlam_eval`, `xlam_test_ood_schema`) verified against `v5_eval/v5_manifest.json`.
2. **Both v5 SpanCall Encoders:** Evaluates `convoicon/spancall-lean-v5-modernbert-8k` and `convoicon/spancall-lean-v5-ultrabert-32k` with measured `B=1` latency and resumable per-split JSONL outputs.
3. **Matched LLM Baselines (ID + OOD-Schema):** Evaluates configurable LLMs via Hugging Face Inference (`scripts/eval/eval_llm_local.py`) on all 4 splits (including `test_ood_schema`).
4. **Zero-Training Routers (`calib`-Frozen Gates):** Simulates `Router` and `Router+Schema` using thresholds frozen on `*_calib` (never tuned on test splits).
5. **Audited v5 Export & CI Verification:** Runs `scripts/eval/export_v5_results.py` (`hit`-gated EM, 3-way Stratum A, arg-count stratification, 10,000-resample cluster-bootstrap 95% CIs + two-sided p-values) and verifies every artifact with `scripts/eval/verify_paper_claims.py`.
6. **Optional External Zero-Shot Benchmark:** DecideBench v2 (`scripts/decidebench/squeeze_decidebench.py`, dev-frozen headline + pure zero-shot `raw_q_state`)."""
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
    sys.executable, "-m", "pip", "install", "-q", "--no-compile", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "openai", "pyyaml",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-compile", "--only-binary=:all:", "flash-attn"], check=False)
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable; falling back to SDPA")

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
print("Device:", DEVICE, "| dtype:", TORCH_DTYPE, "| torch:", torch.__version__)
"""
    ),
    _md("## 1. Configure v5 Checkpoints, LLM Baselines & Splits"),
    _code(
        """from getpass import getpass

HF_DATASET_ID     = "convoicon/spancall"
HF_EVAL_CONFIG    = "v5_eval"
EVAL_SPLITS       = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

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

# Editable list of HF Inference LLM baselines (set enabled=True and supply HF_TOKEN)
LLM_MODELS = [
    {"slug": "gemma4_26b_nr", "model": "google/gemma-4-26B-A4B-it", "reasoning": False, "enabled": True},
    {"slug": "gptoss_120b_r", "model": "openai/gpt-oss-120b",       "reasoning": True,  "enabled": True},
]

RUN_LLMS          = True    # Reuses cached LLM preds if present; runs live HF Inference for missing splits
RUN_DECIDEBENCH   = False   # Optional DecideBench v2 zero-shot OOD evaluation
# Per-backbone calibrated thresholds (UB-32K logits are sharper: median 0.999 vs 0.985 for MB-8K).
# Auto-loads *_calib optimal accuracy thresholds from spancall_v5_b1_calibration.ipynb if present.
CALIB_TAU_OBJECTIVE = "tau_acc_opt"  # "tau_acc_opt" | "tau_youden_opt" | "tau_router_est_opt" | "aw_le_10pct" | "aw_le_15pct"
CALIB_TAU_BY_MODEL  = {"modernbert": 0.94, "ultrabert": 0.997}
CALIB_TAU           = 0.94    # Fallback default (never tuned on test)
_CALIB_SET          = "v5_base"
_cp = Path(PROJECT_ROOT) / "results" / f"b1_calibration_{_CALIB_SET}" / "calib_params.json"
_cp_all = Path(PROJECT_ROOT) / "results" / "b1_calibration_all" / "calib_params_all.json"
_cjson = None
if _cp.is_file():
    import json as _json
    _cjson = _json.loads(_cp.read_text(encoding="utf-8"))
    _cp_src = _cp
elif _cp_all.is_file():
    import json as _json
    _cjson = _json.loads(_cp_all.read_text(encoding="utf-8")).get(_CALIB_SET)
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
BOOTSTRAP_N       = 10000
SEED              = 42
EVAL_DATA_DIR     = Path(PROJECT_ROOT) / "data" / "eval_v5_hf"
RESULTS_DIR       = Path(PROJECT_ROOT) / "results" / "v5_eval"
EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LLM_BASE_URL      = "https://router.huggingface.co/v1"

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
LLM_API_KEY = HF_INFERENCE_TOKEN
print(
    "Splits:", EVAL_SPLITS,
    "| Results:", RESULTS_DIR,
    "| HF_TOKEN:", "set" if HF_TOKEN else "not set",
    "| HF_INFERENCE_TOKEN:", "set" if HF_INFERENCE_TOKEN else "not set",
)
"""
    ),
    _md("## 2. Materialize `convoicon/spancall` (`v5_eval`) & Verify `v5_manifest.json`"),
    _code(
        """import json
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
for sp in EVAL_SPLITS:
    out_p = EVAL_DATA_DIR / f"{sp}.jsonl"
    samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
    assert_unique_sample_ids(samples, label=sp)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in v5_eval_ds[sp]:
            fh.write(json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) + "\\n")
    SPLIT_PATHS[sp] = out_p
    print(f"  materialized {sp:<24}: n={len(samples):5d} -> {out_p.name}")
"""
    ),
    _md("## 3. Evaluate Both SpanCall v5 Checkpoints (`B=1` Measured Wall-Clock Latency)"),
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
        if pred_path.is_file() and sum(1 for _ in pred_path.open()) == len(v5_eval_ds[sp]):
            print(f"  [resume] {pred_path.name} already complete")
            continue
        samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
        with pred_path.open("w", encoding="utf-8") as fh:
            for s in tqdm(samples, desc=f"{slug}:{sp}"):
                t0 = time.perf_counter()
                res = resolver.try_resolve_candidates(
                    s.tools,
                    s.utterance,
                    recent_context=s.recent_context,
                    now=s.current_time_iso,
                )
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
    _md("## 4. Optional: Matched HF Inference LLM Baselines (ID + OOD-Schema)"),
    _code(
        """import hashlib
import json
from getpass import getpass

LLM_PREDS = {sp: {} for sp in EVAL_SPLITS}
EXISTING_LLM_DIRS = [
    Path(PROJECT_ROOT) / "results" / "v5_eval",
    Path(PROJECT_ROOT) / "results" / "v5_continual_eval",
]


def _find_cached_llm_pred(lslug: str, sp: str) -> Path | None:
    expected_n = len(v5_eval_ds[sp])
    results_root = Path(PROJECT_ROOT) / "results"
    dynamic_dirs = sorted(
        (d for d in results_root.glob("*eval") if d.is_dir() and "external" not in d.name),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    ) if results_root.is_dir() else []
    seen = set()
    for base in [RESULTS_DIR, *EXISTING_LLM_DIRS, *dynamic_dirs]:
        bkey = str(base.resolve()) if base.exists() else str(base)
        if bkey in seen:
            continue
        seen.add(bkey)
        for cand in [
            base / "llm" / lslug / f"{sp}_preds.jsonl",
            base / f"llm_{lslug}" / f"{sp}.jsonl",
            base / lslug / f"{sp}.jsonl",
            base / f"{sp}__{lslug}.jsonl",
        ]:
            if cand.is_file():
                n_rows = sum(1 for ln in cand.open(encoding="utf-8") if ln.strip())
                if n_rows == expected_n:
                    return cand
    return None


for lcfg in LLM_MODELS:
    if not lcfg["enabled"]:
        continue
    lslug = lcfg["slug"]
    for sp in EVAL_SPLITS:
        found = _find_cached_llm_pred(lslug, sp)
        if found is not None:
            LLM_PREDS[sp][lslug] = found
            print(f"  [cached LLM] {lslug} | {sp:<22} -> {found}")

if RUN_LLMS:
    missing_any = any(
        lslug not in LLM_PREDS[sp]
        for lcfg in LLM_MODELS if lcfg["enabled"]
        for lslug in [lcfg["slug"]]
        for sp in EVAL_SPLITS
    )
    if missing_any:
        HF_INFERENCE_TOKEN = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
        if not HF_INFERENCE_TOKEN:
            HF_INFERENCE_TOKEN = getpass(
                "Hugging Face Inference token (HF_INFERENCE_TOKEN): "
            ).strip()

        if not HF_INFERENCE_TOKEN:
            print("HF_INFERENCE_TOKEN not provided; skipping live LLM API calls for missing splits.")
        else:
            os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN

            # Write manifest.json in the format expected by eval_llm_local.py / verify_eval_manifest()
            manifest_splits = {}
            for sp in EVAL_SPLITS:
                sp_file = EVAL_DATA_DIR / f"{sp}.jsonl"
                assert sp_file.is_file(), f"Missing materialized split: {sp_file}"
                manifest_splits[sp] = {
                    "filename": sp_file.name,
                    "sha256": hashlib.sha256(sp_file.read_bytes()).hexdigest(),
                }
            (EVAL_DATA_DIR / "manifest.json").write_text(
                json.dumps({"version": "v5", "splits": manifest_splits}, indent=2) + "\\n",
                encoding="utf-8",
            )

            for lcfg in LLM_MODELS:
                if not lcfg["enabled"]:
                    continue
                lslug = lcfg["slug"]
                missing_sp = [sp for sp in EVAL_SPLITS if lslug not in LLM_PREDS[sp]]
                if not missing_sp:
                    continue
                cmd = [
                    sys.executable, "scripts/eval/eval_llm_local.py",
                    "--eval-dir", str(EVAL_DATA_DIR),
                    "--results-dir", str(RESULTS_DIR),
                    "--splits", *missing_sp,
                    "--model", lcfg["model"],
                    "--slug", lslug,
                    "--base-url", LLM_BASE_URL,
                    "--api-key-env", "HF_INFERENCE_TOKEN",
                ]
                if not lcfg["reasoning"]:
                    cmd.extend(["--reasoning-effort", "none"])
                env = dict(os.environ)
                env["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN
                subprocess.check_call(cmd, env=env)
                for sp in missing_sp:
                    found = _find_cached_llm_pred(lslug, sp)
                    if found is not None:
                        LLM_PREDS[sp][lslug] = found
else:
    print("RUN_LLMS=False; skipping live LLM API calls (set RUN_LLMS=True to run matched LLM baselines).")
"""
    ),
    _md("## 5. Zero-Training `Router` & `Router+Schema` (`calib`-Frozen Gate, `F` & Mixed `F+A` Traffic)"),
    _code(
        """from spancall.eval.toolcall.evaluator import ToolCallEvaluator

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

def _tau_for(sc_slug: str) -> float:
    low = sc_slug.lower()
    for key, val in CALIB_TAU_BY_MODEL.items():
        if key in low:
            return float(val)
    return float(CALIB_TAU)


ROUTER_SUMMARY = {}
_ev = ToolCallEvaluator()
for sp in EVAL_SPLITS:
    if not LLM_PREDS[sp] or not SPANCALL_PREDS[sp]:
        continue
    samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
    ROUTER_SUMMARY[sp] = {}
    for sc_slug, sc_path in SPANCALL_PREDS[sp].items():
        if not sc_path.is_file():
            continue
        sc_tau = _tau_for(sc_slug)
        sc_map = _load_pred_map(sc_path)
        for llm_slug, llm_path in LLM_PREDS[sp].items():
            if not llm_path.is_file():
                continue
            llm_map = _load_pred_map(llm_path)
            for mode in ("router", "router_schema"):
                routed_preds = []
                n_local = 0
                for s in samples:
                    p_sc = sc_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None, "confidence": 0.0}
                    p_llm = llm_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None}
                    use_local = bool(p_sc.get("hit")) and float(p_sc.get("confidence", 0.0)) >= sc_tau
                    if mode == "router_schema" and use_local and _is_complex_tool(s, p_sc.get("tool_name")):
                        use_local = False
                    if use_local:
                        n_local += 1
                        routed_preds.append(p_sc)
                    else:
                        routed_preds.append(p_llm)
                out_p = RESULTS_DIR / f"{sp}__{mode}__{sc_slug}__{llm_slug}.jsonl"
                with out_p.open("w", encoding="utf-8") as fh:
                    for rp in routed_preds:
                        fh.write(json.dumps(rp, ensure_ascii=False) + "\\n")
                m = _ev.evaluate(samples, routed_preds)
                key = f"{mode}:{sc_slug}+{llm_slug}"
                ROUTER_SUMMARY[sp][key] = {
                    "calib_tau": sc_tau,
                    "local_coverage_all": n_local / max(len(samples), 1),
                    "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
                    "exact_all_mixed": m.metrics_by_stratum["all"]["exact_payload_match"],
                    "stratum_a_wrong_call_rate": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                    "pred_path": str(out_p),
                }
                print(f"  [{sp} | {key}]", ROUTER_SUMMARY[sp][key])

(RESULTS_DIR / "router_v5_summary.json").write_text(json.dumps(ROUTER_SUMMARY, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 6. Export Audited v5 Tables (`export_v5_results.py`) & Verify Claims (`verify_paper_claims.py`)"),
    _code(
        """from scripts.eval.export_v5_results import main as export_v5_main
from scripts.eval.verify_paper_claims import verify_results_export

SUMMARY_FILES = {}
for sp in EVAL_SPLITS:
    pred_args = []
    routed_paths = {
        k: Path(v["pred_path"])
        for k, v in (ROUTER_SUMMARY.get(sp) or {}).items()
        if Path(v["pred_path"]).is_file()
    }
    all_systems = {**SPANCALL_PREDS[sp], **LLM_PREDS[sp], **routed_paths}
    for name, p in all_systems.items():
        if p.is_file():
            pred_args.extend(["--pred", f"{name}={p}"])
    if not pred_args:
        continue
    out_json = RESULTS_DIR / f"{sp}__v5_summary.json"
    baseline = next(iter(LLM_PREDS[sp].keys()), None) or next(iter(SPANCALL_PREDS[sp].keys()))
    cli_args = [
        "--gold", str(SPLIT_PATHS[sp]),
        *pred_args,
        "--baseline", baseline,
        "--n-boot", str(BOOTSTRAP_N),
        "--seed", str(SEED),
        "--out", str(out_json),
    ]
    export_v5_main(cli_args)
    errs = verify_results_export(out_json)
    assert not errs, f"verify_results_export failed for {sp}: {errs}"
    SUMMARY_FILES[sp] = out_json
    data = json.loads(out_json.read_text(encoding="utf-8"))
    print(f"\\n=== {sp} (n={data['n_samples']}) ===")
    for sname, sres in data["systems"].items():
        fm = sres["metrics_by_stratum"]["F"]
        am = sres["metrics_by_stratum"]["A"]
        print(
            f"  {sname:<20} | exact_F={fm['exact_payload_match']:.3f} tool_F={fm['tool_accuracy']:.3f} "
            f"| A_ok={am['stratum_a_correct_call_rate']:.3f} A_wrong={am['stratum_a_wrong_call_rate']:.3f} A_nocall={am['stratum_a_no_call_rate']:.3f}"
        )
    for cname, cres in data["comparisons"].items():
        print(
            f"  diff {cname}: {cres['diff']*100:+.2f} pp "
            f"[{cres['ci_lo']*100:+.2f}, {cres['ci_hi']*100:+.2f}] p={cres['p_two_sided']:.4f}"
        )
"""
    ),
    _md("## 6. Optional: External DecideBench v2 Eval & Bundle Lightweight Pull Archive"),
    _code(
        """import tarfile

if RUN_DECIDEBENCH:
    print("Run scripts/decidebench/squeeze_decidebench.py against v5 checkpoints (dev-frozen headline + raw_q_state).")

bundle_path = RESULTS_DIR / "v5_eval_pull.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    tar.add(MANIFEST_PATH, arcname="v5_manifest.json")
    for sp, p in SUMMARY_FILES.items():
        tar.add(p, arcname=p.name)
    router_json = RESULTS_DIR / "router_v5_summary.json"
    if router_json.is_file():
        tar.add(router_json, arcname=router_json.name)
print("Saved lightweight v5 eval bundle ->", bundle_path)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_eval.ipynb"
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
