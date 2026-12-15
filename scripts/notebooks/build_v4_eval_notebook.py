#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v4_eval.ipynb``.

Unified SpanCall v4 evaluation notebook (v3.3 parity + both v4 checkpoints +
Hugging Face Inference LLM comparison, using ONLY v4 eval data):

1. **Frozen ``v4`` Fair Eval Benchmark (``data/eval_v4/``):** Built exclusively
   from HF ``convoicon/spancall`` (config ``v4``) via
   ``scripts/data/build_fair_eval_v4.py`` with SHA256 ``manifest.json`` (Tier 1
   1:1 matched ``fair_hermes_eval`` / ``fair_xlam_eval`` + Tier 2 full ID,
   OOD-schema, OOD-para, and adversarial splits).
2. **Both v4 SpanCall Checkpoints:** Evaluates
   ``convoicon/spancall-lean-v4-modernbert-8k`` and
   ``convoicon/spancall-lean-v4-ultrabert`` sequentially with deduplicated
   chunked inference and per-split resume checkpointing.
3. **Multi-LLM Comparison via Hugging Face Inference:** Evaluates an editable
   list of LLMs (default: ``google/gemma-4-26B-A4B-it`` and
   ``openai/gpt-oss-120b``) through ``https://router.huggingface.co/v1`` via
   ``scripts/eval/eval_llm_local.py`` with per-row append-only checkpointing and
   optional persistent directory sync.
4. **Unified Audited Export:** Runs ``scripts/eval/export_v4_results.py`` across
   both v4 SpanCall models + all LLMs + Router fallbacks, reporting ``exact_F``,
   ``tool_acc_F``, ``params_right`` (``n_correct_params / n_gt_params``),
   ``param_F1``, ``hit_F``, ``P@hit``, ``false_hit_A``, paired bootstrap 95%
   CIs (including UltraBERT-32K vs. ModernBERT-8K), Normal vs. Complex,
   Tool-Count Buckets, and Tier 2 ID/OOD/Adversarial tables.
5. **Diagnostics:** Stratum F Resolution Funnel (``tool_correct`` fixed),
   7-bucket error taxonomy, and offline confidence refusal sweep for every
   model.
6. **16-Task Extended τ-bench Agentic Eval** (offline deterministic + optional
   live HF Inference LLM) for both v4 models.
7. **Unified Checklist & Lightweight Archive** (``results/v4_eval_pull.tar.gz``).

Usage::

    python scripts/build_v4_eval_notebook.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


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
        """# SpanCall **v4** — Unified Evaluation & LLM Comparison Suite

End-to-end v3.3-parity evaluation notebook on **v4 eval data only (`data/eval_v4/`)**, comparing **both v4 SpanCall checkpoints** (`ModernBERT-8K` & `UltraBERT-32K`) against a configurable **list of LLMs via Hugging Face Inference**:

1. **Frozen `v4` Fair Eval (`data/eval_v4/`):** Built strictly from HF `convoicon/spancall` (`config="v4"`) with SHA256 `manifest.json` — Tier 1 1:1 matched (`fair_hermes_eval`, `fair_xlam_eval`) + Tier 2 full ID, OOD-schema, OOD-para, and adversarial splits.
2. **Both v4 SpanCall Versions:** Evaluates `spancall_v4_modernbert_8k` (`convoicon/spancall-lean-v4-modernbert-8k`) and `spancall_v4_ultrabert_32k` (`convoicon/spancall-lean-v4-ultrabert`) with deduplicated chunked inference and per-split resume checkpointing.
3. **Multi-LLM Comparison (Hugging Face Inference):** Runs resumable per-row checkpointed evaluation (`scripts/eval/eval_llm_local.py`) via `https://router.huggingface.co/v1` for `google/gemma-4-26B-A4B-it`, `openai/gpt-oss-120b`, and any additional HF Inference models you add.
4. **Unified Audited Export (`export_v4_results.py`):** Side-by-side Headline Accuracy (`exact_F`, `tool_acc_F`, `params_right`, `param_F1`, `hit_F`, `P@hit`, `false_hit_A`), Speed/Cost/Safety, Paired Bootstrap 95% CIs (including `UltraBERT-32K vs. ModernBERT-8K`), Normal vs. Complex, Tool-Count Buckets, and Tier 2 ID/OOD/Adversarial tables.
5. **Resolution Funnel, 7-Bucket Error Taxonomy & Refusal Sweep:** Detailed parameter & error breakdown across both v4 SpanCall models and all evaluated LLMs.
6. **16-Task Extended τ-bench Agentic Eval** + **Lightweight Pull Bundle (`_pull.tar.gz`)**."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Configure Evaluation"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"

# Try installing prebuilt FlashAttention-2 wheel on Ampere+ CUDA; falls back cleanly to SDPA.
INSTALL_FLASH_ATTN = True

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd / "spancall" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    print(f"Cloning repository from {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    subprocess.check_call(["git", "clone", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    res = subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)
    if res.returncode != 0:
        print("git pull note: continuing with local files")

print(f"SpanCall project root: {PROJECT_ROOT}")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "datasets", "huggingface_hub", "tqdm", "openai",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"], check=False)
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable for this torch/CUDA build; falling back to SDPA")

import torch
import transformers
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
"""
    ),
    _code(
        """from getpass import getpass
import shutil

# --- 1. SpanCall v4 Checkpoints to Evaluate (Both v4 Versions) ---
SPANCALL_MODELS = [
    {
        "slug": "spancall_v4_modernbert_8k",
        "source": "convoicon/spancall-lean-v4-modernbert-8k",
        "trust_remote_code": False,
        "enabled": True,
    },
    {
        "slug": "spancall_v4_ultrabert_32k",
        "source": "convoicon/spancall-lean-v4-ultrabert",
        "trust_remote_code": True,
        "enabled": True,
    },
]

ATTN_IMPLEMENTATION = "auto"    # "auto" | "flash_attention_2" | "sdpa" | "eager"
TORCH_DTYPE         = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")

# --- 2. LLM Comparison List (Hugging Face Inference Providers Router) ---
HF_INFERENCE_BASE_URL = os.environ.get("BASE_URL", "https://router.huggingface.co/v1")
LLM_MODELS = [
    {
        "slug": "google-gemma-4-26b-a4b-it-reasoning",
        "model": "google/gemma-4-26B-A4B-it",
        "extra_body": {"reasoning_effort": "medium", "chat_template_kwargs": {"enable_thinking": True}},
        "enabled": True,
    },
    {
        "slug": "google-gemma-4-26b-a4b-it-noreasoning",
        "model": "google/gemma-4-26B-A4B-it",
        "extra_body": {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}},
        "enabled": True,
    },
    {
        "slug": "openai-gpt-oss-120b-reasoning",
        "model": "openai/gpt-oss-120b",
        "extra_body": {"reasoning_effort": "medium"},
        "enabled": True,
    },
    {
        "slug": "openai-gpt-oss-120b-low-reasoning",
        "model": "openai/gpt-oss-120b",
        "extra_body": {"reasoning_effort": "low"},
        "enabled": True,
    },
    {
        "slug": "qwen4-35b-a3b-reasoning",
        "model": "Qwen/Qwen4-35B-A3B",
        "extra_body": {"reasoning_effort": "medium", "chat_template_kwargs": {"enable_thinking": True}},
        "enabled": True,
    },
    {
        "slug": "qwen4-35b-a3b-noreasoning",
        "model": "Qwen/Qwen4-35B-A3B",
        "extra_body": {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}},
        "enabled": True,
    },
]
LLM_EVAL_SPLITS      = ["fair_hermes_eval", "fair_xlam_eval"]
LLM_CONCURRENCY      = 8
LLM_MAX_TOKENS       = 16384
LLM_TIMEOUT          = 120.0
LLM_LIMIT            = 0        # 0 = full Tier 1 splits; set e.g. 50 for a fast smoke test
RETRY_LLM_ERRORS     = False    # Set True to re-run only rows that previously errored

# --- 3. v4 Eval Dataset Config (v4 ONLY) ---
HF_DATASET_ID        = "convoicon/spancall"
HF_DATASET_CONFIG    = "v4"
EVAL_V4_DIR          = str(PROJECT_ROOT / "data" / "eval_v4")
FORCE_REBUILD_EVAL   = False
ADV_LIMIT            = 0        # 0 = full adversarial splits; set 500 for fast smoke eval
BOOTSTRAP_N          = 10000    # 10,000-resample paired bootstrap 95% CIs (0 to skip)
SEED                 = 42

# --- 4. Execution & Checkpointing Toggles ---
RUN_SPANCALL_EVAL       = True   # Section 2: Both v4 SpanCall models on all Tier 1 + Tier 2 v4 splits
SKIP_EXISTING_SPANCALL  = True   # Resume: skip a SpanCall split if preds_*.jsonl already has all rows
RUN_LLM_EVAL            = True   # Section 3: Resumable per-row checkpointed HF Inference LLM eval
RUN_HYBRID_FILL         = False  # Section 3b: Optional HybridFill & HybridFill+Schema
RUN_TAU_OFFLINE         = True   # Section 6a: 16-task τ-bench with DeterministicTauRetailBackend
RUN_TAU_LLM             = False  # Section 6b: 16-task τ-bench with live HF Inference LLM

# Optional persistent checkpoint sync directory (e.g. "/content/drive/MyDrive/spancall_v4_eval_ckpt")
# If set, existing predictions are restored before running and synced after every model/split.
CHECKPOINT_SYNC_DIR     = ""
EXISTING_LLM_DIR        = ""     # Optional: seed results/v4_eval/llm/ from a pre-existing cache dir

# --- 5. Hardware & Output Paths ---
EVAL_BATCH_SIZE      = 32        # Lower to 8-16 if running on <=12 GB VRAM
EVAL_WORKERS         = min(8, os.cpu_count() or 2)
RUN_LABEL            = "v4_eval"
RESULTS_DIR          = str(PROJECT_ROOT / "results" / RUN_LABEL)
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN, for model/dataset download — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

HF_INFERENCE_TOKEN = ""
if RUN_LLM_EVAL or RUN_HYBRID_FILL or RUN_TAU_LLM:
    HF_INFERENCE_TOKEN = getpass("Hugging Face Inference token (HF_INFERENCE_TOKEN, for LLM eval / HybridFill / live τ-bench): ").strip()
if HF_INFERENCE_TOKEN:
    os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN


def _sync_checkpoints_in() -> None:
    if CHECKPOINT_SYNC_DIR and Path(CHECKPOINT_SYNC_DIR).is_dir():
        shutil.copytree(CHECKPOINT_SYNC_DIR, RESULTS_DIR, dirs_exist_ok=True)
        print(f"[ckpt] Restored checkpoints from {CHECKPOINT_SYNC_DIR} -> {RESULTS_DIR}")
    if EXISTING_LLM_DIR and Path(EXISTING_LLM_DIR).is_dir():
        _dst = Path(RESULTS_DIR) / "llm"
        shutil.copytree(EXISTING_LLM_DIR, _dst, dirs_exist_ok=True)
        print(f"[ckpt] Seeded LLM cache from {EXISTING_LLM_DIR} -> {_dst}")


def _sync_checkpoints_out(tag: str = "") -> None:
    if not CHECKPOINT_SYNC_DIR:
        return
    Path(CHECKPOINT_SYNC_DIR).mkdir(parents=True, exist_ok=True)
    for _sub in ("llm", *[m["slug"] for m in SPANCALL_MODELS]):
        _src = Path(RESULTS_DIR) / _sub
        if _src.is_dir():
            shutil.copytree(_src, Path(CHECKPOINT_SYNC_DIR) / _sub, dirs_exist_ok=True)
    print(f"[ckpt] Synced checkpoints ({tag}) -> {CHECKPOINT_SYNC_DIR}")


_sync_checkpoints_in()

ACTIVE_SPANCALL_MODELS = [m for m in SPANCALL_MODELS if m.get("enabled", True)]
ACTIVE_LLM_MODELS      = [m for m in LLM_MODELS if m.get("enabled", True)]
print(f"Device={DEVICE} | dtype={TORCH_DTYPE} | eval_dir={EVAL_V4_DIR} | out={RESULTS_DIR}")
print("SpanCall v4 models :", [m["slug"] for m in ACTIVE_SPANCALL_MODELS])
print("HF Inference LLMs  :", [m["slug"] for m in ACTIVE_LLM_MODELS])
"""
    ),
    _md("## 1. Build & Verify Frozen `v4` Fair Eval Benchmark (`data/eval_v4/`)"),
    _code(
        """import json
import time
from datasets import load_dataset
from IPython.display import Markdown, display
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.eval.llm_parity import verify_eval_manifest

_manifest_path = Path(EVAL_V4_DIR) / "manifest.json"
if FORCE_REBUILD_EVAL or not _manifest_path.is_file():
    _v4_raw_dir = Path(PROJECT_ROOT) / "data" / "v4_raw_from_hf"
    _v4_raw_dir.mkdir(parents=True, exist_ok=True)
    _v4_src_splits = [
        "hermes_eval",
        "xlam_eval",
        "hermes_test_ood_schema",
        "xlam_test_ood_schema",
        "hermes_test_ood_para",
        "xlam_test_ood_para",
        "hermes_test_adversarial",
        "xlam_test_adversarial",
    ]
    for _sp in _v4_src_splits:
        _dst = _v4_raw_dir / f"{_sp}.jsonl"
        if _dst.is_file() and not FORCE_REBUILD_EVAL:
            continue
        _ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=_sp)
        with _dst.open("w", encoding="utf-8") as _fh:
            for _row in _ds:
                _fh.write(json.dumps(hf_row_to_sample_dict(_row), ensure_ascii=False) + "\\n")
        print(f"[v4-data] Exported {_sp:<26} n={len(_ds):>5} -> {_dst}")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "data" / "build_fair_eval_v4.py"),
            "--data-dir", str(_v4_raw_dir),
            "--out-dir", EVAL_V4_DIR,
            "--seed", str(SEED),
            "--adv-limit", str(ADV_LIMIT),
        ],
        check=True,
    )

EVAL_MANIFEST = verify_eval_manifest(EVAL_V4_DIR)
shutil.copy2(_manifest_path, Path(RESULTS_DIR) / "eval_manifest.json")
print(f"[v4-data] Verified frozen v4 eval manifest ({len(EVAL_MANIFEST['splits'])} splits):")
for _sname, _smeta in EVAL_MANIFEST["splits"].items():
    print(f"  {_sname:<32} tier={_smeta['tier']:<11} n={_smeta['n_rows']:>5} sha={_smeta['sha256'][:12]}")
"""
    ),
    _md("## 2. SpanCall v4 Two-Step Inference (Both Versions: ModernBERT-8K & UltraBERT-32K)"),
    _code(
        """import gc
import hashlib
from spancall.eval.llm_parity import latency_percentiles
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.hub import _resolve_file, load_resolver

TARGET_SPLITS = [
    "fair_hermes_eval",
    "fair_xlam_eval",
    "full_hermes_eval",
    "full_xlam_eval",
    "full_hermes_test_ood_schema",
    "full_xlam_test_ood_schema",
    "full_hermes_test_ood_para",
    "full_xlam_test_ood_para",
    "full_hermes_test_adversarial",
    "full_xlam_test_adversarial",
]


def _res_to_pred_dict(s, res):
    return {
        "sample_id": s.sample_id,
        "stratum": s.stratum.value,
        "hit": bool(res.hit),
        "status": getattr(res, "status", "hit" if res.hit else "abstain"),
        "tool_name": res.tool_name,
        "payload": res.payload,
        "payload_partial": getattr(res, "payload_partial", {}),
        "calls": [c.as_dict() for c in (getattr(res, "calls", None) or [])],
        "confidence": float(getattr(res, "confidence", res.accept_score) or 0.0),
        "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
        "abstain_reason": res.abstain_reason,
        "latency_ms": float(getattr(res, "latency_ms", 0.0) or 0.0),
    }


def _count_jsonl_lines(p: Path) -> int:
    if not p.is_file():
        return 0
    with p.open(encoding="utf-8") as _fh:
        return sum(1 for _l in _fh if _l.strip())


# Load & deduplicate all 10 frozen v4 splits once (shared across both v4 models)
_split_samples = {}
_unique_items = []
_key_to_uidx = {}
_split_uidxs = {}

for _sp in TARGET_SPLITS:
    if _sp not in EVAL_MANIFEST["splits"]:
        continue
    _src = Path(EVAL_V4_DIR) / EVAL_MANIFEST["splits"][_sp]["filename"]
    _samples = []
    _uidxs = []
    with _src.open(encoding="utf-8") as _fh:
        for _line in _fh:
            if not _line.strip():
                continue
            _raw = json.loads(_line)
            _s = UnifiedSample.from_dict(_raw)
            _samples.append(_s)
            _sig = hashlib.blake2b(
                json.dumps(
                    [_raw.get("utterance"), _raw.get("tools"), _raw.get("recent_context"), _raw.get("current_time_iso")],
                    sort_keys=True, ensure_ascii=False,
                ).encode("utf-8"),
                digest_size=16,
            ).digest()
            _uidx = _key_to_uidx.get(_sig)
            if _uidx is None:
                _uidx = len(_unique_items)
                _key_to_uidx[_sig] = _uidx
                _unique_items.append({
                    "candidate_schemas": _s.tools,
                    "utterance": _s.utterance,
                    "recent_context": _s.recent_context,
                    "now": _s.current_time_iso,
                })
            _uidxs.append(_uidx)
    _split_samples[_sp] = _samples
    _split_uidxs[_sp] = _uidxs

_total_rows = sum(len(v) for v in _split_samples.values())
print(f"[v4-eval] Deduplicated {_total_rows:,} rows -> {len(_unique_items):,} unique inputs (saved {_total_rows - len(_unique_items):,} rows)")

SPANCALL_DIRS = {}
_quick_rows = [
    "| Model | Split | nF | Exact F | Tool Acc F | Params Right | Param F1 | Hit F | P@hit | FalseHit@A | p50/p90 ms |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
_tc_eval = ToolCallEvaluator()

for _mcfg in ACTIVE_SPANCALL_MODELS:
    _slug = _mcfg["slug"]
    _src_id = _mcfg["source"]
    _model_out = Path(RESULTS_DIR) / _slug
    _model_out.mkdir(parents=True, exist_ok=True)
    SPANCALL_DIRS[_slug] = _model_out

    _missing_splits = [
        _sp for _sp, _samps in _split_samples.items()
        if not (SKIP_EXISTING_SPANCALL and _count_jsonl_lines(_model_out / f"preds_{_sp}_twostep.jsonl") == len(_samps))
    ]

    if not RUN_SPANCALL_EVAL:
        print(f"[{_slug}] Skipped inference (RUN_SPANCALL_EVAL=False).")
    elif not _missing_splits:
        print(f"[{_slug}] All {len(_split_samples)} splits already cached in {_model_out} — resuming cleanly.")
    else:
        print("=" * 72)
        print(f"[{_slug}] Loading {_src_id} ({len(_missing_splits)}/{len(_split_samples)} splits to infer)")
        print("=" * 72)
        _cfg_path = _resolve_file(_src_id, "resolve_config.json", HF_TOKEN or None)
        with open(_cfg_path, encoding="utf-8") as _fh:
            _rcfg = json.load(_fh)
        print(json.dumps(_rcfg, indent=2))
        with (_model_out / "resolve_config.json").open("w", encoding="utf-8") as _fh:
            json.dump(_rcfg, _fh, indent=2)
            _fh.write("\\n")

        _resolver = load_resolver(
            _src_id,
            device=DEVICE,
            token=HF_TOKEN or None,
            attn_implementation=ATTN_IMPLEMENTATION,
            torch_dtype=TORCH_DTYPE,
            trust_remote_code=_mcfg.get("trust_remote_code"),
        )
        # Only infer unique indices needed by missing splits
        _needed_uidxs = sorted({u for _sp in _missing_splits for u in _split_uidxs[_sp]})
        _needed_items = [_unique_items[u] for u in _needed_uidxs]
        _t0 = time.perf_counter()
        _CHUNK = 4096
        _needed_res = []
        for _c0 in range(0, len(_needed_items), _CHUNK):
            _c1 = min(_c0 + _CHUNK, len(_needed_items))
            _ct0 = time.perf_counter()
            _needed_res.extend(
                _resolver.resolve_candidates_batch(
                    _needed_items[_c0:_c1],
                    batch_size=EVAL_BATCH_SIZE,
                    num_workers=min(EVAL_WORKERS, 4),
                    max_tokens_per_batch=65536,
                )
            )
            print(f"[{_slug}] chunk {_c0:>5}-{_c1:<5} / {len(_needed_items)} ({time.perf_counter() - _ct0:.1f}s)")
        print(f"[{_slug}] Total inference wall: {time.perf_counter() - _t0:.1f}s")
        _uidx_to_res = dict(zip(_needed_uidxs, _needed_res))

        for _sp in _missing_splits:
            _out_p = _model_out / f"preds_{_sp}_twostep.jsonl"
            _tmp_p = _out_p.with_suffix(".jsonl.tmp")
            with _tmp_p.open("w", encoding="utf-8") as _out_fh:
                for _s, _u in zip(_split_samples[_sp], _split_uidxs[_sp]):
                    _out_fh.write(json.dumps(_res_to_pred_dict(_s, _uidx_to_res[_u]), default=str) + "\\n")
            os.replace(_tmp_p, _out_p)
            print(f"[{_slug}] wrote {_sp:<30} n={len(_split_samples[_sp]):>5} -> {_out_p}")

        del _resolver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _sync_checkpoints_out(tag=_slug)

    # Quick Tier-1 sanity summary for this SpanCall model
    for _sp in ("fair_hermes_eval", "fair_xlam_eval"):
        _pred_p = _model_out / f"preds_{_sp}_twostep.jsonl"
        if not _pred_p.is_file():
            continue
        _preds = [json.loads(l) for l in _pred_p.open(encoding="utf-8") if l.strip()]
        _m = _tc_eval.evaluate(_split_samples[_sp], _preds)
        _f = _m.metrics_by_stratum.get("F", {})
        _lat = latency_percentiles([p.get("latency_ms", 0.0) for p in _preds])
        _c_p = int(_f.get("n_correct_params", 0))
        _g_p = int(_f.get("n_gt_params", 0))
        _p_str = f"{_c_p:,}/{_g_p:,} ({(_c_p / _g_p) * 100:.1f}%)" if _g_p else "—"
        _quick_rows.append(
            f"| `{_slug}` | `{_sp}` | {int(_f.get('n', 0))} | {_f.get('exact_payload_match', 0.0):.4f} | "
            f"{_f.get('tool_accuracy', 0.0):.4f} | {_p_str} | {_f.get('param_f1', 0.0):.4f} | "
            f"{_f.get('hit_rate', 0.0):.4f} | {_f.get('precision_at_hit', 0.0):.4f} | "
            f"{_m.false_hit_rate_on_a:.4f} | {_lat['p50']:.1f}/{_lat['p90']:.1f} |"
        )

display(Markdown("### SpanCall v4 Quick Tier-1 Summary\\n" + "\\n".join(_quick_rows)))
"""
    ),
    _md("## 3. Multi-LLM Comparison via Hugging Face Inference (Checkpointed & Resumable)"),
    _code(
        """# Each LLM runs through scripts/eval/eval_llm_local.py against data/eval_v4/.
# Predictions are appended row-by-row to results/v4_eval/llm/<slug>/<split>_preds.jsonl
# so interrupted runs automatically resume from the last completed sample_id.

if not RUN_LLM_EVAL:
    print("[llm-eval] Skipped (RUN_LLM_EVAL=False).")
elif not HF_INFERENCE_TOKEN:
    print("[llm-eval] Skipped (HF_INFERENCE_TOKEN not set — set HF_INFERENCE_TOKEN to query Hugging Face Inference).")
else:
    for _lcfg in ACTIVE_LLM_MODELS:
        _lslug = _lcfg["slug"]
        _lmodel = _lcfg["model"]
        print("=" * 72)
        print(f"[llm-eval] Running {_lmodel} (slug={_lslug}) via {HF_INFERENCE_BASE_URL}")
        print("=" * 72)
        _lmax_tok = int(_lcfg.get("max_tokens") or LLM_MAX_TOKENS)
        _cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "eval" / "eval_llm_local.py"),
            "--eval-dir", EVAL_V4_DIR,
            "--results-dir", RESULTS_DIR,
            "--splits", *LLM_EVAL_SPLITS,
            "--model", _lmodel,
            "--slug", _lslug,
            "--base-url", HF_INFERENCE_BASE_URL,
            "--api-key-env", "HF_INFERENCE_TOKEN",
            "--concurrency", str(LLM_CONCURRENCY),
            "--max-tokens", str(_lmax_tok),
            "--timeout", str(LLM_TIMEOUT),
        ]
        if _lcfg.get("extra_body"):
            _cmd.extend(["--extra-body-json", json.dumps(_lcfg["extra_body"])])
        if LLM_LIMIT and int(LLM_LIMIT) > 0:
            _cmd.extend(["--limit", str(int(LLM_LIMIT))])
        if RETRY_LLM_ERRORS:
            _cmd.append("--retry-errors")
        subprocess.run(_cmd, check=True)
        _sync_checkpoints_out(tag=f"llm:{_lslug}")

if RUN_HYBRID_FILL:
    if not HF_INFERENCE_TOKEN:
        print("[hybrid-fill] Skipped (HF_INFERENCE_TOKEN not set).")
    else:
        _shared_llm_dir = Path(RESULTS_DIR) / "llm"
        for _slug, _sc_dir in SPANCALL_DIRS.items():
            _sc_llm_link = _sc_dir / "llm"
            if _shared_llm_dir.is_dir() and not _sc_llm_link.exists():
                os.symlink(_shared_llm_dir.resolve(), _sc_llm_link)
            for _hf_cfg in ACTIVE_LLM_MODELS:
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "eval" / "eval_hybrid_fill.py"),
                        "--eval-dir", EVAL_V4_DIR,
                        "--results-dir", str(_sc_dir),
                        "--splits", *LLM_EVAL_SPLITS,
                        "--model", _hf_cfg["model"],
                        "--slug", _hf_cfg["slug"],
                        "--base-url", HF_INFERENCE_BASE_URL,
                        "--api-key-env", "HF_INFERENCE_TOKEN",
                        "--concurrency", str(LLM_CONCURRENCY),
                    ],
                    check=True,
                )
else:
    print("[hybrid-fill] Skipped (set RUN_HYBRID_FILL=True to run HybridFill / HybridFill+Schema across all LLMs).")
"""
    ),
    _md("## 4. Unified Audited Export — Both v4 SpanCall Models vs. All HF Inference LLMs"),
    _code(
        """EXPORT_DIR = Path(RESULTS_DIR) / "export"

_exp_cmd = [
    sys.executable,
    str(PROJECT_ROOT / "scripts" / "eval" / "export_v4_results.py"),
    "--eval-dir", EVAL_V4_DIR,
    "--results-dir", RESULTS_DIR,
    "--out-dir", str(EXPORT_DIR),
    "--bootstrap-n", str(BOOTSTRAP_N),
    "--seed", str(SEED),
]
for _slug, _sc_dir in SPANCALL_DIRS.items():
    _exp_cmd.extend(["--spancall-dir", f"{_slug}={_sc_dir}"])
if LLM_LIMIT and int(LLM_LIMIT) > 0:
    _exp_cmd.append("--allow-partial")

subprocess.run(_exp_cmd, check=True)

display(Markdown((EXPORT_DIR / "final_report.md").read_text(encoding="utf-8")))
print("\\n" + "=" * 72 + "\\nAUDIT REPORT\\n" + "=" * 72)
print((EXPORT_DIR / "audit_report.md").read_text(encoding="utf-8"))
"""
    ),
    _md(
        "## 5. Diagnostics — Stratum F Resolution Funnel (Incl. Router & R+Schema), 7-Bucket Errors & Refusal Sweep"
    ),
    _code(
        """from spancall.eval.hybrid_fill import merge_router_schema
from spancall.eval.llm_parity import lean_pred_row, load_samples, merge_with_fallback
from spancall.eval.toolcall.evaluator import ToolCallEvaluator

_diag_ev = ToolCallEvaluator()
_funnel_rows = []
_error_rows = []
_refusal_sweep = {}

_llm_root = Path(RESULTS_DIR) / "llm"
_llm_slugs = sorted(p.name for p in _llm_root.iterdir() if p.is_dir()) if _llm_root.is_dir() else []

_funnel_md = [
    "| Split | System | nF | hitF | tool (Tool Acc) | keys | exHit | P@hit | Params Right (Rec) | Param F1 | wVal | swap |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
_err_md = [
    "| Split | System | wrong_tool | wrong_value | entity_swap | dup_span | date_misparse | extra_call | missing_call |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]

for _sp in ("fair_hermes_eval", "fair_xlam_eval"):
    _gold_p = Path(EVAL_V4_DIR) / f"{_sp}.jsonl"
    if not _gold_p.is_file():
        continue
    _samples, _ = load_samples(_gold_p)
    _ids = [s.sample_id for s in _samples]

    # Load SpanCall predictions + LLM predictions, then build Router & Router+Schema merges
    _sc_preds_map = {}
    _eval_entries = []  # (sys_name, is_standalone_sc, preds_by_id)
    for _slug, _sc_dir in SPANCALL_DIRS.items():
        _pp = _sc_dir / f"preds_{_sp}_twostep.jsonl"
        if _pp.is_file():
            _pmap = {
                r["sample_id"]: lean_pred_row(r)
                for r in (json.loads(l) for l in _pp.open(encoding="utf-8") if l.strip())
            }
            _sc_preds_map[_slug] = _pmap
            _eval_entries.append((_slug, True, _pmap))

    for _lslug in _llm_slugs:
        _lp = _llm_root / _lslug / f"{_sp}_preds.jsonl"
        if not _lp.is_file():
            continue
        _lmap = {
            r["sample_id"]: r
            for r in (json.loads(l) for l in _lp.open(encoding="utf-8") if l.strip())
        }
        _eval_entries.append((f"llm:{_lslug}", False, _lmap))
        for _slug, _pmap in _sc_preds_map.items():
            _rmap, _ = merge_with_fallback(_pmap, _lmap, _ids)
            _rsmap = merge_router_schema(_samples, _pmap, _lmap)
            _eval_entries.append((f"router:{_slug}+{_lslug}", False, _rmap))
            _eval_entries.append((f"router_schema:{_slug}+{_lslug}", False, _rsmap))

    for _sys_name, _is_sc, _preds in _eval_entries:
        _aligned_preds = [_preds.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None} for s in _samples]
        _full_m = _diag_ev.evaluate(_samples, _aligned_preds)
        _f_m = _full_m.metrics_by_stratum.get("F", {})

        _nf = _hit = _tool_ok = _keys_ok = _ex_hit = _wval = _swap = 0
        _committed = []  # (confidence, joint_margin, is_ok)
        for _s in _samples:
            if _s.stratum.value != "F" or _s.sample_id not in _preds:
                continue
            _nf += 1
            _p = _preds[_s.sample_id]
            if not _p.get("hit"):
                continue
            _hit += 1
            _gt = _diag_ev._first_gt(_s)
            _r = _diag_ev._score_one(_s, _p, _gt)
            _is_ok = bool(_r.get("correct"))
            _committed.append((
                float(_p.get("confidence", 0.0) or 0.0),
                float(_p.get("joint_margin", 0.0) or 0.0),
                _is_ok,
            ))
            if _r.get("tool_correct"):
                _tool_ok += 1
                _gt_args = _gt.arguments if _gt else {}
                _pr_args = _p.get("payload") or {}
                if set(_pr_args.keys()) == set(_gt_args.keys()):
                    _keys_ok += 1
                    if _is_ok:
                        _ex_hit += 1
                    else:
                        _wval += 1
                        _gv = [str(v).lower() for v in _gt_args.values()]
                        _pv = [str(v).lower() for v in _pr_args.values()]
                        if sorted(_gv) == sorted(_pv) and _gv != _pv:
                            _swap += 1

        _p_at_hit = _ex_hit / max(_hit, 1)
        _hit_r = _hit / max(_nf, 1)
        _tool_r = _tool_ok / max(_nf, 1)
        _keys_r = _keys_ok / max(_nf, 1)
        _ex_r = _ex_hit / max(_nf, 1)
        _c_p = int(_f_m.get("n_correct_params", 0))
        _g_p = int(_f_m.get("n_gt_params", 0))
        _pf1 = float(_f_m.get("param_f1", 0.0))
        _p_str = f"{_c_p:,}/{_g_p:,} ({(_c_p / _g_p) * 100:.1f}%)" if _g_p else "—"

        _funnel_rows.append({
            "split": _sp, "system": _sys_name, "nF": _nf,
            "hitF": _hit, "hitF_rate": round(_hit_r, 4),
            "tool_ok": _tool_ok, "tool_acc_F": round(_tool_r, 4),
            "keys_ok": _keys_ok, "keys_rate": round(_keys_r, 4),
            "exHit": _ex_hit, "exHit_rate": round(_ex_r, 4),
            "P_at_hit": round(_p_at_hit, 4),
            "n_correct_params": _c_p, "n_gt_params": _g_p, "param_f1": round(_pf1, 4),
            "wVal": _wval, "swap": _swap,
        })
        _funnel_md.append(
            f"| `{_sp}` | `{_sys_name}` | {_nf} | {_hit_r:.3f} ({_hit}) | {_tool_r:.3f} ({_tool_ok}) | "
            f"{_keys_r:.3f} ({_keys_ok}) | {_ex_r:.3f} ({_ex_hit}) | {_p_at_hit:.3f} | {_p_str} | {_pf1:.3f} | {_wval} | {_swap} |"
        )

        _err_rec = {
            "split": _sp, "system": _sys_name,
            "wrong_tool": int(_full_m.error_wrong_tool),
            "wrong_value": int(_full_m.error_wrong_value),
            "entity_swap": int(_full_m.error_entity_swap),
            "duplicate_span": int(_full_m.error_duplicate_span),
            "date_misparse": int(_full_m.error_date_misparse),
            "extra_call": int(_full_m.error_extra_call),
            "missing_call": int(_full_m.error_missing_call),
        }
        _error_rows.append(_err_rec)
        _err_md.append(
            f"| `{_sp}` | `{_sys_name}` | {_err_rec['wrong_tool']} | {_err_rec['wrong_value']} | "
            f"{_err_rec['entity_swap']} | {_err_rec['duplicate_span']} | {_err_rec['date_misparse']} | "
            f"{_err_rec['extra_call']} | {_err_rec['missing_call']} |"
        )

        # Paper Table 6 (tab:refusal_sweep): joint (tau_conf, tau_margin) offline refusal sweep
        if _is_sc:
            _sweep = []
            for _tc, _tm in ((0.00, 0.05), (0.00, 0.20), (0.30, 0.10), (0.50, 0.10), (0.50, 0.20), (0.70, 0.00), (0.80, 0.00)):
                _dropped = [ok for c, m, ok in _committed if (c < _tc or m < _tm)]
                _kept = [ok for c, m, ok in _committed if (c >= _tc and m >= _tm)]
                _drop_ok = sum(1 for ok in _dropped if ok)
                _drop_bad = len(_dropped) - _drop_ok
                _kept_ok = sum(1 for ok in _kept if ok)
                _sweep.append({
                    "tau_conf": _tc,
                    "tau_margin": _tm,
                    "dropped": len(_dropped),
                    "drop_ok": _drop_ok,
                    "drop_bad": _drop_bad,
                    "bad_to_ok": round(_drop_bad / max(_drop_ok, 1), 2) if _drop_ok else (float("inf") if _drop_bad else 0.0),
                    "kept": len(_kept),
                    "precision_at_hit": round(_kept_ok / max(len(_kept), 1), 4) if _kept else 0.0,
                })
            _refusal_sweep[f"{_sys_name}|{_sp}"] = _sweep

with (Path(RESULTS_DIR) / "paper_funnel.json").open("w", encoding="utf-8") as _fh:
    json.dump(_funnel_rows, _fh, indent=2)
    _fh.write("\\n")
with (Path(RESULTS_DIR) / "paper_error_taxonomy.json").open("w", encoding="utf-8") as _fh:
    json.dump(_error_rows, _fh, indent=2)
    _fh.write("\\n")
with (Path(RESULTS_DIR) / "paper_refusal_sweep.json").open("w", encoding="utf-8") as _fh:
    json.dump(_refusal_sweep, _fh, indent=2)
    _fh.write("\\n")

display(Markdown("### Stratum F Resolution Funnel & Parameter Extraction (`tab:funnel` / `tab:app_router_funnel`)\\n" + "\\n".join(_funnel_md)))
display(Markdown("### 7-Bucket Error Taxonomy (False Hits)\\n" + "\\n".join(_err_md)))

for _key, _rows in _refusal_sweep.items():
    if _key.endswith("|fair_hermes_eval"):
        _sw_md = [
            "| τ_conf | τ_margin | Dropped | Drop OK | Drop Bad | Bad:OK | Kept | P@hit (kept) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ] + [
            f"| {r['tau_conf']:.2f} | {r['tau_margin']:.2f} | {r['dropped']} | {r['drop_ok']} | {r['drop_bad']} | {r['bad_to_ok']:.2f} | {r['kept']} | {r['precision_at_hit']:.3f} |"
            for r in _rows
        ]
        display(Markdown(f"### Offline Whole-Call Refusal Sweep — `{_key}` (`tab:refusal_sweep`)\\n" + "\\n".join(_sw_md)))
"""
    ),
    _md("## 6. 16-Task Extended τ-bench Agentic Evaluation (Both v4 Models)"),
    _code(
        """from scripts.eval.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite

if not (RUN_TAU_OFFLINE or RUN_TAU_LLM):
    print("[tau-bench] Skipped (RUN_TAU_OFFLINE=False and RUN_TAU_LLM=False).")
else:
    ext_tasks = build_extended_tau_retail_suite()
    TAU_MODES = ["llm_only", "router_schema", "prefetch_router", "shadow"]
    tau_all_offline = {}
    tau_all_llm = {}

    for _mcfg in ACTIVE_SPANCALL_MODELS:
        _slug = _mcfg["slug"]
        _resolver = load_resolver(
            _mcfg["source"],
            device=DEVICE,
            token=HF_TOKEN or None,
            attn_implementation=ATTN_IMPLEMENTATION,
            torch_dtype=TORCH_DTYPE,
            trust_remote_code=_mcfg.get("trust_remote_code"),
        )
        if RUN_TAU_OFFLINE:
            _off_sum, _ = run_simple_tau_retail(
                resolver=_resolver,
                backend=DeterministicTauRetailBackend(),
                modes=TAU_MODES,
                tasks=ext_tasks,
                skip_risk_tiers=("high",),
            )
            tau_all_offline[_slug] = _off_sum
            display(Markdown(f"### 16-Task Extended τ-bench Offline — `{_slug}`\\n" + _format_markdown_table(_off_sum)))

        if RUN_TAU_LLM:
            if not HF_INFERENCE_TOKEN:
                print(f"[tau-llm] Skipped {_slug} (HF_INFERENCE_TOKEN not set).")
            else:
                from spancall.agent.backends.openai_adapter import OpenAIAPIBackend

                _tau_model = ACTIVE_LLM_MODELS[0]["model"] if ACTIVE_LLM_MODELS else "google/gemma-4-26B-A4B-it"
                _llm_backend = OpenAIAPIBackend(
                    model_id=_tau_model,
                    api_base=HF_INFERENCE_BASE_URL,
                    api_key=HF_INFERENCE_TOKEN,
                )
                _llm_sum, _ = run_simple_tau_retail(
                    resolver=_resolver,
                    backend=_llm_backend,
                    modes=TAU_MODES,
                    tasks=ext_tasks,
                    skip_risk_tiers=("high",),
                )
                tau_all_llm[_slug] = _llm_sum
                display(Markdown(f"### 16-Task Extended τ-bench Live LLM (`{_tau_model}`) — `{_slug}`\\n" + _format_markdown_table(_llm_sum)))

        del _resolver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if tau_all_offline:
        with (Path(RESULTS_DIR) / "tau_bench_offline.json").open("w", encoding="utf-8") as _fh:
            json.dump(tau_all_offline, _fh, indent=2, default=str)
            _fh.write("\\n")
    if tau_all_llm:
        with (Path(RESULTS_DIR) / "tau_bench_llm.json").open("w", encoding="utf-8") as _fh:
            json.dump(tau_all_llm, _fh, indent=2, default=str)
            _fh.write("\\n")
"""
    ),
    _md("## 7. Unified Artifact Checklist & Lightweight Results Bundle (No Weights)"),
    _code(
        """_expected = [
    ("v4 manifest snapshot", Path(RESULTS_DIR) / "eval_manifest.json", True),
    ("v4 final_report.md", Path(RESULTS_DIR) / "export" / "final_report.md", True),
    ("v4 audit_report.md", Path(RESULTS_DIR) / "export" / "audit_report.md", True),
    ("v4 final_report.json", Path(RESULTS_DIR) / "export" / "final_report.json", True),
    ("Paper funnel (tab:funnel)", Path(RESULTS_DIR) / "paper_funnel.json", True),
    ("7-bucket error taxonomy", Path(RESULTS_DIR) / "paper_error_taxonomy.json", True),
    ("Refusal sweep (tab:refusal)", Path(RESULTS_DIR) / "paper_refusal_sweep.json", True),
    ("τ-bench offline", Path(RESULTS_DIR) / "tau_bench_offline.json", RUN_TAU_OFFLINE),
    ("τ-bench live LLM", Path(RESULTS_DIR) / "tau_bench_llm.json", RUN_TAU_LLM),
]
print(f"=== Evaluation Artifact Checklist ({RESULTS_DIR}) ===")
for _label, _path, _enabled in _expected:
    if not _enabled:
        _status = "SKIPPED"
    elif _path.is_file():
        _status = f"OK ({_path.stat().st_size:,} bytes)"
    else:
        _status = "MISSING"
    print(f"  {_label:<28} : {_status}")

PULL_DIR = f"{RESULTS_DIR}_pull"
subprocess.run(
    [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "eval" / "collect_run_artifacts.py"),
        "--results-dir", RESULTS_DIR,
        "--out-dir", PULL_DIR,
    ],
    check=True,
)
"""
    ),
]


def build_notebook(out_path: Path) -> None:
    from scripts.notebooks._notebook_guard import guard_code_cells

    guard_code_cells(CELLS)
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "colab": {
                "gpuType": "A100",
                "toc_visible": True,
                "provenance": [],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    build_notebook(Path("notebooks/eval/spancall_v4_eval.ipynb"))
