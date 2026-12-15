#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_bfcl_eval.ipynb``.

Fair Berkeley Function Calling Leaderboard (BFCL v3) evaluation notebook
comparing:
1. Standalone SpanCall v4 checkpoints (ModernBERT-8K, UltraBERT-32K)
2. Hosted or local LLMs via OpenAI-compatible API (HF Inference router default)
3. Zero-training SpanCall + LLM combinations:
   - ``Router`` (offline merge: LLM only on SpanCall abstention)
   - ``Router+Schema`` (offline merge: LLM on abstention or post-H1 complex schema)
   - ``HybridFill`` (plain-JSON partial fill on abstention)
   - ``HybridFill+Schema`` (plain-JSON partial fill on abstention + complex schema)

Usage::

    python scripts/build_bfcl_eval_notebook.py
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
        """# SpanCall × LLM — Fair BFCL v3 Evaluation Notebook

Side-by-side, leak-free evaluation on **`gorilla-llm/Berkeley-Function-Calling-Leaderboard` (BFCL v3)** comparing:

1. **Standalone SpanCall v4 models:** `spancall-lean-v4-modernbert-8k` and `spancall-lean-v4-ultrabert`.
2. **Baseline LLMs (zero-shot, `temperature=0.0`, `tool_choice="auto"`):** Editable list via Hugging Face Inference (`https://router.huggingface.co/v1`) or any OpenAI-compatible endpoint.
3. **Zero-Training Combinations (for every SpanCall × LLM pair):**
   - **`Router`** — SpanCall first; full LLM fallback only when SpanCall abstains *(0 extra API calls — offline merge)*.
   - **`Router+Schema`** — Same, plus routes post-H1 `array`/`object` tools to the LLM *(0 extra API calls — offline merge)*.
   - **`HybridFill`** — Keeps H1 tool + grounded scalars; plain-JSON LLM fill (`tools=[]`) only for missing params on abstentions.
   - **`HybridFill+Schema`** — Same, plus plain-JSON fill for `array`/`object` params on complex tools.

**Fairness guarantees:**
- Every model receives the **exact same `UnifiedSample`** (identical utterance, identical normalized tool schemas, identical candidate ordering).
- Dotted BFCL function names (e.g., `ChaDri.change_drink`) are transparently sanitized for OpenAI-compatible LLM endpoints and restored before scoring, so LLMs are never penalized by provider regex validation.
- Every system is scored with the **exact same BFCL AST evaluator** (`spancall.data.sources.bfcl.evaluate_bfcl_predictions`), honoring BFCL's multi-candidate acceptable values, optional `""` omission, string standardization, and numeric tolerance.
- All inference loops use **append-only per-row JSONL checkpointing** so reruns resume instantly without wasting GPU or API credits."""
    ),
    _md("## 0. Environment Setup & Dependencies"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"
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
    print(f"Pulling latest code from origin/{GIT_BRANCH}...")
    _pull = subprocess.run(
        ["git", "pull", "--rebase", "--autostash", "origin", GIT_BRANCH],
        capture_output=True,
        text=True,
        check=False,
    )
    if _pull.stdout.strip():
        print(_pull.stdout.strip())
    if _pull.returncode != 0:
        print("git pull warning:", _pull.stderr.strip() or f"exit {_pull.returncode}")
    # Drop any cached spancall modules so subsequent cells import the freshly pulled code
    for _mod in [m for m in list(sys.modules) if m == "spancall" or m.startswith("spancall.")]:
        sys.modules.pop(_mod, None)

print(f"SpanCall project root: {PROJECT_ROOT}")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "huggingface_hub", "tqdm", "openai", "matplotlib",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"],
        check=False,
    )
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable; falling back cleanly to SDPA")

import torch
import transformers
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
"""
    ),
    _md("## 1. Benchmark, Model & API Configuration"),
    _code(
        """from getpass import getpass

# --- 1. BFCL v3 Categories to Evaluate ---
# Positive single-call splits (600 rows total): simple (400), multiple (200)
# Irrelevance split (240 rows): irrelevance (240)
BFCL_HUB_ID = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_CATEGORIES = [
    "simple",
    "multiple",
    "irrelevance",
]
# Set to e.g. 50 for a fast smoke test; None runs the full official splits.
MAX_SAMPLES_PER_CATEGORY = None

# --- 2. SpanCall v4 Checkpoints to Evaluate ---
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

ATTN_IMPLEMENTATION = "auto"
TORCH_DTYPE = (
    "bf16"
    if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    else ("fp16" if torch.cuda.is_available() else "fp32")
)
SPANCALL_BATCH_SIZE = 8 if DEVICE == "cuda" else 4

# --- 3. LLMs to Evaluate (OpenAI-compatible API; HF Inference Router default) ---
DEFAULT_BASE_URL = os.environ.get("BASE_URL") or "https://router.huggingface.co/v1"
LLM_MODELS = [
    {
        "slug": "gemma-4-26b-a4b-it",
        "model": "google/gemma-4-26B-A4B-it",
        "base_url": DEFAULT_BASE_URL,
        "enabled": True,
    },
    {
        "slug": "gpt-oss-120b",
        "model": "openai/gpt-oss-120b",
        "base_url": DEFAULT_BASE_URL,
        "enabled": True,
    },
]

# Toggle HybridFill live plain-JSON calls (Router & Router+Schema are always free offline merges)
RUN_HYBRID_FILL = True
HYBRID_MODES = ["hybrid_fill", "hybrid_fill_schema"]

LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 10000
LLM_TIMEOUT = 120.0
LLM_CONCURRENCY = 8
LLM_MAX_RETRIES = 4
BOOTSTRAP_N = 5000

RESULTS_DIR = Path("results/bfcl_eval")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load .env if present (local runs)
_env_file = Path(".env")
if _env_file.is_file():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


def _colab_secret(name: str) -> str:
    try:
        from google.colab import userdata  # type: ignore
        return (userdata.get(name) or "").strip()
    except Exception:
        return ""


# --- 4. Resolve HF_TOKEN (Hub downloads) & HF_INFERENCE_TOKEN (LLM / HybridFill) ---
HF_TOKEN = (os.environ.get("HF_TOKEN") or _colab_secret("HF_TOKEN")).strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN, for model/dataset download — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

enabled_llms = [m for m in LLM_MODELS if m.get("enabled")]
HF_INFERENCE_TOKEN = (
    os.environ.get("HF_INFERENCE_TOKEN")
    or _colab_secret("HF_INFERENCE_TOKEN")
).strip()
if enabled_llms and not HF_INFERENCE_TOKEN:
    HF_INFERENCE_TOKEN = getpass(
        "Hugging Face Inference token (HF_INFERENCE_TOKEN, for LLM eval & HybridFill — Enter to reuse HF_TOKEN/skip): "
    ).strip()
if HF_INFERENCE_TOKEN:
    os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN

API_KEY = (
    HF_INFERENCE_TOKEN
    or os.environ.get("API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or HF_TOKEN
    or None
)

if not API_KEY and enabled_llms:
    print("WARNING: No HF_INFERENCE_TOKEN / API_KEY provided — LLM baselines and HybridFill will be skipped; SpanCall-only will still run.")

print(f"Categories ({len(BFCL_CATEGORIES)}): {BFCL_CATEGORIES}")
print(f"SpanCall models    : {[m['slug'] for m in SPANCALL_MODELS if m.get('enabled')]}")
print(f"LLM models         : {[m['slug'] for m in enabled_llms]}")
print(f"HF_TOKEN set       : {bool(HF_TOKEN)} | HF_INFERENCE_TOKEN set: {bool(HF_INFERENCE_TOKEN)} | LLM API_KEY set: {bool(API_KEY)}")
print(f"Results dir        : {RESULTS_DIR.resolve()}")
"""
    ),
    _md("## 2. Load & Inspect BFCL v3 Dataset Splits"),
    _code(
        """from spancall.data.sources.bfcl import (
    BFCL_IRRELEVANCE_CATEGORIES,
    BFCLLoader,
    _is_complex_sample,
)

bfcl_samples_by_cat = {}
print(f"{'Category':<18} {'Rows':>6} {'Stratum':>8} {'Normal':>8} {'Complex':>8} {'MaxTools':>9}")
print("-" * 64)
total_rows = 0
for cat in BFCL_CATEGORIES:
    loader = BFCLLoader(
        BFCL_HUB_ID,
        category=cat,
        token=HF_TOKEN or None,
        max_samples=MAX_SAMPLES_PER_CATEGORY,
    )
    samples = list(loader.load())
    bfcl_samples_by_cat[cat] = samples
    n = len(samples)
    total_rows += n
    n_complex = sum(1 for s in samples if _is_complex_sample(s))
    n_normal = n - n_complex
    max_tools = max((len(s.tools) for s in samples), default=0)
    stratum_lbl = "A (irrel)" if cat in BFCL_IRRELEVANCE_CATEGORIES else "F (pos)"
    print(f"{cat:<18} {n:>6} {stratum_lbl:>8} {n_normal:>8} {n_complex:>8} {max_tools:>9}")

print("-" * 64)
print(f"{'TOTAL':<18} {total_rows:>6}")
"""
    ),
    _md("## 3. Run Standalone SpanCall Models (Resumable JSONL Checkpointing)"),
    _code(
        """import gc
import json
import time
from tqdm.auto import tqdm
from spancall.hub import load_resolver
from spancall.eval.llm_parity import load_jsonl


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\\n")


def _load_existing_preds(path: Path) -> dict:
    if not path.is_file():
        return {}
    out = {}
    for r in load_jsonl(path):
        sid = str(r.get("sample_id") or "")
        if sid:
            out[sid] = r
    return out


def _result_to_pred_row(sample_id: str, res) -> dict:
    calls = [c.as_dict() for c in (getattr(res, "calls", None) or [])]
    partial = getattr(res, "payload_partial", None)
    if not isinstance(partial, dict):
        params = getattr(res, "parameters", None) or {}
        partial = {
            k: v.value
            for k, v in params.items()
            if getattr(v, "value", None) is not None
        } or None
    return {
        "sample_id": sample_id,
        "hit": bool(res.hit),
        "status": str(res.status),
        "tool_name": res.tool_name,
        "payload": dict(res.payload) if isinstance(res.payload, dict) else None,
        "payload_partial": dict(partial) if isinstance(partial, dict) else None,
        "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
        "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
        "missing_required": list(getattr(res, "missing_required", None) or []),
        "calls": calls,
        "latency_ms": float(getattr(res, "latency_ms", 0.0) or 0.0),
        "features": {"prompt_tokens": 0, "completion_tokens": 0},
        "source": "spancall" if res.hit else "none",
    }


spancall_preds = {}  # {slug: {cat: {sample_id: pred_row}}}

for cfg in [m for m in SPANCALL_MODELS if m.get("enabled")]:
    slug = cfg["slug"]
    spancall_preds[slug] = {}
    model_dir = RESULTS_DIR / "spancall" / slug
    model_dir.mkdir(parents=True, exist_ok=True)

    # Check if all categories are already cached
    pending_cats = []
    for cat, samples in bfcl_samples_by_cat.items():
        pred_path = model_dir / f"{cat}.jsonl"
        existing = _load_existing_preds(pred_path)
        spancall_preds[slug][cat] = existing
        if any(s.sample_id not in existing for s in samples):
            pending_cats.append(cat)

    if not pending_cats:
        print(f"[SpanCall] {slug}: all {len(BFCL_CATEGORIES)} categories already cached.")
        continue

    print(f"\\n[SpanCall] Loading {slug} ({cfg['source']}) on {DEVICE}...")
    resolver = load_resolver(
        cfg["source"],
        device=DEVICE,
        token=HF_TOKEN or None,
        attn_implementation=ATTN_IMPLEMENTATION,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=cfg.get("trust_remote_code", False),
    )

    for cat in pending_cats:
        samples = bfcl_samples_by_cat[cat]
        pred_path = model_dir / f"{cat}.jsonl"
        existing = spancall_preds[slug][cat]
        todo = [s for s in samples if s.sample_id not in existing]
        print(f"  [{slug}] {cat}: running {len(todo)}/{len(samples)} samples...")

        # Warmup one sample for accurate CUDA latency
        if todo and DEVICE == "cuda":
            _w = todo[0]
            _ = resolver.try_resolve_candidates(
                candidate_schemas=_w.tools,
                utterance=_w.utterance,
                recent_context=_w.recent_context,
                now=_w.current_time_iso,
            )
            torch.cuda.synchronize()

        chunk_size = max(SPANCALL_BATCH_SIZE * 8, 32)
        for start in tqdm(range(0, len(todo), chunk_size), desc=f"{slug}:{cat}", leave=False):
            chunk = todo[start : start + chunk_size]
            batch_items = [
                {
                    "candidate_schemas": s.tools,
                    "utterance": s.utterance,
                    "recent_context": s.recent_context,
                    "now": s.current_time_iso,
                }
                for s in chunk
            ]
            t0 = time.perf_counter()
            results = resolver.resolve_candidates_batch(batch_items, batch_size=SPANCALL_BATCH_SIZE)
            per_item_wall_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(chunk), 1)
            for s, res in zip(chunk, results):
                row = _result_to_pred_row(s.sample_id, res)
                if row["latency_ms"] <= 0.0:
                    row["latency_ms"] = per_item_wall_ms
                _append_jsonl(pred_path, row)
                existing[s.sample_id] = row

    del resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\\nSpanCall inference complete.")
"""
    ),
    _md("## 4. Run Baseline LLMs (Fair OpenAI-SDK Tool Calling, Resumable)"),
    _code(
        """from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from openai import OpenAI
from spancall.data.schema import ToolDefinition
from spancall.data.sources.bfcl import build_openai_tool_name_map
from spancall.eval.llm_parity import call_openai_sdk, llm_pred_row, messages_for


def _openai_tools_sanitized(sample):
    \"\"\"Build OpenAI tool schemas with dotted names sanitized, returning (tools, safe_to_orig).\"\"\"
    orig_to_safe, safe_to_orig = build_openai_tool_name_map(sample.tools)
    sanitized_defs = [
        ToolDefinition(
            name=orig_to_safe[t.name],
            description=t.description,
            parameters=t.parameters,
            risk_tier=t.risk_tier,
            object_paths=t.object_paths,
        )
        for t in sample.tools
    ]
    from spancall.agent.backends.litellm_adapter import _tool_definitions_to_openai
    return _tool_definitions_to_openai(sanitized_defs), safe_to_orig


def _run_llm_one_sample(client, model_name, sample):
    oai_tools, safe_to_orig = _openai_tools_sanitized(sample)
    msgs = messages_for(sample)
    resp = call_openai_sdk(
        client,
        model=model_name,
        messages=msgs,
        tools=oai_tools,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        max_retries=LLM_MAX_RETRIES,
    )
    # Restore original BFCL dotted function names before scoring
    for tc in resp.tool_calls:
        if tc.get("tool_name") in safe_to_orig:
            tc["tool_name"] = safe_to_orig[tc["tool_name"]]
    row = llm_pred_row(sample.sample_id, resp, model=model_name)
    row["source"] = "llm"
    return row


llm_preds = {}  # {llm_slug: {cat: {sample_id: pred_row}}}

if API_KEY and enabled_llms:
    for lcfg in enabled_llms:
        lslug = lcfg["slug"]
        llm_preds[lslug] = {}
        ldir = RESULTS_DIR / "llm" / lslug
        ldir.mkdir(parents=True, exist_ok=True)
        client = OpenAI(base_url=lcfg["base_url"], api_key=API_KEY, timeout=LLM_TIMEOUT)

        for cat, samples in bfcl_samples_by_cat.items():
            pred_path = ldir / f"{cat}.jsonl"
            existing = _load_existing_preds(pred_path)
            llm_preds[lslug][cat] = existing
            todo = [s for s in samples if s.sample_id not in existing]
            if not todo:
                print(f"[LLM] {lslug} / {cat}: cached ({len(existing)} rows)")
                continue

            print(f"[LLM] {lslug} / {cat}: calling {len(todo)}/{len(samples)} rows (concurrency={LLM_CONCURRENCY})...")
            write_lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=LLM_CONCURRENCY) as pool:
                futs = {
                    pool.submit(_run_llm_one_sample, client, lcfg["model"], s): s
                    for s in todo
                }
                for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{lslug}:{cat}", leave=False):
                    row = fut.result()
                    with write_lock:
                        _append_jsonl(pred_path, row)
                        existing[row["sample_id"]] = row
else:
    print("Skipping LLM baselines (no API_KEY or no enabled LLM models).")
"""
    ),
    _md(
        "## 5. Run SpanCall + LLM Combination Policies (`Router`, `Router+Schema`, `HybridFill`, `HybridFill+Schema`)"
    ),
    _code(
        """from spancall.eval.llm_parity import merge_with_fallback
from spancall.eval.hybrid_fill import (
    build_hybrid_fill_request,
    call_json_fill_sdk,
    finalize_hybrid_fill_row,
    merge_router_schema,
    plan_hybrid_fill,
)

# Registry of ALL evaluated systems: {system_label: {cat: {sample_id: pred_row}}}
all_systems = {}

# 1. Add standalone SpanCall systems
for sc_slug, cat_map in spancall_preds.items():
    all_systems[sc_slug] = cat_map

# 2. Add standalone LLM systems
for lslug, cat_map in llm_preds.items():
    all_systems[f"LLM:{lslug}"] = cat_map

# 3. Add zero-training combinations for each (SpanCall, LLM) pair
for sc_slug, sc_cat_map in spancall_preds.items():
    for lcfg in enabled_llms:
        lslug = lcfg["slug"]
        if lslug not in llm_preds:
            continue
        llm_cat_map = llm_preds[lslug]

        # 3a. Router (offline merge: LLM only on SpanCall abstention)
        router_label = f"Router({sc_slug}+{lslug})"
        all_systems[router_label] = {}
        # 3b. Router+Schema (offline merge: LLM on abstention or post-H1 array/object tool)
        rschema_label = f"Router+Schema({sc_slug}+{lslug})"
        all_systems[rschema_label] = {}

        for cat, samples in bfcl_samples_by_cat.items():
            lean_by_id = sc_cat_map[cat]
            llm_by_id = llm_cat_map[cat]
            sids = [s.sample_id for s in samples]
            merged_router, _ = merge_with_fallback(lean_by_id, llm_by_id, sids)
            all_systems[router_label][cat] = merged_router
            all_systems[rschema_label][cat] = merge_router_schema(samples, lean_by_id, llm_by_id)

        # 3c. HybridFill & HybridFill+Schema (live plain-JSON partial fill, resumable)
        if RUN_HYBRID_FILL and API_KEY:
            client = OpenAI(base_url=lcfg["base_url"], api_key=API_KEY, timeout=LLM_TIMEOUT)
            for hmode in HYBRID_MODES:
                hlabel = f"{hmode}({sc_slug}+{lslug})"
                all_systems[hlabel] = {}
                hdir = RESULTS_DIR / "hybrid" / f"{sc_slug}__{lslug}__{hmode}"
                hdir.mkdir(parents=True, exist_ok=True)

                for cat, samples in bfcl_samples_by_cat.items():
                    pred_path = hdir / f"{cat}.jsonl"
                    existing = _load_existing_preds(pred_path)
                    all_systems[hlabel][cat] = existing
                    lean_by_id = sc_cat_map[cat]
                    llm_by_id = llm_cat_map[cat]

                    # Plan every pending sample first; only "fill" actions need a live plain-JSON call
                    fill_tasks = []
                    for s in samples:
                        if s.sample_id in existing:
                            continue
                        lean = lean_by_id.get(s.sample_id) or {}
                        llm = llm_by_id.get(s.sample_id)
                        plan = plan_hybrid_fill(s, lean, mode=hmode)
                        if plan.action == "fill":
                            fill_tasks.append((s, lean, llm, plan))
                        else:
                            row = finalize_hybrid_fill_row(plan, lean, None, llm, model=lcfg["model"])
                            _append_jsonl(pred_path, row)
                            existing[s.sample_id] = row

                    if fill_tasks:
                        print(f"[{hmode}] {sc_slug}+{lslug} / {cat}: {len(fill_tasks)} plain-JSON fill calls...")
                        write_lock = threading.Lock()

                        def _do_fill(item):
                            s, lean, llm, plan = item
                            msgs, _ = build_hybrid_fill_request(s, plan)
                            resp = call_json_fill_sdk(
                                client,
                                model=lcfg["model"],
                                messages=msgs,
                                temperature=LLM_TEMPERATURE,
                                max_tokens=10000,
                                max_retries=LLM_MAX_RETRIES,
                            )
                            return finalize_hybrid_fill_row(plan, lean, resp, llm, model=lcfg["model"])

                        with ThreadPoolExecutor(max_workers=LLM_CONCURRENCY) as pool:
                            futs = [pool.submit(_do_fill, it) for it in fill_tasks]
                            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{hmode}:{cat}", leave=False):
                                row = fut.result()
                                with write_lock:
                                    _append_jsonl(pred_path, row)
                                    existing[row["sample_id"]] = row

print(f"\\nTotal systems ready for scoring: {len(all_systems)}")
for k in all_systems:
    print("  -", k)
"""
    ),
    _md("## 6. Fair BFCL AST Scoring, Slicing, Paired Bootstrap CIs & Report Export"),
    _code(
        """from spancall.data.sources.bfcl import (
    BFCL_IRRELEVANCE_CATEGORIES,
    evaluate_bfcl_predictions,
    paired_bootstrap_ci,
)
from spancall.eval.llm_parity import BUCKET_LABELS, tool_bucket

pos_cats = [c for c in BFCL_CATEGORIES if c not in BFCL_IRRELEVANCE_CATEGORIES]
irrel_cats = [c for c in BFCL_CATEGORIES if c in BFCL_IRRELEVANCE_CATEGORIES]

# Score every system on every category
scores_by_sys = {}  # {sys_label: {cat: eval_dict}}
for sys_label, cat_map in all_systems.items():
    scores_by_sys[sys_label] = {}
    for cat in BFCL_CATEGORIES:
        scores_by_sys[sys_label][cat] = evaluate_bfcl_predictions(
            bfcl_samples_by_cat[cat], cat_map[cat]
        )

# Compute aggregate headline rows
summary_rows = []
for sys_label in all_systems:
    per_cat = scores_by_sys[sys_label]
    pos_accs = [per_cat[c]["accuracy"] for c in pos_cats if per_cat[c]["n"] > 0]
    irrel_accs = [per_cat[c]["accuracy"] for c in irrel_cats if per_cat[c]["n"] > 0]
    all_rows_pos = [r for c in pos_cats for r in per_cat[c]["per_row"]]
    norm_pos = [r for r in all_rows_pos if not r["is_complex"]]
    comp_pos = [r for r in all_rows_pos if r["is_complex"]]

    all_n = sum(per_cat[c]["n"] for c in BFCL_CATEGORIES)
    mean_lat = sum(per_cat[c]["mean_latency_ms"] * per_cat[c]["n"] for c in BFCL_CATEGORIES) / max(all_n, 1)
    mean_tok = sum(per_cat[c]["mean_total_tokens"] * per_cat[c]["n"] for c in BFCL_CATEGORIES) / max(all_n, 1)
    llm_rate = sum(per_cat[c]["llm_call_rate"] * per_cat[c]["n"] for c in BFCL_CATEGORIES) / max(all_n, 1)

    summary_rows.append({
        "system": sys_label,
        "pos_macro": (sum(pos_accs) / len(pos_accs)) if pos_accs else 0.0,
        "irrel_macro": (sum(irrel_accs) / len(irrel_accs)) if irrel_accs else None,
        "normal_acc": (sum(1 for r in norm_pos if r["passed"]) / len(norm_pos)) if norm_pos else None,
        "complex_acc": (sum(1 for r in comp_pos if r["passed"]) / len(comp_pos)) if comp_pos else None,
        "per_cat_acc": {c: per_cat[c]["accuracy"] for c in BFCL_CATEGORIES},
        "mean_latency_ms": mean_lat,
        "mean_total_tokens": mean_tok,
        "llm_call_rate": llm_rate,
    })

# Build Markdown report
md_lines = [
    "# BFCL v3 Fair Evaluation Report (SpanCall vs. LLM vs. Combinations)",
    "",
    f"- **Dataset:** `{BFCL_HUB_ID}`",
    f"- **Categories:** {', '.join(f'`{c}` ({len(bfcl_samples_by_cat[c])})' for c in BFCL_CATEGORIES)}",
    "",
    "## 1. Headline BFCL AST Accuracy, Latency & Token Cost",
    "",
]

cat_headers = " | ".join(f"`{c}`" for c in BFCL_CATEGORIES)
md_lines.append(f"| System | **Pos Macro** | Irrel Macro | {cat_headers} | Mean Lat (ms) | Mean Tokens | LLM Rate |")
md_lines.append("| :--- | :---: | :---: | " + " | ".join(":---:" for _ in BFCL_CATEGORIES) + " | :---: | :---: | :---: |")

for row in summary_rows:
    cat_vals = " | ".join(f"{row['per_cat_acc'][c]:.3f}" for c in BFCL_CATEGORIES)
    irrel_s = f"{row['irrel_macro']:.3f}" if row["irrel_macro"] is not None else "—"
    md_lines.append(
        f"| `{row['system']}` | **{row['pos_macro']:.3f}** | {irrel_s} | {cat_vals} "
        f"| {row['mean_latency_ms']:.1f} | {row['mean_total_tokens']:.1f} | {row['llm_call_rate']*100:.1f}% |"
    )

# Table 2: Normal vs Complex
md_lines += [
    "",
    "## 2. Extractive Boundary: Normal (All-Scalar) vs. Complex (`array`/`object`) on Positive Splits",
    "",
    "| System | Normal Acc | Complex Acc |",
    "| :--- | :---: | :---: |",
]
for row in summary_rows:
    ns = f"{row['normal_acc']:.3f}" if row["normal_acc"] is not None else "—"
    cs = f"{row['complex_acc']:.3f}" if row["complex_acc"] is not None else "—"
    md_lines.append(f"| `{row['system']}` | {ns} | {cs} |")

# Table 3: Tool-Count Buckets (Positive Splits)
md_lines += [
    "",
    "## 3. Scaling by Candidate Tool Count (Positive Splits)",
    "",
    "| System | " + " | ".join(f"`{b}` tools" for b in BUCKET_LABELS if b != "<1") + " |",
    "| :--- | " + " | ".join(":---:" for b in BUCKET_LABELS if b != "<1") + " |",
]
active_buckets = [b for b in BUCKET_LABELS if b != "<1"]
for sys_label in all_systems:
    all_pos_rows = [r for c in pos_cats for r in scores_by_sys[sys_label][c]["per_row"]]
    bvals = []
    for b in active_buckets:
        sub = [r for r in all_pos_rows if tool_bucket(r["n_tools"]) == b]
        bvals.append(f"{sum(1 for r in sub if r['passed'])/len(sub):.3f} (n={len(sub)})" if sub else "—")
    md_lines.append(f"| `{sys_label}` | " + " | ".join(bvals) + " |")

# Table 4: Paired Bootstrap 95% CIs vs. LLM Baselines (Positive Splits)
if llm_preds and pos_cats:
    md_lines += [
        "",
        f"## 4. Paired Bootstrap 95% CIs on Positive Splits (n_resamples={BOOTSTRAP_N})",
        "",
        "| Comparison (A vs. B) | Δ Micro Acc (A − B) | 95% CI | Token Savings vs. B |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for lcfg in enabled_llms:
        lslug = lcfg["slug"]
        llm_key = f"LLM:{lslug}"
        if llm_key not in scores_by_sys:
            continue
        b_vec = [1.0 if r["passed"] else 0.0 for c in pos_cats for r in scores_by_sys[llm_key][c]["per_row"]]
        b_tok = next(r["mean_total_tokens"] for r in summary_rows if r["system"] == llm_key)
        for sys_label in all_systems:
            if sys_label == llm_key:
                continue
            if lslug not in sys_label and not sys_label.startswith("spancall"):
                continue
            a_vec = [1.0 if r["passed"] else 0.0 for c in pos_cats for r in scores_by_sys[sys_label][c]["per_row"]]
            a_tok = next(r["mean_total_tokens"] for r in summary_rows if r["system"] == sys_label)
            ci = paired_bootstrap_ci(a_vec, b_vec, n_resamples=BOOTSTRAP_N, seed=42)
            sav = ((1.0 - a_tok / b_tok) * 100.0) if b_tok > 0 else 0.0
            md_lines.append(
                f"| `{sys_label}` vs. `{llm_key}` | {ci['diff']:+.3f} | "
                f"[{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] | {sav:+.1f}% |"
            )

# Table 5: Error Taxonomy (Positive Splits)
err_keys = ["ok", "abstain_on_positive", "wrong_tool", "missing_required_param", "value_mismatch", "extra_param"]
md_lines += [
    "",
    "## 5. Error Taxonomy (Positive Splits)",
    "",
    "| System | " + " | ".join(f"`{k}`" for k in err_keys) + " |",
    "| :--- | " + " | ".join(":---:" for _ in err_keys) + " |",
]
for sys_label in all_systems:
    counts = {k: 0 for k in err_keys}
    for c in pos_cats:
        for k, v in scores_by_sys[sys_label][c]["error_counts"].items():
            if k in counts:
                counts[k] += v
    md_lines.append(f"| `{sys_label}` | " + " | ".join(str(counts[k]) for k in err_keys) + " |")

# Table 6: Offline Confidence-Refusal Sweep (Save-Mode vs. Balanced vs. Quality-First)
CONF_SWEEP_THRESHOLDS = [
    (0.0, "Save-Mode (ungated)"),
    (0.70, "Aggressive Save"),
    (0.90, "Balanced"),
    (0.98, "High-Quality"),
    (0.99, "Quality-First"),
    (0.995, "Near-Parity"),
]
sweep_rows = []
if spancall_preds and llm_preds:
    md_lines += [
        "",
        "## 6. Router+Schema Operating Modes: Offline Confidence-Refusal Sweep",
        "",
        "| Pair | Operating Mode | Gate | Pos Macro | Irrel Macro | LLM Rate | Mean Tokens | Token Savings | Mean Lat (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc_slug, sc_cat_map in spancall_preds.items():
        for lcfg in enabled_llms:
            lslug = lcfg["slug"]
            llm_key = f"LLM:{lslug}"
            if lslug not in llm_preds or llm_key not in scores_by_sys:
                continue
            llm_tok = next(r["mean_total_tokens"] for r in summary_rows if r["system"] == llm_key)
            for thr, mode_lbl in CONF_SWEEP_THRESHOLDS:
                evs = {}
                for cat in BFCL_CATEGORIES:
                    gated_sc = {}
                    for sid, row in sc_cat_map[cat].items():
                        r = dict(row)
                        if r.get("hit") and float(r.get("confidence") or 0.0) < thr:
                            r["hit"] = False
                            r["status"] = "abstain"
                        gated_sc[sid] = r
                    merged = merge_router_schema(bfcl_samples_by_cat[cat], gated_sc, llm_preds[lslug][cat])
                    evs[cat] = evaluate_bfcl_predictions(bfcl_samples_by_cat[cat], merged)
                all_n = sum(evs[c]["n"] for c in BFCL_CATEGORIES)
                p_accs = [evs[c]["accuracy"] for c in pos_cats if evs[c]["n"] > 0]
                i_accs = [evs[c]["accuracy"] for c in irrel_cats if evs[c]["n"] > 0]
                pos_m = (sum(p_accs) / len(p_accs)) if p_accs else 0.0
                irr_m = (sum(i_accs) / len(i_accs)) if i_accs else None
                m_tok = sum(evs[c]["mean_total_tokens"] * evs[c]["n"] for c in BFCL_CATEGORIES) / max(all_n, 1)
                m_lat = sum(evs[c]["mean_latency_ms"] * evs[c]["n"] for c in BFCL_CATEGORIES) / max(all_n, 1)
                m_rate = sum(evs[c]["llm_call_rate"] * evs[c]["n"] for c in BFCL_CATEGORIES) / max(all_n, 1)
                sav = ((1.0 - m_tok / llm_tok) * 100.0) if llm_tok > 0 else 0.0
                irr_s = f"{irr_m:.3f}" if irr_m is not None else "—"
                md_lines.append(
                    f"| `{sc_slug}+{lslug}` | {mode_lbl} | `conf >= {thr:.3f}` | **{pos_m:.3f}** | {irr_s} "
                    f"| {m_rate*100:.1f}% | {m_tok:.1f} | {sav:+.1f}% | {m_lat:.1f} |"
                )
                sweep_rows.append({
                    "pair": f"{sc_slug}+{lslug}",
                    "mode": mode_lbl,
                    "threshold": thr,
                    "pos_macro": pos_m,
                    "irrel_macro": irr_m,
                    "llm_call_rate": m_rate,
                    "mean_total_tokens": m_tok,
                    "token_savings_pct": sav,
                    "mean_latency_ms": m_lat,
                })

report_md = "\\n".join(md_lines) + "\\n"
(RESULTS_DIR / "bfcl_report.md").write_text(report_md, encoding="utf-8")
(RESULTS_DIR / "bfcl_summary.json").write_text(
    json.dumps({"systems": summary_rows, "operating_modes_sweep": sweep_rows}, indent=2, ensure_ascii=False) + "\\n",
    encoding="utf-8",
)

from IPython.display import Markdown, display
display(Markdown(report_md))
print(f"Saved report to {RESULTS_DIR / 'bfcl_report.md'} and {RESULTS_DIR / 'bfcl_summary.json'}")
"""
    ),
    _md("## 7. Accuracy vs. API Token Cost Pareto Chart & Export Zip Bundle"),
    _code(
        """from datetime import datetime, timezone
import shutil
import matplotlib.pyplot as plt

if summary_rows:
    fig, ax = plt.subplots(figsize=(10, 6))
    for row in summary_rows:
        x = row["mean_total_tokens"]
        y = row["pos_macro"] * 100.0
        lbl = row["system"]
        if lbl.startswith("spancall"):
            color, marker = "#1f77b4", "o"
        elif lbl.startswith("LLM:"):
            color, marker = "#d62728", "s"
        elif "Router+Schema" in lbl:
            color, marker = "#2ca02c", "^"
        elif "hybrid_fill_schema" in lbl:
            color, marker = "#9467bd", "D"
        else:
            color, marker = "#ff7f0e", "v"
        ax.scatter(x, y, s=85, color=color, marker=marker, zorder=3)
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7.5)

    # Overlay Router+Schema confidence-refusal operating-mode curves for both SpanCall models
    if sweep_rows:
        pairs = list(dict.fromkeys(r["pair"] for r in sweep_rows))
        for pair in pairs:
            pts = sorted([r for r in sweep_rows if r["pair"] == pair], key=lambda r: r["mean_total_tokens"])
            xs = [p["mean_total_tokens"] for p in pts]
            ys = [p["pos_macro"] * 100.0 for p in pts]
            ax.plot(xs, ys, linestyle="--", linewidth=1.4, alpha=0.75, label=f"Modes: {pair}")
        ax.legend(fontsize=8, loc="lower right")

    ax.set_xlabel("Mean API Tokens / Turn (lower is cheaper)")
    ax.set_ylabel("BFCL v3 Positive Macro AST Accuracy (%)")
    ax.set_title("BFCL v3 Accuracy vs. Token Cost: ModernBERT-8K, UltraBERT-32K, LLMs & Operating Modes")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    chart_path = RESULTS_DIR / "bfcl_pareto.png"
    fig.savefig(chart_path, dpi=160)
    plt.show()
    print(f"Saved Pareto chart to {chart_path}")

# Bundle all predictions, reports, and chart into a single timestamped zip for download
stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
zip_base = RESULTS_DIR.parent / f"bfcl_eval_{stamp}"
zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=str(RESULTS_DIR.parent), base_dir=RESULTS_DIR.name))
size_mb = zip_path.stat().st_size / (1024 * 1024)
print(f"Archived full BFCL results bundle to: {zip_path.resolve()} ({size_mb:.2f} MB)")

# Trigger browser download in Colab, or render a clickable download link in JupyterLab/RunPod
try:
    from google.colab import files as _colab_files  # type: ignore
    _colab_files.download(str(zip_path))
except Exception:
    from IPython.display import FileLink, display as _display
    _rel = zip_path.relative_to(Path.cwd()) if zip_path.resolve().is_relative_to(Path.cwd()) else zip_path
    _display(FileLink(str(_rel), result_html_prefix="Click to download zip: "))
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
    build_notebook(Path("notebooks/eval/spancall_bfcl_eval.ipynb"))
