#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_rust_eval.ipynb``.

Rust Candle (``spancall-server``) core evaluation notebook on the frozen
``convoicon/spancall`` ``v5_eval`` splits (``hermes_eval``,
``hermes_test_ood_schema``, ``xlam_eval``, ``xlam_test_ood_schema``).

Features:
- Quantized Rust inference via ``spancall-server --compute-type``
  (``int8_float16`` / ``int8_bfloat16`` / ``int8_float32`` / ``float16`` /
  ``bfloat16`` / ``float32``), built-in ``SchemaCache`` LRU, and Unix domain
  socket IPC.
- Supports both ``v5_continual`` and ``v5_base`` checkpoints via
  ``CHECKPOINT_SET``.
- Reuses cached LLM predictions when available (zero extra API cost) or runs
  live ``eval_llm_local.py`` baselines when ``RUN_LLMS=True``.
- Computes ``Router`` & ``Router+Schema`` with ``calib``-frozen per-backbone ``tau`` (MB-8K 0.92, UB-32K 0.97),
  p50/p95/mean latency, ``export_v5_results.py`` (10k cluster-paired bootstrap
  95% CIs + two-sided p-values), and ``verify_paper_claims.py``.

Usage::

    python scripts/notebooks/build_v5_rust_eval_notebook.py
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
        """# SpanCall **v5** — Rust Engine Core Evaluation (`Hermes` & `xLAM` Frozen Splits)

Canonical **SpanCall v5** core evaluation powered by the **Rust Candle `spancall-server`** engine:
1. **Zero-Contamination Held-Out Splits (`convoicon/spancall`, `config="v5_eval"`):** Evaluates strictly on `hermes_eval`, `hermes_test_ood_schema`, `xlam_eval`, and `xlam_test_ood_schema` verified against `v5_manifest.json`.
2. **Quantized Rust Inference:** Runs `spancall-server` with `--compute-type` (`int8_float16` / `int8_bfloat16` / `float16` / `float32`), built-in `SchemaCache` LRU, and Unix domain socket IPC for measured `B=1` wall-clock latency (p50 / p95 / mean).
3. **Zero-Training Routers (`calib`-Frozen Gate):** Combines Rust SpanCall predictions with cached or live LLM baselines under `Router` and `Router+Schema` (per-backbone `τ`: MB-8K 0.92, UB-32K 0.97).
4. **Audited Export & Bootstrap CIs:** Runs `export_v5_results.py` (10,000-resample cluster-paired bootstrap 95% CIs + two-sided p-values) and `verify_paper_claims.py`."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Verify Rust Toolchain"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import platform
import shutil
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "main"
AUTO_GIT_PULL = False
INSTALL_RUST_IF_MISSING = True

_cargo_bin_dir = Path.home() / ".cargo" / "bin"
if _cargo_bin_dir.is_dir() and str(_cargo_bin_dir) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_cargo_bin_dir}:{os.environ.get('PATH', '')}"

cwd = Path.cwd().resolve()
_candidates = [cwd, *cwd.parents[:2], cwd / "spancall_core", cwd / "spancall"]
PROJECT_ROOT = next((p for p in _candidates if (p / "spancall" / "__init__.py").is_file()), None)
if PROJECT_ROOT is None:
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if AUTO_GIT_PULL and (PROJECT_ROOT / ".git").is_dir():
    subprocess.run(["git", "pull", "--ff-only", "origin", GIT_BRANCH], check=False)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "openai", "pyyaml", "httpx",
])

CARGO_BIN = shutil.which("cargo")
if not CARGO_BIN and INSTALL_RUST_IF_MISSING:
    print("Installing Rust toolchain via rustup...")
    subprocess.check_call(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        shell=True,
    )
    if _cargo_bin_dir.is_dir() and str(_cargo_bin_dir) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{_cargo_bin_dir}:{os.environ.get('PATH', '')}"
    CARGO_BIN = shutil.which("cargo")

import torch
HAS_CUDA = torch.cuda.is_available()
HAS_METAL = platform.system() == "Darwin" and platform.machine() == "arm64"
RUST_DEVICE = "cuda" if HAS_CUDA else ("metal" if HAS_METAL else "cpu")
RUST_COMPUTE_TYPE = "int8_float16" if HAS_CUDA else ("float16" if HAS_METAL else "int8_float32")
print(
    "PROJECT_ROOT:", PROJECT_ROOT,
    "| cargo:", CARGO_BIN or "MISSING",
    "| rust_device:", RUST_DEVICE,
    "| compute_type:", RUST_COMPUTE_TYPE,
)
"""
    ),
    _md("## 1. Configure Checkpoints, Rust Compute Type, LLM Baselines & Splits"),
    _code(
        """from getpass import getpass

HF_DATASET_ID  = "convoicon/spancall"
HF_EVAL_CONFIG = "v5_eval"
EVAL_SPLITS    = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

# Switch between "v5_base" (main paper Tables 1–4) and "v5_continual" (Appendix Table 6)
CHECKPOINT_SET = "v5_base"

# Layer-fusion A/B toggle:
#   ["unfused", "fused"] -> matched Unfused vs. Fused comparison (default)
#   ["fused"]            -> fused-only run
FUSION_MODES = ["unfused", "fused"]
COOLDOWN_BETWEEN_MODES_S = 5.0
FORCE_RERUN_RUST = False  # Set True to overwrite cached Rust prediction .jsonl files

# Override compute type if desired:
#   "int8_float16" | "int8_bfloat16" | "int8_float32" | "float16" | "bfloat16" | "float32" | "auto"
# Default to float16 on CUDA (verified fastest & lossless for BOTH MB-8K and UB-32K;
# int8_float16 degrades UB-32K by -3.7 to -5.0 pp on xLAM).
RUST_COMPUTE_TYPES = (
    ["float16"] if HAS_CUDA
    else (["float16"] if HAS_METAL else ["float32", "int8_float32"])
)
EFFECTIVE_COMPUTE_TYPE = RUST_COMPUTE_TYPES[0]
EXPORT_BACKBONE_DTYPE = (
    "int8" if EFFECTIVE_COMPUTE_TYPE.startswith("int8")
    else ("bf16" if "bfloat16" in EFFECTIVE_COMPUTE_TYPE else ("fp16" if "float16" in EFFECTIVE_COMPUTE_TYPE else "fp32"))
)
CARGO_PROFILE = "release"
CARGO_FEATURES = ""
MAX_BATCH_SIZE = 8
MAX_BATCH_WAIT_MS = 2

if CHECKPOINT_SET == "v5_continual":
    SPANCALL_MODELS = [
        {
            "slug": "v5_continual_modernbert_8k",
            "source": "convoicon/spancall-lean-v5-continual-modernbert-8k",
            "trust_remote_code": False,
            "enabled": True,
        },
        {
            "slug": "v5_continual_ultrabert_32k",
            "source": "convoicon/spancall-lean-v5-continual-ultrabert-32k",
            "trust_remote_code": True,
            "enabled": True,
        },
    ]
else:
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

LLM_MODELS = [
    {"slug": "gemma4_26b_nr", "model": "google/gemma-4-26B-A4B-it", "reasoning": False, "enabled": True},
    {"slug": "gptoss_120b_r", "model": "openai/gpt-oss-120b",       "reasoning": True,  "enabled": True},
]

RUN_LLMS    = True   # Reuses cached LLM preds if present; calls HF Inference only for missing splits
# Per-backbone calibrated thresholds (UB-32K logits are sharper: median 0.999 vs 0.985 for MB-8K).
# Auto-loads *_calib optimal accuracy thresholds from spancall_v5_b1_calibration.ipynb if present.
CALIB_TAU_OBJECTIVE = "tau_acc_opt"  # "tau_acc_opt" | "tau_youden_opt" | "tau_router_est_opt" | "aw_le_10pct" | "aw_le_15pct"
CALIB_TAU_BY_MODEL = (
    {"modernbert": 0.92, "ultrabert": 0.97}
    if CHECKPOINT_SET == "v5_continual"
    else {"modernbert": 0.94, "ultrabert": 0.997}
)
CALIB_TAU   = CALIB_TAU_BY_MODEL["modernbert"]  # fallback default
_cp = Path(PROJECT_ROOT) / "results" / f"b1_calibration_{CHECKPOINT_SET}" / "calib_params.json"
_cp_all = Path(PROJECT_ROOT) / "results" / "b1_calibration_all" / "calib_params_all.json"
_cjson = None
if _cp.is_file():
    import json as _json
    _cjson = _json.loads(_cp.read_text(encoding="utf-8"))
    _cp_src = _cp
elif _cp_all.is_file():
    import json as _json
    _cjson = _json.loads(_cp_all.read_text(encoding="utf-8")).get(CHECKPOINT_SET)
    _cp_src = _cp_all
if _cjson:
    for _key, _slug in (("modernbert", "mb_8k"), ("ultrabert", "ub_32k")):
        _entry = _cjson.get(_slug, {})
        if CALIB_TAU_OBJECTIVE in _entry:
            CALIB_TAU_BY_MODEL[_key] = float(_entry[CALIB_TAU_OBJECTIVE])
        elif CALIB_TAU_OBJECTIVE in _entry.get("tau_by_aw_cap", {}):
            CALIB_TAU_BY_MODEL[_key] = float(_entry["tau_by_aw_cap"][CALIB_TAU_OBJECTIVE])
    print(f"Loaded {CHECKPOINT_SET} {CALIB_TAU_OBJECTIVE} from {_cp_src}:", CALIB_TAU_BY_MODEL)
else:
    print(f"WARNING: {_cp} not found; using fallback CALIB_TAU_BY_MODEL (run spancall_v5_b1_calibration.ipynb):", CALIB_TAU_BY_MODEL)
BOOTSTRAP_N = 10000
SEED        = 42

EVAL_DATA_DIR      = Path(PROJECT_ROOT) / "data" / "eval_v5_hf"
RESULTS_DIR        = Path(PROJECT_ROOT) / "results" / f"{CHECKPOINT_SET}_rust_{EFFECTIVE_COMPUTE_TYPE}_eval"
CANDLE_BUNDLE_ROOT = Path(PROJECT_ROOT) / "results" / "candle_bundles"
EXISTING_LLM_DIRS  = [
    Path(PROJECT_ROOT) / "results" / "v5_eval",
    Path(PROJECT_ROOT) / "results" / "v5_continual_eval",
]
EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CANDLE_BUNDLE_ROOT.mkdir(parents=True, exist_ok=True)

LLM_BASE_URL = "https://router.huggingface.co/v1"

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

HF_INFERENCE_TOKEN = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
if RUN_LLMS and not HF_INFERENCE_TOKEN:
    HF_INFERENCE_TOKEN = getpass("Hugging Face Inference token (HF_INFERENCE_TOKEN): ").strip()
if HF_INFERENCE_TOKEN:
    os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN

print(
    "Splits:", EVAL_SPLITS,
    "| Checkpoint set:", CHECKPOINT_SET,
    "| Fusion modes:", FUSION_MODES,
    "| Results:", RESULTS_DIR,
    "| compute_types:", RUST_COMPUTE_TYPES,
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
    _md("## 3. Build Rust `spancall-server`, Export Candle Bundles & Evaluate Core Splits"),
    _code(
        """import atexit
import gc
import time
from tqdm.auto import tqdm

from spancall.data.schema import ParameterSchema, ToolDefinition
from spancall.hub import _resolve_file, load_resolver
from spancall.infer.export import export_candle_bundle
from spancall.infer.remote import RemoteModelClient, RemoteResolver

RUST_SERVER_PROCS = []


def _stop_rust_servers() -> None:
    for proc in list(RUST_SERVER_PROCS):
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    RUST_SERVER_PROCS.clear()


atexit.register(_stop_rust_servers)


def _infer_cargo_features(rust_device: str, explicit: str) -> str:
    if explicit.strip():
        return explicit.strip()
    dev = rust_device.strip().lower()
    if dev == "metal":
        return "metal"
    if dev == "cuda":
        return "cuda"
    return ""


def build_rust_server_bin() -> Path:
    if not CARGO_BIN:
        raise RuntimeError("`cargo` is required. Set INSTALL_RUST_IF_MISSING=True in Cell 0.")
    features = _infer_cargo_features(RUST_DEVICE, CARGO_FEATURES)
    cmd = [CARGO_BIN, "build", "-p", "spancall-server"]
    if CARGO_PROFILE == "release":
        cmd.append("--release")
    if features:
        cmd.extend(["--features", features])
    print("Building Rust spancall-server:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(PROJECT_ROOT / "rust"))
    target_sub = "release" if CARGO_PROFILE == "release" else "debug"
    return PROJECT_ROOT / "rust" / "target" / target_sub / "spancall-server"


def _export_dtype_for(ct: str) -> str:
    if ct.startswith("int8"):
        return "int8"
    if "bfloat16" in ct:
        return "bf16"
    if "float16" in ct:
        return "fp16"
    return "fp32"


def ensure_candle_bundle(mcfg: dict, compute_type: str = EFFECTIVE_COMPUTE_TYPE) -> tuple:
    slug = mcfg["slug"]
    exp_dtype = _export_dtype_for(compute_type)
    bundle_dir = CANDLE_BUNDLE_ROOT / f"{slug}_{exp_dtype}"
    ready = (bundle_dir / "model.safetensors").is_file() and (bundle_dir / "resolve_config.json").is_file()
    if ready:
        rc_dict = json.loads((bundle_dir / "resolve_config.json").read_text(encoding="utf-8"))
        print(f"[Candle bundle] reusing cached {bundle_dir} (dtype={exp_dtype})")
        return bundle_dir, rc_dict

    print(f"[Candle bundle] exporting {slug} ({mcfg['source']}, dtype={exp_dtype}) -> {bundle_dir} ...")
    try:
        rc_path = _resolve_file(mcfg["source"], "resolve_config.json", HF_TOKEN or None)
        rc_dict = json.loads(Path(rc_path).read_text(encoding="utf-8"))
    except Exception:
        rc_dict = None

    py_resolver = load_resolver(
        mcfg["source"],
        device="cpu",
        torch_dtype="fp32",
        trust_remote_code=bool(mcfg.get("trust_remote_code", False)),
        token=HF_TOKEN or None,
    )
    export_candle_bundle(
        py_resolver.model,
        py_resolver.tokenizer,
        bundle_dir,
        resolve_config=rc_dict,
        backbone_dtype=exp_dtype,
    )
    del py_resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rc_dict = json.loads((bundle_dir / "resolve_config.json").read_text(encoding="utf-8"))
    return bundle_dir, rc_dict


def start_rust_server(
    server_bin: Path,
    bundle_dir: Path,
    slug: str,
    compute_type: str = EFFECTIVE_COMPUTE_TYPE,
    fused: bool = True,
    startup_timeout_s: float = 90.0,
) -> tuple:
    mode_tag = "fused" if fused else "unfused"
    sock_path = Path(f"/tmp/spancall_{slug}_{compute_type}_{mode_tag}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()
    log_path = RESULTS_DIR / f"spancall_server_{slug}_{compute_type}_{mode_tag}.log"
    log_fh = log_path.open("w", encoding="utf-8")
    env = dict(os.environ)
    env["SPANCALL_FUSED_CUDA"] = "1" if fused else "0"
    env["SPANCALL_DISABLE_CUDA_FUSED"] = "0" if fused else "1"
    env["SPANCALL_DISABLE_METAL_FUSED"] = "0" if fused else "1"
    cmd = [
        str(server_bin),
        "--model-dir", str(bundle_dir),
        "--device", RUST_DEVICE,
        "--compute-type", compute_type,
        "--unix-socket", str(sock_path),
        "--max-batch-size", str(MAX_BATCH_SIZE),
        "--max-batch-wait-ms", str(MAX_BATCH_WAIT_MS),
    ]
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, env=env)
    proc._log_path = log_path
    proc._log_fh = log_fh
    RUST_SERVER_PROCS.append(proc)
    client = RemoteModelClient(unix_socket=str(sock_path), timeout_s=2.0)
    deadline = time.monotonic() + startup_timeout_s
    last_err = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            log_fh.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"spancall-server exited early (code {rc}):\\n{tail.strip()}")
        try:
            if client.health().get("model_loaded"):
                return proc, str(sock_path)
        except Exception as exc:
            last_err = exc
        time.sleep(0.2)
    log_fh.flush()
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    raise RuntimeError(f"Timed out waiting for spancall-server on {sock_path} (last error: {last_err})\\n--- server log ---\\n{tail.strip()}")


def _print_server_log_tail(proc, max_chars: int = 4000) -> None:
    log_path = getattr(proc, "_log_path", None)
    log_fh = getattr(proc, "_log_fh", None)
    if log_fh is not None:
        try:
            log_fh.flush()
        except Exception:
            pass
    if log_path is not None and Path(log_path).is_file():
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-max_chars:].strip()
        if tail:
            print(f"--- spancall-server log tail ({log_path}) ---\\n{tail}")


def stop_server_proc(proc, sock_path: str) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    log_fh = getattr(proc, "_log_fh", None)
    if log_fh is not None:
        try:
            log_fh.close()
        except Exception:
            pass
    if proc in RUST_SERVER_PROCS:
        RUST_SERVER_PROCS.remove(proc)
    sp = Path(sock_path)
    if sp.exists():
        try:
            sp.unlink()
        except OSError:
            pass


_WARMUP_TOOL = ToolDefinition(
    name="get_order_details",
    description="Get details for an order by order ID.",
    parameters=[
        ParameterSchema(name="order_id", description="The order ID", param_type="string", required=True),
    ],
)

RUST_SERVER_BIN = build_rust_server_bin()
SPANCALL_PREDS = {sp: {} for sp in EVAL_SPLITS}
FUSION_PREDS = {}
LATENCY_STATS = {}

for ct in RUST_COMPUTE_TYPES:
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        base_slug = slug if ct == EFFECTIVE_COMPUTE_TYPE else f"{slug}__{ct}"
        bundle_dir, rc_dict = ensure_candle_bundle(mcfg, compute_type=ct)

        for mode_idx, fusion_mode in enumerate(FUSION_MODES):
            is_fused = (fusion_mode == "fused")
            run_slug = base_slug if is_fused else f"{base_slug}__unfused"
            missing_splits = (
                list(EVAL_SPLITS)
                if FORCE_RERUN_RUST
                else [
                    sp for sp in EVAL_SPLITS
                    if not (RESULTS_DIR / f"{sp}__{run_slug}.jsonl").is_file()
                    or sum(1 for _ in (RESULTS_DIR / f"{sp}__{run_slug}.jsonl").open()) != len(v5_eval_ds[sp])
                ]
            )
            for sp in EVAL_SPLITS:
                p_out = RESULTS_DIR / f"{sp}__{run_slug}.jsonl"
                SPANCALL_PREDS[sp][run_slug] = p_out
                FUSION_PREDS[(slug, ct, fusion_mode, sp)] = p_out
            if not missing_splits:
                print(f"[Rust {ct} | {fusion_mode}] {run_slug} already complete for all splits; skipping.")
                continue

            if mode_idx > 0 and COOLDOWN_BETWEEN_MODES_S > 0:
                print(f"  [cooldown] sleeping {COOLDOWN_BETWEEN_MODES_S:.1f}s before {fusion_mode} pass...")
                time.sleep(COOLDOWN_BETWEEN_MODES_S)

            proc, sock_path = start_rust_server(
                RUST_SERVER_BIN, bundle_dir, f"{slug}_core", compute_type=ct, fused=is_fused
            )
            try:
                # First request on a cold GPU triggers CUDA NVRTC / PTX->SASS JIT compilation (>10s);
                # use a generous 120s socket timeout so warmup never spuriously times out.
                resolver = RemoteResolver(
                    unix_socket=sock_path,
                    timeout_s=120.0,
                    resolve_mode=str((rc_dict or {}).get("resolve_mode", "two_step")),
                    min_joint_margin=(rc_dict or {}).get("min_joint_margin"),
                    collapse_guard=bool((rc_dict or {}).get("collapse_guard", True)),
                    prevent_param_collapse=bool((rc_dict or {}).get("prevent_param_collapse", True)),
                )
                for _ in range(3):
                    _ = resolver.try_resolve_candidates([_WARMUP_TOOL], "Check order #W1001")

                for sp in missing_splits:
                    pred_path = SPANCALL_PREDS[sp][run_slug]
                    samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
                    lats = []
                    kv_hits = 0
                    with pred_path.open("w", encoding="utf-8") as fh:
                        for s in tqdm(samples, desc=f"rust:{ct}:{fusion_mode}:{slug}:{sp}"):
                            t0 = time.perf_counter()
                            res = resolver.try_resolve_candidates(
                                s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso
                            )
                            wall_ms = (time.perf_counter() - t0) * 1000.0
                            lats.append(wall_ms)
                            feats = getattr(res, "features", None) or {}
                            if feats.get("kv_cache_hit"):
                                kv_hits += 1
                            rec = {
                                "sample_id": s.sample_id,
                                "hit": bool(res.hit),
                                "tool_name": res.tool_name,
                                "payload": res.payload,
                                "confidence": float(getattr(res, "confidence", 0.0)),
                                "latency_ms": wall_ms,
                            }
                            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\\n")
                    lats_s = sorted(lats)
                    LATENCY_STATS[f"{run_slug}:{sp}"] = {
                        "compute_type": ct,
                        "fused": is_fused,
                        "p50_ms": lats_s[len(lats_s) // 2],
                        "p95_ms": lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))],
                        "mean_ms": sum(lats_s) / max(len(lats_s), 1),
                        "kv_cache_hit_rate": kv_hits / max(len(samples), 1),
                    }
                    st = LATENCY_STATS[f"{run_slug}:{sp}"]
                    print(
                        f"  [Rust {ct:<8} | {fusion_mode:<7} | {slug} | {sp:<22}] "
                        f"p50={st['p50_ms']:.1f}ms p95={st['p95_ms']:.1f}ms mean={st['mean_ms']:.1f}ms "
                        f"kv_hit={st['kv_cache_hit_rate']*100:.1f}%"
                    )
            except Exception:
                _print_server_log_tail(proc)
                raise
            finally:
                stop_server_proc(proc, sock_path)

(RESULTS_DIR / "rust_latency_comparison.json").write_text(json.dumps(LATENCY_STATS, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 3b. Layer Fusion A/B Comparison (`Unfused` vs. `Fused` on Core Splits)"),
    _code(
        """from spancall.eval.toolcall.evaluator import ToolCallEvaluator as _FusionEvaluator


def _lat_summary(rows: list) -> dict:
    lats = sorted(float(r.get("latency_ms", 0.0)) for r in rows)
    if not lats:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": sum(lats) / len(lats),
        "p50_ms": lats[len(lats) // 2],
        "p95_ms": lats[min(len(lats) - 1, int(0.95 * len(lats)))],
    }


FUSION_AB_CORE = {}
if "unfused" in FUSION_MODES and "fused" in FUSION_MODES:
    _fev = _FusionEvaluator()
    print("| Model | Split | n | Ext. EM (U -> F) | FCR (U -> F) | All EM (U -> F) | Agreement | Mean ms (U -> F) | p50 ms (U -> F) | Speedup (Mean / p50) |")
    print("| :--- | :--- | ---: | :--- | :--- | :--- | ---: | :--- | :--- | ---: |")
    for ct in RUST_COMPUTE_TYPES:
        for mcfg in SPANCALL_MODELS:
            if not mcfg["enabled"]:
                continue
            slug = mcfg["slug"]
            for sp in EVAL_SPLITS:
                p_u = FUSION_PREDS.get((slug, ct, "unfused", sp))
                p_f = FUSION_PREDS.get((slug, ct, "fused", sp))
                if not p_u or not p_f or not p_u.is_file() or not p_f.is_file():
                    continue
                samples = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
                rows_u = [json.loads(l) for l in p_u.read_text(encoding="utf-8").splitlines() if l.strip()]
                rows_f = [json.loads(l) for l in p_f.read_text(encoding="utf-8").splitlines() if l.strip()]
                mu = _fev.evaluate(samples, rows_u)
                mf = _fev.evaluate(samples, rows_f)
                map_u = {str(r["sample_id"]): r for r in rows_u}
                map_f = {str(r["sample_id"]): r for r in rows_f}
                agree = sum(
                    1 for s in samples
                    if map_u.get(s.sample_id, {}).get("hit") == map_f.get(s.sample_id, {}).get("hit")
                    and map_u.get(s.sample_id, {}).get("tool_name") == map_f.get(s.sample_id, {}).get("tool_name")
                    and map_u.get(s.sample_id, {}).get("payload") == map_f.get(s.sample_id, {}).get("payload")
                ) / max(len(samples), 1)
                lu = _lat_summary(rows_u)
                lf = _lat_summary(rows_f)
                sp_mean = lu["mean_ms"] / max(lf["mean_ms"], 1e-6)
                sp_p50 = lu["p50_ms"] / max(lf["p50_ms"], 1e-6)
                entry = {
                    "compute_type": ct,
                    "n": len(samples),
                    "agreement": agree,
                    "unfused": {
                        "exact_F": mu.metrics_by_stratum["F"]["exact_payload_match"],
                        "param_f1_F": mu.metrics_by_stratum["F"]["param_f1"],
                        "fcr_A": mu.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                        "exact_all": mu.metrics_by_stratum["all"]["exact_payload_match"],
                        **lu,
                    },
                    "fused": {
                        "exact_F": mf.metrics_by_stratum["F"]["exact_payload_match"],
                        "param_f1_F": mf.metrics_by_stratum["F"]["param_f1"],
                        "fcr_A": mf.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                        "exact_all": mf.metrics_by_stratum["all"]["exact_payload_match"],
                        **lf,
                    },
                    "speedup_mean": sp_mean,
                    "speedup_p50": sp_p50,
                }
                FUSION_AB_CORE[f"{slug}:{ct}:{sp}"] = entry
                u, f = entry["unfused"], entry["fused"]
                print(
                    f"| `{slug}` | `{sp}` | {len(samples)} "
                    f"| {u['exact_F']*100:.2f}% -> {f['exact_F']*100:.2f}% ({(f['exact_F']-u['exact_F'])*100:+.2f} pp) "
                    f"| {u['fcr_A']*100:.2f}% -> {f['fcr_A']*100:.2f}% "
                    f"| {u['exact_all']*100:.2f}% -> {f['exact_all']*100:.2f}% "
                    f"| {agree*100:.2f}% "
                    f"| {u['mean_ms']:.2f} -> {f['mean_ms']:.2f} "
                    f"| {u['p50_ms']:.2f} -> {f['p50_ms']:.2f} "
                    f"| {sp_mean:.2f}x / {sp_p50:.2f}x |"
                )
    (RESULTS_DIR / "fusion_ab_core_summary.json").write_text(
        json.dumps(FUSION_AB_CORE, indent=2) + "\\n", encoding="utf-8"
    )
    print("Saved ->", RESULTS_DIR / "fusion_ab_core_summary.json")
else:
    print("Skipping A/B table (requires both 'unfused' and 'fused' in FUSION_MODES).")
"""
    ),
    _md("## 4. Matched LLM Baselines (Reuse Cached Preds or Run Live HF Inference)"),
    _code(
        """import hashlib

LLM_PREDS = {sp: {} for sp in EVAL_SPLITS}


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
    if not HF_INFERENCE_TOKEN:
        print("HF_INFERENCE_TOKEN not provided; skipping live LLM API calls.")
    else:
        manifest_splits = {}
        for sp in EVAL_SPLITS:
            sp_file = EVAL_DATA_DIR / f"{sp}.jsonl"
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
"""
    ),
    _md("## 5. Zero-Training `Router` & `Router+Schema` (`calib`-Frozen Gate + p50/p95 Latency)"),
    _code(
        """from spancall.eval.toolcall.evaluator import ToolCallEvaluator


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
                lats = []
                n_local = 0
                for s in samples:
                    p_sc = sc_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None, "confidence": 0.0, "latency_ms": 0.0}
                    p_llm = llm_map.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None, "latency_ms": 0.0}
                    use_local = bool(p_sc.get("hit")) and float(p_sc.get("confidence", 0.0)) >= sc_tau
                    if mode == "router_schema" and use_local and _is_complex_tool(s, p_sc.get("tool_name")):
                        use_local = False
                    if use_local:
                        n_local += 1
                        rp = dict(p_sc)
                    else:
                        rp = dict(p_llm)
                        rp["latency_ms"] = float(p_sc.get("latency_ms", 0.0)) + float(p_llm.get("latency_ms", 0.0))
                    routed_preds.append(rp)
                    lats.append(float(rp.get("latency_ms", 0.0)))
                out_p = RESULTS_DIR / f"{sp}__{mode}__{sc_slug}__{llm_slug}.jsonl"
                with out_p.open("w", encoding="utf-8") as fh:
                    for rp in routed_preds:
                        fh.write(json.dumps(rp, ensure_ascii=False) + "\\n")
                m = _ev.evaluate(samples, routed_preds)
                lats_s = sorted(lats)
                key = f"{mode}:{sc_slug}+{llm_slug}"
                ROUTER_SUMMARY[sp][key] = {
                    "calib_tau": sc_tau,
                    "compute_type": EFFECTIVE_COMPUTE_TYPE,
                    "local_coverage_all": n_local / max(len(samples), 1),
                    "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
                    "exact_all_mixed": m.metrics_by_stratum["all"]["exact_payload_match"],
                    "stratum_a_wrong_call_rate": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
                    "p50_ms": lats_s[len(lats_s) // 2] if lats_s else 0.0,
                    "p95_ms": lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))] if lats_s else 0.0,
                    "mean_ms": sum(lats_s) / max(len(lats_s), 1),
                    "pred_path": str(out_p),
                }
                st = ROUTER_SUMMARY[sp][key]
                print(
                    f"  [{sp:<22} | {key:<48}] cov={st['local_coverage_all']*100:.1f}% "
                    f"F={st['exact_F']*100:.1f}% A_wrong={st['stratum_a_wrong_call_rate']*100:.1f}% "
                    f"All={st['exact_all_mixed']*100:.1f}% p50={st['p50_ms']:.1f}ms mean={st['mean_ms']:.1f}ms"
                )

(RESULTS_DIR / "router_v5_rust_summary.json").write_text(json.dumps(ROUTER_SUMMARY, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 6. Export Audited v5 Tables (`export_v5_results.py`) & Verify Claims"),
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
    out_json = RESULTS_DIR / f"{sp}__v5_rust_summary.json"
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
            f"  {sname:<46} | exact_F={fm['exact_payload_match']:.3f} tool_F={fm['tool_accuracy']:.3f} "
            f"| A_wrong={am['stratum_a_wrong_call_rate']:.3f}"
        )
    for cname, cres in data["comparisons"].items():
        print(
            f"  diff {cname}: {cres['diff']*100:+.2f} pp "
            f"[{cres['ci_lo']*100:+.2f}, {cres['ci_hi']*100:+.2f}] p={cres['p_two_sided']:.4f}"
        )
"""
    ),
    _md("## 7. Bundle Lightweight Pull Archive"),
    _code(
        """import tarfile

bundle_path = RESULTS_DIR / f"{CHECKPOINT_SET}_rust_{EFFECTIVE_COMPUTE_TYPE}_eval_pull.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    tar.add(MANIFEST_PATH, arcname="v5_manifest.json")
    for sp, p in SUMMARY_FILES.items():
        tar.add(p, arcname=p.name)
    for extra_name in ("router_v5_rust_summary.json", "rust_latency_comparison.json", "fusion_ab_core_summary.json"):
        ep = RESULTS_DIR / extra_name
        if ep.is_file():
            tar.add(ep, arcname=ep.name)
print("Saved lightweight Rust v5 eval bundle ->", bundle_path)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_rust_eval.ipynb"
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
