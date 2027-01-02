#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_rust_external_eval.ipynb``.

Rust Candle (``spancall-server``) external benchmark suite covering:
1. **DecideBench v2 (``choyiny/decidebench``):** Runs ``squeeze_decidebench``
   directly against the quantized/cached Rust ``spancall-server`` via Unix
   domain socket (``--backend rust --unix-socket``).
2. **BFCL v3 (``simple``, ``multiple``, ``irrelevance``):** Runs
   ``RemoteResolver(unix_socket=...)`` against ``spancall-server``, scores with
   official multi-candidate BFCL AST scoring (``evaluate_bfcl_predictions``),
   and combines with cached/live LLM baselines for ``router`` and
   ``router_schema`` (reporting p50/p95/mean latency).
3. **τ²-bench:** Runs ``eval_tau_bench.py --rust-unix-socket`` against the
   same running Rust ``spancall-server`` (with ``pre_h1_mask=False`` post-H1
   gating and transparent ``prefetch_discarded`` / ``tool_exec_error`` logging).

Supports quantized compute types (``int8_float16`` / ``int8_bfloat16`` /
``int8_float32`` / ``float16`` / ``bfloat16`` / ``float32``), schema LRU
caching, and Unix domain socket IPC for minimal overhead.

Usage::

    python scripts/notebooks/build_v5_rust_external_eval_notebook.py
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
        """# SpanCall **v5** — Rust Engine External Benchmarks (`DecideBench v2` · `BFCL v3` · `τ²-bench`)

High-performance external benchmark suite powered by the **Rust Candle `spancall-server`** engine:
- **Quantized inference:** Supports `--compute-type int8_float16` / `int8_bfloat16` / `float16` / `bfloat16` / `float32`.
- **Schema & prefix caching:** Built-in `SchemaCache` LRU and zero-TCP-overhead **Unix domain socket** IPC.
- **Official scorers & fixed routing:** Uses official multi-candidate BFCL v3 AST scoring (`evaluate_bfcl_predictions`) and post-$H_1$ `ToolCallRouter` gating (`pre_h1_mask=False`)."""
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
INSTALL_RUST_IF_MISSING = True   # Auto-install rustup/cargo on fresh Linux/Colab runtimes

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
# Default to float16 on CUDA/Metal (fastest & lossless for BOTH MB-8K and UB-32K;
# int8_float16 degrades UB-32K by -3.7 to -10 pp on xLAM/DecideBench).
RUST_COMPUTE_TYPE = "float16" if (HAS_CUDA or HAS_METAL) else "int8_float32"
print(
    "PROJECT_ROOT:", PROJECT_ROOT,
    "| cargo:", CARGO_BIN or "MISSING",
    "| rust_device:", RUST_DEVICE,
    "| compute_type:", RUST_COMPUTE_TYPE,
)
"""
    ),
    _md("## 1. Configure Checkpoints, Rust Compute Type & Benchmark Toggles"),
    _code(
        """from getpass import getpass

# Switch between "v5_base" (main paper Tables 1–4) and "v5_continual" (Appendix Table 6)
CHECKPOINT_SET = "v5_base"

# Layer-fusion A/B toggle:
#   ["unfused", "fused"] -> matched Unfused vs. Fused comparison (default)
#   ["fused"]            -> fused-only run
FUSION_MODES = ["unfused", "fused"]
COOLDOWN_BETWEEN_MODES_S = 5.0
FORCE_RERUN_RUST = False  # Set True to overwrite cached Rust outputs

# Override compute type if desired:
#   "int8_float16" | "int8_bfloat16" | "int8_float32" | "float16" | "bfloat16" | "float32" | "auto"
COMPUTE_TYPE_OVERRIDE = ""  # empty -> use RUST_COMPUTE_TYPE detected in Cell 0
EFFECTIVE_COMPUTE_TYPE = COMPUTE_TYPE_OVERRIDE.strip() or RUST_COMPUTE_TYPE
EXPORT_BACKBONE_DTYPE = (
    "int8" if EFFECTIVE_COMPUTE_TYPE.startswith("int8")
    else ("bf16" if "bfloat16" in EFFECTIVE_COMPUTE_TYPE else ("fp16" if "float16" in EFFECTIVE_COMPUTE_TYPE else "fp32"))
)
CARGO_PROFILE = "release"
CARGO_FEATURES = ""  # empty -> auto ("cuda" / "metal" / "")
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

RUN_DECIDEBENCH      = True   # All 4 paper protocols (Table 4)
RUN_BFCL_V3          = True   # Official multi-candidate AST B=1 (Table 2)
RUN_BFCL_BATCH_SWEEP = True   # Micro-batching throughput & AST parity sweep (B=1, 8, 32)
BFCL_BATCH_SIZES     = [1, 8, 32]
RTX_PRO_4000_USD_HR  = 0.57   # Paper cost model ($/hr)
RUN_TAU2_BENCH       = False  # Optional; requires HF_INFERENCE_TOKEN (hosted LLM dominates latency)

RESULTS_DIR = Path(PROJECT_ROOT) / "results" / f"{CHECKPOINT_SET}_rust_{EFFECTIVE_COMPUTE_TYPE}_external_eval"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CANDLE_BUNDLE_ROOT = Path(PROJECT_ROOT) / "results" / "candle_bundles"
CANDLE_BUNDLE_ROOT.mkdir(parents=True, exist_ok=True)

# Optional: reuse already-cached BFCL LLM predictions to avoid paying API calls again
EXISTING_BFCL_LLM_DIR = Path(PROJECT_ROOT) / "results" / "v5_base_rust_float16_external_eval" / "bfcl_v3"

LLM_BASE_URL = "https://router.huggingface.co/v1"

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face Hub token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

HF_INFERENCE_TOKEN = os.environ.get("HF_INFERENCE_TOKEN", "").strip()
if (RUN_TAU2_BENCH or RUN_BFCL_V3) and not HF_INFERENCE_TOKEN:
    HF_INFERENCE_TOKEN = getpass(
        "Hugging Face Inference token (HF_INFERENCE_TOKEN — Enter to skip if using cached LLMs): "
    ).strip()
if HF_INFERENCE_TOKEN:
    os.environ["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN

print(
    "Results dir:", RESULTS_DIR,
    "| checkpoint_set:", CHECKPOINT_SET,
    "| fusion_modes:", FUSION_MODES,
    "| compute_type:", EFFECTIVE_COMPUTE_TYPE,
)
"""
    ),
    _md("## 2. Build Rust `spancall-server` & Export Candle Bundles"),
    _code(
        """import atexit
import gc
import json
import time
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


def ensure_candle_bundle(mcfg: dict) -> tuple:
    slug = mcfg["slug"]
    bundle_dir = CANDLE_BUNDLE_ROOT / f"{slug}_{EXPORT_BACKBONE_DTYPE}"
    ready = (bundle_dir / "model.safetensors").is_file() and (bundle_dir / "resolve_config.json").is_file()
    rc_dict = None
    if ready:
        rc_dict = json.loads((bundle_dir / "resolve_config.json").read_text(encoding="utf-8"))
        print(f"[Candle bundle] reusing cached {bundle_dir} (dtype={EXPORT_BACKBONE_DTYPE})")
        return bundle_dir, rc_dict

    print(f"[Candle bundle] exporting {slug} ({mcfg['source']}, dtype={EXPORT_BACKBONE_DTYPE}) -> {bundle_dir} ...")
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
        backbone_dtype=EXPORT_BACKBONE_DTYPE,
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
    fused: bool = True,
    max_batch_size: int | None = None,
    startup_timeout_s: float = 90.0,
) -> tuple:
    mode_tag = "fused" if fused else "unfused"
    mbs = int(max_batch_size if max_batch_size is not None else MAX_BATCH_SIZE)
    sock_path = Path(f"/tmp/spancall_{slug}_{mode_tag}_b{mbs}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()
    log_path = RESULTS_DIR / f"spancall_server_{slug}_{mode_tag}_b{mbs}.log"
    log_fh = log_path.open("w", encoding="utf-8")
    env = dict(os.environ)
    env["SPANCALL_FUSED_CUDA"] = "1" if fused else "0"
    env["SPANCALL_DISABLE_CUDA_FUSED"] = "0" if fused else "1"
    env["SPANCALL_DISABLE_METAL_FUSED"] = "0" if fused else "1"
    cmd = [
        str(server_bin),
        "--model-dir", str(bundle_dir),
        "--device", RUST_DEVICE,
        "--compute-type", EFFECTIVE_COMPUTE_TYPE,
        "--unix-socket", str(sock_path),
        "--max-batch-size", str(mbs),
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
CANDLE_BUNDLES = {}
for mcfg in SPANCALL_MODELS:
    if mcfg["enabled"]:
        CANDLE_BUNDLES[mcfg["slug"]] = ensure_candle_bundle(mcfg)
print("Rust server binary ready:", RUST_SERVER_BIN)
"""
    ),
    _md("## 3. DecideBench v2 via Rust `spancall-server` (`--backend rust --unix-socket`)"),
    _code(
        """from huggingface_hub import snapshot_download

DECIDE_DIR = Path(PROJECT_ROOT) / "data" / "decidebench"
DECIDE_PROTOCOLS = [
    ("raw_zero_shot",   {"layouts": ["raw_q_state"],             "pmi_alpha": 0.0, "n_perms": 1}),
    ("option_split",    {"layouts": ["D_split_body_meta_q_rec"], "pmi_alpha": 0.0, "n_perms": 1}),
    ("pmi_normalized",  {"layouts": ["D_split_body_meta_q_rec"], "pmi_alpha": 1.0, "n_perms": 1}),
    ("dev_frozen_tta4", {"layouts": ["D_split_body_meta_q_rec"], "pmi_alpha": 1.0, "n_perms": 4}),
]

if RUN_DECIDEBENCH:
    if not (DECIDE_DIR / "data" / "v2" / "test.jsonl").is_file():
        snapshot_download(
            repo_id="choyiny/decidebench",
            repo_type="dataset",
            local_dir=str(DECIDE_DIR),
            token=HF_TOKEN or None,
        )

    decide_results = {}
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        bundle_dir, _rc = CANDLE_BUNDLES[slug]

        for mode_idx, fusion_mode in enumerate(FUSION_MODES):
            is_fused = (fusion_mode == "fused")
            run_slug = slug if is_fused else f"{slug}__unfused"
            out_dir = RESULTS_DIR / "decidebench_v2" / run_slug
            out_dir.mkdir(parents=True, exist_ok=True)

            missing_protos = (
                list(DECIDE_PROTOCOLS)
                if FORCE_RERUN_RUST
                else [
                    (pname, pcfg) for pname, pcfg in DECIDE_PROTOCOLS
                    if not (out_dir / f"{pname}_test.json").is_file()
                ]
            )
            if not missing_protos:
                print(f"[DecideBench v2 | Rust {EFFECTIVE_COMPUTE_TYPE} | {fusion_mode}] {slug} already complete; skipping.")
            else:
                if mode_idx > 0 and COOLDOWN_BETWEEN_MODES_S > 0:
                    time.sleep(COOLDOWN_BETWEEN_MODES_S)
                proc, sock_path = start_rust_server(RUST_SERVER_BIN, bundle_dir, f"{slug}_db", fused=is_fused)
                try:
                    _res = RemoteResolver(unix_socket=sock_path, timeout_s=120.0)
                    for _ in range(3):
                        _ = _res.try_resolve_candidates([_WARMUP_TOOL], "Can you check order #W1001?")

                    env_db = dict(os.environ)
                    env_db["PYTHONPATH"] = str(PROJECT_ROOT)
                    base_cmd = [
                        sys.executable, "-m", "scripts.decidebench.squeeze_decidebench",
                        "--backbone-name", f"{run_slug}_rust_{EFFECTIVE_COMPUTE_TYPE}",
                        "--backend", "rust",
                        "--unix-socket", sock_path,
                        "--dataset", "test",
                        "--dev-path", str(DECIDE_DIR / "data" / "v2" / "examples.jsonl"),
                        "--test-path", str(DECIDE_DIR / "data" / "v2" / "test.jsonl"),
                    ]
                    for pname, pcfg in missing_protos:
                        cfg_p = out_dir / f"cfg_{pname}.json"
                        cfg_p.write_text(json.dumps(pcfg), encoding="utf-8")
                        subprocess.check_call(
                            [*base_cmd, "--config", str(cfg_p), "--out", str(out_dir / f"{pname}_test.json")],
                            env=env_db,
                        )
                    print(f"[DecideBench v2 | Rust {EFFECTIVE_COMPUTE_TYPE} | {fusion_mode}] completed {slug} -> {out_dir}")
                finally:
                    stop_server_proc(proc, sock_path)

            for pname, _ in DECIDE_PROTOCOLS:
                rp = out_dir / f"{pname}_test.json"
                if rp.is_file():
                    decide_results[(slug, fusion_mode, pname)] = json.loads(rp.read_text(encoding="utf-8"))

    if "unfused" in FUSION_MODES and "fused" in FUSION_MODES:
        db_ab = {}
        print("\\n| Model | Protocol | Acc (U -> F) | Pair Acc (U -> F) | Same-Pred (U -> F) | p50 ms (U -> F) | Speedup |")
        print("| :--- | :--- | :--- | :--- | :--- | :--- | ---: |")
        for mcfg in SPANCALL_MODELS:
            if not mcfg["enabled"]:
                continue
            slug = mcfg["slug"]
            for pname, _ in DECIDE_PROTOCOLS:
                u = decide_results.get((slug, "unfused", pname))
                f = decide_results.get((slug, "fused", pname))
                if not u or not f:
                    continue
                sp = float(u.get("p50_ms", 0.0)) / max(float(f.get("p50_ms", 0.0)), 1e-6)
                db_ab[f"{slug}:{pname}"] = {"unfused": u, "fused": f, "speedup_p50": sp}
                print(
                    f"| `{slug}` | `{pname}` "
                    f"| {u['accuracy']*100:.2f}% -> {f['accuracy']*100:.2f}% ({(f['accuracy']-u['accuracy'])*100:+.2f} pp) "
                    f"| {u.get('pair_accuracy', 0.0)*100:.2f}% -> {f.get('pair_accuracy', 0.0)*100:.2f}% "
                    f"| {u.get('same_pred_rate', 0.0)*100:.2f}% -> {f.get('same_pred_rate', 0.0)*100:.2f}% "
                    f"| {u.get('p50_ms', 0.0):.1f} -> {f.get('p50_ms', 0.0):.1f} "
                    f"| {sp:.2f}x |"
                )
        db_ab_path = RESULTS_DIR / "decidebench_v2" / "fusion_ab_decidebench_summary.json"
        db_ab_path.write_text(json.dumps(db_ab, indent=2) + "\\n", encoding="utf-8")
        print("Saved ->", db_ab_path)
else:
    print("RUN_DECIDEBENCH=False; skipping DecideBench v2.")
"""
    ),
    _md("## 4. BFCL v3 via Rust `spancall-server` + Official Multi-Candidate AST Scoring"),
    _code(
        """import concurrent.futures
from openai import OpenAI
from tqdm.auto import tqdm

from spancall.data.sources.bfcl import BFCLLoader, evaluate_bfcl_predictions
from spancall.eval.llm_parity import call_openai_sdk, llm_pred_row, messages_for, openai_tools

BFCL_LLM_MODELS = [
    {"slug": "gemma4_26b_nr", "model": "google/gemma-4-26B-A4B-it", "reasoning": False, "enabled": True},
    {"slug": "gptoss_120b_r", "model": "openai/gpt-oss-120b",       "reasoning": True,  "enabled": True},
]
RUN_BFCL_LLMS = True
BFCL_LLM_WORKERS = 8
# Per-backbone calibrated thresholds (UB-32K logits are sharper: median 0.999 vs 0.985 for MB-8K).
# Auto-loads *_calib optimal accuracy thresholds from spancall_v5_b1_calibration.ipynb if present.
CALIB_TAU_OBJECTIVE = "tau_acc_opt"  # "tau_acc_opt" | "tau_youden_opt" | "tau_router_est_opt" | "aw_le_10pct" | "aw_le_15pct"
CALIB_TAU_BY_MODEL = (
    {"modernbert": 0.92, "ultrabert": 0.97}
    if CHECKPOINT_SET == "v5_continual"
    else {"modernbert": 0.94, "ultrabert": 0.997}
)
CALIB_TAU = CALIB_TAU_BY_MODEL["modernbert"]
_cp = Path(PROJECT_ROOT) / "results" / f"b1_calibration_{CHECKPOINT_SET}" / "calib_params.json"
_cp_all = Path(PROJECT_ROOT) / "results" / "b1_calibration_all" / "calib_params_all.json"
_cjson = None
if _cp.is_file():
    _cjson = json.loads(_cp.read_text(encoding="utf-8"))
    _cp_src = _cp
elif _cp_all.is_file():
    _cjson = json.loads(_cp_all.read_text(encoding="utf-8")).get(CHECKPOINT_SET)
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

if RUN_BFCL_V3:
    bfcl_out = RESULTS_DIR / "bfcl_v3"
    bfcl_out.mkdir(parents=True, exist_ok=True)
    summary_path = bfcl_out / "bfcl_rust_ast_summary.json"
    bfcl_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    bfcl_categories = {}
    for cat in ("simple", "multiple", "irrelevance"):
        loader = BFCLLoader(category=cat, token=HF_TOKEN or None)
        bfcl_categories[cat] = list(loader.load())
        print(f"[BFCL v3] loaded {cat:<12}: n={len(bfcl_categories[cat])}")

    # 1) Rust SpanCall encoders (Unix socket + schema cache + Unfused vs. Fused A/B)
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        bundle_dir, rc_dict = CANDLE_BUNDLES[slug]
        for mode_idx, fusion_mode in enumerate(FUSION_MODES):
            is_fused = (fusion_mode == "fused")
            run_slug = slug if is_fused else f"{slug}__unfused"
            bfcl_summary.setdefault(run_slug, {})
            missing_cats = (
                list(bfcl_categories)
                if FORCE_RERUN_RUST
                else [
                    c for c in bfcl_categories
                    if c not in bfcl_summary[run_slug] or not (bfcl_out / f"preds_{run_slug}_{c}.jsonl").is_file()
                ]
            )
            if not missing_cats:
                print(f"[BFCL v3 | Rust | {fusion_mode}] {run_slug} already complete; skipping.")
                continue

            if mode_idx > 0 and COOLDOWN_BETWEEN_MODES_S > 0:
                time.sleep(COOLDOWN_BETWEEN_MODES_S)

            proc, sock_path = start_rust_server(RUST_SERVER_BIN, bundle_dir, f"{slug}_bfcl", fused=is_fused)
            try:
                resolver = RemoteResolver(
                    unix_socket=sock_path,
                    timeout_s=120.0,
                    resolve_mode=str((rc_dict or {}).get("resolve_mode", "two_step")),
                    min_joint_margin=(rc_dict or {}).get("min_joint_margin"),
                    collapse_guard=bool((rc_dict or {}).get("collapse_guard", True)),
                    prevent_param_collapse=bool((rc_dict or {}).get("prevent_param_collapse", True)),
                )
                # Warmup (3 calls to warm kernels + allocator)
                for _ in range(3):
                    _ = resolver.try_resolve_candidates([_WARMUP_TOOL], "Check order #W1001")

                for cat in missing_cats:
                    samples = bfcl_categories[cat]
                    preds_by_id = {}
                    kv_hits = 0
                    cache_p = bfcl_out / f"preds_{run_slug}_{cat}.jsonl"
                    with cache_p.open("w", encoding="utf-8") as fh:
                        for s in tqdm(samples, desc=f"bfcl:rust:{fusion_mode}:{slug}:{cat}"):
                            t0 = time.perf_counter()
                            res = resolver.try_resolve_candidates(
                                s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso
                            )
                            wall_ms = (time.perf_counter() - t0) * 1000.0
                            feats = getattr(res, "features", None) or {}
                            if feats.get("kv_cache_hit"):
                                kv_hits += 1
                            row = {
                                "sample_id": s.sample_id,
                                "hit": bool(res.hit),
                                "tool_name": res.tool_name,
                                "payload": res.payload,
                                "confidence": float(getattr(res, "confidence", 0.0)),
                                "latency_ms": wall_ms,
                            }
                            preds_by_id[s.sample_id] = row
                            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")
                    ev = evaluate_bfcl_predictions(samples, preds_by_id)
                    ev.pop("per_row", None)
                    ev["kv_cache_hit_rate"] = kv_hits / max(len(samples), 1)
                    ev["fused"] = is_fused
                    bfcl_summary[run_slug][cat] = ev
                    print(
                        f"  [Rust {EFFECTIVE_COMPUTE_TYPE} | {fusion_mode:<7} | {slug} | {cat:<11}] "
                        f"AST={ev['accuracy']*100:.1f}% tool={ev['tool_accuracy']*100:.1f}% "
                        f"p50={ev['p50_latency_ms']:.1f}ms p95={ev['p95_latency_ms']:.1f}ms mean={ev['mean_latency_ms']:.1f}ms kv_hit={ev['kv_cache_hit_rate']*100:.1f}%"
                    )
            finally:
                stop_server_proc(proc, sock_path)

    # 1b) BFCL v3 Unfused vs. Fused A/B summary table
    if "unfused" in FUSION_MODES and "fused" in FUSION_MODES:
        bfcl_ab = {}
        print("\\n| Model | BFCL Split | n | AST (U -> F) | Tool (U -> F) | Agreement | Mean ms (U -> F) | p50 ms (U -> F) | Speedup (Mean / p50) |")
        print("| :--- | :--- | ---: | :--- | :--- | ---: | :--- | :--- | ---: |")
        for mcfg in SPANCALL_MODELS:
            if not mcfg["enabled"]:
                continue
            slug = mcfg["slug"]
            for cat, samples in bfcl_categories.items():
                eu = (bfcl_summary.get(f"{slug}__unfused") or {}).get(cat)
                ef = (bfcl_summary.get(slug) or {}).get(cat)
                pu = bfcl_out / f"preds_{slug}__unfused_{cat}.jsonl"
                pf = bfcl_out / f"preds_{slug}_{cat}.jsonl"
                if not eu or not ef or not pu.is_file() or not pf.is_file():
                    continue
                ru = {str(r["sample_id"]): r for r in (json.loads(l) for l in pu.read_text().splitlines() if l.strip())}
                rf = {str(r["sample_id"]): r for r in (json.loads(l) for l in pf.read_text().splitlines() if l.strip())}
                agree = sum(
                    1 for s in samples
                    if ru.get(s.sample_id, {}).get("hit") == rf.get(s.sample_id, {}).get("hit")
                    and ru.get(s.sample_id, {}).get("tool_name") == rf.get(s.sample_id, {}).get("tool_name")
                    and ru.get(s.sample_id, {}).get("payload") == rf.get(s.sample_id, {}).get("payload")
                ) / max(len(samples), 1)
                sp_mean = eu["mean_latency_ms"] / max(ef["mean_latency_ms"], 1e-6)
                sp_p50 = eu["p50_latency_ms"] / max(ef["p50_latency_ms"], 1e-6)
                bfcl_ab[f"{slug}:{cat}"] = {
                    "n": len(samples),
                    "agreement": agree,
                    "unfused": eu,
                    "fused": ef,
                    "speedup_mean": sp_mean,
                    "speedup_p50": sp_p50,
                }
                print(
                    f"| `{slug}` | `{cat}` | {len(samples)} "
                    f"| {eu['accuracy']*100:.2f}% -> {ef['accuracy']*100:.2f}% ({(ef['accuracy']-eu['accuracy'])*100:+.2f} pp) "
                    f"| {eu['tool_accuracy']*100:.2f}% -> {ef['tool_accuracy']*100:.2f}% "
                    f"| {agree*100:.2f}% "
                    f"| {eu['mean_latency_ms']:.2f} -> {ef['mean_latency_ms']:.2f} "
                    f"| {eu['p50_latency_ms']:.2f} -> {ef['p50_latency_ms']:.2f} "
                    f"| {sp_mean:.2f}x / {sp_p50:.2f}x |"
                )
        (bfcl_out / "fusion_ab_bfcl_summary.json").write_text(json.dumps(bfcl_ab, indent=2) + "\\n", encoding="utf-8")
        print("Saved ->", bfcl_out / "fusion_ab_bfcl_summary.json")

    # 2) LLM baselines (reuses EXISTING_BFCL_LLM_DIR cache if available, otherwise queries API)
    if RUN_BFCL_LLMS:
        client = OpenAI(base_url=LLM_BASE_URL, api_key=HF_INFERENCE_TOKEN) if HF_INFERENCE_TOKEN else None
        for lcfg in BFCL_LLM_MODELS:
            if not lcfg["enabled"]:
                continue
            lslug = lcfg["slug"]
            bfcl_summary.setdefault(lslug, {})
            extra_body = None if lcfg["reasoning"] else {"reasoning_effort": "none"}

            for cat, samples in bfcl_categories.items():
                cache_path = bfcl_out / f"preds_{lslug}_{cat}.jsonl"
                if not cache_path.is_file():
                    _ext_cache_dirs = [EXISTING_BFCL_LLM_DIR] + sorted(
                        (d / "bfcl_v3" for d in (Path(PROJECT_ROOT) / "results").glob("*external_eval") if (d / "bfcl_v3").is_dir()),
                        key=lambda d: d.stat().st_mtime,
                        reverse=True,
                    )
                    for _cdir in _ext_cache_dirs:
                        _cand = _cdir / f"preds_{lslug}_{cat}.jsonl"
                        if _cand.is_file() and _cand.resolve() != cache_path.resolve():
                            shutil.copy2(_cand, cache_path)
                            print(f"[BFCL v3] copied cached LLM preds from {_cand} -> {cache_path.name}")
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
                        print(f"[BFCL v3] Skipping {lslug}/{cat}: {len(todo)} uncached rows and no HF_INFERENCE_TOKEN.")
                        continue

                    def _run_one(s):
                        resp = call_openai_sdk(
                            client, lcfg["model"], messages_for(s), openai_tools(s),
                            temperature=0.0, extra_body=extra_body,
                        )
                        return llm_pred_row(s.sample_id, resp, model=lcfg["model"])

                    with cache_path.open("a", encoding="utf-8") as fh:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=BFCL_LLM_WORKERS) as ex:
                            for row in tqdm(ex.map(_run_one, todo), total=len(todo), desc=f"bfcl:{lslug}:{cat}"):
                                cached[str(row["sample_id"])] = row
                                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\\n")
                                fh.flush()

                ev = evaluate_bfcl_predictions(samples, cached)
                ev.pop("per_row", None)
                bfcl_summary[lslug][cat] = ev
                print(
                    f"  [LLM | {lslug:<14} | {cat:<11}] "
                    f"AST={ev['accuracy']*100:.1f}% p50={ev['p50_latency_ms']:.1f}ms p95={ev['p95_latency_ms']:.1f}ms mean={ev['mean_latency_ms']:.1f}ms"
                )

    summary_path.write_text(json.dumps(bfcl_summary, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

    # 3) Combined router & router_schema (0 extra API calls, official BFCL AST)
    def _is_complex_tool(sample, tool_name):
        if not tool_name:
            return False
        for t in sample.tools or []:
            if t.name == tool_name:
                return any(getattr(p, "param_type", "") in ("array", "object") for p in (t.parameters or []))
        return False

    def _tau_for(sc_slug: str) -> float:
        low = sc_slug.lower()
        for key, val in CALIB_TAU_BY_MODEL.items():
            if key in low:
                return float(val)
        return float(CALIB_TAU)

    router_summary = {}
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        sc_slug = mcfg["slug"]
        sc_tau = _tau_for(sc_slug)
        for lcfg in BFCL_LLM_MODELS:
            if not lcfg["enabled"]:
                continue
            lslug = lcfg["slug"]
            for mode in ("router", "router_schema"):
                key = f"{mode}:{sc_slug}+{lslug}"
                router_summary[key] = {}
                for cat, samples in bfcl_categories.items():
                    sc_p = bfcl_out / f"preds_{sc_slug}_{cat}.jsonl"
                    llm_p = bfcl_out / f"preds_{lslug}_{cat}.jsonl"
                    if not sc_p.is_file() or not llm_p.is_file():
                        continue
                    sc_rows = {str(r["sample_id"]): r for r in (json.loads(l) for l in sc_p.read_text().splitlines() if l.strip())}
                    llm_rows = {str(r["sample_id"]): r for r in (json.loads(l) for l in llm_p.read_text().splitlines() if l.strip())}
                    routed_by_id = {}
                    n_local = 0
                    for s in samples:
                        p_sc = sc_rows[s.sample_id]
                        p_llm = llm_rows[s.sample_id]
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
                        f"AST={ev['accuracy']*100:.1f}% p50={ev['p50_latency_ms']:.1f}ms p95={ev['p95_latency_ms']:.1f}ms mean={ev['mean_latency_ms']:.1f}ms"
                    )

    r_out = bfcl_out / "bfcl_rust_ast_router_summary.json"
    r_out.write_text(json.dumps(router_summary, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print("Saved BFCL v3 Rust AST summaries ->", summary_path, "and", r_out)
else:
    print("RUN_BFCL_V3=False; skipping BFCL v3.")
"""
    ),
    _md("## 4b. BFCL v3 Micro-Batching Throughput & AST Parity Sweep (`B ∈ {1, 8, 32}`, Unfused vs. Fused)"),
    _code(
        """if RUN_BFCL_BATCH_SWEEP:
    bfcl_out = RESULTS_DIR / "bfcl_v3"
    bfcl_out.mkdir(parents=True, exist_ok=True)
    batch_cats = {}
    for cat in ("simple", "multiple", "irrelevance"):
        loader = BFCLLoader(category=cat, token=HF_TOKEN or None)
        batch_cats[cat] = list(loader.load())

    batch_max = max(int(b) for b in BFCL_BATCH_SIZES)
    batch_results = {}
    for mcfg in SPANCALL_MODELS:
        if not mcfg["enabled"]:
            continue
        slug = mcfg["slug"]
        bundle_dir, rc_dict = CANDLE_BUNDLES[slug]

        for mode_idx, fusion_mode in enumerate(FUSION_MODES):
            is_fused = (fusion_mode == "fused")
            if mode_idx > 0 and COOLDOWN_BETWEEN_MODES_S > 0:
                time.sleep(COOLDOWN_BETWEEN_MODES_S)

            proc, sock_path = start_rust_server(
                RUST_SERVER_BIN, bundle_dir, f"{slug}_bfcl_batch", fused=is_fused, max_batch_size=batch_max
            )
            try:
                resolver = RemoteResolver(
                    unix_socket=sock_path,
                    timeout_s=180.0,
                    resolve_mode=str((rc_dict or {}).get("resolve_mode", "two_step")),
                    min_joint_margin=(rc_dict or {}).get("min_joint_margin"),
                    collapse_guard=bool((rc_dict or {}).get("collapse_guard", True)),
                    prevent_param_collapse=bool((rc_dict or {}).get("prevent_param_collapse", True)),
                )
                for _ in range(3):
                    _ = resolver.try_resolve_candidates([_WARMUP_TOOL], "Check order #W1001")

                b1_preds = {}
                for bsz in BFCL_BATCH_SIZES:
                    bsz = int(bsz)
                    for cat, samples in batch_cats.items():
                        batch_lats = []
                        preds_by_id = {}
                        t_start = time.perf_counter()
                        for i in range(0, len(samples), bsz):
                            chunk = samples[i:i + bsz]
                            req_items = [
                                {
                                    "tools": s.tools,
                                    "utterance": s.utterance,
                                    "recent_context": s.recent_context,
                                    "now": s.current_time_iso,
                                }
                                for s in chunk
                            ]
                            t0 = time.perf_counter()
                            res_list = resolver.resolve_candidates_batch(req_items)
                            b_ms = (time.perf_counter() - t0) * 1000.0
                            batch_lats.append(b_ms)
                            per_item_ms = b_ms / max(len(chunk), 1)
                            for s, res in zip(chunk, res_list):
                                preds_by_id[s.sample_id] = {
                                    "sample_id": s.sample_id,
                                    "hit": bool(res.hit),
                                    "tool_name": res.tool_name,
                                    "payload": res.payload,
                                    "confidence": float(getattr(res, "confidence", 0.0)),
                                    "latency_ms": per_item_ms,
                                }
                        total_s = time.perf_counter() - t_start
                        ev = evaluate_bfcl_predictions(samples, preds_by_id)
                        req_per_s = len(samples) / max(total_s, 1e-6)
                        ms_per_item = (total_s * 1000.0) / max(len(samples), 1)
                        bl_sorted = sorted(batch_lats)
                        batch_p50_ms = bl_sorted[len(bl_sorted) // 2] if bl_sorted else 0.0
                        usd_per_1m = (RTX_PRO_4000_USD_HR / 3600.0) * (1_000_000.0 / max(req_per_s, 1e-6))
                        if bsz == 1:
                            b1_preds[cat] = preds_by_id
                            parity_vs_b1 = 1.0
                        elif cat in b1_preds:
                            ref = b1_preds[cat]
                            parity_vs_b1 = sum(
                                1 for s in samples
                                if ref.get(s.sample_id, {}).get("hit") == preds_by_id.get(s.sample_id, {}).get("hit")
                                and ref.get(s.sample_id, {}).get("tool_name") == preds_by_id.get(s.sample_id, {}).get("tool_name")
                                and ref.get(s.sample_id, {}).get("payload") == preds_by_id.get(s.sample_id, {}).get("payload")
                            ) / max(len(samples), 1)
                        else:
                            parity_vs_b1 = None
                        rec = {
                            "n": len(samples),
                            "batch_size": bsz,
                            "fused": is_fused,
                            "req_per_s": req_per_s,
                            "ms_per_item": ms_per_item,
                            "batch_p50_ms": batch_p50_ms,
                            "usd_per_1m": usd_per_1m,
                            "ast_accuracy": ev["accuracy"],
                            "tool_accuracy": ev["tool_accuracy"],
                            "parity_vs_b1": parity_vs_b1,
                        }
                        batch_results[(slug, fusion_mode, bsz, cat)] = rec
                        print(
                            f"  [Batch B={bsz:<2} | {fusion_mode:<7} | {slug} | {cat:<11}] "
                            f"{req_per_s:6.1f} req/s | {ms_per_item:5.2f} ms/item | batch_p50={batch_p50_ms:5.1f}ms "
                            f"| ${usd_per_1m:.2f}/1M | AST={ev['accuracy']*100:.1f}%"
                        )
            finally:
                stop_server_proc(proc, sock_path)

    batch_ab = {}
    if "unfused" in FUSION_MODES and "fused" in FUSION_MODES:
        print("\\n| Model | Split | B | Throughput req/s (U -> F) | ms/item (U -> F) | Batch p50 ms (U -> F) | $/1M (U -> F) | AST (U -> F) | Speedup |")
        print("| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: |")
        for mcfg in SPANCALL_MODELS:
            if not mcfg["enabled"]:
                continue
            slug = mcfg["slug"]
            for cat in ("simple", "multiple", "irrelevance"):
                for bsz in BFCL_BATCH_SIZES:
                    bsz = int(bsz)
                    u = batch_results.get((slug, "unfused", bsz, cat))
                    f = batch_results.get((slug, "fused", bsz, cat))
                    if not u or not f:
                        continue
                    sp = f["req_per_s"] / max(u["req_per_s"], 1e-6)
                    batch_ab[f"{slug}:{cat}:B{bsz}"] = {"unfused": u, "fused": f, "speedup_throughput": sp}
                    print(
                        f"| `{slug}` | `{cat}` | {bsz} "
                        f"| {u['req_per_s']:.1f} -> {f['req_per_s']:.1f} "
                        f"| {u['ms_per_item']:.2f} -> {f['ms_per_item']:.2f} "
                        f"| {u['batch_p50_ms']:.1f} -> {f['batch_p50_ms']:.1f} "
                        f"| ${u['usd_per_1m']:.2f} -> ${f['usd_per_1m']:.2f} "
                        f"| {u['ast_accuracy']*100:.1f}% -> {f['ast_accuracy']*100:.1f}% "
                        f"| {sp:.2f}x |"
                    )
    else:
        for (slug, fm, bsz, cat), rec in batch_results.items():
            batch_ab[f"{slug}:{fm}:{cat}:B{bsz}"] = rec
    batch_out = bfcl_out / "fusion_ab_bfcl_batch_summary.json"
    batch_out.write_text(json.dumps(batch_ab, indent=2) + "\\n", encoding="utf-8")
    print("Saved ->", batch_out)
else:
    print("RUN_BFCL_BATCH_SWEEP=False; skipping BFCL v3 micro-batching sweep.")
"""
    ),
    _md("## 5. τ²-bench via Rust `spancall-server` (Post-$H_1$ Gating + Multi-Run)"),
    _code(
        """import statistics
from collections import defaultdict

TAU2_RUNS = 3
TAU2_MODEL = "google/gemma-4-26B-A4B-it"
TAU2_SUITE = "extended"   # "extended" (16 tasks) or "simple" (10 tasks)
TAU2_LIMIT = 0            # 0 = all tasks
TAU2_MODES = ["llm_only", "router_schema", "prefetch_router"]

if RUN_TAU2_BENCH:
    if not HF_INFERENCE_TOKEN:
        print("HF_INFERENCE_TOKEN not provided; skipping τ²-bench.")
    else:
        tau_dir = RESULTS_DIR / "tau2_bench"
        tau_dir.mkdir(parents=True, exist_ok=True)
        agg = defaultdict(lambda: defaultdict(list))

        for mcfg in SPANCALL_MODELS:
            if not mcfg["enabled"]:
                continue
            slug = mcfg["slug"]
            bundle_dir, _rc = CANDLE_BUNDLES[slug]
            proc, sock_path = start_rust_server(RUST_SERVER_BIN, bundle_dir, f"{slug}_tau2")
            try:
                _ = RemoteResolver(unix_socket=sock_path, timeout_s=120.0).try_resolve_candidates([_WARMUP_TOOL], "Check order #W1001")
                for run_idx in range(TAU2_RUNS):
                    run_out = tau_dir / f"{slug}_{TAU2_SUITE}_run{run_idx}"
                    env = dict(os.environ)
                    env["HF_INFERENCE_TOKEN"] = HF_INFERENCE_TOKEN
                    env["API_KEY"] = HF_INFERENCE_TOKEN
                    env["OPENAI_API_KEY"] = HF_INFERENCE_TOKEN
                    env["BASE_URL"] = LLM_BASE_URL
                    env["OPENAI_BASE_URL"] = LLM_BASE_URL

                    print(f"\\n=== [τ²-bench | Rust {EFFECTIVE_COMPUTE_TYPE}] {slug} | run {run_idx + 1}/{TAU2_RUNS} ===")
                    subprocess.check_call([
                        sys.executable, "scripts/eval/eval_tau_bench.py",
                        "--backend", "openai",
                        "--model", TAU2_MODEL,
                        "--rust-unix-socket", sock_path,
                        "--suite", TAU2_SUITE,
                        "--limit", str(TAU2_LIMIT),
                        "--modes", *TAU2_MODES,
                        "--skip-high-risk",
                        "--out-dir", str(run_out),
                    ], env=env)

                    summary_path = run_out / "summary.json"
                    if summary_path.is_file():
                        for row in json.loads(summary_path.read_text(encoding="utf-8")):
                            diag = row.get("diagnostic_buckets") or {}
                            agg[(slug, row["mode"])]["success_rate"].append(float(row["success_rate"]))
                            agg[(slug, row["mode"])]["total_llm_calls"].append(float(row["total_llm_calls"]))
                            agg[(slug, row["mode"])]["total_spancall_hits"].append(float(row["total_spancall_hits"]))
                            agg[(slug, row["mode"])]["mean_task_latency_ms"].append(float(row["mean_task_latency_ms"]))
                            agg[(slug, row["mode"])]["tool_exec_error"].append(float(diag.get("tool_exec_error", 0)))
                            agg[(slug, row["mode"])]["prefetch_discarded"].append(float(diag.get("prefetch_discarded", 0)))
            finally:
                stop_server_proc(proc, sock_path)

        print("\\n=== Multi-Run Summary (mean ± std) ===")
        for (slug, mode), metrics in sorted(agg.items()):
            def _fmt(vals):
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return f"{mu:.3f}±{sd:.3f}" if mu <= 1.0 else f"{mu:.1f}±{sd:.1f}"
            print(
                f"  {slug:<26} | {mode:<16} | "
                f"succ={_fmt(metrics['success_rate'])} | "
                f"llm={_fmt(metrics['total_llm_calls'])} | "
                f"hits={_fmt(metrics['total_spancall_hits'])} | "
                f"err={_fmt(metrics['tool_exec_error'])} | "
                f"pf_disc={_fmt(metrics['prefetch_discarded'])} | "
                f"lat_ms={_fmt(metrics['mean_task_latency_ms'])}"
            )
else:
    print("RUN_TAU2_BENCH=False; skipping τ²-bench.")
"""
    ),
    _md("## 6. Bundle Rust External Evaluation Results"),
    _code(
        """import tarfile

bundle_path = RESULTS_DIR / f"{CHECKPOINT_SET}_rust_{EFFECTIVE_COMPUTE_TYPE}_pull.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in sorted(RESULTS_DIR.rglob("*.json")):
        tar.add(p, arcname=str(p.relative_to(RESULTS_DIR)))
    bfcl_dir = RESULTS_DIR / "bfcl_v3"
    if bfcl_dir.is_dir():
        for p in sorted(bfcl_dir.glob("preds_*.jsonl")):
            tar.add(p, arcname=str(p.relative_to(RESULTS_DIR)))
print("Saved Rust external eval bundle ->", bundle_path)
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_rust_external_eval.ipynb"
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
