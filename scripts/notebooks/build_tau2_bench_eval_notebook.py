#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_tau2_bench_eval.ipynb``.

Fair end-to-end ``tau2-bench`` evaluation & efficiency notebook comparing:
1. ``llm_only`` — Unmodified baseline LLM via OpenAI-compatible API
2. ``router_schema`` — SpanCall fast path + LLM fallback on abstention or complex schema
3. ``hybrid_fill_schema`` — SpanCall tool/scalar grounding + plain-JSON partial fill
4. Optional ``router`` / ``hybrid_fill`` policies

How it works:
- Runs an in-process OpenAI-compatible ``/v1/chat/completions`` proxy server
  (``http.server.ThreadingHTTPServer``) backed by ``spancall.agent.router.ToolCallRouter``.
- Points ``tau2 run`` at the local proxy via ``OPENAI_API_BASE``.
- Routes ``--agent-llm openai/spancall::<sc>::<policy>::<llm>`` through SpanCall+LLM
  and passes ``--user-llm openai/passthrough::<user_model>`` straight through to the
  upstream LLM without touching SpanCall or polluting agent efficiency telemetry.
- Reports official ``pass^k`` reliability alongside honest agent efficiency metrics
  (0-token SpanCall hit rate, LLM calls saved, prompt/completion/total tokens saved,
  and wall-clock latency including SpanCall overhead) with paired task-level bootstrap CIs.

Usage::

    python scripts/build_tau2_bench_eval_notebook.py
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
        """# SpanCall × LLM — Fair `tau2-bench` Efficiency & Accuracy Evaluation

End-to-end evaluation on **Sierra's `tau2-bench`** (`retail`, `airline`, `telecom`) comparing a baseline LLM (`llm_only`) against zero-training **SpanCall + LLM** routing policies (`router_schema`, `hybrid_fill_schema`, and optional `router` / `hybrid_fill`) through an **in-process OpenAI-compatible `/v1/chat/completions` proxy**.

### Fairness & Accounting Guarantees
1. **Identical benchmark conditions:** Every policy runs on the exact same `tau2-bench` domain, task IDs, `--num-trials`, `--seed`, `--max-steps`, `--user-llm`, and upstream agent LLM (`temperature=0.0`).
2. **Zero-interference user simulator:** `--user-llm` requests use a `passthrough::` prefix so they go directly to the upstream LLM without touching SpanCall and are excluded from agent token/latency totals.
3. **Unmodified fallback prompts:** Whenever SpanCall abstains or defers (complex schema, duplicate call, high-risk mutating tool, or prose turn), the proxy forwards `tau2-bench`'s **exact `messages` (including system policy prompt & tool history) and `tools`** verbatim to the upstream LLM.
4. **Honest latency & token accounting:**
   - Pure SpanCall hits return `usage = {prompt_tokens: 0, completion_tokens: 0, total_tokens: 0}` so `tau2-bench` and our proxy telemetry both record 0 API tokens.
   - Wall-clock agent latency includes **SpanCall encoder overhead on every turn** (both hits and abstentions), never hiding routing latency.
5. **Deduplicated baseline:** `llm_only` runs once per `(domain, llm)` and is paired against every SpanCall checkpoint on the exact same task IDs using paired bootstrap 95% CIs.
6. **Resumable runs:** Completed runs are saved under `results/tau2_bench_eval/` and automatically skipped on rerun unless `FORCE_RERUN = True`."""
    ),
    _md("## 0. Environment Setup: SpanCall, Optional Rust (`spancall-server`) & `tau2-bench`"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "main"
AUTO_GIT_PULL = True
TAU2_REPO_URL = "https://github.com/sierra-research/tau2-bench.git"
INSTALL_FLASH_ATTN = True
INSTALL_RUST_IF_MISSING = True    # Auto-install rustup/cargo on fresh Colab/Linux runtimes for the Rust backend

# Ensure ~/.cargo/bin is visible when Jupyter inherits a minimal PATH
_cargo_bin_dir = Path.home() / ".cargo" / "bin"
if _cargo_bin_dir.is_dir() and str(_cargo_bin_dir) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_cargo_bin_dir}:{os.environ.get('PATH', '')}"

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

if AUTO_GIT_PULL and (PROJECT_ROOT / ".git").is_dir():
    _pull = subprocess.run(
        ["git", "pull", "--ff-only", "origin", GIT_BRANCH],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if _pull.returncode == 0:
        if _pull.stdout.strip():
            print(f"[git pull] {_pull.stdout.strip()}")
    else:
        _msg = (_pull.stderr or _pull.stdout).strip().splitlines()[-1:] or ["continuing with local files"]
        print(f"[git pull] skipped/warning: {_msg[0]}")

print(f"SpanCall project root: {PROJECT_ROOT}")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "huggingface_hub", "safetensors", "tqdm", "openai", "matplotlib",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"],
        check=False,
    )
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable; falling back cleanly to SDPA")

if shutil.which("cargo") is None and INSTALL_RUST_IF_MISSING:
    print("Installing Rust toolchain via rustup...")
    subprocess.check_call(["sh", "-c", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"])
    if _cargo_bin_dir.is_dir() and str(_cargo_bin_dir) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{_cargo_bin_dir}:{os.environ.get('PATH', '')}"
CARGO_BIN = shutil.which("cargo")

# Install official sierra-research/tau2-bench (clone keeps the benchmark data/ dir)
TAU2_REPO_DIR = PROJECT_ROOT / "external" / "tau2-bench"
if not (TAU2_REPO_DIR / "pyproject.toml").is_file():
    TAU2_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning tau2-bench into {TAU2_REPO_DIR} ...")
    subprocess.check_call(["git", "clone", "--depth", "1", TAU2_REPO_URL, str(TAU2_REPO_DIR)])

if shutil.which("tau2") is None:
    print("Installing tau2-bench ...")
    _res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(TAU2_REPO_DIR)],
        check=False,
    )
    if _res.returncode != 0:
        print("pip install -e failed; retrying with --no-deps + litellm/loguru/rich/typer ...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "litellm", "loguru", "rich", "typer", "toml", "tenacity", "scipy",
        ])
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(TAU2_REPO_DIR),
        ])

TAU2_DATA_DIR = (TAU2_REPO_DIR / "data").resolve()
os.environ["TAU2_DATA_DIR"] = str(TAU2_DATA_DIR)
TAU2_BIN = shutil.which("tau2") or str(Path(sys.executable).parent / "tau2")
print("tau2 binary  :", TAU2_BIN)
print("TAU2_DATA_DIR:", TAU2_DATA_DIR)
print("cargo binary :", CARGO_BIN or "(not installed — Python backend only)")
subprocess.check_call([TAU2_BIN, "--help"], stdout=subprocess.DEVNULL)
print("tau2 CLI verified OK.")

import torch
import transformers
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
)
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
"""
    ),
    _md("## 1. Benchmark, Model, Policy & API Configuration"),
    _code(
        """from getpass import getpass

# --- 1. tau2-bench Evaluation Scope ---
# Domains: "retail", "airline", "telecom"
TAU2_DOMAINS = ["retail", "airline"]
# Set TAU2_NUM_TASKS = None for the full official split, or e.g. 20 for a fast fair benchmark.
TAU2_NUM_TASKS = 20
# Optional explicit task IDs per domain (overrides TAU2_NUM_TASKS when non-empty):
# e.g. {"retail": ["0", "1", "2"], "airline": ["0", "1", "2"]}
TAU2_TASK_IDS = {}
# Number of independent trials per task (use 3 or 4 for pass^k reliability curves; 1 for fast efficiency)
TAU2_NUM_TRIALS = 1
TAU2_SEED = 300
TAU2_MAX_STEPS = 100
# Keep 1-2 for cleanest per-turn latency measurements on a single GPU; proxy is thread-safe if higher.
TAU2_MAX_CONCURRENCY = 2

# --- 2. SpanCall Checkpoints to Evaluate ---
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
    {
        "slug": "v5_modernbert_8k",
        "source": "convoicon/spancall-lean-v5-modernbert-8k",
        "trust_remote_code": False,
        "enabled": False,
    },
    {
        "slug": "v5_ultrabert_32k",
        "source": "convoicon/spancall-lean-v5-ultrabert-32k",
        "trust_remote_code": True,
        "enabled": False,
    },
]

ATTN_IMPLEMENTATION = "auto"
TORCH_DTYPE = (
    "bf16"
    if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    else ("fp16" if torch.cuda.is_available() else "fp32")
)

# --- 2b. SpanCall Inference Backend(s): Python (PyTorch) and/or Rust (Candle spancall-server) ---
# Options: ["python"], ["rust"], or ["python", "rust"] for direct side-by-side comparison.
SPANCALL_BACKENDS = ["python", "rust"]  # Runs both PyTorch (Transformers) and Rust (Candle) side-by-side
RUST_DEVICE = "cuda" if DEVICE == "cuda" else ("metal" if DEVICE == "mps" else "cpu")
RUST_COMPUTE_TYPE = "int8_float16" if DEVICE == "cuda" else ("float16" if DEVICE == "mps" else "int8_float32")
EXPORT_BACKBONE_DTYPE = (
    "int8" if RUST_COMPUTE_TYPE.startswith("int8")
    else ("bf16" if "bfloat16" in RUST_COMPUTE_TYPE else ("fp16" if "float16" in RUST_COMPUTE_TYPE else "fp32"))
)
RUST_DTYPE = TORCH_DTYPE
CARGO_PROFILE = "release"        # "release" | "debug"
CARGO_FEATURES = ""              # "" = auto ("cuda" on CUDA, "metal" on MPS; or "cuda,flash-attn")
EXISTING_RUST_SERVER_URL = ""    # Optional (single-model only): e.g. "http://127.0.0.1:8080"
EXISTING_RUST_UNIX_SOCKET = ""   # Optional (single-model only): e.g. "/tmp/spancall.sock"
CANDLE_BUNDLE_ROOT = Path("results/tau2_bench_eval/candle_bundles")

# --- 3. Upstream Agent LLMs & Fixed User Simulator ---
DEFAULT_BASE_URL = os.environ.get("BASE_URL") or "https://router.huggingface.co/v1"

AGENT_LLM_MODELS = [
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
        "enabled": False,
    },
]

# Fixed user simulator & NL-assertion judge shared across EVERY agent policy (critical for fairness)
USER_SIM_MODEL = "openai/gpt-oss-120b"
USER_SIM_BASE_URL = os.environ.get("USER_LLM_BASE_URL") or DEFAULT_BASE_URL
# tau2-bench's internal NL-assertion evaluator calls a hardcoded OpenAI model (e.g. gpt-5.4-mini-*)
# via OPENAI_API_BASE; the proxy transparently maps those judge calls to JUDGE_MODEL.
JUDGE_MODEL = "Qwen/Qwen4-35B-A3B"

# --- 4. Policies & Multi-Turn Safety Settings ---
# Always include "llm_only" as the fair baseline.
# Options: "llm_only", "router", "router_schema", "hybrid_fill", "hybrid_fill_schema", "prefetch_router"
POLICIES = [
    "llm_only",
    "router_schema",
    "prefetch_router",
    "hybrid_fill_schema",
]

# Policy-safe routing on tau2-bench:
# Mutating tools (cancel/modify/book/exchange/return/refund/transfer/etc.) often require
# explicit user confirmation or policy checks in tau2-bench. When True, those tools are
# tagged risk_tier="high" so SpanCall defers them to the LLM while accelerating read-only lookups.
SKIP_HIGH_RISK_TOOLS = True
# Fire SpanCall ONLY on fresh `role="user"` turns (False prevents post-tool spam loops where
# SpanCall keeps re-firing on the same user utterance after a tool result is returned).
ALLOW_SPANCALL_AFTER_TOOL = False
# Domain-agnostic identifier sanity gate: reject SpanCall hits where an identifier param
# (*_id, *_code, *_number, zip, email) captures multi-word prose / sentence fragments.
ENFORCE_ID_SANITY_GATE = True
# Optional stricter joint-margin threshold for conversational multi-turn precision
# (None uses checkpoint default ~0.02; 0.05 trims noisy false hits on long utterances).
SPANCALL_MIN_MARGIN_OVERRIDE = 0.05
HYBRID_FILL_OPTIONAL = False
MAX_PREFETCH = 2   # max parallel read-only scalar tool calls emitted per turn for prefetch_router

LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 10000
LLM_TIMEOUT = 120.0
BOOTSTRAP_N = 5000
FORCE_RERUN = False
# Set True to re-run all SpanCall combine policies while reusing existing `llm_only` baselines.
FORCE_RERUN_COMBINE_ONLY = False

RESULTS_DIR = Path("results/tau2_bench_eval")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load .env if present (local runs)
_env_file = Path(".env")
if _env_file.is_file():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# Resolve credentials separately:
#   1) HF_TOKEN           -> Hugging Face Hub checkpoint downloads ONLY (private/gated repos)
#   2) HF_INFERENCE_TOKEN -> Upstream LLM inference API ONLY (never mixed with HF_TOKEN)
def _colab_secret(name: str) -> str:
    try:
        from google.colab import userdata  # type: ignore
        return (userdata.get(name) or "").strip()
    except Exception:
        return ""


HF_TOKEN = (
    os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    or _colab_secret("HF_TOKEN")
    or ""
).strip() or None
if not HF_TOKEN:
    HF_TOKEN = getpass("Enter HF_TOKEN for Hugging Face Hub downloads (Enter to skip for public repos): ").strip() or None
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

HF_INFERENCE_TOKEN = (
    os.environ.get("HF_INFERENCE_TOKEN")
    or os.environ.get("API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or _colab_secret("HF_INFERENCE_TOKEN")
    or _colab_secret("API_KEY")
    or _colab_secret("OPENAI_API_KEY")
    or ""
).strip() or None
if not HF_INFERENCE_TOKEN:
    HF_INFERENCE_TOKEN = getpass("Enter HF_INFERENCE_TOKEN (or API_KEY / OPENAI_API_KEY) for upstream LLM inference: ").strip() or None
if not HF_INFERENCE_TOKEN:
    raise RuntimeError("HF_INFERENCE_TOKEN (or API_KEY / OPENAI_API_KEY) is required for upstream LLM calls.")

API_KEY = HF_INFERENCE_TOKEN
USER_SIM_API_KEY = (
    os.environ.get("USER_LLM_API_KEY")
    or _colab_secret("USER_LLM_API_KEY")
    or HF_INFERENCE_TOKEN
)

enabled_spancall = [m for m in SPANCALL_MODELS if m.get("enabled")]
enabled_llms = [m for m in AGENT_LLM_MODELS if m.get("enabled")]
assert enabled_llms, "Enable at least one model in AGENT_LLM_MODELS."
assert enabled_spancall or POLICIES == ["llm_only"], "Enable at least one SpanCall model for combine policies."
assert all(b in ("python", "rust") for b in SPANCALL_BACKENDS), f"Invalid SPANCALL_BACKENDS: {SPANCALL_BACKENDS}"
if "rust" in SPANCALL_BACKENDS and len(enabled_spancall) > 1 and (EXISTING_RUST_SERVER_URL or EXISTING_RUST_UNIX_SOCKET):
    raise ValueError("EXISTING_RUST_SERVER_URL / EXISTING_RUST_UNIX_SOCKET can only be used with a single enabled SpanCall model.")

print(f"Domains         : {TAU2_DOMAINS} (num_tasks={TAU2_NUM_TASKS}, trials={TAU2_NUM_TRIALS}, seed={TAU2_SEED})")
print(f"SpanCall models : {[m['slug'] for m in enabled_spancall]} | backends={SPANCALL_BACKENDS}")
print(f"Agent LLMs      : {[m['slug'] for m in enabled_llms]}")
print(f"User Sim LLM    : {USER_SIM_MODEL} @ {USER_SIM_BASE_URL}")
print(f"Judge LLM       : {JUDGE_MODEL} @ {USER_SIM_BASE_URL}")
print(f"Policies        : {POLICIES} (skip_high_risk={SKIP_HIGH_RISK_TOOLS}, after_tool={ALLOW_SPANCALL_AFTER_TOOL})")
print(f"Credentials     : HF_TOKEN={'set' if HF_TOKEN else 'unset'} | HF_INFERENCE_TOKEN={'set' if HF_INFERENCE_TOKEN else 'unset'}")
print(f"Results dir     : {RESULTS_DIR.resolve()}")
"""
    ),
    _md(
        "## 2. Load SpanCall Resolvers (Python PyTorch and/or Rust Candle `spancall-server`) & Warm Up"
    ),
    _code(
        """import atexit
import gc
import json
import socket
import time
from spancall.data.schema import ParameterSchema, ToolDefinition
from spancall.hub import _resolve_file, load_resolver
from spancall.infer.export import export_candle_bundle
from spancall.infer.remote import RemoteModelClient, RemoteResolver

RESOLVERS = {}          # key: f"{slug}__{backend}" -> BaseResolver (LeanResolver or RemoteResolver)
RUST_SERVER_PROCS = []  # managed spancall-server subprocesses cleaned up at exit


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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


def _build_rust_server_bin() -> Path:
    if not CARGO_BIN:
        raise RuntimeError(
            "`cargo` is required for the Rust backend. Set INSTALL_RUST_IF_MISSING=True in Cell 0 "
            "or provide EXISTING_RUST_SERVER_URL / EXISTING_RUST_UNIX_SOCKET."
        )
    features = _infer_cargo_features(RUST_DEVICE, CARGO_FEATURES)
    build_cmd = [CARGO_BIN, "build", "-p", "spancall-server"]
    if CARGO_PROFILE == "release":
        build_cmd.append("--release")
    if features:
        build_cmd.extend(["--features", features])
    print("Building Rust spancall-server:", " ".join(build_cmd))
    subprocess.check_call(build_cmd, cwd=str(PROJECT_ROOT / "rust"))
    target_sub = "release" if CARGO_PROFILE == "release" else "debug"
    return PROJECT_ROOT / "rust" / "target" / target_sub / "spancall-server"


def _spawn_rust_server(server_bin: Path, bundle_dir: Path, port: int, startup_timeout_s: float = 60.0) -> str:
    cmd = [
        str(server_bin),
        "--model-dir", str(bundle_dir),
        "--device", RUST_DEVICE,
        "--compute-type", RUST_COMPUTE_TYPE,
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    RUST_SERVER_PROCS.append(proc)
    base_url = f"http://127.0.0.1:{port}"
    client = RemoteModelClient(base_url=base_url, timeout_s=2.0)
    deadline = time.monotonic() + startup_timeout_s
    last_err = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            _out, err = proc.communicate(timeout=2.0)
            raise RuntimeError(f"spancall-server exited early (code {rc}):\\n{err.strip()}")
        try:
            if client.health().get("model_loaded"):
                return base_url
        except Exception as exc:
            last_err = exc
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for spancall-server at {base_url} (last error: {last_err})")


_warmup_tool = ToolDefinition(
    name="get_order_details",
    description="Get details for an order by order ID.",
    parameters=[
        ParameterSchema(name="order_id", description="The order ID", param_type="string", required=True),
    ],
)

RUST_SERVER_BIN = None
if "rust" in SPANCALL_BACKENDS and not EXISTING_RUST_SERVER_URL and not EXISTING_RUST_UNIX_SOCKET:
    RUST_SERVER_BIN = _build_rust_server_bin()
    print(f"Rust spancall-server binary ready: {RUST_SERVER_BIN}")

for sc_cfg in enabled_spancall:
    slug = sc_cfg["slug"]
    need_py = "python" in SPANCALL_BACKENDS
    need_rust = "rust" in SPANCALL_BACKENDS
    bundle_dir = CANDLE_BUNDLE_ROOT / f"{slug}_{EXPORT_BACKBONE_DTYPE}"
    bundle_ready = (bundle_dir / "model.safetensors").is_file() and (bundle_dir / "resolve_config.json").is_file()

    py_resolver = None
    rc_dict = None
    min_joint_margin = None
    collapse_guard = True
    prevent_param_collapse = True

    if bundle_ready:
        try:
            rc_dict = json.loads((bundle_dir / "resolve_config.json").read_text(encoding="utf-8"))
            min_joint_margin = rc_dict.get("min_joint_margin")
            collapse_guard = bool(rc_dict.get("collapse_guard", True))
            prevent_param_collapse = bool(rc_dict.get("prevent_param_collapse", True))
        except Exception:
            rc_dict = None

    if need_py or (need_rust and not EXISTING_RUST_SERVER_URL and not EXISTING_RUST_UNIX_SOCKET and not bundle_ready):
        print(f"Loading Python SpanCall resolver: {slug} ({sc_cfg['source']}) ...")
        t0 = time.perf_counter()
        if rc_dict is None:
            try:
                _rc_path = _resolve_file(sc_cfg["source"], "resolve_config.json", HF_TOKEN)
                rc_dict = json.loads(Path(_rc_path).read_text(encoding="utf-8"))
            except Exception:
                rc_dict = None
        py_resolver = load_resolver(
            sc_cfg["source"],
            device=DEVICE if need_py else "cpu",
            token=HF_TOKEN,
            attn_implementation=ATTN_IMPLEMENTATION,
            torch_dtype=TORCH_DTYPE if need_py else "fp32",
            trust_remote_code=bool(sc_cfg.get("trust_remote_code", False)),
        )
        min_joint_margin = (
            float(SPANCALL_MIN_MARGIN_OVERRIDE)
            if SPANCALL_MIN_MARGIN_OVERRIDE is not None
            else getattr(py_resolver, "min_joint_margin", None)
        )
        if SPANCALL_MIN_MARGIN_OVERRIDE is not None and hasattr(py_resolver, "min_joint_margin"):
            py_resolver.min_joint_margin = float(SPANCALL_MIN_MARGIN_OVERRIDE)
        collapse_guard = bool(getattr(py_resolver, "collapse_guard", True))
        prevent_param_collapse = bool(getattr(py_resolver, "prevent_param_collapse", True))
        if need_py:
            _ = py_resolver.try_resolve_candidates([_warmup_tool], "Can you check order #W1234567?")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            RESOLVERS[f"{slug}__python"] = py_resolver
            print(f"  Loaded & warmed up {slug}__python in {time.perf_counter() - t0:.1f}s")

    if need_rust:
        if EXISTING_RUST_SERVER_URL or EXISTING_RUST_UNIX_SOCKET:
            rust_url = EXISTING_RUST_SERVER_URL or None
            rust_sock = EXISTING_RUST_UNIX_SOCKET or None
            print(f"Connecting to existing Rust spancall-server: url={rust_url!r} sock={rust_sock!r}")
        else:
            if not bundle_ready:
                assert py_resolver is not None
                print(f"Exporting Candle bundle for {slug} -> {bundle_dir} ...")
                export_candle_bundle(
                    py_resolver.model,
                    py_resolver.tokenizer,
                    bundle_dir,
                    resolve_config=rc_dict,
                    backbone_dtype=EXPORT_BACKBONE_DTYPE,
                )
            if not need_py and py_resolver is not None:
                del py_resolver
                py_resolver = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            rust_port = _find_free_port()
            t0 = time.perf_counter()
            assert RUST_SERVER_BIN is not None
            rust_url = _spawn_rust_server(RUST_SERVER_BIN, bundle_dir, port=rust_port)
            rust_sock = None
            print(f"  Spawned Rust spancall-server for {slug} at {rust_url} in {time.perf_counter() - t0:.1f}s")

        rust_resolver = RemoteResolver(
            base_url=rust_url,
            unix_socket=rust_sock,
            resolve_mode=str((rc_dict or {}).get("resolve_mode", "two_step")),
            min_joint_margin=(
                float(SPANCALL_MIN_MARGIN_OVERRIDE)
                if SPANCALL_MIN_MARGIN_OVERRIDE is not None
                else min_joint_margin
            ),
            collapse_guard=collapse_guard,
            prevent_param_collapse=prevent_param_collapse,
        )
        _ = rust_resolver.try_resolve_candidates([_warmup_tool], "Can you check order #W1234567?")
        RESOLVERS[f"{slug}__rust"] = rust_resolver
        print(f"  Warmed up {slug}__rust (RemoteResolver -> Candle spancall-server)")

print("Active resolvers:", list(RESOLVERS.keys()))
"""
    ),
    _md(
        """## 3. In-Process OpenAI-Compatible `/v1/chat/completions` Proxy

This lightweight `ThreadingHTTPServer` wraps `ToolCallRouter` so `tau2-bench` (via LiteLLM) can talk to SpanCall + LLM as a standard OpenAI endpoint:
- **`spancall::<sc_slug>::<policy>::<llm_slug>`** → routes through `ToolCallRouter` (`llm_only`, `router`, `router_schema`, `hybrid_fill`, `hybrid_fill_schema`), returning `usage = 0` on SpanCall hits and full upstream responses on LLM fallback.
- **`passthrough::<model>`** → forwards directly to the user simulator LLM without touching SpanCall.
- Every request appends a structured telemetry record to the active run's JSONL file."""
    ),
    _code(
        """import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from spancall.agent.backends.base import BaseLLMBackend
from spancall.agent.backends.litellm_adapter import _tool_definitions_to_openai
from spancall.agent.backends.openai_adapter import OpenAIAPIBackend
from spancall.agent.context import latest_user_utterance, rows_from_messages, select_recent_context
from spancall.agent.router import RouterMode, ToolCallRouter, _canonical_call_key
from spancall.combine import coerce_tools


_ID_PARAM_EXACT = frozenset({"id", "zip", "zipcode", "zip_code", "email", "email_address"})
_ID_PARAM_SUFFIXES = ("_id", "_code", "_number", "_num")


def _invalid_id_param_reason(payload: Optional[Dict[str, Any]]) -> Optional[str]:
    \"\"\"Domain-agnostic check: reject multi-word prose / sentence fragments in identifier params.\"\"\"
    if not isinstance(payload, dict):
        return None
    for k, v in payload.items():
        if not isinstance(v, str):
            continue
        kl = str(k).lower()
        if kl in _ID_PARAM_EXACT or kl.endswith(_ID_PARAM_SUFFIXES):
            s = v.strip()
            if not s or any(ch.isspace() for ch in s) or any(p in s for p in (". ", "? ", "! ", ", ")):
                return f"id_param_invalid:{k}"
            if len(s) > 64:
                return f"id_param_too_long:{k}"
    return None


def _is_short_confirmation_utterance(text: str) -> bool:
    \"\"\"Skip SpanCall on brief confirmation/closing turns (e.g. 'Yes, go ahead', 'Thanks!').\"\"\"
    s = (text or "").strip()
    if not s:
        return True
    if any(ch.isdigit() for ch in s) or "@" in s or "#" in s:
        return False
    words = re.findall(r"[A-Za-z']+", s)
    return len(words) <= 4


class _TimedLockedResolver:
    \"\"\"Thin wrapper that times SpanCall inference, locks local PyTorch GPU calls,
    and applies the domain-agnostic identifier sanity gate.\"\"\"

    def __init__(self, inner: Any, lock: Optional[threading.Lock]) -> None:
        self._inner = inner
        self._lock = lock
        self.total_ms = 0.0
        self.calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def try_resolve_candidates(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        if self._lock is not None:
            with self._lock:
                res = self._inner.try_resolve_candidates(*args, **kwargs)
        else:
            res = self._inner.try_resolve_candidates(*args, **kwargs)
        self.total_ms += (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        if ENFORCE_ID_SANITY_GATE and getattr(res, "hit", False):
            bad = _invalid_id_param_reason(getattr(res, "payload", None))
            if bad is not None:
                try:
                    res.hit = False
                    res.status = "abstain"
                    res.abstain_reason = bad
                except Exception:
                    pass
        return res


class _RequestLLMBackend(BaseLLMBackend):
    \"\"\"Per-request LLM backend preserving exact raw JSON schemas & parallel tool calls.

    Accumulates prompt/completion tokens and latency across ALL upstream calls made
    during a turn (including e.g. a failed hybrid-fill call followed by a full fallback)
    so efficiency accounting is 100% honest with zero hidden tokens.
    \"\"\"

    def __init__(
        self,
        proxy_state: Any,
        client: OpenAI,
        upstream_model: str,
        raw_body: Dict[str, Any],
        full_tool_count: int,
    ) -> None:
        self._state = proxy_state
        self._client = client
        self._upstream_model = upstream_model
        self._raw_body = raw_body
        self._full_tool_count = full_tool_count
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_ms = 0.0
        self.llm_calls = 0
        self.last_raw_response: Optional[Dict[str, Any]] = None

    def generate_tool_call(
        self,
        messages: List[Dict[str, Any]],
        tools: List[ToolDefinition],
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        req_body = dict(self._raw_body)
        req_body["messages"] = messages
        req_body["temperature"] = self._raw_body.get("temperature", temperature)
        # Preserve exact unmodified raw JSON schemas on full fallback (zero schema loss);
        # only convert restricted ToolDefinitions on hybrid-fill partial-parameter calls.
        if len(tools) == self._full_tool_count and self._raw_body.get("tools"):
            req_body["tools"] = self._raw_body["tools"]
        elif tools:
            req_body["tools"] = _tool_definitions_to_openai(tools)
            req_body["tool_choice"] = "auto"
        else:
            req_body.pop("tools", None)
            req_body.pop("tool_choice", None)

        out, latency_ms = self._state._raw_upstream_call(self._client, self._upstream_model, req_body)
        usage = out.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.llm_ms += latency_ms
        self.llm_calls += 1
        self.last_raw_response = out

        msg = out["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return {
                "tool_name": None,
                "arguments": None,
                "text": msg.get("content") or "",
                "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok},
                "latency_ms": latency_ms,
            }
        tc0 = tcs[0]
        fn0 = tc0.get("function") or {}
        raw_args = fn0.get("arguments", "{}")
        try:
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
        except Exception:
            args_dict = {}
        return {
            "tool_name": fn0.get("name"),
            "arguments": args_dict,
            "call_id": tc0.get("id"),
            "text": msg.get("content") or "",
            "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok},
            "latency_ms": latency_ms,
        }

    def generate_response(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
    ) -> str:
        res = self.generate_tool_call(messages, tools=[], temperature=temperature)
        return str(res.get("text") or "")

_HIGH_RISK_PREFIXES = (
    "cancel_", "modify_", "update_", "exchange_", "return_", "book_",
    "transfer_", "refund_", "delete_", "remove_", "create_", "send_",
    "set_", "toggle_", "enable_", "disable_", "reset_", "reboot_",
    "suspend_", "resume_", "pay_", "charge_", "apply_", "change_",
)


def _infer_risk_tier(tool_name: str, description: str = "") -> str:
    low = tool_name.lower()
    if low.startswith(_HIGH_RISK_PREFIXES):
        return "high"
    if "transfer" in low and "human" in low:
        return "high"
    return "low"


def _extract_executed_calls(messages: List[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    executed: Set[Tuple[str, str]] = set()
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if name:
                executed.add(_canonical_call_key(name, args))
    return executed


def _build_chat_completion_response(
    *,
    model: str,
    content: Optional[str],
    tool_calls: Optional[List[Dict[str, Any]]],
    prompt_tokens: int,
    completion_tokens: int,
    resp_id: Optional[str] = None,
) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": content}
    finish_reason = "stop"
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return {
        "id": resp_id or f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        },
    }


def _strip_openai_prefix(model_name: str) -> str:
    return model_name[len("openai/"):] if model_name.startswith("openai/") else model_name


class SpanCallOpenAIProxyState:
    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.active_log_path: Optional[Path] = None
        self.active_run_meta: Dict[str, Any] = {}
        self.llm_configs: Dict[str, Dict[str, Any]] = {m["slug"]: m for m in enabled_llms}
        self.raw_clients: Dict[str, OpenAI] = {
            m["slug"]: OpenAI(base_url=m["base_url"], api_key=API_KEY, timeout=LLM_TIMEOUT)
            for m in enabled_llms
        }
        self.user_client = OpenAI(
            base_url=USER_SIM_BASE_URL,
            api_key=USER_SIM_API_KEY,
            timeout=LLM_TIMEOUT,
        )

    def set_run(self, log_path: Optional[Path], meta: Optional[Dict[str, Any]] = None) -> None:
        with self.log_lock:
            self.active_log_path = log_path
            self.active_run_meta = dict(meta or {})

    def log_event(self, record: Dict[str, Any]) -> None:
        with self.log_lock:
            path = self.active_log_path
            if path is None:
                return
            payload = dict(self.active_run_meta)
            payload.update(record)
            payload["ts"] = time.time()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\\n")

    def _raw_upstream_call(
        self,
        client: OpenAI,
        upstream_model: str,
        body: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], float]:
        kwargs: Dict[str, Any] = {
            "model": upstream_model,
            "messages": body.get("messages") or [],
            "temperature": body.get("temperature", LLM_TEMPERATURE),
        }
        if body.get("max_tokens") is not None:
            kwargs["max_tokens"] = int(body["max_tokens"])
        elif LLM_MAX_TOKENS is not None:
            kwargs["max_tokens"] = int(LLM_MAX_TOKENS)
        if body.get("tools"):
            kwargs["tools"] = body["tools"]
            if body.get("tool_choice") is not None:
                kwargs["tool_choice"] = body["tool_choice"]
        t0 = time.perf_counter()
        resp = client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        msg = resp.choices[0].message
        usage_obj = getattr(resp, "usage", None)
        p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        raw_tcs = getattr(msg, "tool_calls", None) or []
        tcs_out: Optional[List[Dict[str, Any]]] = None
        if raw_tcs:
            tcs_out = []
            for tc in raw_tcs:
                fn = getattr(tc, "function", None)
                args_val = getattr(fn, "arguments", "{}") if fn is not None else "{}"
                if not isinstance(args_val, str):
                    args_val = json.dumps(args_val or {}, ensure_ascii=False)
                tcs_out.append({
                    "id": getattr(tc, "id", None) or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": getattr(fn, "name", "") if fn is not None else "",
                        "arguments": args_val,
                    },
                })
        out = _build_chat_completion_response(
            model=body.get("model", upstream_model),
            content=getattr(msg, "content", None),
            tool_calls=tcs_out,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            resp_id=getattr(resp, "id", None),
        )
        return out, latency_ms

    def handle_chat_completions(self, body: Dict[str, Any]) -> Dict[str, Any]:
        req_model = _strip_openai_prefix(str(body.get("model") or ""))
        messages: List[Dict[str, Any]] = list(body.get("messages") or [])
        raw_tools: List[Dict[str, Any]] = list(body.get("tools") or [])
        last_role = str(messages[-1].get("role", "")) if messages else ""

        # --- 1. User simulator & tau2 internal NL-assertion judge passthrough ---
        if not req_model.startswith("spancall::"):
            if req_model == "usersim":
                upstream_model = USER_SIM_MODEL
                ev_role = "user_sim"
            elif req_model.startswith("passthrough::"):
                upstream_model = req_model[len("passthrough::"):]
                ev_role = "user_sim"
            else:
                # tau2's internal NL-assertion evaluator (e.g. gpt-5.4-mini-*) hits OPENAI_API_BASE;
                # route it to JUDGE_MODEL so non-OpenAI endpoints (like HF Inference) succeed cleanly.
                upstream_model = JUDGE_MODEL
                ev_role = "tau2_judge"
            out, llm_ms = self._raw_upstream_call(self.user_client, upstream_model, body)
            usage = out.get("usage") or {}
            self.log_event({
                "role": ev_role,
                "requested_model": req_model,
                "model": upstream_model,
                "source": ev_role,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "total_ms": round(llm_ms, 2),
                "num_messages": len(messages),
                "last_role": last_role,
            })
            return out

        # --- 2. Parse agent routing spec: spancall::<sc_slug>::<policy>::<llm_slug> ---
        parts = req_model.split("::")
        if len(parts) != 4:
            raise ValueError(f"Expected model format spancall::<sc_slug>::<policy>::<llm_slug>, got {req_model!r}")
        _, sc_slug, policy_name, llm_slug = parts
        mode = RouterMode(policy_name)
        llm_cfg = self.llm_configs[llm_slug]
        t_start = time.perf_counter()

        # Pure LLM baseline, no tools, post-tool turn (when disabled), or short confirmation/closing turn
        latest_utt_preview = latest_user_utterance(messages)
        short_confirm = (last_role == "user" and _is_short_confirmation_utterance(latest_utt_preview))
        skip_spancall = (
            mode == RouterMode.LLM_ONLY
            or not raw_tools
            or (not ALLOW_SPANCALL_AFTER_TOOL and last_role == "tool")
            or short_confirm
        )
        if skip_spancall:
            out, llm_ms = self._raw_upstream_call(self.raw_clients[llm_slug], llm_cfg["model"], body)
            usage = out.get("usage") or {}
            tcs = (out["choices"][0]["message"].get("tool_calls") or [])
            skip_reason = (
                None if mode == RouterMode.LLM_ONLY
                else ("no_tools" if not raw_tools else ("post_tool_turn" if last_role == "tool" else "short_confirmation"))
            )
            self.log_event({
                "role": "agent",
                "spancall_slug": sc_slug,
                "policy": policy_name,
                "llm_slug": llm_slug,
                "source": "llm",
                "decision": "llm_only" if mode == RouterMode.LLM_ONLY else "skip_spancall",
                "spancall_hit": False,
                "tool_name": tcs[0]["function"]["name"] if tcs else None,
                "gate_reason": skip_reason,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "spancall_ms": 0.0,
                "llm_ms": round(llm_ms, 2),
                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "num_messages": len(messages),
                "last_role": last_role,
            })
            return out

        # --- 3. Build ToolDefinitions + multi-turn context for ToolCallRouter ---
        tool_defs = coerce_tools(raw_tools)
        if SKIP_HIGH_RISK_TOOLS:
            for td in tool_defs:
                td.risk_tier = _infer_risk_tier(td.name, td.description)

        utterance = latest_user_utterance(messages)
        executed_calls = _extract_executed_calls(messages)
        ctx_rows = rows_from_messages(messages, exclude_last_user=True)
        selected_ctx, _ctx_stats = select_recent_context(
            ctx_rows,
            tools=tool_defs,
            k_recent=32,
            context_budget_tokens=4096,
        )

        raw_resolver = RESOLVERS[sc_slug]
        # Lock only local PyTorch GPU forward passes; Rust spancall-server is HTTP-isolated.
        use_lock = None if isinstance(raw_resolver, RemoteResolver) else self.gpu_lock
        timed_resolver = _TimedLockedResolver(raw_resolver, lock=use_lock)
        req_backend = _RequestLLMBackend(
            proxy_state=self,
            client=self.raw_clients[llm_slug],
            upstream_model=llm_cfg["model"],
            raw_body=body,
            full_tool_count=len(tool_defs),
        )
        router = ToolCallRouter(
            resolver=timed_resolver,
            llm_backend=req_backend,
            mode=mode,
            hybrid_fill_optional=HYBRID_FILL_OPTIONAL,
            skip_risk_tiers=("high",) if SKIP_HIGH_RISK_TOOLS else (),
            pre_h1_mask=False,
            max_prefetch=MAX_PREFETCH,
        )

        # --- 3b. PREFETCH_ROUTER: emit up to MAX_PREFETCH read-only scalar calls in one 0-token turn ---
        if mode == RouterMode.PREFETCH_ROUTER:
            prefetch_hits = router.prefetch_read_only_calls(
                utterance=utterance,
                available_tools=tool_defs,
                session_context=selected_ctx,
                executed_calls=executed_calls,
                max_prefetch=MAX_PREFETCH,
            )
            if prefetch_hits:
                tcs_out = []
                hit_names = []
                for hit_res, _hit_trace in prefetch_hits:
                    tname = str(hit_res["tool_name"])
                    hit_names.append(tname)
                    tcs_out.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": json.dumps(hit_res.get("arguments") or {}, ensure_ascii=False, sort_keys=True),
                        },
                    })
                out = _build_chat_completion_response(
                    model=req_model,
                    content=None,
                    tool_calls=tcs_out,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                total_ms = (time.perf_counter() - t_start) * 1000.0
                self.log_event({
                    "role": "agent",
                    "spancall_slug": sc_slug,
                    "policy": policy_name,
                    "llm_slug": llm_slug,
                    "source": "spancall",
                    "decision": "spancall_prefetch",
                    "spancall_hit": True,
                    "hybrid_fill": False,
                    "llm_calls": 0,
                    "num_prefetched": len(tcs_out),
                    "tool_name": ",".join(hit_names),
                    "gate_reason": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "spancall_ms": round(timed_resolver.total_ms, 2),
                    "llm_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                    "num_messages": len(messages),
                    "last_role": last_role,
                })
                return out

            # No grounded read-only prefetch hits -> unmodified upstream LLM fallback
            out, llm_ms = self._raw_upstream_call(self.raw_clients[llm_slug], llm_cfg["model"], body)
            out["model"] = req_model
            usage = out.get("usage") or {}
            tcs = (out["choices"][0]["message"].get("tool_calls") or [])
            total_ms = (time.perf_counter() - t_start) * 1000.0
            self.log_event({
                "role": "agent",
                "spancall_slug": sc_slug,
                "policy": policy_name,
                "llm_slug": llm_slug,
                "source": "llm",
                "decision": "llm_fallback",
                "spancall_hit": False,
                "hybrid_fill": False,
                "llm_calls": 1,
                "num_prefetched": 0,
                "tool_name": tcs[0]["function"]["name"] if tcs else None,
                "gate_reason": "no_prefetch_hit",
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "spancall_ms": round(timed_resolver.total_ms, 2),
                "llm_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
                "num_messages": len(messages),
                "last_role": last_role,
            })
            return out

        result, trace = router.route_turn(
            utterance=utterance,
            messages=messages,
            available_tools=tool_defs,
            session_context=selected_ctx,
            executed_calls=executed_calls,
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        spancall_ms = timed_resolver.total_ms
        llm_ms = req_backend.llm_ms
        p_tok = req_backend.prompt_tokens
        c_tok = req_backend.completion_tokens
        decision = str(getattr(getattr(trace, "decision", None), "value", getattr(trace, "decision", "unknown")))
        feats = dict(getattr(trace, "spancall_features", None) or {})
        gate_reason = feats.get("router_gate_reason") or feats.get("spancall_abstain_reason")

        is_spancall_hit = bool(result.get("spancall"))
        is_hybrid_fill = bool(result.get("hybrid_fill"))
        if is_spancall_hit and not is_hybrid_fill:
            source = "spancall"
        elif is_hybrid_fill:
            source = "spancall+llm_fill"
        else:
            source = "llm"

        tool_name = result.get("tool_name")
        if source == "llm" and req_backend.last_raw_response is not None:
            # Preserve exact upstream response (including parallel tool_calls & content)
            out = dict(req_backend.last_raw_response)
            out["model"] = req_model
            out["usage"] = {
                "prompt_tokens": int(p_tok),
                "completion_tokens": int(c_tok),
                "total_tokens": int(p_tok) + int(c_tok),
            }
        elif result.get("hit") and tool_name:
            args_dict = result.get("arguments") or {}
            tc_id = result.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"
            tcs_out = [{
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": str(tool_name),
                    "arguments": json.dumps(args_dict, ensure_ascii=False, sort_keys=True),
                },
            }]
            out = _build_chat_completion_response(
                model=req_model,
                content=None,
                tool_calls=tcs_out,
                prompt_tokens=0 if source == "spancall" else p_tok,
                completion_tokens=0 if source == "spancall" else c_tok,
            )
        else:
            out = _build_chat_completion_response(
                model=req_model,
                content=str(result.get("text") or ""),
                tool_calls=None,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )

        self.log_event({
            "role": "agent",
            "spancall_slug": sc_slug,
            "policy": policy_name,
            "llm_slug": llm_slug,
            "source": source,
            "decision": decision,
            "spancall_hit": bool(source == "spancall"),
            "hybrid_fill": bool(is_hybrid_fill),
            "llm_calls": int(req_backend.llm_calls),
            "tool_name": tool_name,
            "gate_reason": gate_reason,
            "prompt_tokens": int(out["usage"]["prompt_tokens"]),
            "completion_tokens": int(out["usage"]["completion_tokens"]),
            "total_tokens": int(out["usage"]["total_tokens"]),
            "spancall_ms": round(spancall_ms, 2),
            "llm_ms": round(llm_ms, 2),
            "total_ms": round(total_ms, 2),
            "num_messages": len(messages),
            "last_role": last_role,
        })
        return out


    def handle_responses(self, body: Dict[str, Any]) -> Dict[str, Any]:
        \"\"\"OpenAI Responses API (/v1/responses) compatibility shim over handle_chat_completions.\"\"\"
        messages: List[Dict[str, Any]] = []
        if body.get("instructions"):
            messages.append({"role": "system", "content": str(body["instructions"])})
        raw_input = body.get("input")
        if isinstance(raw_input, str):
            messages.append({"role": "user", "content": raw_input})
        elif isinstance(raw_input, list):
            for item in raw_input:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "function_call":
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": str(item.get("name") or ""),
                                "arguments": item.get("arguments") if isinstance(item.get("arguments"), str) else json.dumps(item.get("arguments") or {}),
                            },
                        }],
                    })
                elif itype == "function_call_output":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "content": item.get("output") if isinstance(item.get("output"), str) else json.dumps(item.get("output") or ""),
                    })
                else:
                    role = item.get("role") or "user"
                    content = item.get("content")
                    if isinstance(content, list):
                        parts = [
                            str(p.get("text") or "")
                            for p in content
                            if isinstance(p, dict) and p.get("text") is not None
                        ]
                        content = "\\n".join(parts)
                    messages.append({"role": role, "content": content})

        chat_tools: List[Dict[str, Any]] = []
        for t in (body.get("tools") or []):
            if not isinstance(t, dict):
                continue
            if "function" in t:
                chat_tools.append(t)
            elif t.get("type") == "function":
                chat_tools.append({
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                })

        chat_body: Dict[str, Any] = {
            "model": body.get("model"),
            "messages": messages,
            "temperature": body.get("temperature", LLM_TEMPERATURE),
        }
        if body.get("max_output_tokens") is not None:
            chat_body["max_tokens"] = int(body["max_output_tokens"])
        if chat_tools:
            chat_body["tools"] = chat_tools
            if body.get("tool_choice") is not None:
                chat_body["tool_choice"] = body["tool_choice"]

        chat_resp = self.handle_chat_completions(chat_body)
        msg = chat_resp["choices"][0]["message"]
        usage = chat_resp.get("usage") or {}
        output_items: List[Dict[str, Any]] = []
        if msg.get("content"):
            output_items.append({
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": str(msg["content"]), "annotations": []}],
            })
        for tc in (msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            output_items.append({
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "name": str(fn.get("name") or ""),
                "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}),
            })
        return {
            "id": f"resp_{uuid.uuid4().hex[:16]}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": chat_resp.get("model", body.get("model")),
            "output": output_items,
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
        }


PROXY_STATE = SpanCallOpenAIProxyState()


class _ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # suppress per-request stderr noise

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            self._send_json(200, {"status": "ok", "object": "list", "data": []})
            return
        self._send_json(404, {"error": f"Unknown path: {self.path}"})

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0].rstrip("/")
        if not (clean_path.endswith("/chat/completions") or clean_path.endswith("/responses")):
            self._send_json(404, {"error": f"Unsupported endpoint: {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if clean_path.endswith("/responses"):
                resp = PROXY_STATE.handle_responses(body)
            else:
                resp = PROXY_STATE.handle_chat_completions(body)
            self._send_json(200, resp)
        except Exception as exc:
            self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "proxy_error"}})


PROXY_SERVER = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
PROXY_PORT = PROXY_SERVER.server_address[1]
PROXY_BASE_URL = f"http://127.0.0.1:{PROXY_PORT}/v1"
PROXY_THREAD = threading.Thread(target=PROXY_SERVER.serve_forever, daemon=True)
PROXY_THREAD.start()
print(f"SpanCall OpenAI-compatible proxy listening at {PROXY_BASE_URL}")
"""
    ),
    _md("## 4. Proxy Smoke Test (Verify 0-Token Hit, Duplicate Guard & Fallback)"),
    _code(
        """_smoke_client = OpenAI(base_url=PROXY_BASE_URL, api_key="spancall-local-proxy", timeout=LLM_TIMEOUT)
_sc_keys = list(RESOLVERS.keys())
_llm_slug0 = enabled_llms[0]["slug"]

_smoke_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": "Get details of an order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID such as #W1234567"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_pending_order",
            "description": "Cancel a pending order after explicit user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID"},
                    "reason": {"type": "string", "description": "Cancellation reason"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]

for _sc_key in _sc_keys:
    _r1 = _smoke_client.chat.completions.create(
        model=f"spancall::{_sc_key}::router_schema::{_llm_slug0}",
        messages=[
            {"role": "system", "content": "You are a helpful retail agent."},
            {"role": "user", "content": "Please check the status of order #W8842109."},
        ],
        tools=_smoke_tools,
        temperature=0.0,
    )
    print(f"[{_sc_key}] Turn 1 (router_schema) :", _r1.choices[0].message.tool_calls, "| tokens:", _r1.usage.total_tokens)

    # Simulate tool output returned -> duplicate guard prevents re-calling get_order_details
    _tc1 = _r1.choices[0].message.tool_calls[0] if _r1.choices[0].message.tool_calls else None
    if _tc1 is not None:
        _r2 = _smoke_client.chat.completions.create(
            model=f"spancall::{_sc_key}::router_schema::{_llm_slug0}",
            messages=[
                {"role": "system", "content": "You are a helpful retail agent."},
                {"role": "user", "content": "Please check the status of order #W8842109."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": _tc1.id,
                        "type": "function",
                        "function": {"name": _tc1.function.name, "arguments": _tc1.function.arguments},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": _tc1.id,
                    "name": _tc1.function.name,
                    "content": json.dumps({"order_id": "#W8842109", "status": "shipped"}),
                },
            ],
            tools=_smoke_tools,
            temperature=0.0,
        )
        print(f"[{_sc_key}] Turn 2 (after tool)    :", repr((_r2.choices[0].message.content or "")[:120]), "| tokens:", _r2.usage.total_tokens)

_r_user = _smoke_client.chat.completions.create(
    model=f"passthrough::{USER_SIM_MODEL}",
    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
    temperature=0.0,
    max_tokens=16,
)
print("User-sim passthrough   :", repr((_r_user.choices[0].message.content or "").strip()))
"""
    ),
    _md("## 5. Run Fair `tau2-bench` Evaluation Matrix (Resumable)"),
    _code(
        """import shutil as _shutil


def _find_tau2_simulation_file(save_name: str) -> Optional[Path]:
    candidates = [
        TAU2_DATA_DIR / "simulations" / save_name / "results.json",
        TAU2_DATA_DIR / "tau2" / "simulations" / save_name / "results.json",
        TAU2_DATA_DIR / "simulations" / f"{save_name}.json",
        TAU2_DATA_DIR / "tau2" / "simulations" / f"{save_name}.json",
        Path("data/simulations") / save_name / "results.json",
        Path("data/simulations") / f"{save_name}.json",
    ]
    for c in candidates:
        if c.is_file():
            return c
    for root in (TAU2_DATA_DIR, Path("data")):
        if root.is_dir():
            matches = sorted(
                list(root.rglob(f"*{save_name}*/results.json")) + list(root.rglob(f"*{save_name}*.json")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0]
    return None


def _clear_stale_tau2_save(save_name: str) -> None:
    \"\"\"Remove any leftover partial tau2 checkpoint so tau2 never prompts (y/n)
    and proxy_telemetry.jsonl stays 1-to-1 aligned with results.json.\"\"\"
    for base in (TAU2_DATA_DIR / "simulations", TAU2_DATA_DIR / "tau2" / "simulations", Path("data/simulations")):
        d = base / save_name
        if d.is_dir():
            _shutil.rmtree(d)
        f = base / f"{save_name}.json"
        if f.is_file():
            f.unlink()


def _build_eval_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    seen_llm_only: Set[Tuple[str, str]] = set()
    sc_list = enabled_spancall if enabled_spancall else [{"slug": "none"}]
    for domain in TAU2_DOMAINS:
        for llm_cfg in enabled_llms:
            llm_slug = llm_cfg["slug"]
            for policy in POLICIES:
                if policy == "llm_only":
                    key = (domain, llm_slug)
                    if key in seen_llm_only:
                        continue
                    seen_llm_only.add(key)
                    jobs.append({
                        "domain": domain,
                        "sc_slug": "baseline",
                        "backend": "baseline",
                        "resolver_key": "baseline",
                        "policy": "llm_only",
                        "llm_slug": llm_slug,
                        "run_slug": f"{domain}__baseline__{llm_slug}__llm_only",
                    })
                else:
                    for sc_cfg in sc_list:
                        sc_slug = sc_cfg["slug"]
                        for backend_name in SPANCALL_BACKENDS:
                            resolver_key = f"{sc_slug}__{backend_name}"
                            jobs.append({
                                "domain": domain,
                                "sc_slug": sc_slug,
                                "backend": backend_name,
                                "resolver_key": resolver_key,
                                "policy": policy,
                                "llm_slug": llm_slug,
                                "run_slug": f"{domain}__{sc_slug}__{backend_name}__{llm_slug}__{policy}",
                            })
    return jobs


EVAL_JOBS = _build_eval_jobs()
print(f"Scheduled {len(EVAL_JOBS)} fair tau2-bench runs:")
for _j in EVAL_JOBS:
    print("  -", _j["run_slug"])

for idx, job in enumerate(EVAL_JOBS, start=1):
    run_slug = job["run_slug"]
    run_dir = RESULTS_DIR / run_slug
    sim_out = run_dir / "tau2_simulations.json"
    tel_out = run_dir / "proxy_telemetry.jsonl"
    meta_out = run_dir / "run_meta.json"

    should_rerun = FORCE_RERUN or (FORCE_RERUN_COMBINE_ONLY and job["policy"] != "llm_only")
    if sim_out.is_file() and tel_out.is_file() and not should_rerun:
        print(f"[{idx}/{len(EVAL_JOBS)}] SKIP (already completed): {run_slug}")
        continue

    run_dir.mkdir(parents=True, exist_ok=True)
    if tel_out.is_file():
        tel_out.unlink()
    _clear_stale_tau2_save(run_slug)

    agent_model_str = f"openai/spancall::{job['resolver_key']}::{job['policy']}::{job['llm_slug']}"
    # Use clean alias "openai/usersim" (mapped to USER_SIM_MODEL inside the proxy) so LiteLLM
    # never triggers its /v1/responses heuristic on model names like "gpt-oss-120b".
    user_model_str = "openai/usersim"

    cmd = [
        TAU2_BIN, "run",
        "--domain", job["domain"],
        "--agent-llm", agent_model_str,
        "--user-llm", user_model_str,
        "--agent-llm-args", json.dumps({"temperature": LLM_TEMPERATURE}),
        "--user-llm-args", json.dumps({"temperature": LLM_TEMPERATURE}),
        "--num-trials", str(TAU2_NUM_TRIALS),
        "--seed", str(TAU2_SEED),
        "--max-steps", str(TAU2_MAX_STEPS),
        "--max-concurrency", str(TAU2_MAX_CONCURRENCY),
        "--save-to", run_slug,
    ]
    explicit_ids = TAU2_TASK_IDS.get(job["domain"])
    if explicit_ids:
        cmd.extend(["--task-ids", *[str(x) for x in explicit_ids]])
    elif TAU2_NUM_TASKS is not None:
        cmd.extend(["--num-tasks", str(TAU2_NUM_TASKS)])

    env = dict(os.environ)
    env["OPENAI_API_BASE"] = PROXY_BASE_URL
    env["OPENAI_BASE_URL"] = PROXY_BASE_URL
    env["OPENAI_API_KEY"] = "spancall-local-proxy"
    env["TAU2_DATA_DIR"] = str(TAU2_DATA_DIR)

    PROXY_STATE.set_run(tel_out, meta=job)
    print(f"\\n[{idx}/{len(EVAL_JOBS)}] RUNNING {run_slug} ...")
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        _suppressed_cost_warns = 0
        for _line in proc.stdout:
            if "get_response_cost" in _line and "This model isn't mapped yet" in _line:
                _suppressed_cost_warns += 1
                continue
            print(_line, end="", flush=True)
        _rc = proc.wait()
        if _suppressed_cost_warns:
            print(f"  (suppressed {_suppressed_cost_warns} harmless LiteLLM unmapped-model cost warnings)")
        if _rc != 0:
            raise subprocess.CalledProcessError(_rc, cmd)
    finally:
        PROXY_STATE.set_run(None)
    elapsed_s = time.perf_counter() - t0

    src_sim = _find_tau2_simulation_file(run_slug)
    if src_sim is None:
        raise FileNotFoundError(
            f"tau2 run finished for {run_slug}, but simulation JSON was not found under {TAU2_DATA_DIR}"
        )
    _shutil.copy2(src_sim, sim_out)
    meta_out.write_text(
        json.dumps(
            {
                **job,
                "elapsed_wall_s": round(elapsed_s, 2),
                "tau2_source_file": str(src_sim),
                "num_trials": TAU2_NUM_TRIALS,
                "num_tasks": TAU2_NUM_TASKS,
                "seed": TAU2_SEED,
                "skip_high_risk_tools": SKIP_HIGH_RISK_TOOLS,
                "allow_spancall_after_tool": ALLOW_SPANCALL_AFTER_TOOL,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[{idx}/{len(EVAL_JOBS)}] DONE {run_slug} in {elapsed_s:.1f}s -> {sim_out}")
"""
    ),
    _md("## 6. Fair Results: Official `pass^k`, Token & Latency Savings, Paired Bootstrap CIs"),
    _code(
        """import csv
import math
import random
from collections import defaultdict


def _comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def _compute_pass_hat_k(task_rewards: Dict[str, List[float]], max_k: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for k in range(1, max_k + 1):
        vals = []
        for rewards in task_rewards.values():
            n = len(rewards)
            if n < k:
                continue
            c = sum(1 for r in rewards if float(r) >= 1.0 - 1e-9)
            vals.append(_comb(c, k) / _comb(n, k))
        out[k] = (sum(vals) / len(vals)) if vals else float("nan")
    return out


def _paired_bootstrap_ci(
    a_vals: List[float],
    b_vals: List[float],
    n_boot: int = BOOTSTRAP_N,
    seed: int = 42,
) -> Tuple[float, float, float]:
    assert len(a_vals) == len(b_vals) and len(a_vals) > 0
    n = len(a_vals)
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    lo = boot[int(0.025 * n_boot)]
    hi = boot[int(0.975 * n_boot)]
    return mean_diff, lo, hi


def _load_run_summary(run_dir: Path) -> Dict[str, Any]:
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    sim_data = json.loads((run_dir / "tau2_simulations.json").read_text(encoding="utf-8"))
    sims = sim_data.get("simulations") if isinstance(sim_data, dict) else sim_data
    sims = list(sims or [])

    task_rewards: Dict[str, List[float]] = defaultdict(list)
    step_counts: List[int] = []
    term_counts: Dict[str, int] = defaultdict(int)
    for s in sims:
        tid = str(s.get("task_id", "unknown"))
        rinfo = s.get("reward_info") or {}
        rew = float(rinfo.get("reward", 0.0) or 0.0)
        task_rewards[tid].append(rew)
        msgs = s.get("messages") or []
        step_counts.append(len(msgs))
        term_counts[str(s.get("termination_reason") or "unknown")] += 1

    n_episodes = max(1, len(sims))
    max_k = min(TAU2_NUM_TRIALS, max((len(v) for v in task_rewards.values()), default=1))
    pass_hat = _compute_pass_hat_k(task_rewards, max_k)
    task_mean_reward = {tid: sum(v) / len(v) for tid, v in task_rewards.items()}

    # Load proxy telemetry (strictly agent turns, excluding user simulator)
    agent_events: List[Dict[str, Any]] = []
    user_events: List[Dict[str, Any]] = []
    tel_path = run_dir / "proxy_telemetry.jsonl"
    if tel_path.is_file():
        for line in tel_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("role") == "agent":
                agent_events.append(ev)
            elif ev.get("role") == "user_sim":
                user_events.append(ev)

    n_turns = len(agent_events)
    n_sc_hits = sum(1 for e in agent_events if e.get("source") == "spancall")
    n_hybrid = sum(1 for e in agent_events if e.get("source") == "spancall+llm_fill")
    n_llm_calls = sum(int(e.get("llm_calls", 0 if e.get("source") == "spancall" else 1) or 0) for e in agent_events)
    tot_prompt = sum(int(e.get("prompt_tokens", 0) or 0) for e in agent_events)
    tot_comp = sum(int(e.get("completion_tokens", 0) or 0) for e in agent_events)
    tot_tokens = tot_prompt + tot_comp
    tot_agent_ms = sum(float(e.get("total_ms", 0.0) or 0.0) for e in agent_events)
    tot_sc_ms = sum(float(e.get("spancall_ms", 0.0) or 0.0) for e in agent_events)

    return {
        **meta,
        "run_dir": str(run_dir),
        "n_tasks": len(task_rewards),
        "n_episodes": len(sims),
        "pass_hat": pass_hat,
        "pass_1": pass_hat.get(1, float("nan")),
        "task_mean_reward": task_mean_reward,
        "mean_messages_per_ep": sum(step_counts) / n_episodes,
        "termination_reasons": dict(term_counts),
        "agent_turns": n_turns,
        "agent_turns_per_ep": n_turns / n_episodes,
        "spancall_hit_rate": (n_sc_hits / n_turns) if n_turns else 0.0,
        "hybrid_fill_rate": (n_hybrid / n_turns) if n_turns else 0.0,
        "llm_calls_per_ep": n_llm_calls / n_episodes,
        "prompt_tokens_per_ep": tot_prompt / n_episodes,
        "completion_tokens_per_ep": tot_comp / n_episodes,
        "total_tokens_per_ep": tot_tokens / n_episodes,
        "mean_agent_turn_ms": (tot_agent_ms / n_turns) if n_turns else 0.0,
        "mean_spancall_ms": (tot_sc_ms / n_turns) if n_turns else 0.0,
        "agent_latency_s_per_ep": (tot_agent_ms / 1000.0) / n_episodes,
        "user_sim_calls": len(user_events),
        "agent_events": agent_events,
    }


RUN_SUMMARIES: List[Dict[str, Any]] = []
for job in EVAL_JOBS:
    rdir = RESULTS_DIR / job["run_slug"]
    if (rdir / "tau2_simulations.json").is_file() and (rdir / "run_meta.json").is_file():
        RUN_SUMMARIES.append(_load_run_summary(rdir))

# Index baselines by (domain, llm_slug)
BASELINES = {
    (r["domain"], r["llm_slug"]): r
    for r in RUN_SUMMARIES
    if r["policy"] == "llm_only"
}

rows_for_export: List[Dict[str, Any]] = []
header = (
    "| Domain | SpanCall | Backend | LLM | Policy | Tasks | pass^1 | Δpass^1 (95% CI) | "
    "SC Hit% | LLM Calls/Ep | Agent Tok/Ep | Tok Saved% | Agent Lat (s/Ep) | Speedup |"
)
sep = "| :--- | :--- | :---: | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |"
print(header)
print(sep)

for r in RUN_SUMMARIES:
    base = BASELINES.get((r["domain"], r["llm_slug"]))
    backend_col = r.get("backend", "baseline" if r["policy"] == "llm_only" else "python")
    delta_str = "—"
    tok_saved_pct = 0.0
    speedup = 1.0
    if base is not None and r["policy"] != "llm_only":
        shared_tids = sorted(set(r["task_mean_reward"]) & set(base["task_mean_reward"]))
        if shared_tids:
            a_v = [r["task_mean_reward"][t] for t in shared_tids]
            b_v = [base["task_mean_reward"][t] for t in shared_tids]
            d_mean, d_lo, d_hi = _paired_bootstrap_ci(a_v, b_v, n_boot=BOOTSTRAP_N)
            delta_str = f"{d_mean*100:+.1f} [{d_lo*100:+.1f}, {d_hi*100:+.1f}]"
        if base["total_tokens_per_ep"] > 0:
            tok_saved_pct = 100.0 * (1.0 - r["total_tokens_per_ep"] / base["total_tokens_per_ep"])
        if r["agent_latency_s_per_ep"] > 0:
            speedup = base["agent_latency_s_per_ep"] / r["agent_latency_s_per_ep"]

    print(
        f"| {r['domain']} | {r['sc_slug']} | `{backend_col}` | {r['llm_slug']} | `{r['policy']}` | "
        f"{r['n_tasks']} | {r['pass_1']*100:.1f}% | {delta_str} | "
        f"{r['spancall_hit_rate']*100:.1f}% | {r['llm_calls_per_ep']:.2f} | "
        f"{r['total_tokens_per_ep']:,.0f} | {tok_saved_pct:+.1f}% | "
        f"{r['agent_latency_s_per_ep']:.2f}s | {speedup:.2f}× |"
    )

    export_row = {
        "domain": r["domain"],
        "spancall_slug": r["sc_slug"],
        "backend": backend_col,
        "llm_slug": r["llm_slug"],
        "policy": r["policy"],
        "n_tasks": r["n_tasks"],
        "n_episodes": r["n_episodes"],
        "pass_1": round(r["pass_1"], 4),
        "pass_hat": {str(k): round(v, 4) for k, v in r["pass_hat"].items()},
        "delta_pass_1_ci": delta_str,
        "spancall_hit_rate": round(r["spancall_hit_rate"], 4),
        "hybrid_fill_rate": round(r["hybrid_fill_rate"], 4),
        "agent_turns_per_ep": round(r["agent_turns_per_ep"], 3),
        "llm_calls_per_ep": round(r["llm_calls_per_ep"], 3),
        "prompt_tokens_per_ep": round(r["prompt_tokens_per_ep"], 1),
        "completion_tokens_per_ep": round(r["completion_tokens_per_ep"], 1),
        "total_tokens_per_ep": round(r["total_tokens_per_ep"], 1),
        "token_saved_pct": round(tok_saved_pct, 2),
        "mean_agent_turn_ms": round(r["mean_agent_turn_ms"], 2),
        "mean_spancall_ms": round(r["mean_spancall_ms"], 2),
        "agent_latency_s_per_ep": round(r["agent_latency_s_per_ep"], 3),
        "speedup_vs_llm_only": round(speedup, 3),
    }
    rows_for_export.append(export_row)

summary_json = RESULTS_DIR / "tau2_summary.json"
summary_json.write_text(json.dumps(rows_for_export, indent=2), encoding="utf-8")

summary_csv = RESULTS_DIR / "tau2_summary.csv"
if rows_for_export:
    csv_fields = [k for k in rows_for_export[0].keys() if k != "pass_hat"]
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows_for_export:
            writer.writerow({k: row[k] for k in csv_fields})

print(f"\\nSaved summary -> {summary_json} and {summary_csv}")
"""
    ),
    _md("## 7. Routing Breakdown & Gate Diagnostics"),
    _code(
        """from collections import Counter

for r in RUN_SUMMARIES:
    if r["policy"] == "llm_only":
        continue
    events = r["agent_events"]
    sources = Counter(e.get("source", "unknown") for e in events)
    gates = Counter(str(e.get("gate_reason") or "none") for e in events if e.get("source") != "spancall")
    hit_tools = Counter(str(e.get("tool_name") or "none") for e in events if e.get("source") == "spancall")
    print(f"=== {r['domain']} | {r['sc_slug']} [{r.get('backend', 'python')}] + {r['llm_slug']} ({r['policy']}) ===")
    print("  Sources        :", dict(sources))
    print("  Top Hit Tools  :", hit_tools.most_common(6))
    print("  Top Defer Gates:", gates.most_common(6))
    print("  Mean SC ms/turn:", f"{r['mean_spancall_ms']:.1f} ms")
"""
    ),
    _md("## 8. Efficiency Pareto Charts (`pass^1` vs. Agent Tokens & Latency)"),
    _code(
        """import matplotlib.pyplot as plt

if rows_for_export:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    palette = {
        "llm_only": ("#d62728", "s"),
        "router": ("#ff7f0e", "v"),
        "router_schema": ("#2ca02c", "^"),
        "prefetch_router": ("#17becf", "P"),
        "hybrid_fill": ("#1f77b4", "o"),
        "hybrid_fill_schema": ("#9467bd", "D"),
    }
    for row in rows_for_export:
        color, marker = palette.get(row["policy"], ("#333333", "o"))
        lbl = f"{row['domain']}:{row['policy']}"
        if row["policy"] != "llm_only":
            lbl += f" ({row['spancall_slug'].replace('spancall_', '')}/{row.get('backend', 'py')})"
        y = row["pass_1"] * 100.0
        axes[0].scatter(row["total_tokens_per_ep"], y, s=95, color=color, marker=marker, zorder=3)
        axes[0].annotate(lbl, (row["total_tokens_per_ep"], y), textcoords="offset points", xytext=(6, 4), fontsize=8)
        axes[1].scatter(row["agent_latency_s_per_ep"], y, s=95, color=color, marker=marker, zorder=3)
        axes[1].annotate(lbl, (row["agent_latency_s_per_ep"], y), textcoords="offset points", xytext=(6, 4), fontsize=8)

    axes[0].set_xlabel("Mean Agent API Tokens / Episode (lower is cheaper)")
    axes[0].set_ylabel("tau2-bench pass^1 (%)")
    axes[0].set_title("Accuracy vs. Token Cost")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_xlabel("Mean Agent Wall-Clock Latency / Episode (s, incl. SpanCall)")
    axes[1].set_ylabel("tau2-bench pass^1 (%)")
    axes[1].set_title("Accuracy vs. Agent Latency")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("tau2-bench Efficiency Pareto: Baseline LLM vs. SpanCall + LLM Combine", fontsize=12)
    fig.tight_layout()
    chart_path = RESULTS_DIR / "tau2_efficiency_pareto.png"
    fig.savefig(chart_path, dpi=160)
    plt.show()
    print(f"Saved Pareto chart to {chart_path}")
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
    build_notebook(Path("notebooks/eval/spancall_tau2_bench_eval.ipynb"))
