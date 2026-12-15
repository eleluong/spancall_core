#!/usr/bin/env python3
"""Build ``notebooks/runtime/spancall_rust_python_parity.ipynb``.

Generates a Colab/Jupyter-compatible parity & comparison notebook for testing
Python ``LeanResolver`` (PyTorch) against Rust ``spancall-server`` (Candle):

1. **Environment & Hardware Setup** (local macOS/Linux or Colab, plus optional Rust toolchain).
2. **Stage 0 — Build ``spancall-server`` & Unit Tests** (``cargo build`` + ``pytest``).
3. **Stage 1 — Golden Fixtures & Rust Parity Tests** (``export_parity_fixtures`` + ``SPANCALL_PARITY_DIR=... cargo test``).
4. **Stage 2 — Live Python vs Rust Server Comparison** (``scripts/runtime/compare_rust_python.py``).
5. **Report Tables, Mismatch Inspector & Latency Charts**.
6. **Interactive Single-Utterance Playground**.

Usage::

    .venv/bin/python scripts/build_rust_python_parity_notebook.py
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
        """# SpanCall — Rust (Candle) vs Python (PyTorch) Parity & Dual-Model Comparison Suite

Interactive notebook for end-to-end verification and side-by-side benchmarking of **both v4 SpanCall models** (`ModernBERT-8K` & `UltraBERT-32K`) between Python `LeanResolver` (PyTorch) and Rust `spancall-server` (Candle):

1. **Stage 0 — Build & Unit Tests:** Compiles `spancall-server` for CPU / Apple Metal / CUDA and runs `tests/test_candle_export_and_remote.py`.
2. **Stage 1 — Golden Fixture Parity (Per Model):** Exports a Candle bundle + PyTorch golden traces via `scripts/runtime/export_parity_fixtures.py` and runs `SPANCALL_PARITY_DIR=... cargo test --workspace` (`parity_test.rs` + `pipeline_parity_test.rs`) for every enabled model.
3. **Stage 2 — Live Server Comparison (Per Model):** Runs `scripts/runtime/compare_rust_python.py` against a live `spancall-server` for every enabled model (checking `H1`/`H3` logit parity, `/v1/resolve` agreement, `/v1/resolve/batch` parity, `ToolCallEvaluator` deltas, and stage-by-stage latencies).
4. **Cross-Model Tables & Charts:** Renders a unified ModernBERT-8K vs UltraBERT-32K (Python & Rust) comparison table, per-model Stage 1 / Stage 2 / `ToolCallEvaluator` tables, mismatch diffs, and latency charts.
5. **Interactive Playground:** Test custom utterances, tools, and recent context side-by-side across all enabled models."""
    ),
    _md("## 0. Environment Bootstrap & Configuration"),
    _code(
        """import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

IS_COLAB = "COLAB_RELEASE_TAG" in os.environ
GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH = "main"
AUTO_GIT_PULL = True               # Pull latest origin/<GIT_BRANCH> on startup (non-fatal if offline/dirty)
AUTO_INSTALL_MISSING_DEPS = True   # Installs missing deps without touching pre-installed torch
INSTALL_RUST_IF_MISSING = False    # Set True on fresh Colab/Linux runtimes without cargo


def run_cmd(cmd, *, cwd=None, env=None):
    \"\"\"Run a subprocess while streaming stdout/stderr directly into Jupyter cell output.\"\"\"
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


# Ensure ~/.cargo/bin is visible when Jupyter inherits a minimal PATH.
cargo_bin = Path.home() / ".cargo" / "bin"
if cargo_bin.is_dir() and str(cargo_bin) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd / "spancall" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    print(f"Cloning repository from {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    run_cmd(["git", "clone", "--branch", GIT_BRANCH, GIT_REPO_URL])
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

if AUTO_INSTALL_MISSING_DEPS:
    _pkg_map = {
        "jinja2": "jinja2>=3.1.0",
        "yaml": "PyYAML>=6.0",
        "pydantic": "pydantic>=2.0.0",
        "safetensors": "safetensors",
        "transformers": "transformers>=4.40.0",
        "datasets": "datasets>=2.0.0",
        "huggingface_hub": "huggingface_hub",
        "tqdm": "tqdm",
        "pytest": "pytest>=7.0.0",
    }
    _missing = [pkg for mod, pkg in _pkg_map.items() if importlib.util.find_spec(mod) is None]
    if _missing:
        print("Installing missing Python packages:", _missing)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *_missing])
    if importlib.util.find_spec("spancall") is None:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])

if shutil.which("cargo") is None and INSTALL_RUST_IF_MISSING:
    print("Installing Rust toolchain via rustup...")
    run_cmd([
        "sh", "-c", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"
    ])
    os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"

import torch

CARGO_BIN = shutil.which("cargo")
_has_pytest = importlib.util.find_spec("pytest") is not None
_git_rev = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    cwd=str(PROJECT_ROOT),
    text=True,
    capture_output=True,
    check=False,
)
_commit_str = _git_rev.stdout.strip() if _git_rev.returncode == 0 else "unknown"
print(f"Project root : {PROJECT_ROOT} (commit={_commit_str})")
print(f"Python       : {sys.executable} ({platform.python_version()})")
print(f"PyTorch      : {torch.__version__} (cuda={torch.cuda.is_available()}, mps={getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()})")
print(f"pytest       : {'OK' if _has_pytest else 'MISSING'}")
print(f"Cargo        : {CARGO_BIN or 'NOT FOUND'}")
"""
    ),
    _code(
        """from getpass import getpass

# --- Mode & Model Selection (Both v4 Models Enabled by Default) ---
MODE = "checkpoint"  # "checkpoint" (real full eval set) | "synthetic" (offline 2-sample smoke test)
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
ACTIVE_MODELS = (
    [{"slug": "synthetic", "source": None, "trust_remote_code": None, "enabled": True}]
    if MODE == "synthetic"
    else [m for m in SPANCALL_MODELS if m.get("enabled", True)]
)
if not ACTIVE_MODELS:
    raise ValueError("Enable at least one model in SPANCALL_MODELS.")

HF_TOKEN = os.environ.get("HF_TOKEN") or getpass("Hugging Face token [optional — Enter to skip]: ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
ATTN_IMPLEMENTATION = "auto"    # "auto" | "flash_attention_2" | "sdpa" | "eager"

# --- Full Eval Set Selection ---
#   "fair_v4"   : Tier 1 matched v4 Fair Eval (data/eval_v4/fair_eval_combined.jsonl; auto-built from HF v4 if missing)
#   "fair_v3_3" : Legacy Tier 1 matched v3.3 Fair Eval (data/eval_v3_3/fair_eval_combined.jsonl)
#   "hf_v4"     : Direct HF splits (convoicon/spancall v4 -> hermes_eval,xlam_eval)
#   "custom"    : Custom JSONL at DATA_PATH
EVAL_SET = "fair_v4"
FAIR_SPLIT_NAME = "fair_eval_combined"
HF_DATASET_ID = "convoicon/spancall"
HF_DATASET_CONFIG = "v4"
HF_EVAL_SPLITS = "hermes_eval,xlam_eval"
DATA_PATH = str(PROJECT_ROOT / "data" / "eval_v4" / f"{FAIR_SPLIT_NAME}.jsonl")

# --- 1-Input Side-by-Side Execution ---
LIMIT = 0               # 0 = full eval set
SEED = 42
MAX_CALLS = 1
WARMUP = 1
EVAL_BATCH_SIZE = 8     # >1 for batched throughput (1 = single-input side-by-side Python vs Rust)
EVAL_WORKERS = min(8, os.cpu_count() or 2)
LOGITS_LIMIT = 50       # Raw H1/H3 logit parity check on N evenly-spaced rows (0 = all)
FIXTURE_LIMIT = 5       # Golden fixture slice for Stage 1 `cargo test`
BATCH_SIZE = 0          # > 0 also runs secondary /v1/resolve/batch vs single-call parity

# --- Device & Precision (auto-uses GPU when available) ---
if MODE == "synthetic":
    PY_DEVICE = "cpu"
    PY_DTYPE = "fp32"
    RUST_DEVICE = "cpu"
    RUST_DTYPE = "fp32"
else:
    _has_cuda = torch.cuda.is_available()
    _has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    PY_DEVICE = "cuda" if _has_cuda else ("mps" if _has_mps else "cpu")
    PY_DTYPE = "bf16" if (_has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if (_has_cuda or _has_mps) else "fp32")
    RUST_DEVICE = "cuda" if _has_cuda else ("metal" if _has_mps else "cpu")
    RUST_DTYPE = PY_DTYPE

# --- Rust Server Build / Connection ---
CARGO_PROFILE = "release"       # "release" | "debug"
CARGO_FEATURES = ""             # "" = auto ("cuda" on CUDA, "metal" on MPS; set "cuda,flash-attn" for FA2)
EXISTING_SERVER_URL = ""        # Optional (single-model only): e.g. "http://127.0.0.1:8080"
EXISTING_UNIX_SOCKET = ""       # Optional (single-model only): e.g. "/tmp/spancall.sock"
if len(ACTIVE_MODELS) > 1 and (EXISTING_SERVER_URL or EXISTING_UNIX_SOCKET):
    raise ValueError("EXISTING_SERVER_URL / EXISTING_UNIX_SOCKET can only be used with a single active model.")

# --- Verification Toggles ---
CHECK_LOGITS = True
STRICT_GATES = True
RUN_UNIT_TESTS = True
RUN_RUST_FIXTURE_TESTS = True

# --- Output Locations ---
OUT_DIR = str(PROJECT_ROOT / "results" / "rust_python_parity_nb")
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
MULTI_REPORT_PATH = str(Path(OUT_DIR) / "multi_model_comparison_report.json")

print(
    f"MODE={MODE} | MODELS={[m['slug'] for m in ACTIVE_MODELS]} | EVAL_SET={EVAL_SET} | LIMIT={LIMIT or 'ALL'} | "
    f"eval_bs={EVAL_BATCH_SIZE} | Py={PY_DEVICE}/{PY_DTYPE} | Rust={RUST_DEVICE}/{RUST_DTYPE}"
)
"""
    ),
    _md("## 1. Stage 0 — Build `spancall-server` & Run Unit Tests"),
    _code(
        """def _infer_cargo_features(rust_device: str, explicit: str) -> str:
    if explicit.strip():
        return explicit.strip()
    dev = rust_device.strip().lower()
    if dev == "metal":
        return "metal"
    if dev == "cuda":
        return "cuda"
    return ""


EFFECTIVE_CARGO_FEATURES = _infer_cargo_features(RUST_DEVICE, CARGO_FEATURES)
SERVER_BIN = None

if not EXISTING_SERVER_URL and not EXISTING_UNIX_SOCKET:
    if not CARGO_BIN:
        raise RuntimeError("`cargo` is required to build spancall-server; install Rust or set EXISTING_SERVER_URL.")
    build_cmd = [CARGO_BIN, "build", "-p", "spancall-server"]
    if CARGO_PROFILE == "release":
        build_cmd.append("--release")
    if EFFECTIVE_CARGO_FEATURES:
        build_cmd.extend(["--features", EFFECTIVE_CARGO_FEATURES])
    print("Building spancall-server:", " ".join(build_cmd))
    run_cmd(build_cmd, cwd=str(PROJECT_ROOT / "rust"))
    target_sub = "release" if CARGO_PROFILE == "release" else "debug"
    SERVER_BIN = str(PROJECT_ROOT / "rust" / "target" / target_sub / "spancall-server")
    print(f"Built server binary: {SERVER_BIN}")
else:
    print(f"Using external server: url={EXISTING_SERVER_URL!r} unix_socket={EXISTING_UNIX_SOCKET!r}")

if RUN_UNIT_TESTS:
    print("\\nRunning Python export & remote client tests...")
    run_cmd([sys.executable, "-m", "pytest", "-v", "tests/test_candle_export_and_remote.py"], cwd=str(PROJECT_ROOT))
"""
    ),
    _md("## 1b. Prepare Full Evaluation Dataset"),
    _code(
        """ACTIVE_DATA_PATH = None
FIXTURE_DATA_PATH = None

if MODE == "synthetic":
    print("Synthetic mode: using built-in synthetic samples (set MODE='checkpoint' for full eval).")
elif EVAL_SET in ("fair_v4", "fair_v3_3"):
    _is_v4 = EVAL_SET == "fair_v4"
    _eval_dir = PROJECT_ROOT / "data" / ("eval_v4" if _is_v4 else "eval_v3_3")
    _target_file = _eval_dir / f"{FAIR_SPLIT_NAME}.jsonl"
    if not _target_file.is_file() or not (_eval_dir / "manifest.json").is_file():
        from datasets import load_dataset
        from spancall.data.schema import hf_row_to_sample_dict

        _raw_dir = PROJECT_ROOT / "data" / ("v4_raw_from_hf" if _is_v4 else "v3_3_raw_from_hf")
        _raw_dir.mkdir(parents=True, exist_ok=True)
        _src_splits = [
            "hermes_eval",
            "xlam_eval",
            "hermes_test_ood_schema",
            "xlam_test_ood_schema",
            "hermes_test_ood_para",
            "xlam_test_ood_para",
            "hermes_test_adversarial",
            "xlam_test_adversarial",
        ]
        for _sp in _src_splits:
            _dst = _raw_dir / f"{_sp}.jsonl"
            if _dst.is_file():
                continue
            try:
                _ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=_sp, token=HF_TOKEN or None)
            except Exception as _exc:
                print(f"[eval-prep] HF split {_sp} unavailable ({_exc}) -- skipped")
                continue
            with _dst.open("w", encoding="utf-8") as _fh:
                for _row in _ds:
                    _fh.write(json.dumps(hf_row_to_sample_dict(_row), ensure_ascii=False) + "\\n")
            print(f"[eval-prep] Exported {_sp:<26} n={len(_ds):>5} -> {_dst}")
        _builder_script = "build_fair_eval_v4.py" if _is_v4 else "build_fair_eval_v3_3.py"
        run_cmd(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / _builder_script),
                "--data-dir", str(_raw_dir),
                "--out-dir", str(_eval_dir),
                "--seed", str(SEED),
            ],
            cwd=str(PROJECT_ROOT),
        )
    ACTIVE_DATA_PATH = str(_target_file)
    FIXTURE_DATA_PATH = str(_target_file)
    _n_rows = sum(1 for _line in Path(ACTIVE_DATA_PATH).open(encoding="utf-8") if _line.strip())
    print(f"Prepared Fair Eval ({EVAL_SET}) split: {ACTIVE_DATA_PATH} ({_n_rows} rows)")
elif EVAL_SET == "hf_v4":
    from datasets import load_dataset
    from spancall.data.schema import hf_row_to_sample_dict

    _slice_path = Path(OUT_DIR) / "hf_fixture_slice.jsonl"
    _first_sp = [s.strip() for s in HF_EVAL_SPLITS.split(",") if s.strip()][0]
    _ds_slice = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=_first_sp, token=HF_TOKEN or None)
    if "n_calls" in getattr(_ds_slice, "column_names", ()):
        _ds_slice = _ds_slice.filter(lambda x: x["n_calls"] <= MAX_CALLS)
    _take = min(len(_ds_slice), max(1, FIXTURE_LIMIT))
    with _slice_path.open("w", encoding="utf-8") as _fh:
        for _row in _ds_slice.select(range(_take)):
            _fh.write(json.dumps(hf_row_to_sample_dict(_row), ensure_ascii=False) + "\\n")
    FIXTURE_DATA_PATH = str(_slice_path)
    print(f"Using HF splits {HF_EVAL_SPLITS!r} (fixture slice: {_slice_path}, {_take} rows)")
else:
    if not Path(DATA_PATH).is_file():
        raise FileNotFoundError(f"Custom DATA_PATH not found: {DATA_PATH}")
    ACTIVE_DATA_PATH = DATA_PATH
    FIXTURE_DATA_PATH = DATA_PATH
    _n_rows = sum(1 for _line in Path(ACTIVE_DATA_PATH).open(encoding="utf-8") if _line.strip())
    print(f"Using custom eval JSONL: {ACTIVE_DATA_PATH} ({_n_rows} rows)")
"""
    ),
    _md("## 2. Stage 1 — Export Golden Fixtures & Run Rust Workspace Parity Tests (Per Model)"),
    _code(
        """import gc
from scripts.runtime.export_parity_fixtures import export_parity_fixtures

BUNDLE_DIRS = {}
if RUN_RUST_FIXTURE_TESTS:
    if not CARGO_BIN:
        raise RuntimeError("`cargo` not found; cannot run Rust fixture parity tests.")
    _fix_n = min(LIMIT, FIXTURE_LIMIT) if LIMIT > 0 else FIXTURE_LIMIT
    for _m in ACTIVE_MODELS:
        _slug = _m["slug"]
        _parity_dir = str(Path(OUT_DIR) / _slug / "parity_fixtures")
        print(f"\\n=== Stage 1 Golden Fixtures: {_slug} ({_m['source'] or 'synthetic'}) ===")
        summary = export_parity_fixtures(
            out_dir=_parity_dir,
            checkpoint=None if MODE == "synthetic" else _m["source"],
            synthetic=(MODE == "synthetic"),
            data_path=None if MODE == "synthetic" else FIXTURE_DATA_PATH,
            limit=min(_fix_n, 5) if MODE == "synthetic" else _fix_n,
            backbone_dtype="fp32",
            seed=SEED,
            trust_remote_code=_m.get("trust_remote_code"),
            token=HF_TOKEN or None,
        )
        BUNDLE_DIRS[_slug] = summary["bundle_dir"]
        print(json.dumps({k: v for k, v in summary.items() if k != "bundle_summary"}, indent=2))
        print(
            f"[{_slug}] backbone={summary['bundle_summary']['resolve_config'].get('backbone_type')} | "
            f"head_param_count={summary['bundle_summary']['head_param_count']} | "
            f"max_cands={summary['bundle_summary']['resolve_config']['max_cands']} | "
            f"template_stamp={summary['bundle_summary']['resolve_config']['template_stamp'][:12]}..."
        )

        test_env = dict(os.environ)
        test_env["SPANCALL_PARITY_DIR"] = _parity_dir
        test_cmd = [CARGO_BIN, "test", "--workspace"]
        if CARGO_PROFILE == "release":
            test_cmd.append("--release")
        test_cmd.extend(["--", "--nocapture"])
        print("Running:", " ".join(test_cmd))
        run_cmd(
            test_cmd,
            cwd=str(PROJECT_ROOT / "rust"),
            env=test_env,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
else:
    print("Skipping Stage 1 golden fixture tests (RUN_RUST_FIXTURE_TESTS=False).")
"""
    ),
    _md("## 3. Stage 2 — Run Full Eval-Set Side-by-Side Comparison (Python vs Rust, Both Models)"),
    _code(
        """import gc

REPORT_PATHS = {}
ALL_REPORTS = {}
STAGE2_FAILURES = {}

for _m in ACTIVE_MODELS:
    _slug = _m["slug"]
    _model_out = Path(OUT_DIR) / _slug
    _model_out.mkdir(parents=True, exist_ok=True)
    _report_path = _model_out / "comparison_report.json"

    cmp_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "runtime" / "compare_rust_python.py"),
        "--limit", str(LIMIT),
        "--logits-limit", str(LOGITS_LIMIT),
        "--seed", str(SEED),
        "--max-calls", str(MAX_CALLS),
        "--warmup", str(WARMUP),
        "--eval-batch-size", str(EVAL_BATCH_SIZE),
        "--eval-workers", str(EVAL_WORKERS),
        "--batch-size", str(BATCH_SIZE),
        "--py-device", PY_DEVICE,
        "--py-dtype", PY_DTYPE,
        "--rust-device", RUST_DEVICE,
        "--rust-dtype", RUST_DTYPE,
        "--attn-implementation", ATTN_IMPLEMENTATION,
        "--out", str(_model_out),
        "--report", str(_report_path),
    ]

    if MODE == "synthetic":
        cmp_cmd.append("--synthetic")
    else:
        cmp_cmd.extend(["--checkpoint", _m["source"]])
        _trc = _m.get("trust_remote_code")
        if _trc is True:
            cmp_cmd.append("--trust-remote-code")
        elif _trc is False:
            cmp_cmd.append("--no-trust-remote-code")
        if EVAL_SET == "hf_v4":
            cmp_cmd.extend([
                "--hf-dataset", HF_DATASET_ID,
                "--hf-config", HF_DATASET_CONFIG,
                "--hf-split", HF_EVAL_SPLITS,
            ])
        elif ACTIVE_DATA_PATH:
            cmp_cmd.extend(["--data", ACTIVE_DATA_PATH])

    if EXISTING_SERVER_URL:
        cmp_cmd.extend(["--server-url", EXISTING_SERVER_URL])
    elif EXISTING_UNIX_SOCKET:
        cmp_cmd.extend(["--unix-socket", EXISTING_UNIX_SOCKET])
    else:
        if SERVER_BIN:
            cmp_cmd.extend(["--server-bin", SERVER_BIN])
        # Reuse the Stage 1 bundle only when Rust runs fp32; otherwise let compare_rust_python export at RUST_DTYPE.
        if BUNDLE_DIRS.get(_slug) and RUST_DTYPE == "fp32":
            cmp_cmd.extend(["--bundle-dir", BUNDLE_DIRS[_slug]])

    cmp_cmd.append("--check-logits" if CHECK_LOGITS else "--no-check-logits")
    # Note: collect all models' reports first, then enforce STRICT_GATES after saving combined JSON.
    print(f"\\n=== Stage 2 Comparison: {_slug} ({_m['source'] or 'synthetic'}) ===")
    print("Running:", " ".join(cmp_cmd))
    run_cmd(cmp_cmd, cwd=str(PROJECT_ROOT))

    REPORT_PATHS[_slug] = str(_report_path)
    _rep = json.loads(_report_path.read_text(encoding="utf-8"))
    ALL_REPORTS[_slug] = _rep
    if _rep.get("gate_failures"):
        STAGE2_FAILURES[_slug] = _rep["gate_failures"]
    if _slug not in BUNDLE_DIRS and (_model_out / "bundle").is_dir():
        BUNDLE_DIRS[_slug] = str(_model_out / "bundle")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

_combined = {
    "models": ALL_REPORTS,
    "gate_failures": STAGE2_FAILURES,
}
Path(MULTI_REPORT_PATH).write_text(json.dumps(_combined, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
print(f"\\nSaved combined multi-model report: {MULTI_REPORT_PATH}")
if STRICT_GATES and STAGE2_FAILURES:
    raise RuntimeError(f"Parity gate failures: {json.dumps(STAGE2_FAILURES, indent=2)}")
"""
    ),
    _md("## 4. Cross-Model Comparison Summary, Eval Deltas & Latency Visualization"),
    _code(
        """combined_doc = json.loads(Path(MULTI_REPORT_PATH).read_text(encoding="utf-8"))
all_reports = combined_doc["models"]

try:
    import pandas as pd
    _HAS_PD = True
except ImportError:
    pd = None
    _HAS_PD = False


def _show_rows(title: str, rows: list[dict[str, object]]) -> None:
    print(f"\\n=== {title} ===")
    if _HAS_PD and rows:
        display(pd.DataFrame(rows))
    else:
        for row in rows:
            print(" ", row)


# 4a. Side-by-side Cross-Model Overview (ModernBERT-8K vs UltraBERT-32K, Python vs Rust)
overview_rows = []
for slug, rep in all_reports.items():
    s1 = rep.get("stage1")
    s2 = rep["stage2"]
    ev = rep.get("eval")
    lat = rep["latency"]
    bb = (rep.get("server") or {}).get("info", {}).get("backbone_type", "?")
    row = {
        "model": slug,
        "backbone": bb,
        "n_samples": rep["n_samples"],
        "s1_step1_max": round(s1["step1_max_abs_diff"], 6) if s1 else None,
        "s1_step2_max": round(s1["step2_max_abs_diff"], 6) if s1 else None,
        "s2_hit_pct": round(s2["agreement"]["hit"] * 100.0, 2),
        "s2_tool_pct": round(s2["agreement"]["tool_name"] * 100.0, 2),
        "s2_payload_pct": round(s2["agreement"]["payload"] * 100.0, 2),
        "py_exact_F_pct": round(ev["python"]["exact_F"] * 100.0, 2) if ev else None,
        "rust_exact_F_pct": round(ev["rust"]["exact_F"] * 100.0, 2) if ev else None,
        "py_tool_acc_pct": round(ev["python"]["tool_accuracy"] * 100.0, 2) if ev else None,
        "rust_tool_acc_pct": round(ev["rust"]["tool_accuracy"] * 100.0, 2) if ev else None,
        "py_param_f1_pct": round(ev["python"]["param_f1"] * 100.0, 2) if ev else None,
        "rust_param_f1_pct": round(ev["rust"]["param_f1"] * 100.0, 2) if ev else None,
        "py_false_hit_A_pct": round(ev["python"]["false_hit_rate_on_a"] * 100.0, 2) if ev else None,
        "rust_false_hit_A_pct": round(ev["rust"]["false_hit_rate_on_a"] * 100.0, 2) if ev else None,
        "py_mean_ms": round(lat["python"]["mean_ms"], 2),
        "rust_mean_ms": round(lat["rust"]["mean_ms"], 2),
        "rust_p95_ms": round(lat["rust"]["p95_ms"], 2),
        "speedup_x": round(lat["speedup_x"], 2),
        "gate": "FAIL" if rep.get("gate_failures") else "PASS",
    }
    overview_rows.append(row)

_show_rows("Cross-Model Summary (Python PyTorch vs Rust Candle)", overview_rows)

# 4b. Per-model detailed tables
for slug, report in all_reports.items():
    print(f"\\n{'=' * 72}\\nDETAILED REPORT: {slug}\\n{'=' * 72}")
    s1 = report.get("stage1")
    if s1 is not None:
        _show_rows(f"[{slug}] Stage 1 Neural Logit Parity", [
            {
                "head": "H1 (step1)",
                "checked": s1["step1_checked"],
                "max_abs_diff": s1["step1_max_abs_diff"],
                "worst_sample": s1["step1_worst_sample"],
                "gate": report["logit_tolerance"],
            },
            {
                "head": "H3 (step2)",
                "checked": s1["step2_checked"],
                "max_abs_diff": s1["step2_max_abs_diff"],
                "worst_sample": s1["step2_worst_sample"],
                "gate": report["logit_tolerance"],
            },
        ])

    s2 = report["stage2"]
    n_total = report["n_samples"]
    _show_rows(f"[{slug}] Stage 2 End-to-End Agreement", [
        {
            "field": k,
            "exact_matches": f"{s2['exact_counts'][k]}/{n_total}",
            "agreement_pct": round(s2["agreement"][k] * 100.0, 3),
        }
        for k in ("hit", "status", "tool_name", "payload")
    ])
    print(
        f"[{slug}] Max score diffs: joint_margin={s2['joint_margin_max_abs_diff']:.6g} | "
        f"confidence={s2['confidence_max_abs_diff']:.6g}"
    )

    ev = report.get("eval")
    if ev is not None:
        _metric_keys = [k for k, v in ev["python"].items() if isinstance(v, (int, float))]
        _show_rows(f"[{slug}] ToolCallEvaluator Metrics (Python vs Rust)", [
            {
                "metric": k,
                "python_pct": round(ev["python"][k] * 100.0, 3),
                "rust_pct": round(ev["rust"][k] * 100.0, 3),
                "delta_pp": round(ev["delta_pp"][k], 4),
            }
            for k in _metric_keys
        ])
        _py_err = ev["python"].get("errors") or {}
        _ru_err = ev["rust"].get("errors") or {}
        if _py_err:
            _show_rows(f"[{slug}] 7-Bucket Error Taxonomy (False Hits)", [
                {
                    "bucket": b,
                    "python": _py_err.get(b, 0),
                    "rust": _ru_err.get(b, 0),
                    "diff": _ru_err.get(b, 0) - _py_err.get(b, 0),
                }
                for b in _py_err
            ])

    mismatches = s2["mismatches"]
    if mismatches:
        _show_rows(f"[{slug}] Stage 2 Mismatches ({len(mismatches)} total)", [
            {
                "sample_id": m["sample_id"],
                "diff_fields": ",".join(m["diff_fields"]),
                "py_status": m["python"]["status"],
                "py_tool": m["python"]["tool_name"],
                "py_margin": round(m["python"]["joint_margin"], 4),
                "rust_status": m["rust"]["status"],
                "rust_tool": m["rust"]["tool_name"],
                "rust_margin": round(m["rust"]["joint_margin"], 4),
            }
            for m in mismatches[:25]
        ])
    else:
        print(f"\\n[{slug}] Zero Stage 2 mismatches.")
"""
    ),
    _code(
        """try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    plt = None
    _HAS_MPL = False

if _HAS_MPL and all_reports:
    n_models = len(all_reports)
    fig, axes = plt.subplots(n_models, 2, figsize=(12, 4 * n_models), squeeze=False)
    stages = ["pre_ms", "mask_ms", "enc_ms", "heads_ms", "decode_ms", "post_ms"]
    metrics = ["mean_ms", "p50_ms", "p95_ms"]
    w = 0.35

    for row_idx, (slug, rep) in enumerate(all_reports.items()):
        lat = rep["latency"]
        ax_l, ax_r = axes[row_idx][0], axes[row_idx][1]

        py_vals = [lat["python"][m] for m in metrics]
        ru_vals = [lat["rust"][m] for m in metrics]
        x = list(range(len(metrics)))
        ax_l.bar([i - w / 2 for i in x], py_vals, width=w, label="Python (PyTorch)")
        ax_l.bar([i + w / 2 for i in x], ru_vals, width=w, label="Rust (Candle)")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(["mean", "p50", "p95"])
        ax_l.set_ylabel("Latency (ms)")
        ax_l.set_title(f"{slug} — End-to-End Latency (speedup={lat['speedup_x']:.2f}x)")
        ax_l.legend()
        ax_l.grid(axis="y", alpha=0.3)

        py_st = [lat["python_stages_ms"][s] for s in stages]
        ru_st = [lat["rust_stages_ms"][s] for s in stages]
        xs = list(range(len(stages)))
        ax_r.bar([i - w / 2 for i in xs], py_st, width=w, label="Python")
        ax_r.bar([i + w / 2 for i in xs], ru_st, width=w, label="Rust")
        ax_r.set_xticks(xs)
        ax_r.set_xticklabels([s.replace("_ms", "") for s in stages])
        ax_r.set_ylabel("Mean stage time (ms)")
        ax_r.set_title(f"{slug} — Per-Stage Latency Breakdown")
        ax_r.legend()
        ax_r.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()
else:
    print("matplotlib not installed; skipping charts. Latency summaries:", {
        slug: rep["latency"] for slug, rep in all_reports.items()
    })
"""
    ),
    _md("## 5. Interactive Single-Utterance Side-by-Side Playground (All Models)"),
    _code(
        """import gc
from scripts.runtime.compare_rust_python import _find_free_port, _spawn_server, _stop_server
from scripts.runtime.export_parity_fixtures import _build_synthetic_resolver
from spancall.data.schema import ToolDefinition
from spancall.infer.remote import RemoteResolver

DEMO_UTTERANCE = "Book a flight from Hanoi to Da Nang tomorrow for 2 passengers"
DEMO_NOW = "2026-10-23"
DEMO_RECENT_CONTEXT = [{"key": "user_tier", "value": "gold", "source": "recent"}]
DEMO_TOOLS = [
    {
        "name": "search_flights",
        "description": "Search available flights",
        "risk_tier": "read_only",
        "parameters": [
            {"name": "origin", "description": "Origin city", "param_type": "string", "required": True},
            {"name": "destination", "description": "Destination city", "param_type": "string", "required": True},
            {"name": "date", "description": "Departure date", "param_type": "date", "required": True},
            {"name": "passengers", "description": "Seat count", "param_type": "integer", "required": False},
        ],
    },
    {
        "name": "get_weather",
        "description": "Get forecast for a city",
        "risk_tier": "read_only",
        "parameters": [
            {"name": "city", "description": "City name", "param_type": "string", "required": True},
        ],
    },
]

demo_tools_obj = [ToolDefinition.from_dict(t) for t in DEMO_TOOLS]

for _m in ACTIVE_MODELS:
    _slug = _m["slug"]
    print(f"\\n=== Playground: {_slug} ===")
    if MODE == "synthetic":
        demo_py_resolver, _ = _build_synthetic_resolver(seed=SEED)
    else:
        from spancall.hub import load_resolver
        demo_py_resolver = load_resolver(
            _m["source"],
            device=None if PY_DEVICE == "auto" else PY_DEVICE,
            token=HF_TOKEN or None,
            torch_dtype=PY_DTYPE,
            trust_remote_code=_m.get("trust_remote_code"),
        )

    py_out = demo_py_resolver.try_resolve_candidates(
        demo_tools_obj,
        DEMO_UTTERANCE,
        recent_context=DEMO_RECENT_CONTEXT,
        now=DEMO_NOW,
    )

    demo_proc = None
    try:
        if EXISTING_SERVER_URL or EXISTING_UNIX_SOCKET:
            demo_url = EXISTING_SERVER_URL or None
            demo_sock = EXISTING_UNIX_SOCKET or None
        else:
            _bdir = BUNDLE_DIRS.get(_slug)
            if not SERVER_BIN or not _bdir:
                raise RuntimeError(f"Run Sections 1–3 first so SERVER_BIN and BUNDLE_DIRS[{_slug!r}] are populated.")
            demo_port = _find_free_port()
            demo_proc, demo_url = _spawn_server(
                Path(SERVER_BIN),
                Path(_bdir),
                device=RUST_DEVICE,
                dtype=RUST_DTYPE,
                port=demo_port,
            )
            demo_sock = None

        demo_rust_resolver = RemoteResolver(
            base_url=demo_url,
            unix_socket=demo_sock,
            min_joint_margin=getattr(demo_py_resolver, "min_joint_margin", None),
            collapse_guard=bool(getattr(demo_py_resolver, "collapse_guard", True)),
            prevent_param_collapse=bool(getattr(demo_py_resolver, "prevent_param_collapse", True)),
        )
        rust_out = demo_rust_resolver.try_resolve_candidates(
            demo_tools_obj,
            DEMO_UTTERANCE,
            recent_context=DEMO_RECENT_CONTEXT,
            now=DEMO_NOW,
        )
    finally:
        _stop_server(demo_proc)

    print("Python:", json.dumps({
        "hit": py_out.hit,
        "status": py_out.status,
        "tool_name": py_out.tool_name,
        "payload": py_out.payload,
        "joint_margin": round(py_out.joint_margin, 6),
        "latency_ms": round(py_out.latency_ms, 3),
    }, default=str, ensure_ascii=False))
    print("Rust  :", json.dumps({
        "hit": rust_out.hit,
        "status": rust_out.status,
        "tool_name": rust_out.tool_name,
        "payload": rust_out.payload,
        "joint_margin": round(rust_out.joint_margin, 6),
        "latency_ms": round(rust_out.latency_ms, 3),
    }, default=str, ensure_ascii=False))

    del demo_py_resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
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
    build_notebook(Path("notebooks/runtime/spancall_rust_python_parity.ipynb"))
