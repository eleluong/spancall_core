#!/usr/bin/env python3
"""Build ``notebooks/spancall_ctranslate2_benchmark_parity.ipynb``.

Generates a Colab / NVIDIA CUDA GPU notebook that evaluates CTranslate2
(float32, float16, bfloat16, int8_float16) head-to-head against PyTorch CUDA
on the frozen SpanCall v4 Fair Eval benchmarks (``fair_hermes_eval`` and
``fair_xlam_eval``) using the official ``ToolCallEvaluator`` metrics, sample-by-sample
agreement rates, joint-margin deltas, and a mismatch diff inspector.

Usage::

    .venv/bin/python scripts/build_ct2_benchmark_parity_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]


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
        """# SpanCall — CTranslate2 vs PyTorch Benchmark Accuracy Parity (GPU)

Validates that converting SpanCall to **CTranslate2** preserves exact benchmark accuracy on the official **SpanCall v4 Fair Eval** (`fair_hermes_eval` & `fair_xlam_eval`, 1,735 turns each = 3,470 turns):

1. **Build / Verify Patched CTranslate2 (CUDA)** (skips rebuild if already installed in the runtime).
2. **Build Frozen `v4` Benchmark (`data/eval_v4/`)** from Hugging Face `convoicon/spancall` (`config="v4"`).
3. **Convert SpanCall Checkpoint** (`convoicon/spancall-lean-v4-modernbert-8k` or `ultrabert`) to CTranslate2 `float32`, `float16`, `bfloat16` (Ampere+), and `int8_float16`.
4. **Evaluate All Backends with `ToolCallEvaluator`**: compares `exact_F`, `tool_acc_F`, `param_F1`, `hit_F`, `P@hit`, `false_hit_A`, sample-by-sample agreement vs PyTorch FP32, `joint_margin` MAE, and wall-clock speedup.
5. **Mismatch Diff Inspector & Charts**: inspects any sample where a quantized backend diverges from PyTorch FP32."""
    ),
    _md("## 0. GPU Check, Workspace Bootstrap & Configuration"),
    _code(
        """import importlib
import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_XET"] = "1"

IS_COLAB = "COLAB_RELEASE_TAG" in os.environ
GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH = "main"
AUTO_GIT_PULL = True  # Pull latest origin/<GIT_BRANCH> on Colab when repo already exists


def run_cmd(cmd, *, cwd=None, env=None):
    \"\"\"Stream subprocess stdout/stderr directly into notebook cell output.\"\"\"
    print("$", " ".join(str(x) for x in cmd))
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
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed ({ret}): {cmd}")


run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])

import torch
assert torch.cuda.is_available(), "CUDA GPU required! In Colab: Runtime -> Change runtime type -> GPU."
SM_MAJOR, SM_MINOR = torch.cuda.get_device_capability()
GPU_NAME = torch.cuda.get_device_name(0)
CUDA_ARCH = f"{SM_MAJOR}.{SM_MINOR}"
SUPPORTS_BF16 = SM_MAJOR >= 8
print(f"PyTorch {torch.__version__} | GPU: {GPU_NAME} | SM {CUDA_ARCH} | BF16={SUPPORTS_BF16}")

if not Path("spancall/__init__.py").is_file():
    if Path("/content/spancall_core/spancall/__init__.py").is_file():
        os.chdir("/content/spancall_core")
    elif Path("/content/spancall/spancall/__init__.py").is_file():
        os.chdir("/content/spancall")
    else:
        target = Path("/content/spancall_core") if IS_COLAB else Path("spancall_core")
        run_cmd(["git", "clone", "--depth", "1", "-b", GIT_BRANCH, GIT_REPO_URL, str(target)])
        os.chdir(target)

if IS_COLAB and AUTO_GIT_PULL and Path(".git").is_dir():
    run_cmd(["git", "fetch", "--depth", "1", "origin", GIT_BRANCH])
    run_cmd(["git", "reset", "--hard", f"origin/{GIT_BRANCH}"])

REPO_ROOT = Path.cwd()
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))
# Clear any PEP 420 namespace 'spancall' shadowed by /content/spancall
for _m in [k for k in list(sys.modules) if k == "spancall" or k.startswith("spancall.")]:
    if getattr(sys.modules[_m], "__file__", None) is None:
        del sys.modules[_m]
print("Working directory:", REPO_ROOT)"""
    ),
    _code(
        """# --- Benchmark Configuration Knobs ---
CHECKPOINT_SOURCE = "convoicon/spancall-lean-v4-modernbert-8k"
# Also works with:
#   "convoicon/spancall-lean-v4-ultrabert"
#   "convoicon/spancall-lean-v3-3"

HF_DATASET_ID = "convoicon/spancall"
HF_DATASET_CONFIG = "v4"

# Tier 1 matched fair eval splits (1,735 rows each = 3,470 rows total)
EVAL_SPLITS = ["fair_hermes_eval", "fair_xlam_eval"]
# Set to e.g. 200 for a quick smoke check, or None for the FULL benchmark
MAX_SAMPLES_PER_SPLIT = None

EVAL_BATCH_SIZE = 16
MAX_TOKENS_PER_BATCH = 65536
RESOLVE_MODE = "two_step"

PT_DTYPES = ["fp32", "fp16", "bf16"] if SUPPORTS_BF16 else ["fp32", "fp16"]
CT2_QUANTIZATIONS = ["float32", "float16", "bfloat16", "int8_float16"] if SUPPORTS_BF16 else ["float32", "float16", "int8_float16"]

SKIP_EXISTING = True  # Reuse cached prediction JSONLs if already complete
HF_TOKEN = os.environ.get("HF_TOKEN") or None

OUT_ROOT = REPO_ROOT / "results" / "ct2_benchmark"
BUNDLE_ROOT = OUT_ROOT / "bundles"
PRED_ROOT = OUT_ROOT / "preds"
DATA_EVAL_DIR = REPO_ROOT / "data" / "eval_v4"
DATA_PROC_DIR = REPO_ROOT / "data" / "processed_v4"
for _d in (OUT_ROOT, BUNDLE_ROOT, PRED_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

run_cmd([
    sys.executable, "-m", "pip", "install", "-q",
    "cmake", "ninja", "pybind11", "safetensors", "huggingface_hub",
    "transformers", "datasets", "matplotlib", "pandas",
])"""
    ),
    _md("## 1. Build / Verify Patched CTranslate2 (CUDA)"),
    _code(
        """# Skip C++ build only if patched ctranslate2 with CUDA is installed AND matches current patch SHA
import hashlib

CT2_DIR = REPO_ROOT / "third_party" / "ctranslate2"
CT2_BUILD = CT2_DIR / "build_cuda"
CT2_INSTALL = CT2_DIR / "install_cuda"
PATCH_FILE = REPO_ROOT / "patches" / "ctranslate2_spancall.patch"
PATCH_STAMP = CT2_DIR / ".applied_patch.sha256"
WANT_PATCH_SHA = hashlib.sha256(PATCH_FILE.read_bytes()).hexdigest() if PATCH_FILE.is_file() else ""
HAVE_PATCH_SHA = PATCH_STAMP.read_text().strip() if PATCH_STAMP.is_file() else ""

def _ct2_cuda_ready() -> bool:
    if WANT_PATCH_SHA and HAVE_PATCH_SHA != WANT_PATCH_SHA:
        return False
    try:
        import ctranslate2
        from ctranslate2.converters.transformers import ModernBertLoader  # noqa: F401
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


if _ct2_cuda_ready():
    import ctranslate2
    print(f"Patched ctranslate2 {ctranslate2.__version__} ({WANT_PATCH_SHA[:12]}) with CUDA already installed — skipping build.")
else:
    if not (CT2_DIR / "CMakeLists.txt").is_file():
        CT2_DIR.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/opennmt/ctranslate2.git", str(CT2_DIR)])
        run_cmd([
            "git", "-C", str(CT2_DIR), "submodule", "update", "--init", "--recursive", "--depth", "1",
            "third_party/spdlog", "third_party/cpu_features", "third_party/thrust", "third_party/cxxopts",
        ])

    if PATCH_FILE.is_file():
        run_cmd(["git", "-C", str(CT2_DIR), "checkout", "--", "."])
        run_cmd(["git", "-C", str(CT2_DIR), "apply", str(PATCH_FILE)])
        PATCH_STAMP.write_text(WANT_PATCH_SHA + "\\n")
        print(f"Applied patches/ctranslate2_spancall.patch ({WANT_PATCH_SHA[:12]}).")

    cmake_bin = shutil.which("cmake") or "cmake"
    nprocs = str(os.cpu_count() or 4)
    run_cmd([
        cmake_bin, "-G", "Ninja", "-S", str(CT2_DIR), "-B", str(CT2_BUILD),
        f"-DCMAKE_INSTALL_PREFIX={CT2_INSTALL}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DWITH_CUDA=ON", "-DWITH_CUDNN=OFF",
        "-DWITH_MKL=OFF", "-DWITH_OPENBLAS=OFF", "-DWITH_RUY=OFF",
        "-DOPENMP_RUNTIME=COMP", "-DBUILD_CLI=OFF", "-DBUILD_TESTS=OFF",
        f"-DCUDA_ARCH_LIST={CUDA_ARCH}",
    ])
    run_cmd([cmake_bin, "--build", str(CT2_BUILD), "--target", "install", "-j", nprocs])

    env = dict(os.environ)
    env["CTRANSLATE2_ROOT"] = str(CT2_INSTALL)
    env["LD_LIBRARY_PATH"] = f"{CT2_INSTALL}/lib:" + env.get("LD_LIBRARY_PATH", "")
    run_cmd([
        sys.executable, "-m", "pip", "install",
        "--no-build-isolation", "--no-deps", "--force-reinstall",
        str(CT2_DIR / "python"),
    ], env=env)

    importlib.invalidate_caches()
    for _sp in site.getsitepackages():
        site.addsitedir(_sp)

    import ctranslate2
    print("Installed ctranslate2:", ctranslate2.__version__, "| CUDA types:", ctranslate2.get_supported_compute_types("cuda"))"""
    ),
    _md("## 2. Prepare Frozen `v4` Fair Eval Benchmark (`data/eval_v4/`)"),
    _code(
        """from datasets import load_dataset
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.eval.llm_parity import verify_eval_manifest

# Download convoicon/spancall (v4) from Hugging Face using hf_row_to_sample_dict
# and build the exact frozen Tier-1 Fair Eval splits (matching spancall_v4_eval.ipynb).
manifest_path = DATA_EVAL_DIR / "manifest.json"
need_build = (not manifest_path.is_file()) or any(not (DATA_EVAL_DIR / f"{sp}.jsonl").is_file() for sp in EVAL_SPLITS)
if need_build:
    v4_raw_dir = REPO_ROOT / "data" / "v4_raw_from_hf"
    v4_raw_dir.mkdir(parents=True, exist_ok=True)
    DATA_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    needed_hf_splits = [
        "hermes_eval", "hermes_test_ood_schema", "hermes_test_ood_para", "hermes_test_adversarial",
        "xlam_eval", "xlam_test_ood_schema", "xlam_test_ood_para", "xlam_test_adversarial",
    ]
    print(f"Downloading {HF_DATASET_ID} ({HF_DATASET_CONFIG}) splits from Hugging Face...")
    for hf_sp in needed_hf_splits:
        out_p = v4_raw_dir / f"{hf_sp}.jsonl"
        ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=hf_sp, token=HF_TOKEN)
        with out_p.open("w", encoding="utf-8") as fh:
            for row in ds:
                fh.write(json.dumps(hf_row_to_sample_dict(row), ensure_ascii=False) + "\\n")
        print(f"  wrote {hf_sp:<28} ({len(ds):,} rows)")

    run_cmd([
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_fair_eval_v4.py"),
        "--data-dir", str(v4_raw_dir),
        "--out-dir", str(DATA_EVAL_DIR),
    ])

verify_eval_manifest(str(DATA_EVAL_DIR))

SPLIT_SAMPLES = {}
for sp in EVAL_SPLITS:
    p = DATA_EVAL_DIR / f"{sp}.jsonl"
    assert p.is_file(), f"Missing eval split: {p}"
    samples = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            samples.append(UnifiedSample.from_dict(json.loads(line)))
            if MAX_SAMPLES_PER_SPLIT is not None and len(samples) >= MAX_SAMPLES_PER_SPLIT:
                break
    SPLIT_SAMPLES[sp] = samples
    n_f = sum(1 for s in samples if str(getattr(s.stratum, "value", s.stratum)) == "F")
    n_a = len(samples) - n_f
    print(f"Loaded {sp:<20}: total={len(samples):,} (Stratum F={n_f:,}, Stratum A={n_a:,})")"""
    ),
    _md("## 3. Convert SpanCall Checkpoint to CTranslate2 Bundles"),
    _code(
        """import time
from spancall.infer.ct2_export import CTranslate2BundleExporter

BUNDLE_PATHS = {}
for quant in CT2_QUANTIZATIONS:
    out_dir = BUNDLE_ROOT / f"bundle_{quant}"
    if (out_dir / "model.bin").is_file() and (out_dir / "spancall_heads.pt").is_file():
        print(f"[{quant:12s}] reusing existing bundle at {out_dir}")
    else:
        t0 = time.perf_counter()
        CTranslate2BundleExporter.from_hub_or_dir(
            CHECKPOINT_SOURCE, out_dir, quantization=quant, token=HF_TOKEN, force=True,
        )
        print(f"[{quant:12s}] converted in {time.perf_counter() - t0:5.1f}s -> {out_dir}")
    BUNDLE_PATHS[quant] = out_dir"""
    ),
    _md("## 4. Run Full Benchmark: PyTorch CUDA vs CTranslate2 CUDA"),
    _code(
        """import gc
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.hub import _resolve_file
from spancall.lean.model import LeanSpanCallModel
from spancall.lean.resolver import LeanResolver
from spancall.model.encoder import SpanCallTransformerEncoder
from spancall.infer.ct2_encoder import load_ct2_resolver


def _load_pytorch_cuda(source: str, dtype_str: str):
    with open(_resolve_file(source, "resolve_config.json", HF_TOKEN), encoding="utf-8") as fh:
        cfg = json.load(fh)
    bb = cfg.get("backbone_name") or cfg.get("backbone")
    trust = bool(cfg.get("trust_remote_code", False))
    tok = AutoTokenizer.from_pretrained(source, token=HF_TOKEN, trust_remote_code=trust)
    bb_cfg = AutoConfig.from_pretrained(bb, trust_remote_code=trust)
    if hasattr(bb_cfg, "reference_compile"):
        bb_cfg.reference_compile = False
    hf_bb = AutoModel.from_config(bb_cfg, trust_remote_code=trust)
    enc = SpanCallTransformerEncoder(model_name_or_path=bb, tokenizer=tok, backbone=hf_bb, trust_remote_code=trust)
    enc.add_marker_tokens(list(SPECIAL_MARKER_TOKENS))
    model = LeanSpanCallModel(
        encoder=enc,
        head_dim=int(cfg["head_dim"]),
        max_span_width=int(cfg.get("max_span_width", 16)),
        hidden_dim=enc.hidden_dim,
    )
    state = torch.load(_resolve_file(source, "model.pt", HF_TOKEN), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().cuda()
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_str]
    model.backbone.to(dtype=dt)
    model.tool_head.to(dtype=torch.float32)
    model.pointer_head.to(dtype=torch.float32)
    torch.cuda.synchronize()
    opts = {
        "max_seq_len": cfg.get("max_seq_len"),
        "max_span_width": int(cfg.get("max_span_width", 16)),
        "max_cands": int(cfg.get("max_cands", 1024)),
        "min_joint_margin": cfg.get("min_joint_margin"),
        "resolve_mode": RESOLVE_MODE,
        "collapse_guard": bool(cfg.get("collapse_guard", True)),
        "prevent_param_collapse": bool(cfg.get("prevent_param_collapse", True)),
    }
    for k in ("max_calls", "call_min_prob", "call_min_prob_ratio"):
        if k in cfg:
            opts[k] = cfg[k]
    return LeanResolver(model=model, encoder=enc, tokenizer=tok, **opts)


def _sample_to_item(s):
    return {
        "candidate_schemas": s.tools,
        "utterance": s.utterance,
        "recent_context": s.recent_context,
        "now": s.current_time_iso,
    }


def _res_to_pred_dict(sample, res, latency_ms: float):
    return {
        "sample_id": sample.sample_id,
        "hit": bool(res.hit),
        "status": str(res.status),
        "tool_name": res.tool_name,
        "payload": res.payload,
        "joint_margin": float(res.joint_margin) if res.joint_margin is not None else 0.0,
        "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
        "error_reason": getattr(res, "error_reason", None),
        "latency_ms": float(latency_ms),
    }


def _count_lines(p: Path) -> int:
    if not p.is_file():
        return 0
    with p.open(encoding="utf-8") as fh:
        return sum(1 for l in fh if l.strip())


def run_backend_eval(backend_slug: str, loader_fn, is_torch_cuda: bool):
    out_dir = PRED_ROOT / backend_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        sp for sp, samps in SPLIT_SAMPLES.items()
        if not (
            SKIP_EXISTING
            and len(samps) > 0
            and (out_dir / f"preds_{sp}.jsonl").is_file()
            and _count_lines(out_dir / f"preds_{sp}.jsonl") == len(samps)
        )
    ]
    timing_path = out_dir / "timing.json"
    timings = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.is_file() else {}

    if not missing:
        print(f"[{backend_slug:22s}] all splits cached in {out_dir}")
        return out_dir, timings

    t_load0 = time.perf_counter()
    resolver = loader_fn()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    timings["load_ms"] = round(load_ms, 1)

    # Warmup on first 4 samples
    warm_items = [_sample_to_item(s) for s in SPLIT_SAMPLES[missing[0]][:4]]
    _ = resolver.resolve_candidates_batch(warm_items, batch_size=min(4, EVAL_BATCH_SIZE), max_tokens_per_batch=MAX_TOKENS_PER_BATCH)
    if is_torch_cuda:
        torch.cuda.synchronize()

    for sp in missing:
        samps = SPLIT_SAMPLES[sp]
        items = [_sample_to_item(s) for s in samps]
        t0 = time.perf_counter()
        results = resolver.resolve_candidates_batch(
            items,
            batch_size=EVAL_BATCH_SIZE,
            num_workers=2,
            max_tokens_per_batch=MAX_TOKENS_PER_BATCH,
        )
        if is_torch_cuda:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        per_sample_ms = (wall_s * 1000.0) / max(len(samps), 1)
        timings[sp] = {
            "wall_s": round(wall_s, 3),
            "ms_per_sample": round(per_sample_ms, 2),
            "samples_per_sec": round(len(samps) / max(wall_s, 1e-9), 2),
        }
        pred_p = out_dir / f"preds_{sp}.jsonl"
        with pred_p.open("w", encoding="utf-8") as fh:
            for s, r in zip(samps, results):
                fh.write(json.dumps(_res_to_pred_dict(s, r, per_sample_ms), default=str) + "\\n")
        print(
            f"[{backend_slug:22s}] {sp:<18} n={len(samps):4d} | "
            f"wall={wall_s:6.2f}s ({per_sample_ms:5.2f} ms/sample, {len(samps)/wall_s:6.1f} ex/s)"
        )

    timing_path.write_text(json.dumps(timings, indent=2) + "\\n", encoding="utf-8")
    del resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir, timings


ALL_BACKENDS = []
BACKEND_DIRS = {}
BACKEND_TIMINGS = {}

for dt in PT_DTYPES:
    slug = f"pytorch_{dt}"
    ALL_BACKENDS.append(slug)
    d, t = run_backend_eval(slug, lambda dt=dt: _load_pytorch_cuda(CHECKPOINT_SOURCE, dt), is_torch_cuda=True)
    BACKEND_DIRS[slug] = d
    BACKEND_TIMINGS[slug] = t

for q in CT2_QUANTIZATIONS:
    slug = f"ct2_{q}"
    ALL_BACKENDS.append(slug)
    d, t = run_backend_eval(
        slug,
        lambda q=q: load_ct2_resolver(BUNDLE_PATHS[q], device="cuda", compute_type=q, resolve_mode=RESOLVE_MODE),
        is_torch_cuda=False,
    )
    BACKEND_DIRS[slug] = d
    BACKEND_TIMINGS[slug] = t"""
    ),
    _md("## 5. Official `ToolCallEvaluator` Accuracy Parity & Agreement Report"),
    _code(
        """import pandas as pd
from IPython.display import Markdown, display
from spancall.eval.toolcall.evaluator import ToolCallEvaluator, payload_equal

tc_eval = ToolCallEvaluator()
REF_BACKEND = "pytorch_fp32"

def _load_preds(slug: str, sp: str):
    p = BACKEND_DIRS[slug] / f"preds_{sp}.jsonl"
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]

def _preds_match(a: dict, b: dict) -> bool:
    if bool(a.get("hit")) != bool(b.get("hit")):
        return False
    if not a.get("hit"):
        return True
    if a.get("tool_name") != b.get("tool_name"):
        return False
    return bool(payload_equal(a.get("payload"), b.get("payload")))

ref_metrics = {}
ref_preds_by_split = {}
for sp in EVAL_SPLITS:
    rp = _load_preds(REF_BACKEND, sp)
    ref_preds_by_split[sp] = rp
    ref_metrics[sp] = tc_eval.evaluate(SPLIT_SAMPLES[sp], rp)

summary_rows = []
mismatch_examples = {}

for sp in EVAL_SPLITS:
    samps = SPLIT_SAMPLES[sp]
    ref_p = ref_preds_by_split[sp]
    ref_exact_f = ref_metrics[sp].metrics_by_stratum.get("F", {}).get("exact_payload_match", 0.0)
    ref_wall = BACKEND_TIMINGS[REF_BACKEND].get(sp, {}).get("wall_s", 0.0)

    for slug in ALL_BACKENDS:
        preds = _load_preds(slug, sp)
        m = tc_eval.evaluate(samps, preds)
        f = m.metrics_by_stratum.get("F", {})
        exact_f = float(f.get("exact_payload_match", 0.0))
        tool_acc_f = float(f.get("tool_accuracy", 0.0))
        param_f1 = float(f.get("param_f1", 0.0))
        hit_f = float(f.get("hit_rate", 0.0))
        p_at_hit = float(f.get("precision_at_hit", 0.0))
        false_hit_a = float(m.false_hit_rate_on_a)

        agree = 0
        margin_diffs = []
        mismatches = []
        for s, rp, pp in zip(samps, ref_p, preds):
            if _preds_match(rp, pp):
                agree += 1
            else:
                if len(mismatches) < 10:
                    mismatches.append({
                        "sample_id": s.sample_id,
                        "stratum": str(getattr(s.stratum, "value", s.stratum)),
                        "utterance": s.utterance[:120],
                        "ref": {"hit": rp["hit"], "tool": rp["tool_name"], "payload": rp["payload"], "margin": round(rp["joint_margin"], 4)},
                        "cand": {"hit": pp["hit"], "tool": pp["tool_name"], "payload": pp["payload"], "margin": round(pp["joint_margin"], 4)},
                    })
            margin_diffs.append(abs(float(rp.get("joint_margin", 0.0)) - float(pp.get("joint_margin", 0.0))))

        mismatch_examples[(slug, sp)] = mismatches
        t_info = BACKEND_TIMINGS[slug].get(sp, {})
        wall_s = float(t_info.get("wall_s", 0.0))
        speedup = (ref_wall / wall_s) if (ref_wall > 0 and wall_s > 0) else 1.0

        summary_rows.append({
            "split": sp,
            "backend": slug,
            "n_F": int(f.get("n", 0)),
            "exact_F": round(exact_f, 4),
            "delta_exact_F_pp": round((exact_f - ref_exact_f) * 100.0, 2),
            "tool_acc_F": round(tool_acc_f, 4),
            "param_F1": round(param_f1, 4),
            "hit_F": round(hit_f, 4),
            "P_at_hit": round(p_at_hit, 4),
            "false_hit_A": round(false_hit_a, 4),
            "agree_vs_pt_fp32_pct": round((agree / max(len(samps), 1)) * 100.0, 2),
            "margin_mae": round(float(np.mean(margin_diffs)), 5),
            "wall_s": round(wall_s, 2),
            "ms_per_ex": round(float(t_info.get("ms_per_sample", 0.0)), 2),
            "speedup_vs_pt_fp32": round(speedup, 2),
        })

df_parity = pd.DataFrame(summary_rows)
df_parity.to_csv(OUT_ROOT / "benchmark_parity_summary.csv", index=False)
(OUT_ROOT / "benchmark_parity_summary.json").write_text(
    json.dumps({"gpu": GPU_NAME, "sm": CUDA_ARCH, "checkpoint": CHECKPOINT_SOURCE, "rows": summary_rows}, indent=2) + "\\n",
    encoding="utf-8",
)

# Render clean Markdown table
md_lines = [
    f"### Benchmark Accuracy Parity (`{CHECKPOINT_SOURCE}` on {GPU_NAME}, B={EVAL_BATCH_SIZE}, `{RESOLVE_MODE}`)",
    "",
    "| Split | Backend | `exact_F` | Δ `exact_F` (pp) | `tool_acc_F` | `param_F1` | `false_hit_A` ↓ | Agree vs PT-fp32 | Margin MAE | ms/ex | Speedup |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for r in summary_rows:
    delta_str = f"{r['delta_exact_F_pp']:+.2f}" if r["backend"] != REF_BACKEND else "ref"
    md_lines.append(
        f"| `{r['split']}` | `{r['backend']}` | {r['exact_F']:.4f} | {delta_str} | "
        f"{r['tool_acc_F']:.4f} | {r['param_F1']:.4f} | {r['false_hit_A']:.4f} | "
        f"{r['agree_vs_pt_fp32_pct']:.2f}% | {r['margin_mae']:.5f} | {r['ms_per_ex']:.2f} | {r['speedup_vs_pt_fp32']:.2f}× |"
    )
display(Markdown("\\n".join(md_lines)))

# Parity assertion for CTranslate2 FP32 vs PyTorch FP32
for r in summary_rows:
    if r["backend"] == "ct2_float32":
        print(
            f"[PARITY CHECK] {r['split']} ct2_float32 vs pytorch_fp32: "
            f"Δexact_F={r['delta_exact_F_pp']:+.2f} pp, agreement={r['agree_vs_pt_fp32_pct']:.2f}%, margin_MAE={r['margin_mae']:.5f}"
        )"""
    ),
    _md("## 6. Mismatch Diff Inspector & Accuracy/Latency Plot"),
    _code(
        """# Print first few mismatches (if any) for each CTranslate2 quantization vs PyTorch FP32
for sp in EVAL_SPLITS:
    for q in CT2_QUANTIZATIONS:
        slug = f"ct2_{q}"
        mm = mismatch_examples.get((slug, sp), [])
        print(f"\\n=== {slug} on {sp}: {len(mm)} sample mismatch(es) shown (capped at 10) ===")
        for ex in mm[:5]:
            print(f"  [{ex['sample_id']} | {ex['stratum']}] {ex['utterance']}")
            print(f"    PT-fp32 : {ex['ref']}")
            print(f"    {slug:<8}: {ex['cand']}")"""
    ),
    _code(
        """import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Left: Macro exact_F across splits per backend
macro = df_parity.groupby("backend", sort=False).agg(
    exact_F=("exact_F", "mean"),
    ms_per_ex=("ms_per_ex", "mean"),
    agree=("agree_vs_pt_fp32_pct", "mean"),
).reset_index()

ax = axes[0]
bars = ax.bar(macro["backend"], macro["exact_F"], color=["#4c78a8" if b.startswith("pytorch") else "#54a24b" for b in macro["backend"]])
ax.set_title("Macro Exact Payload Match (Stratum F)")
ax.set_ylabel("exact_F")
ax.set_ylim(max(0.0, macro["exact_F"].min() - 0.05), min(1.0, macro["exact_F"].max() + 0.03))
ax.tick_params(axis="x", rotation=25)
ax.grid(True, axis="y", alpha=0.3)
for bar, val in zip(bars, macro["exact_F"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=9)

# Right: Mean ms/sample across splits per backend
ax = axes[1]
bars2 = ax.bar(macro["backend"], macro["ms_per_ex"], color=["#4c78a8" if b.startswith("pytorch") else "#54a24b" for b in macro["backend"]])
ax.set_title(f"Mean Latency per Sample (B={EVAL_BATCH_SIZE}, {GPU_NAME})")
ax.set_ylabel("ms / sample (lower is better)")
ax.tick_params(axis="x", rotation=25)
ax.grid(True, axis="y", alpha=0.3)
for bar, val in zip(bars2, macro["ms_per_ex"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.2, f"{val:.2f}ms", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plot_path = OUT_ROOT / "ct2_benchmark_parity.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved chart to:", plot_path)"""
    ),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = _ROOT / "notebooks" / "spancall_ctranslate2_benchmark_parity.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=2)
        fh.write("\n")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
