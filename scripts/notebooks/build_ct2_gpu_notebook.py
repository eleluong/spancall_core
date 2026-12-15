#!/usr/bin/env python3
"""Build ``notebooks/runtime/spancall_ctranslate2_gpu.ipynb``.

Generates a Colab / NVIDIA CUDA GPU notebook for building patched CTranslate2
(with bidirectional sliding-window attention + ModernBERT/UltraBERT support),
converting SpanCall checkpoints, verifying parity against PyTorch CUDA, and
running extensive time-based latency/throughput sweeps (B = 1, 4, 8, 16, 32;
L = 128..4096) plus sustained soak testing on GPU.

Usage::

    .venv/bin/python scripts/build_ct2_gpu_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[2]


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
        """# SpanCall on CTranslate2 (NVIDIA CUDA GPU — Extensive Benchmark Suite)

End-to-end GPU notebook to:
1. **Check out, patch, and compile CTranslate2 with CUDA** (targeting your exact GPU SM architecture so the build finishes in ~2 minutes).
2. **Convert a SpanCall checkpoint** (`convoicon/spancall-lean-v4-modernbert-8k` or `convoicon/spancall-lean-v4-ultrabert`) into CTranslate2 `float16`, `bfloat16` (Ampere+), `int8_float16`, and `float32` bundles.
3. **Verify end-to-end tool-calling parity** (tool choice, extracted payload, and `joint_margin`) against PyTorch CUDA.
4. **Run an extensive time-based Encoder Sweep** across `batch_size ∈ {1, 4, 8, 16, 32}` and `seq_len ∈ {128, 256, 512, 1024, 2048, 4096}` (each point warmed up and timed over sustained duration, comparing CTranslate2 CUDA vs PyTorch CUDA side-by-side with p50/p95/p99, tokens/sec, and VRAM).
5. **Run a sustained End-to-End Soak Test** (60s+ continuous load) to measure steady-state throughput, tail latency (p50/p95/p99/max), and thermal/memory stability, plus plots & CSV/JSON export."""
    ),
    _md("## 0. GPU Check & Workspace Bootstrap"),
    _code(
        """import os
import shutil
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


# Inspect GPU
run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"])

import torch
assert torch.cuda.is_available(), "CUDA GPU required! In Colab: Runtime -> Change runtime type -> GPU."
SM_MAJOR, SM_MINOR = torch.cuda.get_device_capability()
GPU_NAME = torch.cuda.get_device_name(0)
GPU_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
CUDA_ARCH = f"{SM_MAJOR}.{SM_MINOR}"
SUPPORTS_BF16 = SM_MAJOR >= 8
print(f"PyTorch {torch.__version__} | GPU: {GPU_NAME} ({GPU_VRAM_GB:.1f} GB) | SM {CUDA_ARCH} | BF16={SUPPORTS_BF16}")

# Ensure we are in the SpanCall repository root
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
        """# --- Configuration Knobs ---
CHECKPOINT_SOURCE = "convoicon/spancall-lean-v4-modernbert-8k"
# Also works with:
#   "convoicon/spancall-lean-v4-ultrabert"
#   "convoicon/spancall-lean-v3-3"

QUANTIZATIONS = ["float16", "int8_float16", "float32"]
if SUPPORTS_BF16:
    QUANTIZATIONS.insert(1, "bfloat16")

RESOLVE_MODE = "two_step"   # "two_step" or "single_pass"

# Extensive Sweep Configuration
SWEEP_BATCH_SIZES = [1, 4, 8, 16, 32]
SWEEP_SEQ_LENS = [128, 256, 512, 1024, 2048, 4096]
SWEEP_WARMUP_SECS = 2.0      # Time-based GPU warmup per (backend, B, L)
SWEEP_DURATION_SECS = 10.0   # Sustained measurement window per (backend, B, L)
SWEEP_MIN_ITERS = 20         # Minimum timed iterations per (backend, B, L)
SWEEP_MAX_TOKENS_PER_BATCH = 65536  # Skip B*L above this cap (prevents OOM on 16GB T4)

# Sustained End-to-End Soak Test Configuration
SOAK_DURATION_SECS = 60.0    # Sustained continuous load duration per backend (increase to 180-300s for thermal soak)
SOAK_WARMUP_SECS = 5.0

OUT_ROOT = REPO_ROOT / "results" / "ct2_gpu"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# Optional HF token for private repos (leave blank for public repos)
HF_TOKEN = os.environ.get("HF_TOKEN") or None

# Install lightweight build/runtime deps without replacing Colab's torch
run_cmd([
    sys.executable, "-m", "pip", "install", "-q",
    "cmake", "ninja", "pybind11", "safetensors", "huggingface_hub", "transformers", "matplotlib", "pandas",
])"""
    ),
    _md("## 1. Checkout, Patch & Build CTranslate2 with CUDA"),
    _code(
        """CT2_DIR = REPO_ROOT / "third_party" / "ctranslate2"
CT2_BUILD = CT2_DIR / "build_cuda"
CT2_INSTALL = CT2_DIR / "install_cuda"
PATCH_FILE = REPO_ROOT / "patches" / "ctranslate2_spancall.patch"

if not (CT2_DIR / "CMakeLists.txt").is_file():
    CT2_DIR.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/opennmt/ctranslate2.git", str(CT2_DIR)])
    run_cmd(
        [
            "git", "-C", str(CT2_DIR), "submodule", "update", "--init", "--recursive", "--depth", "1",
            "third_party/spdlog", "third_party/cpu_features", "third_party/thrust", "third_party/cxxopts",
        ]
    )

# Apply SpanCall patch (auto-updates if patches/ctranslate2_spancall.patch changed)
import hashlib
PATCH_STAMP = CT2_DIR / ".applied_patch.sha256"
if PATCH_FILE.is_file():
    want_sha = hashlib.sha256(PATCH_FILE.read_bytes()).hexdigest()
    have_sha = PATCH_STAMP.read_text().strip() if PATCH_STAMP.is_file() else ""
    if have_sha == want_sha:
        print(f"Patch already up to date ({want_sha[:12]}).")
    else:
        run_cmd(["git", "-C", str(CT2_DIR), "checkout", "--", "."])
        run_cmd(["git", "-C", str(CT2_DIR), "apply", str(PATCH_FILE)])
        PATCH_STAMP.write_text(want_sha + "\\n")
        print(f"Applied updated patches/ctranslate2_spancall.patch ({want_sha[:12]}).")
else:
    print("WARNING: patches/ctranslate2_spancall.patch not found; assuming third_party/ctranslate2 is already patched.")"""
    ),
    _code(
        """# Configure & compile libctranslate2.so for this GPU's exact SM arch (~2 min on Colab)
cmake_bin = shutil.which("cmake") or "cmake"
nprocs = str(os.cpu_count() or 4)

run_cmd([
    cmake_bin,
    "-G", "Ninja",
    "-S", str(CT2_DIR),
    "-B", str(CT2_BUILD),
    f"-DCMAKE_INSTALL_PREFIX={CT2_INSTALL}",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
    "-DWITH_CUDA=ON",
    "-DWITH_CUDNN=OFF",
    "-DWITH_MKL=OFF",
    "-DWITH_OPENBLAS=OFF",
    "-DWITH_RUY=OFF",
    "-DOPENMP_RUNTIME=COMP",
    "-DBUILD_CLI=OFF",
    "-DBUILD_TESTS=OFF",
    f"-DCUDA_ARCH_LIST={CUDA_ARCH}",
])

run_cmd([cmake_bin, "--build", str(CT2_BUILD), "--target", "install", "-j", nprocs])

# Build & install Python bindings pointing at our freshly built CUDA libctranslate2
env = dict(os.environ)
env["CTRANSLATE2_ROOT"] = str(CT2_INSTALL)
env["LD_LIBRARY_PATH"] = f"{CT2_INSTALL}/lib:" + env.get("LD_LIBRARY_PATH", "")
run_cmd(
    [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "--force-reinstall", str(CT2_DIR / "python")],
    env=env,
)

# Refresh import caches so the running Jupyter kernel sees the newly installed package immediately
import importlib
import site
importlib.invalidate_caches()
for _sp in site.getsitepackages():
    site.addsitedir(_sp)

# Verify CUDA backend
import ctranslate2
print("ctranslate2 version:", ctranslate2.__version__)
print("CUDA compute types :", ctranslate2.get_supported_compute_types("cuda"))
print("CUDA device count  :", ctranslate2.get_cuda_device_count())"""
    ),
    _code(
        """# Quick synthetic parity check (short L=24 + sliding-window L=160) on CUDA
import tempfile
import torch
from transformers import ModernBertConfig, ModernBertModel
from spancall.infer.ct2_export import build_modernbert_ct2_spec
from spancall.infer.ct2_encoder import CTranslate2SpanCallEncoder

torch.manual_seed(42)
cfg = ModernBertConfig(
    vocab_size=256, hidden_size=64, intermediate_size=128,
    num_hidden_layers=4, num_attention_heads=4, max_position_embeddings=512,
    local_attention=128, pad_token_id=0, eos_token_id=1, bos_token_id=2, cls_token_id=2, sep_token_id=1,
)
cfg.reference_compile = False
m = ModernBertModel(cfg).eval().cuda()

class _DummyTok:
    unk_token = "<unk>"
    def get_vocab(self): return {f"t{i}": i for i in range(256)}

spec = build_modernbert_ct2_spec(m.cpu(), _DummyTok())
m.cuda()
spec.validate()

with tempfile.TemporaryDirectory() as td:
    spec.save(td)
    enc = CTranslate2SpanCallEncoder(td, hidden_dim=64, device="cuda", compute_type="float32")
    for L in (24, 160):
        ids = torch.randint(3, 250, (2, L), dtype=torch.long)
        mask = torch.ones_like(ids)
        mask[1, L - 5:] = 0
        with torch.no_grad():
            pt = m(input_ids=ids.cuda(), attention_mask=mask.cuda()).last_hidden_state.cpu()
            ct2 = enc(ids, mask)
        d0 = (pt[0] - ct2[0]).abs().max().item()
        d1 = (pt[1, :L - 5] - ct2[1, :L - 5]).abs().max().item()
        print(f"CUDA FP32 parity L={L:3d}: max_abs_diff row0={d0:.2e}, row1={d1:.2e}")
        assert d0 < 1e-4 and d1 < 1e-4
print("CUDA sliding-window parity PASSED!")"""
    ),
    _md("## 2. Convert SpanCall Checkpoint to CTranslate2 Bundles"),
    _code(
        """import json
import time
from spancall.infer.ct2_export import CTranslate2BundleExporter

BUNDLE_PATHS = {}
for quant in QUANTIZATIONS:
    out_dir = OUT_ROOT / f"bundle_{quant}"
    t0 = time.perf_counter()
    summary = CTranslate2BundleExporter.from_hub_or_dir(
        CHECKPOINT_SOURCE,
        out_dir,
        quantization=quant,
        token=HF_TOKEN,
        force=True,
    )
    dt = time.perf_counter() - t0
    model_mb = (out_dir / "model.bin").stat().st_size / (1024 * 1024)
    heads_mb = (out_dir / "spancall_heads.pt").stat().st_size / (1024 * 1024)
    BUNDLE_PATHS[quant] = out_dir
    print(f"[{quant:12s}] exported in {dt:5.1f}s | model.bin={model_mb:6.1f} MB | heads={heads_mb:4.1f} MB -> {out_dir}")"""
    ),
    _md("## 3. End-to-End Tool Calling Parity (CTranslate2 CUDA vs PyTorch CUDA)"),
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
from scripts.runtime.run_ct2_spancall import DEMO_TOOLS, DEMO_PROMPTS


def load_pytorch_cuda_resolver(source: str, dtype_str: str = "fp16"):
    t0 = time.perf_counter()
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
    load_ms = (time.perf_counter() - t0) * 1000.0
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
    resolver = LeanResolver(model=model, encoder=enc, tokenizer=tok, **opts)
    return resolver, load_ms


def summarize_latencies(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def bench_resolver_timed(resolver, duration_s=10.0, warmup_s=2.0, sync_cuda=False):
    t_end = time.perf_counter() + warmup_s
    idx = 0
    while time.perf_counter() < t_end:
        item = DEMO_PROMPTS[idx % len(DEMO_PROMPTS)]
        resolver.try_resolve_candidates(DEMO_TOOLS, item["utterance"], now=item["now"])
        idx += 1
    if sync_cuda:
        torch.cuda.synchronize()

    times = []
    outputs = {}
    t_start = time.perf_counter()
    idx = 0
    while (time.perf_counter() - t_start) < duration_s or idx < len(DEMO_PROMPTS) * 3:
        item = DEMO_PROMPTS[idx % len(DEMO_PROMPTS)]
        t0 = time.perf_counter()
        r = resolver.try_resolve_candidates(DEMO_TOOLS, item["utterance"], now=item["now"])
        if sync_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
        if item["label"] not in outputs:
            outputs[item["label"]] = (r.hit, r.tool_name, r.payload, round(float(r.joint_margin), 4))
        idx += 1
    stats = summarize_latencies(times)
    stats["outputs"] = outputs
    stats["turns_per_sec"] = len(times) / (time.perf_counter() - t_start)
    return stats


parity_rows = []
pt_dtypes = ["fp16", "bf16", "fp32"] if SUPPORTS_BF16 else ["fp16", "fp32"]
pt_ref_outputs = None

for dt in pt_dtypes:
    pt_res, load_ms = load_pytorch_cuda_resolver(CHECKPOINT_SOURCE, dt)
    st = bench_resolver_timed(pt_res, duration_s=10.0, warmup_s=2.0, sync_cuda=True)
    if dt == "fp32":
        pt_ref_outputs = st["outputs"]
    parity_rows.append((f"PyTorch CUDA ({dt})", load_ms, st))
    del pt_res
    gc.collect()
    torch.cuda.empty_cache()

for quant, bdir in BUNDLE_PATHS.items():
    t0 = time.perf_counter()
    ct2_res = load_ct2_resolver(bdir, device="cuda", compute_type=quant, resolve_mode=RESOLVE_MODE)
    load_ms = (time.perf_counter() - t0) * 1000.0
    st = bench_resolver_timed(ct2_res, duration_s=10.0, warmup_s=2.0, sync_cuda=False)
    parity_rows.append((f"CTranslate2 CUDA ({quant})", load_ms, st))
    del ct2_res
    gc.collect()

print(f"\\n{'Backend':30s} | {'Load ms':>8s} | {'N':>4s} | {'Mean ms':>8s} | {'P50 ms':>7s} | {'P95 ms':>7s} | {'P99 ms':>7s} | {'Turns/s':>7s} | Parity")
print("-" * 112)
for name, load_ms, st in parity_rows:
    matches = sum(1 for k in pt_ref_outputs if st["outputs"][k][:3] == pt_ref_outputs[k][:3])
    print(
        f"{name:30s} | {load_ms:8.1f} | {st['n']:4d} | {st['mean_ms']:8.2f} | "
        f"{st['p50_ms']:7.2f} | {st['p95_ms']:7.2f} | {st['p99_ms']:7.2f} | "
        f"{st['turns_per_sec']:7.2f} | {matches}/{len(pt_ref_outputs)}"
    )"""
    ),
    _md(
        """## 4. Extensive Encoder Sweep: Batch Size (`1, 4, 8, 16, 32`) × Sequence Length (`128..4096`)

Each `(backend, B, L)` cell is warmed up for `SWEEP_WARMUP_SECS` and timed continuously for `SWEEP_DURATION_SECS` (minimum `SWEEP_MIN_ITERS` iterations). Both **CTranslate2 CUDA** (`float16`, `int8_float16`, and `bfloat16` on Ampere+) and **PyTorch CUDA** (`fp16` / `bf16`) are measured on the exact same grid."""
    ),
    _code(
        """import ctranslate2
import pandas as pd


def _timed_loop(fn, warmup_s: float, duration_s: float, min_iters: int):
    # Warmup
    t_end = time.perf_counter() + warmup_s
    fn()
    while time.perf_counter() < t_end:
        fn()
    # Timed window
    latencies = []
    t_start = time.perf_counter()
    while (time.perf_counter() - t_start) < duration_s or len(latencies) < min_iters:
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - t_start
    return latencies, elapsed


sweep_records = []

# 4a. CTranslate2 CUDA sweep
sweep_ct2_quants = [q for q in ("float16", "int8_float16", "bfloat16") if q in BUNDLE_PATHS]
for quant in sweep_ct2_quants:
    backend_name = f"ct2_{quant}"
    print(f"\\n=== Sweeping {backend_name} ===")
    enc = ctranslate2.Encoder(str(BUNDLE_PATHS[quant]), device="cuda", compute_type=quant)
    for L in SWEEP_SEQ_LENS:
        for B in SWEEP_BATCH_SIZES:
            if B * L > SWEEP_MAX_TOKENS_PER_BATCH:
                print(f"  [skip] {backend_name} B={B:2d} L={L:4d} (B*L={B*L} > cap {SWEEP_MAX_TOKENS_PER_BATCH})")
                continue
            ids = [[50281] + [100 + ((i + b) % 5000) for i in range(L - 2)] + [50282] for b in range(B)]

            def _step_ct2():
                out = enc.forward_batch(ids)
                # Force device->host sync so timing reflects true completion
                _ = out.last_hidden_state.to_device(ctranslate2.Device.cpu)

            try:
                lats, elapsed = _timed_loop(_step_ct2, SWEEP_WARMUP_SECS, SWEEP_DURATION_SECS, SWEEP_MIN_ITERS)
                st = summarize_latencies(lats)
                rec = {
                    "backend": backend_name,
                    "batch_size": B,
                    "seq_len": L,
                    "tokens_per_batch": B * L,
                    "iters": st["n"],
                    "elapsed_s": round(elapsed, 2),
                    "batch_mean_ms": st["mean_ms"],
                    "batch_p50_ms": st["p50_ms"],
                    "batch_p95_ms": st["p95_ms"],
                    "batch_p99_ms": st["p99_ms"],
                    "per_ex_mean_ms": st["mean_ms"] / B,
                    "examples_per_sec": (B * st["n"]) / elapsed,
                    "tokens_per_sec": (B * L * st["n"]) / elapsed,
                }
                sweep_records.append(rec)
                print(
                    f"  B={B:2d} L={L:4d} | n={st['n']:4d} | "
                    f"batch={st['mean_ms']:7.2f}ms (p95={st['p95_ms']:7.2f}ms) | "
                    f"per-ex={rec['per_ex_mean_ms']:6.2f}ms | {rec['tokens_per_sec']:9.0f} tok/s"
                )
            except Exception as e:
                print(f"  [OOM/ERR] {backend_name} B={B} L={L}: {e}")
                break
    del enc
    gc.collect()
    torch.cuda.empty_cache()

# 4b. PyTorch CUDA sweep (fp16, plus bf16 on Ampere+)
sweep_pt_dtypes = ["fp16", "bf16"] if SUPPORTS_BF16 else ["fp16"]
for dt in sweep_pt_dtypes:
    backend_name = f"pytorch_{dt}"
    print(f"\\n=== Sweeping {backend_name} ===")
    pt_res, _ = load_pytorch_cuda_resolver(CHECKPOINT_SOURCE, dt)
    backbone = pt_res.model.backbone
    for L in SWEEP_SEQ_LENS:
        for B in SWEEP_BATCH_SIZES:
            if B * L > SWEEP_MAX_TOKENS_PER_BATCH:
                continue
            input_ids = torch.randint(100, 5100, (B, L), dtype=torch.long, device="cuda")
            input_ids[:, 0] = 50281
            input_ids[:, -1] = 50282
            attn_mask = torch.ones_like(input_ids)

            def _step_pt():
                with torch.no_grad():
                    _ = backbone(input_ids, attn_mask)
                torch.cuda.synchronize()

            try:
                torch.cuda.reset_peak_memory_stats()
                lats, elapsed = _timed_loop(_step_pt, SWEEP_WARMUP_SECS, SWEEP_DURATION_SECS, SWEEP_MIN_ITERS)
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                st = summarize_latencies(lats)
                rec = {
                    "backend": backend_name,
                    "batch_size": B,
                    "seq_len": L,
                    "tokens_per_batch": B * L,
                    "iters": st["n"],
                    "elapsed_s": round(elapsed, 2),
                    "batch_mean_ms": st["mean_ms"],
                    "batch_p50_ms": st["p50_ms"],
                    "batch_p95_ms": st["p95_ms"],
                    "batch_p99_ms": st["p99_ms"],
                    "per_ex_mean_ms": st["mean_ms"] / B,
                    "examples_per_sec": (B * st["n"]) / elapsed,
                    "tokens_per_sec": (B * L * st["n"]) / elapsed,
                    "peak_vram_gb": round(peak_gb, 2),
                }
                sweep_records.append(rec)
                print(
                    f"  B={B:2d} L={L:4d} | n={st['n']:4d} | "
                    f"batch={st['mean_ms']:7.2f}ms (p95={st['p95_ms']:7.2f}ms) | "
                    f"per-ex={rec['per_ex_mean_ms']:6.2f}ms | {rec['tokens_per_sec']:9.0f} tok/s | VRAM={peak_gb:.2f}GB"
                )
            except torch.cuda.OutOfMemoryError:
                print(f"  [OOM] {backend_name} B={B} L={L}")
                torch.cuda.empty_cache()
                break
    del pt_res, backbone
    gc.collect()
    torch.cuda.empty_cache()

df_sweep = pd.DataFrame(sweep_records)
df_sweep.to_csv(OUT_ROOT / "sweep_results.csv", index=False)
with open(OUT_ROOT / "sweep_results.json", "w", encoding="utf-8") as fh:
    json.dump({"gpu": GPU_NAME, "sm": CUDA_ARCH, "records": sweep_records}, fh, indent=2)
print(f"\\nSaved {len(df_sweep)} benchmark points to {OUT_ROOT / 'sweep_results.csv'}")
df_sweep.head(20)"""
    ),
    _md("## 5. Sustained End-to-End Soak Test (Steady-State Tail Latency & Throughput)"),
    _code(
        """# Runs continuous end-to-end SpanCall resolution for SOAK_DURATION_SECS per backend
# to measure steady-state GPU clocks, tail latency (p50/p95/p99/max), and stability.
soak_summary = {}

def run_soak(name: str, resolver, sync_cuda: bool):
    print(f"\\nStarting {SOAK_DURATION_SECS:.0f}s soak test for {name} (warmup {SOAK_WARMUP_SECS:.0f}s)...")
    t_warm = time.perf_counter() + SOAK_WARMUP_SECS
    i = 0
    while time.perf_counter() < t_warm:
        item = DEMO_PROMPTS[i % len(DEMO_PROMPTS)]
        resolver.try_resolve_candidates(DEMO_TOOLS, item["utterance"], now=item["now"])
        i += 1
    if sync_cuda:
        torch.cuda.synchronize()

    lats = []
    timestamps = []
    t0_all = time.perf_counter()
    next_log = t0_all + 15.0
    i = 0
    while (time.perf_counter() - t0_all) < SOAK_DURATION_SECS:
        item = DEMO_PROMPTS[i % len(DEMO_PROMPTS)]
        ts = time.perf_counter()
        _ = resolver.try_resolve_candidates(DEMO_TOOLS, item["utterance"], now=item["now"])
        if sync_cuda:
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - ts) * 1000.0
        lats.append(dt_ms)
        timestamps.append(ts - t0_all)
        i += 1
        if time.perf_counter() >= next_log:
            recent = np.asarray(lats[-100:])
            print(
                f"  t={time.perf_counter()-t0_all:5.1f}s | turns={len(lats):5d} | "
                f"recent mean={recent.mean():6.2f}ms p95={np.percentile(recent,95):6.2f}ms"
            )
            next_log += 15.0
    elapsed = time.perf_counter() - t0_all
    st = summarize_latencies(lats)
    st["elapsed_s"] = elapsed
    st["turns_per_sec"] = len(lats) / elapsed
    st["timestamps"] = timestamps
    st["latencies_ms"] = lats
    print(
        f"DONE {name}: {st['n']} turns in {elapsed:.1f}s ({st['turns_per_sec']:.2f} turns/s) | "
        f"mean={st['mean_ms']:.2f}ms p50={st['p50_ms']:.2f}ms p95={st['p95_ms']:.2f}ms "
        f"p99={st['p99_ms']:.2f}ms max={st['max_ms']:.2f}ms"
    )
    return st


# Soak CTranslate2 float16 (and int8_float16)
for q in [q for q in ("float16", "int8_float16") if q in BUNDLE_PATHS]:
    ct2_res = load_ct2_resolver(BUNDLE_PATHS[q], device="cuda", compute_type=q, resolve_mode=RESOLVE_MODE)
    soak_summary[f"ct2_{q}"] = run_soak(f"CTranslate2 CUDA ({q})", ct2_res, sync_cuda=False)
    del ct2_res
    gc.collect()

# Soak PyTorch CUDA fp16 baseline
pt_res, _ = load_pytorch_cuda_resolver(CHECKPOINT_SOURCE, "fp16")
soak_summary["pytorch_fp16"] = run_soak("PyTorch CUDA (fp16)", pt_res, sync_cuda=True)
del pt_res
gc.collect()
torch.cuda.empty_cache()

# Save soak summary (without raw arrays to keep JSON compact)
compact_soak = {
    k: {mk: mv for mk, mv in v.items() if mk not in ("timestamps", "latencies_ms")}
    for k, v in soak_summary.items()
}
with open(OUT_ROOT / "soak_results.json", "w", encoding="utf-8") as fh:
    json.dump({"gpu": GPU_NAME, "sm": CUDA_ARCH, "resolve_mode": RESOLVE_MODE, "soak": compact_soak}, fh, indent=2)

print("\\n=== Sustained Soak Summary ===")
print(f"{'Backend':24s} | {'Turns':>6s} | {'Turns/s':>8s} | {'Mean':>7s} | {'P50':>7s} | {'P95':>7s} | {'P99':>7s} | {'Max':>7s}")
print("-" * 92)
for k, st in compact_soak.items():
    print(
        f"{k:24s} | {st['n']:6d} | {st['turns_per_sec']:8.2f} | "
        f"{st['mean_ms']:7.2f} | {st['p50_ms']:7.2f} | {st['p95_ms']:7.2f} | "
        f"{st['p99_ms']:7.2f} | {st['max_ms']:7.2f}"
    )"""
    ),
    _md("## 6. Plots: Throughput Scaling, Speedup vs PyTorch & Soak Timeline"),
    _code(
        """import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(19, 5))

# Plot 1: Throughput (tokens/sec) vs Batch Size at L=512
ax = axes[0]
sub = df_sweep[df_sweep["seq_len"] == 512]
for backend, grp in sub.groupby("backend"):
    grp = grp.sort_values("batch_size")
    ax.plot(grp["batch_size"], grp["tokens_per_sec"] / 1000.0, marker="o", label=backend)
ax.set_title(f"Encoder Throughput @ L=512 ({GPU_NAME})")
ax.set_xlabel("Batch Size")
ax.set_ylabel("Throughput (k tokens/sec)")
ax.set_xticks(SWEEP_BATCH_SIZES)
ax.grid(True, alpha=0.3)
ax.legend()

# Plot 2: Per-example latency vs Sequence Length at B=8 (or largest available <=8)
ax = axes[1]
target_b = 8 if 8 in df_sweep["batch_size"].values else int(df_sweep["batch_size"].min())
sub2 = df_sweep[df_sweep["batch_size"] == target_b]
for backend, grp in sub2.groupby("backend"):
    grp = grp.sort_values("seq_len")
    ax.plot(grp["seq_len"], grp["per_ex_mean_ms"], marker="s", label=backend)
ax.set_title(f"Per-Example Latency vs Seq Len (B={target_b})")
ax.set_xlabel("Sequence Length (tokens)")
ax.set_ylabel("Mean Latency / Example (ms)")
ax.set_xscale("log", base=2)
ax.grid(True, alpha=0.3)
ax.legend()

# Plot 3: Sustained Soak Latency Timeline
ax = axes[2]
for name, st in soak_summary.items():
    ax.plot(st["timestamps"], st["latencies_ms"], alpha=0.6, linewidth=0.9, label=f"{name} (p50={st['p50_ms']:.1f}ms)")
ax.set_title(f"Sustained {SOAK_DURATION_SECS:.0f}s End-to-End Soak ({RESOLVE_MODE})")
ax.set_xlabel("Elapsed Time (s)")
ax.set_ylabel("Turn Latency (ms)")
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plot_path = OUT_ROOT / "ct2_gpu_benchmark_plots.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved plots to:", plot_path)"""
    ),
    _md("## 7. Interactive Playground"),
    _code(
        """# Edit utterance & tools below to test live on CTranslate2 CUDA
ct2_live = load_ct2_resolver(BUNDLE_PATHS["float16"], device="cuda", compute_type="float16", resolve_mode="two_step")

utterance = "Book me a hotel in Da Nang starting 2026-12-24 for 4 nights."
t0 = time.perf_counter()
res = ct2_live.try_resolve_candidates(DEMO_TOOLS, utterance, now="2026-12-08")
ms = (time.perf_counter() - t0) * 1000.0

print(f"Latency     : {ms:.2f} ms")
print(f"Hit         : {res.hit} ({res.status})")
print(f"Tool        : {res.tool_name}")
print(f"Payload     : {json.dumps(res.payload, indent=2)}")
print(f"Joint Margin: {res.joint_margin:.4f}")"""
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
    out_path = _ROOT / "notebooks" / "runtime" / "spancall_ctranslate2_gpu.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=2)
        fh.write("\n")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
