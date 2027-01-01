#!/usr/bin/env python3
"""Build separate SpanCall v5 training notebooks for ModernBERT-8K and UltraBERT-32K:

- ``notebooks/train/spancall_v5_modernbert_8k_train.ipynb``
- ``notebooks/train/spancall_v5_ultrabert_32k_train.ipynb``

Both notebooks:
1. Pull strictly from HF ``convoicon/spancall`` config ``v5_train``
   (``hermes_train``, ``hermes_dev``, ``hermes_calib``, ``xlam_train``,
   ``xlam_dev``, ``xlam_calib``) — physically isolated from ``v5_eval``.
2. Download & verify ``v5_train/v5_manifest.json`` SHA-256 provenance.
3. Fix Python, NumPy, PyTorch, and CUDA seeds (``SEED = 42``).
4. Tensorize 1:1 balanced Hermes/xLAM (including natural no-tool negatives) and
   train via ``scripts/train/train_lean.py`` (emitting ``train_log.jsonl``).
5. Save ``resolve_config.json`` and calibrate router/abstention confidence
   thresholds strictly on ``*_calib``.
6. Optionally push the v5 checkpoint to Hugging Face Hub and archive results.

Usage::

    python scripts/notebooks/build_v5_train_notebook.py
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
        """# SpanCall **v5** — Clean Training & Calibration (`ModernBERT-8K` / `UltraBERT-32K`)

Canonical **SpanCall v5** training notebook (see [`docs/spec/v5_spec.md`](../../docs/spec/v5_spec.md)):

1. **Zero-Contamination Training Source:** Loads strictly from `convoicon/spancall` (`config="v5_train"`) containing only `train`, `dev`, and `calib` splits (held-out `test_id` and `test_ood_schema` live in `config="v5_eval"`).
2. **Deterministic Seeding & Provenance:** Fixes Python/NumPy/PyTorch/CUDA seeds and records `v5_manifest.json` SHA-256 + git SHA in `train_log.jsonl`.
3. **Dual-Backbone Support:** Switch `BACKBONE_PRESET` between `"modernbert_8k"` (`answerdotai/ModernBERT-large`, 8K) and `"ultrabert_32k"` (`dmis-lab/UltraBERT-380M`, 16K train / 32K native).
4. **Calib-Only Threshold Tuning:** Fits router/abstention confidence gates strictly on `hermes_calib` + `xlam_calib` and saves `calib_thresholds.json` alongside `resolve_config.json`.
5. **Hub Export & Archive:** Optionally pushes `convoicon/spancall-lean-v5-{modernbert-8k|ultrabert-32k}` and bundles `train_log.jsonl` + calibration artifacts."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Seed Environment"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import random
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
    print(f"Cloning repository from {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    res = subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)
    if res.returncode != 0:
        print("git pull note: continuing with local files")

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "pyyaml",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"], check=False)
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable; falling back to SDPA")

import numpy as np
import torch
import transformers
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, "| torch:", torch.__version__, "| transformers:", transformers.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
"""
    ),
    _md("## 1. Configure SpanCall v5 Run"),
    _code(
        """from getpass import getpass

# Choose backbone preset: "modernbert_8k" | "ultrabert_32k"
BACKBONE_PRESET = "modernbert_8k"

_PRESETS = {
    "modernbert_8k": {
        "backbone": "answerdotai/ModernBERT-large",
        "base_yaml": "configs/v4_modernbert_8k.yaml",
        "trust_remote_code": False,
        "max_seq_len": 8192,
        "context_budget_tok": 5120,
        "hf_repo": "convoicon/spancall-lean-v5-modernbert-8k",
    },
    "ultrabert_32k": {
        "backbone": "dmis-lab/UltraBERT-380M",
        "base_yaml": "configs/v4_ultrabert_32k.yaml",
        "trust_remote_code": True,
        "max_seq_len": 16384,
        "context_budget_tok": 12288,
        "hf_repo": "convoicon/spancall-lean-v5-ultrabert-32k",
    },
    "t5gemma2_1b": {
        "backbone": "google/t5gemma-2-1b-1b",
        "base_yaml": "configs/v5_t5gemma2_1b.yaml",
        "trust_remote_code": False,
        "max_seq_len": 8192,
        "context_budget_tok": 5120,
        "hf_repo": "convoicon/spancall-lean-v5-t5gemma2-1b",
    },
}
assert BACKBONE_PRESET in _PRESETS, f"Unknown BACKBONE_PRESET={BACKBONE_PRESET!r}"
_P = _PRESETS[BACKBONE_PRESET]

BACKBONE               = _P["backbone"]
BASE_YAML              = _P["base_yaml"]
TRUST_REMOTE_CODE      = _P["trust_remote_code"]
MAX_SEQ_LEN            = _P["max_seq_len"]
CONTEXT_BUDGET_TOK     = _P["context_budget_tok"]
ATTN_IMPLEMENTATION    = "auto"
TORCH_DTYPE            = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")

# --- v5 Dataset Config (train/dev/calib only) ---
HF_DATASET_ID          = "convoicon/spancall"
HF_DATASET_CONFIG      = "v5_train"
DATA_SOURCES           = ["hermes", "xlam"]
BALANCE_HERMES_TO_XLAM = True
INCLUDE_TRUE_NEGATIVES = True     # Include natural no-tool Hermes turns (n_calls == 0)
PACK_TOOLS             = 6
MAX_SPAN_WIDTH         = 16
MAX_CANDS              = 1024
MAX_POS                = 1

# --- Training Hyperparameters (logged verbatim to train_log.jsonl) ---
SEED                   = 42
NUM_EPOCHS             = 3
MICRO_BATCH_SIZE       = 16       # Use 8 on <=24 GB VRAM
EFFECTIVE_BATCH        = 128      # grad_accum = EFFECTIVE_BATCH // MICRO_BATCH_SIZE
MAX_TOKENS_PER_BATCH   = 16384
GRAD_CHECKPOINTING     = False
NUM_WORKERS            = min(8, os.cpu_count() or 2)

# --- Output & Optional HF Hub Push ---
EXPERIMENT_NAME        = f"spancall_v5_{BACKBONE_PRESET}"
TENSOR_DIR             = str(PROJECT_ROOT / "data" / f"tensors_v5_{BACKBONE_PRESET}")
RESULTS_DIR            = str(PROJECT_ROOT / "results" / f"v5_{BACKBONE_PRESET}")
COLAB_CFG_PATH         = str(Path(RESULTS_DIR) / "v5_train_config.yaml")
PUSH_TO_HUB            = False
HF_TARGET_REPO         = _P["hf_repo"]
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
print("HF_TOKEN:", "set" if HF_TOKEN else "not set (public read-only)")

# Fix all seeds immediately
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
Path(TENSOR_DIR).mkdir(parents=True, exist_ok=True)
print(f"Preset={BACKBONE_PRESET} | Backbone={BACKBONE} | Dataset={HF_DATASET_ID}/{HF_DATASET_CONFIG} | Seed={SEED}")
"""
    ),
    _md("## 2. Load `convoicon/spancall` (`v5_train`) & Verify `v5_manifest.json`"),
    _code(
        """import hashlib
import json
import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download

# Download v5_manifest.json into TENSOR_DIR so train_lean.py records its SHA-256 in train_log.jsonl
manifest_local = Path(TENSOR_DIR) / "v5_manifest.json"
_dl_manifest = hf_hub_download(
    repo_id=HF_DATASET_ID,
    filename=f"{HF_DATASET_CONFIG}/v5_manifest.json",
    repo_type="dataset",
    token=HF_TOKEN or None,
)
manifest_bytes = Path(_dl_manifest).read_bytes()
manifest_local.write_bytes(manifest_bytes)
manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
manifest_data = json.loads(manifest_bytes.decode("utf-8"))
assert manifest_data.get("spec_version") == "v5", "Expected v5 manifest"
for src, gate in (manifest_data.get("contamination_gate") or {}).items():
    assert gate.get("status") == "PASS", f"Contamination gate failed for {src}"
print(f"Verified v5_manifest.json (sha256={manifest_sha[:16]}...)")

v5_train_ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, token=HF_TOKEN or None)
for k, ds in v5_train_ds.items():
    print(f"  loaded {k:<16}: n={len(ds):6d}")

with open(BASE_YAML, "r", encoding="utf-8") as fh:
    v5_cfg = yaml.safe_load(fh)
"""
    ),
    _md("## 3. Tensorize `v5_train` (1:1 Hermes/xLAM Balance, Clean Dev Splits)"),
    _code(
        """import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.lean.tensorize import (
    ToolPool,
    has_positive_targets,
    tensorize_sample_lean,
)
from spancall.model.masks import CandidateMaskBuilder

tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, trust_remote_code=TRUST_REMOTE_CODE)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})
mask_builder = CandidateMaskBuilder(max_span_width=MAX_SPAN_WIDTH)


def _upsample_with_copy_idx(lines, target_n, seed):
    rng = random.Random(seed)
    n = len(lines)
    if n == 0 or target_n <= n:
        return [(l, 0) for l in lines]
    out = [(l, 0) for l in lines]
    copy_idx = 1
    while len(out) < target_n:
        idxs = list(range(n))
        rng.shuffle(idxs)
        for idx in idxs:
            out.append((lines[idx], copy_idx))
            if len(out) >= target_n:
                break
        copy_idx += 1
    return out


allowed_calls = (0, 1) if INCLUDE_TRUE_NEGATIVES else (1,)
train_by_source = {}
dev_by_source = {}
pool_tools = []
for src in DATA_SOURCES:
    ds_tr = v5_train_ds[f"{src}_train"].filter(lambda x: x["n_calls"] in allowed_calls)
    ds_dv = v5_train_ds[f"{src}_dev"].filter(lambda x: x["n_calls"] in allowed_calls)
    tr_l = [json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) for r in ds_tr]
    dv_l = [json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) for r in ds_dv]
    print(f"Source {src:<10} (n_calls in {allowed_calls}): train={len(tr_l):6d} | dev={len(dv_l):5d}")
    train_by_source[src] = tr_l
    if dv_l:
        dev_by_source[f"dev_{src}"] = [(l, 0) for l in dv_l]
    for raw in tr_l:
        pool_tools.extend(UnifiedSample.from_dict(json.loads(raw)).tools)

train_pairs = []
if BALANCE_HERMES_TO_XLAM and "hermes" in train_by_source and "xlam" in train_by_source:
    _target = max(len(train_by_source["hermes"]), len(train_by_source["xlam"]))
    train_pairs.extend(_upsample_with_copy_idx(train_by_source["hermes"], _target, SEED))
    train_pairs.extend(_upsample_with_copy_idx(train_by_source["xlam"], _target, SEED + 7))
else:
    for tr_l in train_by_source.values():
        train_pairs.extend([(l, 0) for l in tr_l])

random.Random(SEED).shuffle(train_pairs)
pool = ToolPool(pool_tools, seed=SEED)
print(f"ToolPool size={len(pool)} | total train_pairs={len(train_pairs)}")


def _serialize_row(row):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in row.items()}


def _tensorize_one(task):
    i, copy_idx, line, is_train = task
    try:
        sample = UnifiedSample.from_dict(json.loads(line))
        if sample.n_calls > 1:
            return None, 0, "multi_call"
        if sample.n_calls == 0 and not INCLUDE_TRUE_NEGATIVES:
            return None, 0, "abstain_skipped"
        ts_stats = {}
        row = tensorize_sample_lean(
            sample,
            tokenizer=tok,
            mask_builder=mask_builder,
            max_seq_len=MAX_SEQ_LEN,
            max_cands=MAX_CANDS,
            max_pos=MAX_POS,
            stats=ts_stats,
            tool_pool=pool if is_train else None,
            pack_tools=PACK_TOOLS if is_train else 1,
            k_recent=64,
            context_budget_tokens=CONTEXT_BUDGET_TOK,
            jitter=is_train,
            jitter_seed=(SEED + int(copy_idx) * 1009 + i) if is_train else SEED,
            jitter_min_tools=1,
            include_abstain=INCLUDE_TRUE_NEGATIVES,
        )
        if row is None:
            return None, 0, "dropped_over_length" if ts_stats.get("dropped_over_length") else "tensorize_none"
        if is_train and not has_positive_targets(row) and not bool(row.get("is_abstain", 0)):
            return None, 0, "no_positive_targets"
        inp = row.get("input_ids")
        n_tok = int(inp.numel()) if hasattr(inp, "numel") else len(inp or [])
        return json.dumps(_serialize_row(row), ensure_ascii=False), n_tok, None
    except Exception as exc:
        return None, 0, f"err:{type(exc).__name__}"


def _tensorize_chunk(chunk_task):
    start_idx, chunk_pairs, is_train = chunk_task
    out_lines, lens, drops = [], [], {}
    for offset, (line, copy_idx) in enumerate(chunk_pairs):
        out_line, n_tok, drop_reason = _tensorize_one((start_idx + offset, copy_idx, line, is_train))
        if drop_reason is not None:
            drops[drop_reason] = drops.get(drop_reason, 0) + 1
            continue
        out_lines.append(out_line)
        lens.append(n_tok)
    return out_lines, lens, drops


def _tensorize_split(split_name: str, pairs, is_train: bool):
    t0 = time.perf_counter()
    out_path = Path(TENSOR_DIR) / f"{split_name}.jsonl"
    kept, drops, seq_lens = 0, Counter(), []
    chunks = [(i, pairs[i : i + 128], is_train) for i in range(0, len(pairs), 128)]
    use_fork = NUM_WORKERS > 1 and len(pairs) >= 128 and "fork" in multiprocessing.get_all_start_methods()
    with out_path.open("w", encoding="utf-8") as fh:
        if use_fork:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as ex:
                for out_lines, lens, c_drops in tqdm(ex.map(_tensorize_chunk, chunks), total=len(chunks), desc=f"tensorize:{split_name}"):
                    drops.update(c_drops)
                    seq_lens.extend(lens)
                    if out_lines:
                        fh.write("\\n".join(out_lines) + "\\n")
                        kept += len(out_lines)
        else:
            for ch in tqdm(chunks, desc=f"tensorize:{split_name}"):
                out_lines, lens, c_drops = _tensorize_chunk(ch)
                drops.update(c_drops)
                seq_lens.extend(lens)
                if out_lines:
                    fh.write("\\n".join(out_lines) + "\\n")
                    kept += len(out_lines)
    seq_lens.sort()
    p50 = seq_lens[len(seq_lens) // 2] if seq_lens else 0
    p95 = seq_lens[int(len(seq_lens) * 0.95)] if seq_lens else 0
    print(f"[{split_name:<14}] kept={kept:6d}/{len(pairs):6d} ({time.perf_counter()-t0:.1f}s) | p50={p50} p95={p95} | drops={dict(drops)}")
    return kept


N_TRAIN = _tensorize_split("t2", train_pairs, is_train=True)
EVAL_SPLITS = [dv_name for dv_name, dv_lines in dev_by_source.items() if _tensorize_split(dv_name, dv_lines, is_train=False) > 0]
print("Ready dev splits:", EVAL_SPLITS)
"""
    ),
    _md("## 4. Train SpanCall v5 (`scripts/train/train_lean.py`)"),
    _code(
        """from scripts.train.train_lean import main as train_lean_main

v5_cfg["experiment"]["name"] = EXPERIMENT_NAME
v5_cfg["experiment"]["seed"] = SEED
v5_cfg["experiment"]["output_dir"] = RESULTS_DIR
v5_cfg["experiment"]["data_dir"] = TENSOR_DIR
v5_cfg["data"]["fraction"] = 1.0

v5_cfg["optimization"]["num_epochs"] = NUM_EPOCHS
v5_cfg["optimization"]["batch_size"] = MICRO_BATCH_SIZE
v5_cfg["optimization"]["effective_batch_size"] = EFFECTIVE_BATCH
v5_cfg["optimization"]["max_tokens_per_batch"] = MAX_TOKENS_PER_BATCH
v5_cfg["optimization"]["mixed_precision"] = TORCH_DTYPE if TORCH_DTYPE in ("bf16", "fp16") else "fp32"
v5_cfg["optimization"]["early_stopping_agg"] = "macro_mean"

v5_cfg.setdefault("training", {})
v5_cfg["training"]["gradient_accumulation_steps"] = max(int(round(EFFECTIVE_BATCH / MICRO_BATCH_SIZE)), 1)
v5_cfg["training"]["gradient_checkpointing"] = GRAD_CHECKPOINTING
v5_cfg["training"]["eval_splits"] = EVAL_SPLITS or ["dev_hermes", "dev_xlam"]
v5_cfg["training"]["eval_limit"] = 5000

with open(COLAB_CFG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(v5_cfg, fh, sort_keys=False)

train_lean_main([
    "--config", COLAB_CFG_PATH,
    "--experiment_name", EXPERIMENT_NAME,
    "--output_dir", RESULTS_DIR,
    "--data_dir", TENSOR_DIR,
    "--stages", "T2",
    "--device", DEVICE,
    "--seed", str(SEED),
])
"""
    ),
    _md("## 5. Persist `resolve_config.json` & Calibrate Router Threshold Strictly on `*_calib`"),
    _code(
        """import glob
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.hub import load_resolver

exp_root = Path(RESULTS_DIR) / f"{EXPERIMENT_NAME}_seed{SEED}"
best_cp = exp_root / "best_checkpoint"
if (best_cp / "model.pt").is_file():
    CHECKPOINT_DIR = str(best_cp)
else:
    cps = sorted(glob.glob(str(exp_root / "**" / "model.pt"), recursive=True))
    CHECKPOINT_DIR = str(Path(cps[-1]).parent) if cps else ""
assert CHECKPOINT_DIR, f"No model.pt found under {exp_root}"
print("CHECKPOINT_DIR =", CHECKPOINT_DIR)

_rcfg = {
    "version": "v5",
    "backbone_name": BACKBONE,
    "trust_remote_code": bool(TRUST_REMOTE_CODE),
    "head_dim": int(v5_cfg["model"]["head_dim"]),
    "max_seq_len": int(MAX_SEQ_LEN),
    "max_span_width": int(MAX_SPAN_WIDTH),
    "max_cands": int(MAX_CANDS),
    "attn_implementation": ATTN_IMPLEMENTATION,
    "torch_dtype": TORCH_DTYPE,
    "resolve_mode": "two_step",
    "min_joint_margin": 0.02,
    "collapse_guard": True,
    "prevent_param_collapse": True,
    "v5_manifest_sha256": manifest_sha,
}
(Path(CHECKPOINT_DIR) / "resolve_config.json").write_text(json.dumps(_rcfg, indent=2) + "\\n", encoding="utf-8")
tok.save_pretrained(CHECKPOINT_DIR)

resolver = load_resolver(
    CHECKPOINT_DIR,
    device=DEVICE,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    trust_remote_code=TRUST_REMOTE_CODE,
)

# Calibrate confidence threshold strictly on *_calib (never on test_id / test_ood_schema)
ev = ToolCallEvaluator()
calib_thresholds = {}
for src in DATA_SOURCES:
    calib_samples = [UnifiedSample.from_hf_row(r) for r in v5_train_ds[f"{src}_calib"]]
    preds = []
    for s in tqdm(calib_samples, desc=f"calib:{src}"):
        res = resolver.try_resolve_candidates(s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso)
        preds.append({
            "sample_id": s.sample_id,
            "hit": bool(res.hit),
            "tool_name": res.tool_name,
            "payload": res.payload,
            "confidence": float(getattr(res, "confidence", 0.0)),
        })
    grid = []
    for tau in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95):
        gated = [
            p if (p["hit"] and p["confidence"] >= tau) else {**p, "hit": False, "payload": None}
            for p in preds
        ]
        m = ev.evaluate(calib_samples, gated)
        f_m = m.metrics_by_stratum["F"]
        a_m = m.metrics_by_stratum["A"]
        grid.append({
            "tau": tau,
            "hit_rate_F": f_m["hit_rate"],
            "precision_at_hit_F": f_m["precision_at_hit"],
            "exact_F": f_m["exact_payload_match"],
            "stratum_a_wrong_call_rate": a_m["stratum_a_wrong_call_rate"],
        })
    calib_thresholds[src] = grid
    print(f"[calib:{src}]", grid)

(Path(CHECKPOINT_DIR) / "calib_thresholds.json").write_text(
    json.dumps(calib_thresholds, indent=2) + "\\n", encoding="utf-8"
)
"""
    ),
    _md("## 6. Optional Push to Hugging Face Hub & Bundle Artifacts"),
    _code(
        """import tarfile
from huggingface_hub import HfApi

if PUSH_TO_HUB:
    api = HfApi(token=HF_TOKEN or None)
    api.create_repo(repo_id=HF_TARGET_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=CHECKPOINT_DIR,
        repo_id=HF_TARGET_REPO,
        repo_type="model",
        commit_message=f"Upload SpanCall v5 {BACKBONE_PRESET} (seed={SEED}, manifest={manifest_sha[:12]})",
    )
    train_log = exp_root / "train_log.jsonl"
    if train_log.is_file():
        api.upload_file(
            path_or_fileobj=str(train_log),
            path_in_repo="train_log.jsonl",
            repo_id=HF_TARGET_REPO,
            repo_type="model",
            commit_message="Upload v5 train_log.jsonl",
        )
    print(f"Pushed checkpoint + train_log.jsonl to https://huggingface.co/{HF_TARGET_REPO}")

bundle_path = Path(RESULTS_DIR) / f"{EXPERIMENT_NAME}_artifacts.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in (exp_root / "train_log.jsonl", exp_root / "summary.json", Path(CHECKPOINT_DIR) / "resolve_config.json", Path(CHECKPOINT_DIR) / "calib_thresholds.json"):
        if p.is_file():
            tar.add(p, arcname=p.name)
print("Saved artifact bundle ->", bundle_path)
"""
    ),
]


PRESET_SPECS = {
    "modernbert_8k": {
        "title": "ModernBERT-8K (`answerdotai/ModernBERT-large`)",
        "out_name": "spancall_v5_modernbert_8k_train.ipynb",
    },
    "ultrabert_32k": {
        "title": "UltraBERT-32K (`dmis-lab/UltraBERT-380M`)",
        "out_name": "spancall_v5_ultrabert_32k_train.ipynb",
    },
    "t5gemma2_1b": {
        "title": "T5Gemma2-1B Text Encoder (`google/t5gemma-2-1b-1b`, 8K window)",
        "out_name": "spancall_v5_t5gemma2_1b_train.ipynb",
    },
}


def build_cells(preset: str) -> List[Dict[str, Any]]:
    title = PRESET_SPECS[preset]["title"]
    cells = [json.loads(json.dumps(c)) for c in CELLS]
    cells[0] = _md(
        f"""# SpanCall **v5** — Clean Training & Calibration: {title}

Canonical **SpanCall v5** training notebook (see [`docs/spec/v5_spec.md`](../../docs/spec/v5_spec.md)):

1. **Zero-Contamination Training Source:** Loads strictly from `convoicon/spancall` (`config="v5_train"`) containing only `train`, `dev`, and `calib` splits (held-out `test_id` and `test_ood_schema` live in `config="v5_eval"`).
2. **Deterministic Seeding & Provenance:** Fixes Python/NumPy/PyTorch/CUDA seeds and records `v5_manifest.json` SHA-256 + git SHA in `train_log.jsonl`.
3. **Calib-Only Threshold Tuning:** Fits router/abstention confidence gates strictly on `hermes_calib` + `xlam_calib` and saves `calib_thresholds.json` alongside `resolve_config.json`.
4. **Hub Export & Archive:** Optionally pushes `convoicon/spancall-lean-v5-{preset.replace('_', '-')}` and bundles `train_log.jsonl` + calibration artifacts."""
    )
    cells[4]["source"] = [
        line.replace('BACKBONE_PRESET = "modernbert_8k"', f'BACKBONE_PRESET = "{preset}"')
        for line in cells[4]["source"]
    ]
    if preset == "t5gemma2_1b":
        cells[2]["source"] = [
            line.replace('GIT_BRANCH   = "main"', 'GIT_BRANCH   = "v6"')
            .replace('"transformers>=4.48"', '"transformers>=5.0"')
            for line in cells[2]["source"]
        ]
        cells[4]["source"] = [
            line.replace("MICRO_BATCH_SIZE       = 16", "MICRO_BATCH_SIZE       = 8")
            .replace("GRAD_CHECKPOINTING     = False", "GRAD_CHECKPOINTING     = True")
            .replace('ATTN_IMPLEMENTATION    = "auto"', 'ATTN_IMPLEMENTATION    = "sdpa"')
            for line in cells[4]["source"]
        ]
        cells.append(_md("## 7. Rust Engine (`spancall-server`) Export, Parity & Frozen Benchmark Evaluation"))
        cells.append(
            _code(
                """import platform
import shutil
import statistics
import time
from datasets import load_dataset
from spancall import SpanCallEngine
from spancall.data.schema import UnifiedSample
from spancall.data.sources.bfcl import BFCLLoader, evaluate_bfcl_predictions
from spancall.eval.toolcall.evaluator import ToolCallEvaluator

RUN_RUST_EVAL = True
RUST_COMPUTE_TYPE = "bfloat16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("float16" if (torch.cuda.is_available() or platform.system() == "Darwin") else "float32")
CANDLE_DIR = Path(RESULTS_DIR) / "candle_bundle"
RUST_EVAL_DIR = Path(RESULTS_DIR) / "rust_eval"
RUST_EVAL_DIR.mkdir(parents=True, exist_ok=True)
RUST_SOCK = f"/tmp/spancall_{EXPERIMENT_NAME}.sock"

if RUN_RUST_EVAL:
    # 1. Export trained T5Gemma2-1B checkpoint to Candle safetensors bundle
    _exp_dtype = "bf16" if RUST_COMPUTE_TYPE == "bfloat16" else ("fp16" if RUST_COMPUTE_TYPE == "float16" else "fp32")
    subprocess.check_call([
        sys.executable, "-m", "spancall.infer.export",
        "--source", str(CHECKPOINT_DIR),
        "--out", str(CANDLE_DIR),
        "--backbone-dtype", _exp_dtype,
    ])
    print("Exported Candle bundle ->", CANDLE_DIR)

    # 2. Build spancall-server if not already present (auto-selects CUDA on Linux GPU or Metal on macOS)
    _server_bin = PROJECT_ROOT / "rust" / "target" / "release" / "spancall-server"
    if not _server_bin.is_file():
        if not shutil.which("cargo"):
            subprocess.check_call("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y", shell=True)
            os.environ["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{os.environ.get('PATH', '')}"
        _cargo_cmd = ["cargo", "build", "--release", "--manifest-path", "rust/Cargo.toml", "-p", "spancall-server"]
        if torch.cuda.is_available():
            _cargo_cmd += ["--features", "cuda"]
        elif platform.system() == "Darwin":
            _cargo_cmd += ["--features", "metal"]
        print("Building Rust server:", " ".join(_cargo_cmd))
        subprocess.check_call(_cargo_cmd)

    # 3. Launch spancall-server on Unix socket
    if Path(RUST_SOCK).exists():
        Path(RUST_SOCK).unlink()
    _rust_dev = "cuda" if torch.cuda.is_available() else ("metal" if platform.system() == "Darwin" else "cpu")
    _srv_log = open(RUST_EVAL_DIR / "spancall_server.log", "w")
    _srv_proc = subprocess.Popen(
        [
            str(_server_bin),
            "--model-dir", str(CANDLE_DIR),
            "--device", _rust_dev,
            "--compute-type", RUST_COMPUTE_TYPE,
            "--unix-socket", RUST_SOCK,
        ],
        stdout=_srv_log,
        stderr=_srv_log,
    )
    try:
        for _ in range(120):
            if Path(RUST_SOCK).exists():
                break
            if _srv_proc.poll() is not None:
                raise RuntimeError(f"spancall-server exited early; see {RUST_EVAL_DIR / 'spancall_server.log'}")
            time.sleep(0.25)
        assert Path(RUST_SOCK).exists(), "Timed out waiting for spancall-server socket"
        _rust_engine = SpanCallEngine.from_remote(unix_socket=RUST_SOCK, resolve_mode="two_step", timeout_s=60.0)
        print(f"Rust spancall-server live on {_rust_dev}/{RUST_COMPUTE_TYPE} ({RUST_SOCK})")

        # 4. Evaluate frozen v5_eval splits (Hermes ID/OOD + xLAM ID/OOD)
        _ev_ds = load_dataset(HF_DATASET_ID, "v5_eval", token=HF_TOKEN or None)
        _evaluator = ToolCallEvaluator()
        _core_summary = {}
        for _sp in ("hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"):
            if _sp not in _ev_ds:
                continue
            _samples = [UnifiedSample.from_hf_row(r) for r in _ev_ds[_sp]]
            _preds, _lats = [], []
            for _s in _samples:
                _t0 = time.perf_counter()
                _r = _rust_engine.resolve(_s.utterance, _s.tools, recent_context=_s.recent_context, now=_s.current_time_iso)
                _lats.append((time.perf_counter() - _t0) * 1000.0)
                _preds.append({
                    "sample_id": _s.sample_id,
                    "hit": bool(_r.hit),
                    "tool_name": _r.tool_name,
                    "payload": _r.payload or {},
                    "accept_probability": float(_r.confidence or 0.0),
                })
            (RUST_EVAL_DIR / f"{_sp}_preds.jsonl").write_text("\\n".join(json.dumps(p) for p in _preds) + "\\n")
            _rep_obj = _evaluator.evaluate(_samples, _preds)
            _rep = _rep_obj.to_dict() if hasattr(_rep_obj, "to_dict") else _rep_obj.__dict__
            _fm = (_rep.get("metrics_by_stratum") or {}).get("F", {})
            _am = (_rep.get("metrics_by_stratum") or {}).get("A", {})
            _p50 = statistics.median(_lats) if _lats else 0.0
            _core_summary[_sp] = {"F": _fm, "A": _am, "p50_ms": _p50}
            print(
                f"[Rust {_sp:22s}] F(n={int(_fm.get('n',0)):4d}): "
                f"exact={_fm.get('exact_payload_match',0)*100:5.2f}% "
                f"hit={_fm.get('hit_rate',0)*100:5.2f}% "
                f"tool={_fm.get('tool_accuracy',0)*100:5.2f}% "
                f"pF1={_fm.get('param_f1',0)*100:5.2f}% | "
                f"A no_call={_am.get('stratum_a_no_call_rate',0)*100:5.1f}% | p50={_p50:.1f}ms"
            )
        (RUST_EVAL_DIR / "core_v5_eval_summary.json").write_text(json.dumps(_core_summary, indent=2))

        # 5. Evaluate BFCL v3 (simple / multiple / irrelevance)
        _bfcl_summary = {}
        for _cat in ("simple", "multiple", "irrelevance"):
            _bsamples = list(BFCLLoader(category=_cat, token=HF_TOKEN or None).load())
            _bpreds = {}
            for _s in _bsamples:
                _t0 = time.perf_counter()
                _r = _rust_engine.resolve(_s.utterance, _s.tools, recent_context=_s.recent_context, now=_s.current_time_iso)
                _bpreds[_s.sample_id] = {
                    "sample_id": _s.sample_id,
                    "hit": bool(_r.hit),
                    "tool_name": _r.tool_name,
                    "payload": _r.payload or {},
                    "confidence": float(_r.confidence or 0.0),
                    "latency_ms": (time.perf_counter() - _t0) * 1000.0,
                }
            _bm = evaluate_bfcl_predictions(_bsamples, _bpreds)
            _bfcl_summary[_cat] = _bm
            print(
                f"[Rust BFCL {_cat:12s}] acc={_bm['accuracy']*100:5.2f}% "
                f"(normal={(_bm['normal_acc'] or 0)*100:5.2f}%, complex={(_bm['complex_acc'] or 0)*100:5.2f}%) "
                f"hit={_bm['hit_rate']*100:5.2f}% p50={_bm['p50_latency_ms']:.1f}ms"
            )
        (RUST_EVAL_DIR / "bfcl_v3_summary.json").write_text(json.dumps(_bfcl_summary, indent=2))

        # 6. Evaluate DecideBench v2 (raw zero-shot)
        _decide_dir = PROJECT_ROOT / "data" / "decidebench"
        if not (_decide_dir / "data" / "v2" / "examples.jsonl").is_file():
            from huggingface_hub import snapshot_download as _snap_dl
            _snap_dl(repo_id="choyiny/decidebench", repo_type="dataset", local_dir=str(_decide_dir), token=HF_TOKEN or None)
        _db_cfg = PROJECT_ROOT / "results" / "v5_external_eval" / "decidebench_v2" / "v5_modernbert_8k" / "cfg_raw_zero_shot.json"
        if not _db_cfg.is_file():
            _db_cfg = RUST_EVAL_DIR / "cfg_raw_zero_shot.json"
            _db_cfg.write_text(json.dumps({"layouts": ["raw_q_state"], "desc_mode": "choose_if", "resolve_mode": "single_pass", "n_perms": 1, "pmi_alpha": 0.0}))
        subprocess.check_call([
            sys.executable, "scripts/decidebench/squeeze_decidebench.py",
            "--backbone-name", EXPERIMENT_NAME,
            "--backend", "rust",
            "--unix-socket", RUST_SOCK,
            "--dataset", "test",
            "--config", str(_db_cfg),
            "--out", str(RUST_EVAL_DIR / "decidebench_raw_zero_shot.json"),
        ], env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)})
    finally:
        _srv_proc.terminate()
        _srv_proc.wait(timeout=10)
        _srv_log.close()
        if Path(RUST_SOCK).exists():
            Path(RUST_SOCK).unlink()
        print("Stopped Rust spancall-server cleanly.")
"""
            )
        )
    return cells


def main() -> int:
    for preset, spec in PRESET_SPECS.items():
        cells = build_cells(preset)
        guard_code_cells(cells)
        out_path = _ROOT / "notebooks" / "train" / spec["out_name"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nb = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.10"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out_path} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
