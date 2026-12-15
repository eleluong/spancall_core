#!/usr/bin/env python3
"""Build ``notebooks/train/spancall_v4_modernbert_8k_train.ipynb``.

Apples-to-apples 8K training notebook on ``answerdotai/ModernBERT-large``
matching ``notebooks/train/spancall_v4_ultrabert_32k_train.ipynb`` (same v3.3
extractive data mix ``hermes`` + ``xlam`` with 1:1 balancing, same seed,
same evaluation, extended to native 8K context).

Usage::

    python scripts/build_v4_modernbert_8k_train_notebook.py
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
        """# SpanCall **v4** — 8K Long-Context Training on `answerdotai/ModernBERT-large`

Apples-to-apples comparison notebook against `spancall_v4_ultrabert_32k_train.ipynb`:
1. **Backbone Compatibility & 1K–8K Scaling Probe:** Verifies `answerdotai/ModernBERT-large` (395M, native 8,192 window, `sdpa` / `flash_attention_2`, `bf16`) latency, VRAM, and gradient flow across `1024, 2048, 4096, 8192`.
2. **Native HF Data Mix (`convoicon/spancall`, config `v4`, `seed=42`):** Pulls pre-aligned `hermes` + `xlam` natively via `datasets.load_dataset` (Parquet/Arrow, no local JSONL prep), matching v3.3 1:1 Hermes/xLAM balancing.
3. **8K Tensorization:** Packs 1–6 candidate tools + up to 5,120 tokens of `<|ctx_recent|>` matching v3.3 dev/train tensorization (`max_pos=1`) and reports `p50 / p95 / max` sequence lengths and truncation counts.
4. **Training (`LeanTrainer`):** Trains `ModernBERT-large` @ 8K in `bf16` with macro-averaged dev early stopping (`dev_hermes`, `dev_xlam`).
5. **Agentic Verification:** Persists `resolve_config.json` and runs the 16-task extended τ-bench suite (`llm_only`, `router_schema`, `prefetch_router`, `shadow`).
6. **Held-Out Two-Step Evaluation (HF `v4` + Frozen `v3.3`):** Evaluates `v4_resolver` on both the native HF `v4` `*_eval` splits (`hermes_eval`, `xlam_eval`) and the frozen v3.3 Tier 1 & Tier 2 splits (`fair_*`, `full_*`, `ood_schema`, `ood_para`, `adversarial`) with `scripts/export_v3_3_results.py` (`audit_report.md`).
7. **Hub Export & Results Archive:** Copies `MODEL_CARD.md`, optionally pushes to `convoicon/spancall-lean-v4-modernbert-8k`, and writes a `.tar.gz` results archive."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Configure Run"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Set before any transformers import to prevent fork contention
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # Avoid fragmentation on variable-length batches
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"

# Try installing prebuilt FlashAttention-2 wheel on Ampere+ CUDA (A100/L4/H100) for ModernBERT unpadding.
# Uses --only-binary=:all: so it never stalls compiling from source; falls back cleanly to SDPA if no wheel matches.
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

# --- Backbone & 8K Context Config ---
BACKBONE             = "answerdotai/ModernBERT-large"
TRUST_REMOTE_CODE    = False
MAX_SEQ_LEN          = 8192      # Native ModernBERT-large window
CONTEXT_BUDGET_TOK   = 5120      # Leaves ~3K tokens for native agent tool schemas + utterance inside 8,192 window
ATTN_IMPLEMENTATION  = "auto"    # "auto" | "flash_attention_2" | "sdpa" | "eager"
TORCH_DTYPE          = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
PACK_TOOLS           = 6         # Match v3.3 floor
MAX_SPAN_WIDTH       = 16
MAX_CANDS            = 1024
MAX_DEV_ROWS         = 2000

# --- Data & Training Knobs (full run: 1.0 fraction x 3 epochs; set 0.2 x 2 for quick test) ---
HF_DATASET_ID          = "convoicon/spancall"
HF_DATASET_CONFIG      = "v4"
DATA_SOURCES           = ["hermes", "xlam"]
DATA_FRACTION          = 1.0       # Fallback fraction for sources not listed in SOURCE_FRACTIONS
SOURCE_FRACTIONS       = {
    "hermes": 1.0,                 # 100% Hermes (~19K 1-call rows; upsampled 1:1 with xLAM when BALANCE_HERMES_TO_XLAM=True)
    "xlam": 1.0,                   # 100% xLAM (~69K 1-call rows)
}
BALANCE_HERMES_TO_XLAM = True      # Match v3.3: upsample Hermes 1:1 with xLAM using fresh per-copy jitter_seed
NUM_WORKERS            = min(8, os.cpu_count() or 2)
NUM_EPOCHS             = 3
MICRO_BATCH_SIZE       = 16        # Packs short xlam/hermes rows (~750-1K tok) up to 16K token cap (use 8 on <=24 GB VRAM)
EFFECTIVE_BATCH        = 128       # accum = 128 / 16 = 8
MAX_TOKENS_PER_BATCH   = 16384     # ~28-30 GB peak VRAM with GRAD_CHECKPOINTING=False (use 12288 on <=24 GB VRAM)
GRAD_CHECKPOINTING     = False     # ~25-30% faster than True; set True on <=24 GB VRAM if OOM
SEED                   = 42

# --- Evaluation Knobs (HF v4 + Frozen v3.3) ---
EVAL_BATCH_SIZE        = 32        # Safe on 32 GB in inference mode (no backward activations)
EVAL_WORKERS           = NUM_WORKERS
MAX_V4_EVAL_ROWS       = 2000
RUN_V3_3_EVAL          = True
EVAL_V3_3_DIR          = str(PROJECT_ROOT / "data" / "eval_v3_3")
ADV_LIMIT              = 500

# --- Output & Optional HF Hub Push ---
EXPERIMENT_NAME        = "spancall_v4_modernbert_8k"
_h_pct                 = int(round(SOURCE_FRACTIONS.get("hermes", DATA_FRACTION) * 100))
_x_pct                 = int(round(SOURCE_FRACTIONS.get("xlam", DATA_FRACTION) * 100))
_bal_tag               = "_bal" if BALANCE_HERMES_TO_XLAM else ""
TENSOR_DIR             = str(PROJECT_ROOT / "data" / f"tensorized_v4_modernbert_8k_h{_h_pct}_x{_x_pct}{_bal_tag}")
RESULTS_DIR          = str(PROJECT_ROOT / "results" / "v4_modernbert_8k")
HF_REPO_ID           = "convoicon/spancall-lean-v4-modernbert-8k"
HF_PUSH_PRIVATE      = True

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HF_TOKEN = getpass("Hugging Face token [optional — Enter to skip]: ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

print(f"Backbone={BACKBONE} | max_seq_len={MAX_SEQ_LEN} | device={DEVICE}")
"""
    ),
    _md("## 1. Backbone Compatibility & 1K–8K Scaling Probe (`ModernBERT-large`)"),
    _code(
        """from IPython.display import Markdown, display
from scripts.train.probe_backbone import _format_report, probe_backbone

PROBE_SEQ_LENS = [1024, 2048, 4096, 8192]
probe_report = probe_backbone(
    BACKBONE,
    trust_remote_code=TRUST_REMOTE_CODE,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    device=DEVICE,
    seq_lens=PROBE_SEQ_LENS,
    iters=3,
    check_backward=True,
    gradient_checkpointing=GRAD_CHECKPOINTING,
)
display(Markdown("### Backbone Probe Report\\n" + _format_report(probe_report)))
import gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""
    ),
    _md(
        "## 2. Load Complex Multi-Turn Data Natively from Hugging Face (`convoicon/spancall`, config `v4`)"
    ),
    _code(
        """import json
import random
import yaml
from pathlib import Path
from datasets import load_dataset

with open("configs/v4_modernbert_8k.yaml", "r", encoding="utf-8") as fh:
    v4_cfg = yaml.safe_load(fh)

v4_cfg["model"]["backbone_name"] = BACKBONE
v4_cfg["model"]["trust_remote_code"] = TRUST_REMOTE_CODE
v4_cfg["model"]["max_seq_len"] = MAX_SEQ_LEN
v4_cfg["model"]["max_span_width"] = MAX_SPAN_WIDTH
v4_cfg["model"]["attn_implementation"] = ATTN_IMPLEMENTATION
# Keep master weights in fp32 for AdamW stability; AMP autocast uses mixed_precision=TORCH_DTYPE (bf16).
v4_cfg["model"]["torch_dtype"] = "fp32"
v4_cfg["data"]["pack_tools"] = PACK_TOOLS
v4_cfg["data"]["recent"]["context_budget_tokens"] = CONTEXT_BUDGET_TOK

COLAB_CFG_PATH = str(PROJECT_ROOT / "configs" / "colab_v4_modernbert_8k.yaml")
with open(COLAB_CFG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(v4_cfg, fh, sort_keys=False)

train_datasets = {}
dev_datasets = {}
for src in DATA_SOURCES:
    ds_tr = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=f"{src}_train")
    ds_dv = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=f"{src}_dev")
    full_tr_n = len(ds_tr)
    src_frac = float(SOURCE_FRACTIONS.get(src, DATA_FRACTION))
    if 0.0 < src_frac < 1.0 and full_tr_n > 0:
        k = max(1, int(round(full_tr_n * src_frac)))
        rng = random.Random(SEED)
        idxs = sorted(rng.sample(range(full_tr_n), k))
        ds_tr = ds_tr.select(idxs)
    if MAX_DEV_ROWS and len(ds_dv) > MAX_DEV_ROWS:
        ds_dv = ds_dv.select(range(MAX_DEV_ROWS))
    train_datasets[src] = ds_tr
    dev_datasets[src] = ds_dv
    print(
        f"Source {src:<20}: train={len(ds_tr):6d}/{full_tr_n:6d} (frac={src_frac}) | "
        f"dev={len(ds_dv):5d}"
    )
"""
    ),
    _md("## 3. 8K Tensorization (`tensorize_sample_lean` @ `MAX_SEQ_LEN=8192`)"),
    _code(
        """from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
from pathlib import Path
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.lean.tensorize import ToolPool, has_positive_targets, tensorize_sample_lean
from spancall.model.masks import CandidateMaskBuilder

tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, trust_remote_code=TRUST_REMOTE_CODE)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})
if hasattr(tok, "model_max_length"):
    tok.model_max_length = MAX_SEQ_LEN
mask_builder = CandidateMaskBuilder(max_seq_len=MAX_SEQ_LEN, max_span_width=MAX_SPAN_WIDTH)

tensor_root = Path(TENSOR_DIR)
tensor_root.mkdir(parents=True, exist_ok=True)

MAX_POS = int(v4_cfg["optimization"].get("max_pos", 1))

def _upsample_with_copy_idx(lines, target_n: int, seed: int):
    # Return target_n (raw_line, copy_idx) pairs for fresh per-copy distractor jitter.
    if not lines or len(lines) >= target_n:
        return [(l, 0) for l in lines[:target_n]]
    out = []
    full_copies, rem = divmod(target_n, len(lines))
    for c_idx in range(full_copies):
        for l in lines:
            out.append((l, c_idx))
    if rem > 0:
        rng = random.Random(int(seed) + full_copies * 31)
        idxs = list(range(len(lines)))
        rng.shuffle(idxs)
        for idx_i in idxs[:rem]:
            out.append((lines[idx_i], full_copies))
    return out


train_by_source = {}
dev_by_source = {}
pool_tools = []
for src in DATA_SOURCES:
    # Match v3.3 softmax CE: keep 1-call rows only
    ds_tr = train_datasets[src].filter(lambda x: x["n_calls"] == 1)
    ds_dv = dev_datasets[src].filter(lambda x: x["n_calls"] == 1)
    tr_l = [json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) for r in ds_tr]
    dv_l = [json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) for r in ds_dv]
    print(f"Source {src:<20} (1-call): train_rows={len(tr_l):6d} | dev_rows={len(dv_l):5d}")
    train_by_source[src] = tr_l
    if dv_l:
        dev_by_source[f"dev_{src}"] = [(l, 0) for l in dv_l]
    for raw in tr_l:
        pool_tools.extend(UnifiedSample.from_dict(json.loads(raw)).tools)

train_pairs = []
if BALANCE_HERMES_TO_XLAM and "hermes" in train_by_source and "xlam" in train_by_source:
    _h_raw = train_by_source["hermes"]
    _x_raw = train_by_source["xlam"]
    _target = max(len(_h_raw), len(_x_raw))
    _h_pairs = _upsample_with_copy_idx(_h_raw, _target, SEED)
    _x_pairs = _upsample_with_copy_idx(_x_raw, _target, SEED + 7)
    train_pairs.extend(_h_pairs)
    train_pairs.extend(_x_pairs)
    print(f"[balance] hermes={len(_h_raw)} -> {len(_h_pairs)} | xlam={len(_x_raw)} -> {len(_x_pairs)}")
    for src, tr_l in train_by_source.items():
        if src not in ("hermes", "xlam"):
            train_pairs.extend([(l, 0) for l in tr_l])
else:
    for tr_l in train_by_source.values():
        train_pairs.extend([(l, 0) for l in tr_l])

random.Random(SEED).shuffle(train_pairs)
pool = ToolPool(pool_tools, seed=SEED)
print(f"Combined ToolPool size: {len(pool)} tools | total train_pairs={len(train_pairs)} | MAX_POS={MAX_POS}")


def _serialize_row(row):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in row.items()}


def _tensorize_one(task):
    i, copy_idx, line, is_train = task
    try:
        sample = UnifiedSample.from_dict(json.loads(line))
        if sample.n_calls > 1:
            return None, 0, "multi_call"
        if sample.n_calls == 0:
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
            include_abstain=False,
        )
        if row is None:
            if ts_stats.get("dropped_over_length"):
                return None, 0, "dropped_over_length"
            return None, 0, "tensorize_none"
        if is_train and not has_positive_targets(row) and not bool(row.get("is_abstain", 0)):
            return None, 0, "no_positive_targets"
        inp = row.get("input_ids")
        n_tok = int(inp.numel()) if hasattr(inp, "numel") else len(inp or [])
        return json.dumps(_serialize_row(row), ensure_ascii=False), n_tok, None
    except Exception as exc:
        return None, 0, f"err:{type(exc).__name__}"


def _tensorize_chunk(chunk_task):
    start_idx, chunk_pairs, is_train = chunk_task
    out_lines = []
    lens = []
    drops = {}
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
    out_path = tensor_root / f"{split_name}.jsonl"
    kept = 0
    drops = Counter()
    seq_lens = []
    chunk_size = 128
    chunks = [
        (i, pairs[i : i + chunk_size], is_train)
        for i in range(0, len(pairs), chunk_size)
    ]
    use_fork = NUM_WORKERS > 1 and len(pairs) >= 128 and "fork" in multiprocessing.get_all_start_methods()
    with out_path.open("w", encoding="utf-8") as fh:
        if use_fork:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as ex:
                for out_lines, lens, c_drops in tqdm(
                    ex.map(_tensorize_chunk, chunks),
                    total=len(chunks),
                    desc=f"tensorize:{split_name} ({NUM_WORKERS}w)",
                    unit="chunk",
                ):
                    drops.update(c_drops)
                    seq_lens.extend(lens)
                    if out_lines:
                        fh.write("\\n".join(out_lines) + "\\n")
                        kept += len(out_lines)
        else:
            for ch in tqdm(chunks, desc=f"tensorize:{split_name}", unit="chunk"):
                out_lines, lens, c_drops = _tensorize_chunk(ch)
                drops.update(c_drops)
                seq_lens.extend(lens)
                if out_lines:
                    fh.write("\\n".join(out_lines) + "\\n")
                    kept += len(out_lines)
    seq_lens.sort()
    p50 = seq_lens[len(seq_lens) // 2] if seq_lens else 0
    p95 = seq_lens[int(len(seq_lens) * 0.95)] if seq_lens else 0
    mx = seq_lens[-1] if seq_lens else 0
    dt = time.perf_counter() - t0
    print(f"[{split_name:<22}] kept={kept:6d}/{len(pairs):6d} ({dt:.1f}s) | seq_len p50={p50} p95={p95} max={mx} | drops={dict(drops)}", flush=True)
    return kept


N_TRAIN = _tensorize_split("t2", train_pairs, is_train=True)
EVAL_SPLITS = []
for dv_name, dv_lines in dev_by_source.items():
    if _tensorize_split(dv_name, dv_lines, is_train=False) > 0:
        EVAL_SPLITS.append(dv_name)
print("Ready eval splits:", EVAL_SPLITS)
"""
    ),
    _md("## 4. Train SpanCall v4 (`LeanTrainer` @ 8K `ModernBERT-large`)"),
    _code(
        """from scripts.train.train_lean import main as train_lean_main

v4_cfg["experiment"]["name"] = EXPERIMENT_NAME
v4_cfg["experiment"]["seed"] = SEED
v4_cfg["experiment"]["output_dir"] = RESULTS_DIR
v4_cfg["experiment"]["data_dir"] = TENSOR_DIR
# Section 2 (prepare_data --fraction) already subsampled by DATA_FRACTION; keep trainer fraction=1.0 to avoid double-subsampling.
v4_cfg["data"]["fraction"] = 1.0

v4_cfg["optimization"]["num_epochs"] = NUM_EPOCHS
v4_cfg["optimization"]["batch_size"] = MICRO_BATCH_SIZE
v4_cfg["optimization"]["effective_batch_size"] = EFFECTIVE_BATCH
v4_cfg["optimization"]["max_tokens_per_batch"] = MAX_TOKENS_PER_BATCH
v4_cfg["optimization"]["mixed_precision"] = TORCH_DTYPE if TORCH_DTYPE in ("bf16", "fp16") else "fp32"
v4_cfg["optimization"]["early_stopping_agg"] = "macro_mean"

v4_cfg.setdefault("training", {})
v4_cfg["training"]["gradient_accumulation_steps"] = max(int(round(EFFECTIVE_BATCH / MICRO_BATCH_SIZE)), 1)
v4_cfg["training"]["gradient_checkpointing"] = GRAD_CHECKPOINTING
v4_cfg["training"]["eval_splits"] = EVAL_SPLITS or ["dev_hermes", "dev_xlam"]
v4_cfg["training"]["eval_limit"] = 5000

with open(COLAB_CFG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(v4_cfg, fh, sort_keys=False)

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
    _md("## 5. Inspect Training Curve, Save `resolve_config.json` & Verify on 16-Task τ-bench"),
    _code(
        """import glob
from scripts.eval.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite
from spancall.hub import load_resolver

exp_root = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_seed{SEED}")
log_path = os.path.join(exp_root, "train_log.jsonl")
if os.path.exists(log_path):
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("event") in ("epoch_eval", "epoch_eval_macro"):
                print(r)

best_cp = os.path.join(exp_root, "best_checkpoint")
if os.path.exists(os.path.join(best_cp, "model.pt")):
    CHECKPOINT_DIR = best_cp
else:
    cps = sorted(glob.glob(os.path.join(exp_root, "**", "model.pt"), recursive=True))
    CHECKPOINT_DIR = os.path.dirname(cps[-1]) if cps else None
assert CHECKPOINT_DIR is not None, f"No model.pt found under {exp_root}"
print("CHECKPOINT_DIR =", CHECKPOINT_DIR)

_rcfg = {
    "version": "v4",
    "backbone_name": BACKBONE,
    "trust_remote_code": bool(TRUST_REMOTE_CODE),
    "head_dim": int(v4_cfg["model"]["head_dim"]),
    "max_seq_len": int(MAX_SEQ_LEN),
    "max_span_width": int(MAX_SPAN_WIDTH),
    "max_cands": int(MAX_CANDS),
    "attn_implementation": ATTN_IMPLEMENTATION,
    "torch_dtype": TORCH_DTYPE,
    "resolve_mode": "two_step",
    "min_joint_margin": 0.02,
    "collapse_guard": True,
    "prevent_param_collapse": True,
}
with open(os.path.join(CHECKPOINT_DIR, "resolve_config.json"), "w", encoding="utf-8") as fh:
    json.dump(_rcfg, fh, indent=2)
    fh.write("\\n")
tok.save_pretrained(CHECKPOINT_DIR)

v4_resolver = load_resolver(
    CHECKPOINT_DIR,
    device=DEVICE,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    trust_remote_code=TRUST_REMOTE_CODE,
)
ext_tasks = build_extended_tau_retail_suite()
v4_summaries, _ = run_simple_tau_retail(
    resolver=v4_resolver,
    backend=DeterministicTauRetailBackend(),
    modes=["llm_only", "router_schema", "prefetch_router", "shadow"],
    tasks=ext_tasks,
    skip_risk_tiers=("high",),
)
display(Markdown("### v4 ModernBERT-8K Verification (16-Task Extended τ-bench, Offline Backend)\\n" + _format_markdown_table(v4_summaries)))
"""
    ),
    _md("## 6a. Two-Step Held-Out Evaluation on HF `v4` `*_eval` Splits"),
    _code(
        """from spancall.eval.toolcall.evaluator import ToolCallEvaluator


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


_tc_eval = ToolCallEvaluator()
v4_eval_summary = {}
_md_rows = [
    "| Split | n | Exact Call | Tool Acc | Param F1 | Hit Rate | Prec@Hit | FalseHit@A | Wall (s) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]

for src in DATA_SOURCES:
    split_name = f"{src}_eval"
    try:
        ds_ev = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=split_name)
    except Exception as exc:
        print(f"[v4-eval] {split_name} unavailable ({exc}) — skipped")
        continue
    ds_ev = ds_ev.filter(lambda x: x["n_calls"] <= 1)
    if MAX_V4_EVAL_ROWS and len(ds_ev) > MAX_V4_EVAL_ROWS:
        ds_ev = ds_ev.select(range(MAX_V4_EVAL_ROWS))
    samples = [UnifiedSample.from_hf_row(row) for row in ds_ev]
    if not samples:
        continue
    batch_in = [
        {
            "candidate_schemas": s.tools,
            "utterance": s.utterance,
            "recent_context": s.recent_context,
            "now": s.current_time_iso,
        }
        for s in samples
    ]
    t0 = time.perf_counter()
    results = v4_resolver.resolve_candidates_batch(
        batch_in,
        batch_size=EVAL_BATCH_SIZE,
        num_workers=min(EVAL_WORKERS, 4),
        max_tokens_per_batch=65536,
    )
    wall_s = time.perf_counter() - t0
    preds = [_res_to_pred_dict(s, res) for s, res in zip(samples, results)]

    out_p = Path(RESULTS_DIR) / f"preds_v4_{split_name}_twostep.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as out_fh:
        for rec in preds:
            out_fh.write(json.dumps(rec, default=str) + "\\n")

    m = _tc_eval.evaluate(samples, preds)
    v4_eval_summary[split_name] = {
        "n": int(m.total_samples),
        "exact_payload_match": float(m.exact_payload_match),
        "tool_accuracy": float(m.tool_accuracy),
        "param_f1": float(m.param_f1),
        "hit_rate": float(m.hit_rate),
        "precision_at_hit": float(m.precision_at_hit),
        "false_hit_rate_on_a": float(m.false_hit_rate_on_a),
        "wall_s": round(wall_s, 1),
    }
    _md_rows.append(
        f"| `{split_name}` | {m.total_samples} | {m.exact_payload_match:.4f} | "
        f"{m.tool_accuracy:.4f} | {m.param_f1:.4f} | {m.hit_rate:.4f} | "
        f"{m.precision_at_hit:.4f} | {m.false_hit_rate_on_a:.4f} | {wall_s:.1f} |"
    )
    print(f"[v4-eval] {split_name:<26} n={len(samples):>5} exact={m.exact_payload_match:.4f} wall={wall_s:.1f}s -> {out_p}")

with open(Path(RESULTS_DIR) / "v4_eval_summary.json", "w", encoding="utf-8") as fh:
    json.dump(v4_eval_summary, fh, indent=2)
    fh.write("\\n")

display(Markdown("### HF `v4` Held-Out Two-Step Evaluation\\n" + "\\n".join(_md_rows)))
"""
    ),
    _md(
        "## 6b. Frozen `v3.3` Tier 1 & Tier 2 Fair Eval + Audited Export (`export_v3_3_results.py`)"
    ),
    _code(
        """from spancall.eval.llm_parity import verify_eval_manifest

if not RUN_V3_3_EVAL:
    print("[v3.3-eval] Skipped (RUN_V3_3_EVAL=False).")
else:
    _manifest_path = Path(EVAL_V3_3_DIR) / "manifest.json"
    if not _manifest_path.is_file():
        _v3_3_raw = Path(PROJECT_ROOT) / "data" / "v3_3_raw_from_hf"
        _v3_3_raw.mkdir(parents=True, exist_ok=True)
        _v3_3_src_splits = [
            "hermes_eval",
            "xlam_eval",
            "hermes_test_ood_schema",
            "xlam_test_ood_schema",
            "hermes_test_ood_para",
            "xlam_test_ood_para",
            "hermes_test_adversarial",
            "xlam_test_adversarial",
        ]
        for _sp in _v3_3_src_splits:
            _dst = _v3_3_raw / f"{_sp}.jsonl"
            if _dst.is_file():
                continue
            try:
                _ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=_sp)
            except Exception as _exc:
                print(f"[v3.3-eval] HF split {_sp} unavailable ({_exc}) — skipped")
                continue
            with _dst.open("w", encoding="utf-8") as _fh:
                for _row in _ds:
                    _fh.write(json.dumps(hf_row_to_sample_dict(_row), ensure_ascii=False) + "\\n")
            print(f"[v3.3-eval] Exported {_sp:<26} n={len(_ds):>5} -> {_dst}")
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "build_fair_eval_v3_3.py"),
                "--data-dir", str(_v3_3_raw),
                "--out-dir", EVAL_V3_3_DIR,
                "--seed", str(SEED),
                "--adv-limit", str(ADV_LIMIT),
            ],
            check=True,
        )

    _v3_3_manifest = verify_eval_manifest(EVAL_V3_3_DIR)
    print("[v3.3-eval] Verified frozen eval manifest:", len(_v3_3_manifest["splits"]), "splits")

    V3_3_TARGET_SPLITS = [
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
    import hashlib

    _split_samples = {}
    _unique_items = []
    _key_to_uidx = {}
    _split_uidxs = {}

    for _sp in V3_3_TARGET_SPLITS:
        if _sp not in _v3_3_manifest["splits"]:
            print(f"[v3.3-eval] {_sp} not in manifest — skipped")
            continue
        _src = Path(EVAL_V3_3_DIR) / _v3_3_manifest["splits"][_sp]["filename"]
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
    print(f"[v3.3-eval] Deduplicated {_total_rows} rows -> {len(_unique_items)} unique inputs (saved {_total_rows - len(_unique_items)} rows)")

    _t0 = time.perf_counter()
    _CHUNK = 4096
    _unique_results = []
    for _c0 in range(0, len(_unique_items), _CHUNK):
        _c1 = min(_c0 + _CHUNK, len(_unique_items))
        _ct0 = time.perf_counter()
        _unique_results.extend(
            v4_resolver.resolve_candidates_batch(
                _unique_items[_c0:_c1],
                batch_size=EVAL_BATCH_SIZE,
                num_workers=min(EVAL_WORKERS, 4),
                max_tokens_per_batch=65536,
            )
        )
        print(f"[v3.3-eval] chunk {_c0:>5}-{_c1:<5} / {len(_unique_items)} ({time.perf_counter() - _ct0:.1f}s)")
    print(f"[v3.3-eval] Total inference wall: {time.perf_counter() - _t0:.1f}s")

    for _sp, _samples in _split_samples.items():
        _out_p = Path(RESULTS_DIR) / f"preds_{_sp}_twostep.jsonl"
        _uidxs = _split_uidxs[_sp]
        with _out_p.open("w", encoding="utf-8") as _out_fh:
            for _s, _uidx in zip(_samples, _uidxs):
                _out_fh.write(json.dumps(_res_to_pred_dict(_s, _unique_results[_uidx]), default=str) + "\\n")
        print(f"[v3.3-eval] wrote {_sp:<30} n={len(_samples):>5} -> {_out_p}")

    EXPORT_DIR = Path(RESULTS_DIR) / "export"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "export_v3_3_results.py"),
            "--eval-dir", EVAL_V3_3_DIR,
            "--results-dir", RESULTS_DIR,
            "--out-dir", str(EXPORT_DIR),
            "--bootstrap-n", "0",
        ],
        check=True,
    )
    print((EXPORT_DIR / "audit_report.md").read_text(encoding="utf-8"))
"""
    ),
    _md("## 7. (Optional) Push v4 ModernBERT-8K Checkpoint to Hugging Face Hub & Archive Results"),
    _code(
        """import shutil

_model_card_src = PROJECT_ROOT / "MODEL_CARD.md"
if _model_card_src.is_file():
    shutil.copy2(_model_card_src, os.path.join(CHECKPOINT_DIR, "README.md"))

if HF_TOKEN and HF_REPO_ID:
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=HF_PUSH_PRIVATE, exist_ok=True)
    api.upload_folder(folder_path=CHECKPOINT_DIR, repo_id=HF_REPO_ID, repo_type="model")
    print(f"[hf] Pushed v4 ModernBERT-8K checkpoint -> https://huggingface.co/{HF_REPO_ID}")
else:
    print("[hf] Skipped push (set HF_TOKEN and HF_REPO_ID to upload).")

_src_manifest = Path(EVAL_V3_3_DIR) / "manifest.json"
if _src_manifest.is_file():
    shutil.copy2(_src_manifest, Path(RESULTS_DIR) / "eval_manifest.json")

# Collect all lightweight artifacts (jsonl, md, json, csv, tex, yaml) into one
# folder + .tar.gz for easy local pull — explicitly excluding model weights.
PULL_DIR = f"{RESULTS_DIR}_pull"
subprocess.run(
    [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "eval" / "collect_run_artifacts.py"),
        "--results-dir", RESULTS_DIR,
        "--out-dir", PULL_DIR,
        "--config", COLAB_CFG_PATH,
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
    build_notebook(Path("notebooks/train/spancall_v4_modernbert_8k_train.ipynb"))
