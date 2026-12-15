#!/usr/bin/env python3
"""Build ``notebooks/train/spancall_v4_1_modernbert_kv_train.ipynb``.

Isolated v4.1 continual-finetuning notebook for ``ModernBERT-large`` 8K with
**Prefix-Causal KV Caching** (uses ``spancall/v4_1/`` on branch
``exp/v4_1_kv_cache_aware_training``, keeping v4 completely untouched).
Optimized for NVIDIA T4 (15 GB VRAM, FP16 + GradScaler + gradient checkpointing)
with post-training Rust installation and Rust-vs-Python KV benchmarking.

Usage::

    python scripts/build_v4_1_modernbert_kv_train_notebook.py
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
        """# SpanCall **v4.1** — ModernBERT-large 8K Prefix-Causal KV-Cache Continual Finetuning (T4-Optimized)

Isolated v4.1 experiment (`exp/v4_1_kv_cache_aware_training` / `spancall.v4_1`):
1. **Starts from v4 weights (`convoicon/spancall-lean-v4-modernbert-8k`)** — zero new special tokens, zero embedding resizing.
2. **T4-Optimized 20% Data Pilot:** Auto-detects T4 (15 GB VRAM, SM 7.5) and enables FP16 + `GradScaler`, gradient checkpointing, `MAX_SEQ_LEN=4096`, and `BATCH_SIZE=4 x GRAD_ACCUM=4` (effective batch 16) while scaling up automatically on L4/A100.
3. **Prefix-Causal Layout (`spancall/v4_1/template_prefix_causal.py`):**
   - **Prefix (`0..P`, cached KV across requests/turns):** static tool/param schemas, `<|ctx_meta|>`, and `<|ctx_enum|>`.
   - **Suffix (`P..P+S`, uncached per-turn):** `<|ctx_time|>`, user `utterance`, `<|ctx_recent|>`, and suffix-side `<|tool|>`, `<|param|>`, `<|none|>` readout anchors.
4. **3-Way Python Accuracy Check, Candle FP16 Export & Rust-vs-Python Benchmark:** Compares `v4_bidir` vs `v4_zeroshot_kv` vs `v4_1_trained_kv`, exports a Candle FP16 bundle (`template_mode="prefix_causal"`), installs Rust (`rustup`), runs `cargo test -p spancall-model`, and benchmarks Rust Candle KV vs Python PyTorch right in Colab."""
    ),
    _md("## 0a. Clone / Pull `spancall_core` (`main`)"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "main"

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd / "spancall_core" / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall_core"
elif (cwd / "spancall" / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    print(f"Cloning {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    subprocess.run(["git", "checkout", GIT_BRANCH], check=False)
    subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)

print("PROJECT_ROOT:", PROJECT_ROOT)
"""
    ),
    _md("## 0b. Install Python Dependencies"),
    _code(
        """subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "datasets", "huggingface_hub", "tqdm", "safetensors",
])
print("Dependencies installed.")
"""
    ),
    _md("## 0c. Check GPU, PyTorch & Transformers"),
    _code(
        """import torch
import transformers

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        "| VRAM:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1),
        "GB | bf16:",
        getattr(torch.cuda, "is_bf16_supported", lambda: False)(),
    )
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
"""
    ),
    _md("## 1a. Configure Checkpoint, Dataset & Pilot Hyperparameters (`DATA_FRACTION=0.20`)"),
    _code(
        """from getpass import getpass

INIT_CHECKPOINT  = "convoicon/spancall-lean-v4-modernbert-8k"
HF_DATASET_ID    = "convoicon/spancall"
HF_DATASET_CFG   = "v4"
DATA_SOURCES     = ["hermes", "xlam"]

OUTPUT_DIR          = "results/v4_1_modernbert_kv"
CANDLE_OUT_DIR      = "results/candle_v4_1_modernbert_kv_fp16"
CANDLE_INT8_OUT_DIR = "results/candle_v4_1_modernbert_kv_int8"
HF_REPO_ID          = "convoicon/spancall-lean-v4-1-modernbert-kv"
PUSH_TO_HUB      = True     # Push right after training (4c) & after Candle export (6b) for local testing
HF_PUSH_PRIVATE  = True

SEED             = 42
DATA_FRACTION    = 0.20     # 20% data pilot to validate KV-cache-aware training theory
MAX_DEV_ROWS     = 500
MAX_SPAN_WIDTH   = 16
MAX_CANDS        = 1024
PACK_TOOLS       = 4

EPOCHS           = 2
BACKBONE_LR      = 2e-5
HEAD_LR          = 1e-4
EVAL_EVERY_STEPS = 100
LOG_EVERY_STEPS  = 25

if PUSH_TO_HUB and not os.environ.get("HF_TOKEN"):
    _tok = getpass("HF_TOKEN [Enter to skip Hub push]: ").strip()
    if _tok:
        os.environ["HF_TOKEN"] = _tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = _tok
    else:
        PUSH_TO_HUB = False
        print("No HF_TOKEN provided; set PUSH_TO_HUB=False.")
print(f"Init checkpoint: {INIT_CHECKPOINT} -> {OUTPUT_DIR} (DATA_FRACTION={DATA_FRACTION}, PUSH_TO_HUB={PUSH_TO_HUB})")
"""
    ),
    _md("## 1b. Auto-Tune GPU Profile (15 GB T4 vs L4 vs A100)"),
    _code(
        """_has_cuda = torch.cuda.is_available()
_vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1024**3) if _has_cuda else 0.0
_bf16_ok = _has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)()

if _has_cuda and _vram_gb <= 18.0:
    # NVIDIA T4 (15 GB usable, Turing SM 7.5): FP16 + GradScaler + gradient checkpointing
    # Length-bucketed MAX_TOKENS_PER_BATCH=4096 keeps VRAM flat (~8-9 GB) instead of spiking to 16 GB.
    GPU_PROFILE               = "T4_15GB"
    AMP_DTYPE                 = "bf16" if _bf16_ok else "fp16"
    GRADIENT_CHECKPOINTING    = True
    MAX_SEQ_LEN               = 4096
    CONTEXT_BUDGET            = 2048
    BATCH_SIZE                = 4
    GRAD_ACCUM                = 4                  # effective batch size = 16
    MAX_TOKENS_PER_BATCH      = 4096
    EVAL_BATCH_SIZE           = 4
    EVAL_MAX_TOKENS_PER_BATCH = 6144
elif _has_cuda and _vram_gb <= 28.0:
    # NVIDIA L4 (22.0 GiB usable, Ada SM 8.9): 4D prefix-causal masks disable FlashAttn-2,
    # so GRADIENT_CHECKPOINTING=True + MAX_TOKENS_PER_BATCH=8192 keeps peak VRAM ~10-12 GiB.
    GPU_PROFILE               = "L4_24GB"
    AMP_DTYPE                 = "bf16" if _bf16_ok else "fp16"
    GRADIENT_CHECKPOINTING    = True
    MAX_SEQ_LEN               = 4096
    CONTEXT_BUDGET            = 2048
    BATCH_SIZE                = 4
    GRAD_ACCUM                = 4
    MAX_TOKENS_PER_BATCH      = 8192
    EVAL_BATCH_SIZE           = 4
    EVAL_MAX_TOKENS_PER_BATCH = 8192
else:
    # A100 / H100 (40–80 GB) or CPU fallback
    GPU_PROFILE               = "A100_PLUS" if _has_cuda else "CPU"
    AMP_DTYPE                 = ("bf16" if _bf16_ok else "fp16") if _has_cuda else "none"
    GRADIENT_CHECKPOINTING    = False
    MAX_SEQ_LEN               = 8192
    CONTEXT_BUDGET            = 4096
    BATCH_SIZE                = 16
    GRAD_ACCUM                = 4
    MAX_TOKENS_PER_BATCH      = 16384
    EVAL_BATCH_SIZE           = 16
    EVAL_MAX_TOKENS_PER_BATCH = 32768

print(
    f"Profile={GPU_PROFILE} (VRAM={_vram_gb:.1f} GB, bf16={_bf16_ok}) | "
    f"amp={AMP_DTYPE} | grad_ckpt={GRADIENT_CHECKPOINTING} | "
    f"max_seq={MAX_SEQ_LEN} | bs<={BATCH_SIZE}x{GRAD_ACCUM} | "
    f"tok_cap={MAX_TOKENS_PER_BATCH} (eval_bs<={EVAL_BATCH_SIZE}, eval_tok_cap={EVAL_MAX_TOKENS_PER_BATCH})"
)
"""
    ),
    _md("## 2a. Load `convoicon/spancall` (`v4`) Train & Dev Splits"),
    _code(
        """import json
import random
from datasets import load_dataset
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict

train_by_source = {}
dev_by_source = {}
for src in DATA_SOURCES:
    ds_tr = load_dataset(HF_DATASET_ID, HF_DATASET_CFG, split=f"{src}_train").filter(lambda x: x["n_calls"] == 1)
    ds_dv = load_dataset(HF_DATASET_ID, HF_DATASET_CFG, split=f"{src}_dev").filter(lambda x: x["n_calls"] == 1)
    if 0.0 < DATA_FRACTION < 1.0:
        rng = random.Random(SEED)
        idxs = sorted(rng.sample(range(len(ds_tr)), max(1, int(round(len(ds_tr) * DATA_FRACTION)))))
        ds_tr = ds_tr.select(idxs)
    if MAX_DEV_ROWS and len(ds_dv) > MAX_DEV_ROWS:
        ds_dv = ds_dv.select(range(MAX_DEV_ROWS))
    train_by_source[src] = [UnifiedSample.from_dict(hf_row_to_sample_dict(r)) for r in ds_tr]
    dev_by_source[src] = [UnifiedSample.from_dict(hf_row_to_sample_dict(r)) for r in ds_dv]
    print(f"{src:<8}: train={len(train_by_source[src]):6d} | dev={len(dev_by_source[src]):5d}")
"""
    ),
    _md("## 2b. Sanity-Check Prefix Byte-Invariance on a Real Sample"),
    _code(
        """from datetime import date
from span_template.template import RecentRow
from spancall.data.align import tooldef_to_template_tool
from spancall.v4_1 import build_input_prefix_causal

s0 = train_by_source[DATA_SOURCES[0]][0]
r1 = build_input_prefix_causal(
    [tooldef_to_template_tool(t) for t in s0.tools],
    s0.utterance,
    now=date(2026, 12, 11),
)
r2 = build_input_prefix_causal(
    [tooldef_to_template_tool(t) for t in s0.tools],
    "Completely different utterance",
    recent_context=[RecentRow(key="user", value="u1")],
    now=date(2027, 1, 1),
)
assert r1.prefix_text == r2.prefix_text
print(
    f"Prefix invariance OK | prefix_chars={r1.prefix_char_end} | "
    f"readout anchors={sum(1 for e in r1.suffix_entries() if e.segment == 'schema')}"
)
"""
    ),
    _md("## 3a. Load Tokenizer, Build `ToolPool`, & Create 1:1 Balanced Train Split"),
    _code(
        """from transformers import AutoTokenizer
from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.lean.tensorize import ToolPool
from spancall.v4_1 import tensorize_prefix_causal_sample

tok = AutoTokenizer.from_pretrained(INIT_CHECKPOINT, use_fast=True)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})

pool_tools = [t for s_list in train_by_source.values() for s in s_list for t in s.tools]
pool = ToolPool(pool_tools, seed=SEED)

def _upsample(items, target_n, seed):
    if len(items) >= target_n:
        return items[:target_n]
    rng = random.Random(seed)
    out = list(items) * (target_n // len(items))
    rem = target_n - len(out)
    if rem > 0:
        out.extend(rng.sample(items, rem))
    return out

h_tr = train_by_source.get("hermes", [])
x_tr = train_by_source.get("xlam", [])
target_n = max(len(h_tr), len(x_tr))
balanced_train = _upsample(h_tr, target_n, SEED) + _upsample(x_tr, target_n, SEED + 7)
random.Random(SEED).shuffle(balanced_train)
print(f"Tokenizer vocab={len(tok)} | ToolPool tools={len(pool.names)} | balanced_train={len(balanced_train)}")
"""
    ),
    _md("## 3b. Tensorize `train_rows` (`tensorize_prefix_causal_sample`)"),
    _code(
        """train_stats = {}
train_rows = []
for idx, sample in enumerate(balanced_train):
    row = tensorize_prefix_causal_sample(
        sample,
        tok,
        max_seq_len=MAX_SEQ_LEN,
        max_span_width=MAX_SPAN_WIDTH,
        max_cands=MAX_CANDS,
        context_budget_tokens=CONTEXT_BUDGET,
        tool_pool=pool,
        pack_tools=PACK_TOOLS,
        jitter=True,
        jitter_seed=SEED + idx,
        stats=train_stats,
    )
    if row is not None and bool((row["pos_indices"] >= 0).any()):
        train_rows.append(row)

kept = max(1, len(train_rows))
print(f"Tensorized train_rows={len(train_rows)} (from {len(balanced_train)})")
print(
    f"Mean prefix_tok={train_stats.get('prefix_tokens_sum', 0) / kept:.1f} | "
    f"mean suffix_tok={train_stats.get('suffix_tokens_sum', 0) / kept:.1f} | "
    f"dropped_over_length={train_stats.get('dropped_over_length', 0)}"
)
"""
    ),
    _md("## 3c. Tensorize `dev_rows`"),
    _code(
        """dev_rows = []
for src, samples in dev_by_source.items():
    for sample in samples:
        row = tensorize_prefix_causal_sample(
            sample,
            tok,
            max_seq_len=MAX_SEQ_LEN,
            max_span_width=MAX_SPAN_WIDTH,
            max_cands=MAX_CANDS,
            context_budget_tokens=CONTEXT_BUDGET,
            tool_pool=None,
            pack_tools=1,
            jitter=False,
        )
        if row is not None:
            dev_rows.append(row)

print(f"Tensorized dev_rows={len(dev_rows)}")
"""
    ),
    _md("## 4a. Run Continual Finetuning (`train_v4_1_prefix_causal`)"),
    _code(
        """from spancall.v4_1 import train_v4_1_prefix_causal

summary = train_v4_1_prefix_causal(
    checkpoint_source=INIT_CHECKPOINT,
    train_rows=train_rows,
    dev_rows=dev_rows,
    output_dir=OUTPUT_DIR,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    grad_accum=GRAD_ACCUM,
    max_tokens_per_batch=MAX_TOKENS_PER_BATCH,
    eval_max_tokens_per_batch=EVAL_MAX_TOKENS_PER_BATCH,
    backbone_lr=BACKBONE_LR,
    head_lr=HEAD_LR,
    eval_every_steps=EVAL_EVERY_STEPS,
    eval_batch_size=EVAL_BATCH_SIZE,
    log_every_steps=LOG_EVERY_STEPS,
    amp_dtype=AMP_DTYPE,
    gradient_checkpointing=GRADIENT_CHECKPOINTING,
    seed=SEED,
)
print("Training finished:", {k: v for k, v in summary.items() if k != "history"})
"""
    ),
    _md("## 4b. Inspect Saved Checkpoint & Free Training VRAM"),
    _code(
        """import gc

out_files = sorted(p.name for p in Path(OUTPUT_DIR).iterdir()) if Path(OUTPUT_DIR).is_dir() else []
print("Saved files in", OUTPUT_DIR, ":", out_files)
print("Dev history:", summary.get("history", []))

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print("CUDA cache cleared.")
"""
    ),
    _md("## 4c. Push Trained Checkpoint to Hugging Face Hub (Before Testing)"),
    _code(
        """if PUSH_TO_HUB:
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = getpass("HF_TOKEN: ").strip()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(HF_REPO_ID, private=HF_PUSH_PRIVATE, exist_ok=True)
    api.upload_folder(
        folder_path=OUTPUT_DIR,
        repo_id=HF_REPO_ID,
        commit_message="Upload v4.1 KV-cache-aware trained checkpoint (post-training)",
    )
    print(f"Uploaded checkpoint {OUTPUT_DIR} -> https://huggingface.co/{HF_REPO_ID} (private={HF_PUSH_PRIVATE})")
else:
    print("PUSH_TO_HUB=False; skipped post-training Hub upload.")
"""
    ),
    _md("## 5a. Load & Tensorize Aligned `eval_v4` Split (Bidirectional vs Prefix-Causal)"),
    _code(
        """import contextlib
import gc
from spancall.lean.tensorize import LeanBatchCollate, tensorize_sample_lean
from spancall.model.masks import CandidateMaskBuilder
from spancall.v4_1.tensorize import collate_prefix_causal
from spancall.v4_1.train import load_v4_for_prefix_causal_finetune

dev = "cuda" if torch.cuda.is_available() else "cpu"
init_model, init_kv_enc, eval_tok, eval_cfg = load_v4_for_prefix_causal_finetune(
    INIT_CHECKPOINT, device=dev
)
init_model.eval()
init_kv_enc.eval()
pad_id = int(
    getattr(eval_tok, "pad_token_id", None)
    if getattr(eval_tok, "pad_token_id", None) is not None
    else eval_cfg.get("pad_token_id", 0)
)
mask_builder = CandidateMaskBuilder(max_seq_len=MAX_SEQ_LEN, max_span_width=MAX_SPAN_WIDTH)

v4_rows_by_src = {}
v4_1_rows_by_src = {}
for src in DATA_SOURCES:
    ds_ev = load_dataset(HF_DATASET_ID, HF_DATASET_CFG, split=f"{src}_eval").filter(
        lambda x: x["n_calls"] == 1
    )
    ev_samples = [UnifiedSample.from_dict(hf_row_to_sample_dict(r)) for r in ds_ev][:MAX_DEV_ROWS]
    ev_pool = ToolPool([t for s in ev_samples for t in s.tools], seed=SEED)
    r_v4, r_v4_1 = [], []
    for s in ev_samples:
        pool_arg = ev_pool if len(s.tools) == 1 else None
        pack_arg = 2 if len(s.tools) == 1 else 1
        row_v4 = tensorize_sample_lean(
            s,
            eval_tok,
            mask_builder,
            max_seq_len=MAX_SEQ_LEN,
            max_cands=MAX_CANDS,
            context_budget_tokens=CONTEXT_BUDGET,
            tool_pool=pool_arg,
            pack_tools=pack_arg,
            jitter=False,
        )
        row_v4_1 = tensorize_prefix_causal_sample(
            s,
            eval_tok,
            max_seq_len=MAX_SEQ_LEN,
            max_span_width=MAX_SPAN_WIDTH,
            max_cands=MAX_CANDS,
            context_budget_tokens=CONTEXT_BUDGET,
            tool_pool=pool_arg,
            pack_tools=pack_arg,
            jitter=False,
        )
        if (
            row_v4 is not None
            and row_v4_1 is not None
            and bool((row_v4["pos_indices"] >= 0).any())
            and bool((row_v4_1["pos_indices"] >= 0).any())
        ):
            r_v4.append(row_v4)
            r_v4_1.append(row_v4_1)
    v4_rows_by_src[src] = r_v4
    v4_1_rows_by_src[src] = r_v4_1
    print(f"Aligned {src}_eval rows: {len(r_v4)}")
"""
    ),
    _md("## 5b. Evaluate `v4` Bidirectional & `v4` Zero-Shot KV Baselines"),
    _code(
        """from spancall.v4_1.train import make_token_budget_batches


def _eval_model(
    model,
    rows,
    *,
    kv_enc=None,
    pad_token_id=0,
    device=dev,
    batch_size=EVAL_BATCH_SIZE,
    max_tokens_per_batch=EVAL_MAX_TOKENS_PER_BATCH,
):
    collator = None if kv_enc is not None else LeanBatchCollate()
    _torch_amp = (
        torch.bfloat16
        if AMP_DTYPE == "bf16"
        else (torch.float16 if AMP_DTYPE == "fp16" else None)
    )
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=_torch_amp)
        if (_torch_amp is not None and str(device).startswith("cuda"))
        else contextlib.nullcontext()
    )
    tool_ok = tool_tot = ptr_ok = ptr_tot = 0
    with torch.no_grad():
        for chunk in make_token_budget_batches(
            rows,
            batch_size=batch_size,
            max_tokens_per_batch=max_tokens_per_batch,
            shuffle=False,
        ):
            if kv_enc is not None:
                batch = collate_prefix_causal(chunk, pad_token_id=pad_token_id)
            else:
                batch = collator(chunk)
                batch["input_ids"] = torch.where(
                    batch["attention_mask"] == 0,
                    torch.full_like(batch["input_ids"], int(pad_token_id)),
                    batch["input_ids"],
                )
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            with amp_ctx:
                if kv_enc is not None:
                    h = kv_enc(batch["input_ids"], batch["attention_mask"], batch["prefix_lens"])
                else:
                    h = model.backbone(batch["input_ids"], attention_mask=batch["attention_mask"])
            h = h.float()
            tp = batch["tool_positions"]
            valid_t = tp >= 0
            t_emb = torch.gather(h, 1, tp.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1)))
            t_logits = model.tool_head(t_emb, cls_embedding=h[:, 0, :]).masked_fill(~valid_t, -1e4)
            pred_t = t_logits.argmax(-1)
            tt = batch["tool_targets"]
            m_t = tt >= 0
            tool_ok += int((pred_t[m_t] == tt[m_t]).sum().item())
            tool_tot += int(m_t.sum().item())

            pp = batch["param_positions"]
            valid_p = pp >= 0
            p_emb = torch.gather(h, 1, pp.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1)))
            s_logits = model.pointer_head(
                p_emb, h, {"starts": batch["cand_starts"], "ends": batch["cand_ends"]}
            )["span_logits"]
            pred_c = s_logits.argmax(-1)
            pos = batch["pointer_positives"]
            has_pos = (pos >= 0).any(-1) & valid_p
            matched = (pos == pred_c.unsqueeze(-1)).any(-1)
            ptr_ok += int((matched & has_pos).sum().item())
            ptr_tot += int(has_pos.sum().item())
    return {
        "n_rows": len(rows),
        "h1_ok": tool_ok,
        "h1_tot": tool_tot,
        "h1_acc": tool_ok / max(1, tool_tot),
        "h3_ok": ptr_ok,
        "h3_tot": ptr_tot,
        "h3_acc": ptr_ok / max(1, ptr_tot),
    }


def _agg_overall(per_src):
    h1_ok = sum(v["h1_ok"] for v in per_src.values())
    h1_tot = sum(v["h1_tot"] for v in per_src.values())
    h3_ok = sum(v["h3_ok"] for v in per_src.values())
    h3_tot = sum(v["h3_tot"] for v in per_src.values())
    return {
        "n_rows": sum(v["n_rows"] for v in per_src.values()),
        "h1_ok": h1_ok,
        "h1_tot": h1_tot,
        "h1_acc": h1_ok / max(1, h1_tot),
        "h3_ok": h3_ok,
        "h3_tot": h3_tot,
        "h3_acc": h3_ok / max(1, h3_tot),
    }


comparison = {"v4_bidir": {}, "v4_zeroshot_kv": {}, "v4_1_trained_kv": {}}
for src in DATA_SOURCES:
    comparison["v4_bidir"][src] = _eval_model(
        init_model, v4_rows_by_src[src], kv_enc=None, pad_token_id=pad_id, device=dev
    )
    comparison["v4_zeroshot_kv"][src] = _eval_model(
        init_model, v4_1_rows_by_src[src], kv_enc=init_kv_enc, pad_token_id=pad_id, device=dev
    )
    b, z = comparison["v4_bidir"][src], comparison["v4_zeroshot_kv"][src]
    print(
        f"[{src}] v4_bidir H1={b['h1_acc']*100:.2f}% H3={b['h3_acc']*100:.2f}% | "
        f"v4_zeroshot_kv H1={z['h1_acc']*100:.2f}% H3={z['h3_acc']*100:.2f}%"
    )

del init_model, init_kv_enc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
"""
    ),
    _md("## 5c. Evaluate `v4.1` Trained KV & Print 3-Way Comparison Table"),
    _code(
        """trained_model, trained_kv_enc, _, _ = load_v4_for_prefix_causal_finetune(OUTPUT_DIR, device=dev)
trained_model.eval()
trained_kv_enc.eval()
for src in DATA_SOURCES:
    comparison["v4_1_trained_kv"][src] = _eval_model(
        trained_model, v4_1_rows_by_src[src], kv_enc=trained_kv_enc, pad_token_id=pad_id, device=dev
    )

for k in comparison:
    comparison[k]["overall"] = _agg_overall({s: comparison[k][s] for s in DATA_SOURCES})

print("\\n### Post-Training Accuracy Comparison (Held-Out `eval_v4`)\\n")
print("| Split | System | H1 tool_acc | H3 param_top1 | H1 delta vs v4_bidir | H3 delta vs v4_bidir | H3 delta vs zeroshot_kv |")
print("|:---|:---|---:|---:|---:|---:|---:|")
for sp in [*DATA_SOURCES, "overall"]:
    b = comparison["v4_bidir"][sp]
    z = comparison["v4_zeroshot_kv"][sp]
    t = comparison["v4_1_trained_kv"][sp]
    for name, m in (("v4_bidir", b), ("v4_zeroshot_kv", z), ("v4_1_trained_kv", t)):
        dh1 = (m["h1_acc"] - b["h1_acc"]) * 100.0
        dh3 = (m["h3_acc"] - b["h3_acc"]) * 100.0
        dz3 = (m["h3_acc"] - z["h3_acc"]) * 100.0
        print(
            f"| {sp} | `{name}` | {m['h1_acc']*100:.2f}% | {m['h3_acc']*100:.2f}% | "
            f"{dh1:+.2f} pp | {dh3:+.2f} pp | {dz3:+.2f} pp |"
        )
"""
    ),
    _md("## 5d. Verify Prefix Invariance (`0.0` Drift) & Save `post_train_comparison.json`"),
    _code(
        """# Mutating suffix [p:] must leave prefix hidden states [0:p] bitwise identical
probe_rows = [r for src in DATA_SOURCES for r in v4_1_rows_by_src[src]][:3]
max_drifts = []
with torch.no_grad():
    for r in probe_rows:
        p = int(r["prefix_len"])
        b1 = collate_prefix_causal([r], pad_token_id=pad_id)
        ids1 = b1["input_ids"].to(dev)
        attn1 = b1["attention_mask"].to(dev)
        plens = b1["prefix_lens"].to(dev)
        ids2 = ids1.clone()
        if ids2.size(1) > p + 1:
            ids2[:, p:] = torch.roll(ids1[:, p:], shifts=1, dims=1)
        h1 = trained_kv_enc(ids1, attn1, plens).float()
        h2 = trained_kv_enc(ids2, attn1, plens).float()
        max_drifts.append(float((h1[:, :p, :] - h2[:, :p, :]).abs().max().item()))
print(f"Prefix-Invariance Check (3 samples): max_abs_diff = {max(max_drifts or [0.0]):.3e}")

comparison["prefix_invariance_max_abs_diff"] = max(max_drifts or [0.0])
comp_path = Path(OUTPUT_DIR) / "post_train_comparison.json"
comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
print("Saved post-training comparison ->", comp_path)
"""
    ),
    _md("## 6a. Export Candle FP16 Bundle (`template_mode='prefix_causal'`) & Package `.tar.gz`"),
    _code(
        """import json
import tarfile
from spancall.infer.export import CandleBundleExporter

CandleBundleExporter.from_hub_or_dir(
    OUTPUT_DIR,
    CANDLE_OUT_DIR,
    backbone_dtype="fp16",
)
rc_path = Path(CANDLE_OUT_DIR) / "resolve_config.json"
rc = json.loads(rc_path.read_text(encoding="utf-8"))
rc["template_mode"] = "prefix_causal"
rc["resolve_mode"] = "single_pass"
rc_path.write_text(json.dumps(rc, indent=2), encoding="utf-8")
print("Exported v4.1 Candle FP16 bundle ->", CANDLE_OUT_DIR)

archive_path = Path(CANDLE_OUT_DIR).with_suffix(".tar.gz")
with tarfile.open(archive_path, "w:gz") as tar:
    tar.add(CANDLE_OUT_DIR, arcname=Path(CANDLE_OUT_DIR).name)
size_mb = archive_path.stat().st_size / (1024 * 1024)
print(f"Packaged archive -> {archive_path} ({size_mb:.1f} MB)")
print("Local unpack & compare command:")
print(
    f"  tar -xzf {archive_path.name} -C results && "
    f".venv/bin/python scripts/runtime/compare_v4_vs_v4_1_rust.py --v4-1-dir {CANDLE_OUT_DIR}"
)
"""
    ),
    _md(
        "## 6b. Export Candle INT8 Bundle (`backbone_dtype='int8'`, `template_mode='prefix_causal'`) & Package `.tar.gz`"
    ),
    _code(
        """import json
import tarfile
from spancall.infer.export import CandleBundleExporter

CandleBundleExporter.from_hub_or_dir(
    OUTPUT_DIR,
    CANDLE_INT8_OUT_DIR,
    backbone_dtype="int8",
)
rc_int8_path = Path(CANDLE_INT8_OUT_DIR) / "resolve_config.json"
rc_int8 = json.loads(rc_int8_path.read_text(encoding="utf-8"))
rc_int8["template_mode"] = "prefix_causal"
rc_int8["resolve_mode"] = "single_pass"
rc_int8_path.write_text(json.dumps(rc_int8, indent=2), encoding="utf-8")

int8_archive_path = Path(CANDLE_INT8_OUT_DIR).with_suffix(".tar.gz")
with tarfile.open(int8_archive_path, "w:gz") as tar:
    tar.add(CANDLE_INT8_OUT_DIR, arcname=Path(CANDLE_INT8_OUT_DIR).name)

fp16_mb = (Path(CANDLE_OUT_DIR) / "model.safetensors").stat().st_size / (1024 * 1024)
int8_mb = (Path(CANDLE_INT8_OUT_DIR) / "model.safetensors").stat().st_size / (1024 * 1024)
print(
    f"Exported v4.1 Candle INT8 bundle -> {CANDLE_INT8_OUT_DIR} "
    f"(safetensors: {int8_mb:.1f} MB vs FP16 {fp16_mb:.1f} MB, {fp16_mb / max(int8_mb, 1e-6):.2f}x smaller)"
)
print(f"Packaged archive -> {int8_archive_path} ({int8_archive_path.stat().st_size / (1024 * 1024):.1f} MB)")
"""
    ),
    _md("## 6c. Push Exported Candle Bundles (`fp16` + `int8`) & Eval Results to Hugging Face Hub"),
    _code(
        """if PUSH_TO_HUB:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(HF_REPO_ID, private=HF_PUSH_PRIVATE, exist_ok=True)
    api.upload_folder(
        folder_path=CANDLE_OUT_DIR,
        path_in_repo="candle_fp16",
        repo_id=HF_REPO_ID,
        commit_message="Upload v4.1 Candle FP16 bundle (template_mode=prefix_causal)",
    )
    api.upload_folder(
        folder_path=CANDLE_INT8_OUT_DIR,
        path_in_repo="candle_int8",
        repo_id=HF_REPO_ID,
        commit_message="Upload v4.1 Candle INT8 bundle (template_mode=prefix_causal)",
    )
    comp_path = Path(OUTPUT_DIR) / "post_train_comparison.json"
    if comp_path.is_file():
        api.upload_file(
            path_or_fileobj=str(comp_path),
            path_in_repo="post_train_comparison.json",
            repo_id=HF_REPO_ID,
            commit_message="Upload post-training 3-way comparison JSON",
        )
    print(f"Uploaded FP16 + INT8 Candle bundles & eval JSON -> https://huggingface.co/{HF_REPO_ID}")
else:
    print("PUSH_TO_HUB=False; skipped Candle Hub upload.")
"""
    ),
    _md("## 7a. Install Rust Toolchain (`rustup`)"),
    _code(
        """import shutil
import subprocess

RUN_RUST_VERIFY = True
RUST_PREFIX_LENS = [256, 512, 1024, 2048]
RUST_SUFFIX_LEN = 128
RUST_WARMUP = 2
RUST_ITERS = 5

if RUN_RUST_VERIFY:
    cargo_bin_dir = Path.home() / ".cargo" / "bin"
    if cargo_bin_dir.is_dir() and str(cargo_bin_dir) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{cargo_bin_dir}:{os.environ.get('PATH', '')}"

    if shutil.which("cargo") is None:
        print("Installing Rust toolchain via rustup (minimal profile)...")
        subprocess.check_call([
            "sh", "-c",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal",
        ])
        os.environ["PATH"] = f"{cargo_bin_dir}:{os.environ.get('PATH', '')}"

    CARGO = shutil.which("cargo")
    assert CARGO is not None, "cargo still not found on PATH after rustup install"
    print("rustc:", subprocess.check_output(["rustc", "--version"], text=True).strip())
    print("cargo:", subprocess.check_output([CARGO, "--version"], text=True).strip())
else:
    CARGO = None
    print("Skipped Rust install (RUN_RUST_VERIFY=False).")
"""
    ),
    _md("## 7b. Run Rust `spancall-model` Unit Tests (`cargo test`)"),
    _code(
        """if RUN_RUST_VERIFY:
    print("Running cargo test -p spancall-model...")
    proc = subprocess.run(
        [CARGO, "test", "--manifest-path", "rust/Cargo.toml", "-p", "spancall-model"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout[-4000:] if len(proc.stdout) > 4000 else proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"cargo test failed (exit={proc.returncode})")
else:
    print("Skipped cargo test (RUN_RUST_VERIFY=False).")
"""
    ),
    _md("## 7c. Build `spancall-bench` (`--release --features cuda/metal`)"),
    _code(
        """import time

if RUN_RUST_VERIFY:
    _has_cuda = torch.cuda.is_available()
    _has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if _has_cuda:
        rust_device = "cuda"
        rust_compute_type = "fp16"  # matches exported candle_v4_1_modernbert_kv_fp16 bundle
        cargo_features = "cuda"
    elif _has_mps:
        rust_device = "metal"
        rust_compute_type = "fp16"
        cargo_features = "metal"
    else:
        rust_device = "cpu"
        rust_compute_type = "fp32"
        cargo_features = ""

    build_cmd = [CARGO, "build", "--manifest-path", "rust/Cargo.toml", "--release", "-p", "spancall-bench"]
    if cargo_features:
        build_cmd.extend(["--features", cargo_features])
    print("Building spancall-bench:", " ".join(build_cmd))
    t_build = time.perf_counter()
    proc = subprocess.run(build_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-8000:] if len(proc.stdout) > 8000 else proc.stdout)
        raise RuntimeError(f"cargo build failed (exit={proc.returncode})")
    bench_bin = Path("rust/target/release/spancall-bench")
    print(f"Built {bench_bin} in {time.perf_counter() - t_build:.1f}s (device={rust_device}, dtype={rust_compute_type})")
else:
    print("Skipped cargo build (RUN_RUST_VERIFY=False).")
"""
    ),
    _md("## 7d. Benchmark Python PyTorch v4.1 (GPU FP16/BF16) & Free VRAM"),
    _code(
        """import contextlib
import gc
import statistics
import time

py_bench_ms = {}
if RUN_RUST_VERIFY:
    _has_cuda = torch.cuda.is_available()
    _has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    py_dev = "cuda" if _has_cuda else ("mps" if _has_mps else "cpu")
    py_amp = (
        torch.bfloat16
        if AMP_DTYPE == "bf16"
        else (torch.float16 if AMP_DTYPE == "fp16" else None)
    )
    py_amp_ctx = (
        torch.amp.autocast(py_dev, dtype=py_amp)
        if (py_amp is not None and py_dev == "cuda")
        else contextlib.nullcontext()
    )

    if "trained_kv_enc" not in globals() or trained_kv_enc is None:
        trained_model, trained_kv_enc, _, _ = load_v4_for_prefix_causal_finetune(OUTPUT_DIR, device=py_dev)
        trained_model.eval()
        trained_kv_enc.eval()

    with torch.no_grad():
        for p_len in RUST_PREFIX_LENS:
            s_len = RUST_SUFFIX_LEN
            prefix_ids = [1 + (i % 400) for i in range(p_len)]
            suffix_ids = [10 + (i % 400) for i in range(s_len)]
            full_ids = torch.tensor([prefix_ids + suffix_ids], dtype=torch.long, device=py_dev)
            attn_mask = torch.ones_like(full_ids)
            p_tensor = torch.tensor([p_len], dtype=torch.long, device=py_dev)

            for _ in range(RUST_WARMUP):
                with py_amp_ctx:
                    _ = trained_kv_enc(full_ids, attn_mask, p_tensor)
                if py_dev == "cuda":
                    torch.cuda.synchronize()

            times = []
            for _ in range(RUST_ITERS):
                t0 = time.perf_counter()
                with py_amp_ctx:
                    _ = trained_kv_enc(full_ids, attn_mask, p_tensor)
                if py_dev == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
            py_bench_ms[p_len] = statistics.mean(times)
            print(f"[Python {py_dev}/{AMP_DTYPE}] P={p_len:4d}, S={s_len} -> {py_bench_ms[p_len]:.2f} ms")

    # Free PyTorch VRAM so Rust Candle gets the full 15 GB T4 GPU
    if "trained_model" in globals():
        del trained_model
    if "trained_kv_enc" in globals():
        del trained_kv_enc
    gc.collect()
    if _has_cuda:
        torch.cuda.empty_cache()
else:
    print("Skipped Python latency bench (RUN_RUST_VERIFY=False).")
"""
    ),
    _md("## 7e. Benchmark Rust Candle FP16 (Non-KV vs KV Cache)"),
    _code(
        """from scripts.runtime.compare_v4_vs_v4_1_rust import parse_bench_output

rust_fp16_rows = {}
if RUN_RUST_VERIFY:
    for p_len in RUST_PREFIX_LENS:
        cmd = [
            str(bench_bin),
            "--model-dir", CANDLE_OUT_DIR,
            "--device", rust_device,
            "--compute-type", rust_compute_type,
            "--kv-prefix-len", str(p_len),
            "--kv-suffix-len", str(RUST_SUFFIX_LEN),
            "--warmup", str(RUST_WARMUP),
            "--iters", str(RUST_ITERS),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"spancall-bench FP16 failed (P={p_len}):\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"
            )
        row = parse_bench_output(proc.stdout + "\\n" + proc.stderr)
        rust_fp16_rows[p_len] = row
        print(
            f"[Rust FP16] P={p_len:4d}, S={RUST_SUFFIX_LEN} | "
            f"non_kv={row['uncached_full_ms']:.2f} ms | kv={row['cached_suffix_ms']:.2f} ms "
            f"({row['speedup']:.2f}x) | kv_mb={row['kv_mb']:.1f} | diff={row['max_abs_diff']:.6f}"
        )
else:
    print("Skipped Rust FP16 bench (RUN_RUST_VERIFY=False).")
"""
    ),
    _md(
        "## 7f. Benchmark Rust Candle INT8 & Print 2×2 Matrix (Quantized vs Non-Quantized × KV vs Non-KV)"
    ),
    _code(
        """import json

rust_int8_rows = {}
if RUN_RUST_VERIFY:
    rust_int8_compute_type = "int8_float16" if rust_device in ("cuda", "metal") else "int8_float32"
    for p_len in RUST_PREFIX_LENS:
        cmd = [
            str(bench_bin),
            "--model-dir", CANDLE_INT8_OUT_DIR,
            "--device", rust_device,
            "--compute-type", rust_int8_compute_type,
            "--kv-prefix-len", str(p_len),
            "--kv-suffix-len", str(RUST_SUFFIX_LEN),
            "--warmup", str(RUST_WARMUP),
            "--iters", str(RUST_ITERS),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"spancall-bench INT8 failed (P={p_len}):\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}"
            )
        row = parse_bench_output(proc.stdout + "\\n" + proc.stderr)
        rust_int8_rows[p_len] = row
        print(
            f"[Rust INT8] P={p_len:4d}, S={RUST_SUFFIX_LEN} | "
            f"non_kv={row['uncached_full_ms']:.2f} ms | kv={row['cached_suffix_ms']:.2f} ms "
            f"({row['speedup']:.2f}x) | kv_mb={row['kv_mb']:.1f} | diff={row['max_abs_diff']:.6f}"
        )

    print(
        f"\\n### Concrete 2x2 Matrix: Quantized (INT8) vs Non-Quantized (FP16) x KV Cache vs Non-KV "
        f"(Rust `{rust_device}` vs Python `{py_dev}/{AMP_DTYPE}`)\\n"
    )
    print(
        "| P | S | Mode | Quantized | KV Cache | Latency (ms) | Prefill (ms) | "
        "vs Python | vs FP16 Non-KV | KV MB | Max Abs Diff |"
    )
    print("|---:|---:|:---|:---:|:---:|---:|---:|---:|---:|---:|---:|")
    matrix_rows = []
    for p_len in RUST_PREFIX_LENS:
        py_ms = py_bench_ms[p_len]
        fp = rust_fp16_rows[p_len]
        q8 = rust_int8_rows[p_len]
        fp_non_kv = fp["uncached_full_ms"]
        entries = [
            ("Python PyTorch", "No (AMP)", "No",  py_ms,                 None,             1.0,                            py_ms / max(fp_non_kv, 1e-6), 0.0,         None),
            ("Rust FP16",      "No (FP16)", "No",  fp["uncached_full_ms"], None,             py_ms / max(fp["uncached_full_ms"], 1e-6), 1.0,                 0.0,         None),
            ("Rust FP16",      "No (FP16)", "Yes", fp["cached_suffix_ms"], fp["prefill_ms"], py_ms / max(fp["cached_suffix_ms"], 1e-6), fp_non_kv / max(fp["cached_suffix_ms"], 1e-6), fp["kv_mb"], fp["max_abs_diff"]),
            ("Rust INT8",      "Yes (INT8)", "No", q8["uncached_full_ms"], None,             py_ms / max(q8["uncached_full_ms"], 1e-6), fp_non_kv / max(q8["uncached_full_ms"], 1e-6), 0.0,         None),
            ("Rust INT8",      "Yes (INT8)", "Yes", q8["cached_suffix_ms"], q8["prefill_ms"], py_ms / max(q8["cached_suffix_ms"], 1e-6), fp_non_kv / max(q8["cached_suffix_ms"], 1e-6), q8["kv_mb"], q8["max_abs_diff"]),
        ]
        for mode, quant, kv_flag, lat, prefill, vs_py, vs_fp, kv_mb, diff in entries:
            pf_s = f"{prefill:.2f}" if prefill is not None else "—"
            kv_s = f"{kv_mb:.1f}" if kv_mb > 0 else "—"
            df_s = f"{diff:.6f}" if diff is not None else "—"
            print(
                f"| {p_len} | {RUST_SUFFIX_LEN} | `{mode}` | {quant} | {kv_flag} | "
                f"{lat:.2f} | {pf_s} | {vs_py:.2f}x | {vs_fp:.2f}x | {kv_s} | {df_s} |"
            )
            matrix_rows.append({
                "prefix_len": p_len,
                "suffix_len": RUST_SUFFIX_LEN,
                "mode": mode,
                "quantized": quant,
                "kv_cache": kv_flag == "Yes",
                "latency_ms": lat,
                "prefill_ms": prefill,
                "speedup_vs_python": vs_py,
                "speedup_vs_fp16_non_kv": vs_fp,
                "kv_mb": kv_mb,
                "max_abs_diff": diff,
            })

    rust_comp_path = Path(OUTPUT_DIR) / "rust_vs_python_comparison.json"
    rust_comp_path.write_text(
        json.dumps(
            {
                "gpu_profile": GPU_PROFILE,
                "python_device": py_dev,
                "python_amp": AMP_DTYPE,
                "rust_device": rust_device,
                "rust_fp16_compute_type": rust_compute_type,
                "rust_int8_compute_type": rust_int8_compute_type,
                "candle_fp16_dir": CANDLE_OUT_DIR,
                "candle_int8_dir": CANDLE_INT8_OUT_DIR,
                "fp16_rows": list(rust_fp16_rows.values()),
                "int8_rows": list(rust_int8_rows.values()),
                "matrix": matrix_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\\nSaved concrete 2x2 comparison ->", rust_comp_path)
    if PUSH_TO_HUB and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        HfApi(token=os.environ.get("HF_TOKEN")).upload_file(
            path_or_fileobj=str(rust_comp_path),
            path_in_repo="rust_vs_python_comparison.json",
            repo_id=HF_REPO_ID,
            commit_message="Upload 2x2 Quantized/Non-Quantized x KV/Non-KV benchmark JSON",
        )
        print(f"Uploaded rust_vs_python_comparison.json -> https://huggingface.co/{HF_REPO_ID}")
else:
    print("Skipped Rust INT8 bench & 2x2 matrix (RUN_RUST_VERIFY=False).")
"""
    ),
]


def build_notebook(out_path: Path) -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    build_notebook(_ROOT / "notebooks" / "train" / "spancall_v4_1_modernbert_kv_train.ipynb")
