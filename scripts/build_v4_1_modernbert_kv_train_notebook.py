#!/usr/bin/env python3
"""Build ``notebooks/spancall_v4_1_modernbert_kv_train.ipynb``.

Isolated v4.1 continual-finetuning notebook for ``ModernBERT-large`` 8K with
**Prefix-Causal KV Caching** (uses ``spancall/v4_1/`` on branch
``exp/v4_1_modernbert_kv_cache``, keeping v4 completely untouched).

Usage::

    python scripts/build_v4_1_modernbert_kv_train_notebook.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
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
        """# SpanCall **v4.1** — ModernBERT-large 8K Prefix-Causal KV-Cache Continual Finetuning

Isolated v4.1 experiment (`exp/v4_1_modernbert_kv_cache` / `spancall.v4_1`):
1. **Starts from v4 weights (`convoicon/spancall-lean-v4-modernbert-8k`)** — zero new special tokens, zero embedding resizing.
2. **Prefix-Causal Layout (`spancall/v4_1/template_prefix_causal.py`):**
   - **Prefix (`0..P`, cached KV across requests/turns):** static tool/param schemas, `<|ctx_meta|>`, and `<|ctx_enum|>`.
   - **Suffix (`P..P+S`, uncached per-turn):** `<|ctx_time|>`, user `utterance`, `<|ctx_recent|>`, and suffix-side `<|tool|>`, `<|param|>`, `<|none|>` readout anchors.
3. **Exact Train/Serve Parity (`spancall/v4_1/mask.py` <-> `kv_cache.rs`):** 4D `{"full_attention", "sliding_attention"}` masks matching Candle's `forward_prefix_with_hook` + `forward_suffix_with_kv_hook` (`2.8x–5.1x` speedup on Metal FP16).
4. **Held-out Evaluation & Candle Export:** Evaluates prefix-causal exact-match accuracy on `eval_v4` (`hermes` + `xlam`) and exports a Candle bundle stamped with `template_mode="prefix_causal"` & `resolve_mode="single_pass"`."""
    ),
    _md("## 0. Pull `exp/v4_1_modernbert_kv_cache`, Install Dependencies & Check GPU"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "exp/v4_1_modernbert_kv_cache"

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd / "spancall" / "spancall" / "v4_1" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    print(f"Cloning {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    subprocess.check_call(["git", "clone", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    subprocess.run(["git", "checkout", GIT_BRANCH], check=False)
    subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "datasets", "huggingface_hub", "tqdm", "safetensors",
])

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
    _md("## 1. Configure v4.1 Continual-Finetuning Run"),
    _code(
        """from getpass import getpass

INIT_CHECKPOINT  = "convoicon/spancall-lean-v4-modernbert-8k"
HF_DATASET_ID    = "convoicon/spancall"
HF_DATASET_CFG   = "v4"
DATA_SOURCES     = ["hermes", "xlam"]

OUTPUT_DIR       = "results/v4_1_modernbert_kv"
CANDLE_OUT_DIR   = "results/candle_v4_1_modernbert_kv_fp16"
HF_REPO_ID       = "convoicon/spancall-lean-v4-1-modernbert-kv"
PUSH_TO_HUB      = False

SEED             = 42
MAX_SEQ_LEN      = 8192
MAX_SPAN_WIDTH   = 16
MAX_CANDS        = 1024
PACK_TOOLS       = 4
CONTEXT_BUDGET   = 4096
DATA_FRACTION    = 0.20     # 20% data pilot run
MAX_DEV_ROWS     = 500

EPOCHS           = 2
BATCH_SIZE       = 4
GRAD_ACCUM       = 4
BACKBONE_LR      = 2e-5
HEAD_LR          = 1e-4
EVAL_EVERY_STEPS = 100
USE_BF16         = True

if PUSH_TO_HUB and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = getpass("HF_TOKEN: ")
print(f"Init checkpoint: {INIT_CHECKPOINT} -> {OUTPUT_DIR}")
"""
    ),
    _md("## 2. Load `convoicon/spancall` (`v4`) Splits & Verify Prefix-Causal Invariance"),
    _code(
        """import json
import random
from datasets import load_dataset
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.v4_1 import build_input_prefix_causal, ModernBertPrefixCausalEncoder
from spancall.data.align import tooldef_to_template_tool
from span_template.template import RecentRow
from datetime import date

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

# Sanity-check prefix byte-invariance on a real sample
s0 = train_by_source[DATA_SOURCES[0]][0]
r1 = build_input_prefix_causal([tooldef_to_template_tool(t) for t in s0.tools], s0.utterance, now=date(2026, 12, 11))
r2 = build_input_prefix_causal([tooldef_to_template_tool(t) for t in s0.tools], "Completely different utterance", recent_context=[RecentRow(key="user", value="u1")], now=date(2027, 1, 1))
assert r1.prefix_text == r2.prefix_text
print(f"Prefix invariance OK | prefix_chars={r1.prefix_char_end} | readout anchors={sum(1 for e in r1.suffix_entries() if e.segment == 'schema')}")
"""
    ),
    _md("## 3. Tensorize with `spancall.v4_1.tensorize_prefix_causal_sample` (1:1 Hermes/xLAM Balance)"),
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

train_stats = {}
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

dev_rows = []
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

kept = max(1, len(train_rows))
print(f"Tensorized train_rows={len(train_rows)} | dev_rows={len(dev_rows)}")
print(
    f"Mean prefix_tok={train_stats.get('prefix_tokens_sum', 0) / kept:.1f} | "
    f"mean suffix_tok={train_stats.get('suffix_tokens_sum', 0) / kept:.1f} | "
    f"dropped_over_length={train_stats.get('dropped_over_length', 0)}"
)
"""
    ),
    _md("## 4. Continual Finetuning (`train_v4_1_prefix_causal`)"),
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
    backbone_lr=BACKBONE_LR,
    head_lr=HEAD_LR,
    eval_every_steps=EVAL_EVERY_STEPS,
    use_bf16=USE_BF16,
    seed=SEED,
)
print("Training finished:", {k: v for k, v in summary.items() if k != "history"})
"""
    ),
    _md("## 5. Post-Training Comparison: `v4` Bidirectional vs `v4` Zero-Shot KV vs `v4.1` Trained KV"),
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


def _eval_model(model, rows, *, kv_enc=None, pad_token_id=0, device=dev, batch_size=8):
    collator = None if kv_enc is not None else LeanBatchCollate()
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (USE_BF16 and str(device).startswith("cuda"))
        else contextlib.nullcontext()
    )
    tool_ok = tool_tot = ptr_ok = ptr_tot = 0
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            chunk = rows[i : i + batch_size]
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

del init_model, init_kv_enc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

trained_model, trained_kv_enc, _, _ = load_v4_for_prefix_causal_finetune(OUTPUT_DIR, device=dev)
trained_model.eval()
trained_kv_enc.eval()
for src in DATA_SOURCES:
    comparison["v4_1_trained_kv"][src] = _eval_model(
        trained_model, v4_1_rows_by_src[src], kv_enc=trained_kv_enc, pad_token_id=pad_id, device=dev
    )

for k in comparison:
    comparison[k]["overall"] = _agg_overall(comparison[k])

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

# 3-sample Prefix-Invariance Check: mutating suffix [p:] must leave prefix hidden states [0:p] identical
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
print(f"\\nPrefix-Invariance Check (3 samples): max_abs_diff = {max(max_drifts or [0.0]):.3e}")

comparison["prefix_invariance_max_abs_diff"] = max(max_drifts or [0.0])
comp_path = Path(OUTPUT_DIR) / "post_train_comparison.json"
comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
print("Saved post-training comparison ->", comp_path)
"""
    ),
    _md("## 6. Export Candle FP16 Bundle (`template_mode='prefix_causal'`) & Optional Hub Push"),
    _code(
        """from spancall.infer.export import export_candle_bundle

export_candle_bundle(
    OUTPUT_DIR,
    CANDLE_OUT_DIR,
    backbone_dtype="fp16",
    verify_parity=False,
)
rc_path = Path(CANDLE_OUT_DIR) / "resolve_config.json"
rc = json.loads(rc_path.read_text(encoding="utf-8"))
rc["template_mode"] = "prefix_causal"
rc["resolve_mode"] = "single_pass"
rc_path.write_text(json.dumps(rc, indent=2), encoding="utf-8")
print("Exported v4.1 Candle FP16 bundle ->", CANDLE_OUT_DIR)

import tarfile
archive_path = Path(CANDLE_OUT_DIR).with_suffix(".tar.gz")
with tarfile.open(archive_path, "w:gz") as tar:
    tar.add(CANDLE_OUT_DIR, arcname=Path(CANDLE_OUT_DIR).name)
size_mb = archive_path.stat().st_size / (1024 * 1024)
print(f"Packaged archive -> {archive_path} ({size_mb:.1f} MB)")
print("Local unpack & compare command:")
print(
    f"  tar -xzf {archive_path.name} -C results && "
    f".venv/bin/python scripts/compare_v4_vs_v4_1_rust.py --v4-1-dir {CANDLE_OUT_DIR}"
)

if PUSH_TO_HUB:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(HF_REPO_ID, exist_ok=True)
    api.upload_folder(folder_path=OUTPUT_DIR, repo_id=HF_REPO_ID)
    print(f"Uploaded {OUTPUT_DIR} -> https://huggingface.co/{HF_REPO_ID}")
"""
    ),
    _md("## 7. Optional: Run Rust Candle KV Benchmark in Colab"),
    _code(
        """RUN_RUST_BENCH_IN_COLAB = False  # Set True if cargo is installed in this runtime

if RUN_RUST_BENCH_IN_COLAB:
    import shutil
    import subprocess
    if shutil.which("cargo"):
        subprocess.run(
            ["cargo", "build", "--manifest-path", "rust/Cargo.toml", "--release", "-p", "spancall-bench"],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/compare_v4_vs_v4_1_rust.py",
                "--v4-1-dir",
                CANDLE_OUT_DIR,
                "--device",
                "cpu",
                "--compute-type",
                "float32",
                "--prefix-lens",
                "256,512",
            ],
            check=True,
        )
    else:
        print("cargo not found in Colab runtime; run locally on Apple Silicon Metal instead.")
else:
    print("Skipped Colab Rust bench (RUN_RUST_BENCH_IN_COLAB=False).")
    print("Download", Path(CANDLE_OUT_DIR).with_suffix(".tar.gz"), "and run locally on Mac Metal:")
    print(
        f"  tar -xzf {Path(CANDLE_OUT_DIR).with_suffix('.tar.gz').name} -C results && "
        f".venv/bin/python scripts/compare_v4_vs_v4_1_rust.py "
        f"--v4-1-dir {CANDLE_OUT_DIR} --v4-1-checkpoint {OUTPUT_DIR} --compare-v4-server"
    )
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
    build_notebook(_ROOT / "notebooks" / "spancall_v4_1_modernbert_kv_train.ipynb")
