#!/usr/bin/env python3
"""Build separate SpanCall v5 continual-training notebooks for ModernBERT-8K and UltraBERT-32K:

- ``notebooks/train/spancall_v5_continual_modernbert_8k_train.ipynb``
- ``notebooks/train/spancall_v5_continual_ultrabert_32k_train.ipynb``

Follows the exact SpanCall v5 training & calibration flow
(``build_v5_train_notebook.py``), warm-starting strictly from published v5
checkpoints (``convoicon/spancall-lean-v5-{modernbert-8k|ultrabert-32k}``) on
the <=3,000-sample continual mix (DecideBench examples + multi-hop agent traces
+ clean ``v5_train`` replay) to beat DecideBench v2 and τ²-bench.

Usage::

    python scripts/notebooks/build_v5_continual_train_notebook.py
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
        """# SpanCall **v5 Continual** — Training & Calibration (`ModernBERT-8K` / `UltraBERT-32K`)

Uses the exact **SpanCall v5** training & calibration flow, warm-starting strictly from the published v5 checkpoint on a **≤ 3,000-sample** continual mix to beat **DecideBench v2** and **τ²-bench** without losing v5 Hermes/xLAM performance:

1. **Zero-Contamination v5 Provenance:** Verifies `convoicon/spancall` (`config="v5_train"`) `v5_manifest.json` SHA-256 and pulls replay + calibration strictly from `v5_train` (physically isolated from `v5_eval`).
2. **≤ 3,000-Sample Continual Mix:** `600` schema-disjoint DecideBench `examples.jsonl` (`D_split`, `≤ 4×` shuffles, `test.jsonl` leak-checked) + `1,050` trajectory-disjoint multi-hop agent trace turns (`kimi` + `glm-5.1`) + `1,350` `v5_train` replay (`675` Hermes + `675` xLAM).
3. **Strict v5 Warm-Start:** Trains via `scripts/train/train_lean.py --init_from convoicon/spancall-lean-v5-...` with low continual LRs (`5e-6` encoder / `2e-5` head, optional LoRA fallback).
4. **Calib-Only Threshold Tuning & Head-to-Head Eval:** Fits `calib_thresholds.json` strictly on `*_calib`, then compares **Frozen v5 vs. Continual v5** on DecideBench v2 (`raw`, `ex_pmi α=1.0`, `dev_frozen_tta4`) and 16-task offline τ-bench."""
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
GIT_BRANCH   = "feat/v5_continual_decide_agent"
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
    "transformers>=4.48", "datasets", "huggingface_hub", "tqdm", "pyyaml", "peft",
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
_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1) if torch.cuda.is_available() else 0.0
print("Device:", DEVICE, "| torch:", torch.__version__, "| transformers:", transformers.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", _vram_gb, "GB")
"""
    ),
    _md("## 1. Configure SpanCall v5 Continual Run"),
    _code(
        """from getpass import getpass

# Choose backbone preset: "modernbert_8k" | "ultrabert_32k"
BACKBONE_PRESET = "modernbert_8k"

_PRESETS = {
    "modernbert_8k": {
        "backbone": "answerdotai/ModernBERT-large",
        "init_from": "convoicon/spancall-lean-v5-modernbert-8k",
        "base_yaml": "configs/v5_continual_modernbert_8k.yaml",
        "trust_remote_code": False,
        "max_seq_len": 8192,
        "context_budget_tok": 5120,
        "hf_repo": "convoicon/spancall-lean-v5-continual-modernbert-8k",
    },
    "ultrabert_32k": {
        "backbone": "dmis-lab/UltraBERT-380M",
        "init_from": "convoicon/spancall-lean-v5-ultrabert-32k",
        "base_yaml": "configs/v5_continual_ultrabert_32k.yaml",
        "trust_remote_code": True,
        "max_seq_len": 16384,
        "context_budget_tok": 12288,
        "hf_repo": "convoicon/spancall-lean-v5-continual-ultrabert-32k",
    },
}
assert BACKBONE_PRESET in _PRESETS, f"Unknown BACKBONE_PRESET={BACKBONE_PRESET!r}"
_P = _PRESETS[BACKBONE_PRESET]

BACKBONE               = _P["backbone"]
INIT_FROM              = _P["init_from"]
BASE_YAML              = _P["base_yaml"]
TRUST_REMOTE_CODE      = _P["trust_remote_code"]
MAX_SEQ_LEN            = _P["max_seq_len"]
CONTEXT_BUDGET_TOK     = _P["context_budget_tok"]
ATTN_IMPLEMENTATION    = "auto"
TORCH_DTYPE            = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")

# --- v5 Dataset Config (train/dev/calib only — never v5_eval) ---
HF_DATASET_ID          = "convoicon/spancall"
HF_DATASET_CONFIG      = "v5_train"
DATA_SOURCES           = ["hermes", "xlam"]

# --- <= 3,000-Sample Continual Mix Budget (600 + 1,050 + 1,350 = 3,000) ---
N_DECIDE               = 600
N_AGENT                = 1050
N_REPLAY_PER_SOURCE    = 675
N_DEV_AGENT            = 200
N_DEV_REPLAY_SRC       = 150
MAX_PER_TOOL_AGENT     = 80       # Per-tool cap to prevent coding/shell tools from dominating
STREAM_LIMIT_AGENT     = 2000     # Shuffled per-config pool scanned before stratified sampling
INCLUDE_TRUE_NEGATIVES = False    # Set True to include natural n_calls==0 Hermes turns in replay
PACK_TOOLS             = 6
MAX_SPAN_WIDTH         = 16
MAX_CANDS              = 1024
MAX_POS                = 1

# --- Continual Training Hyperparameters ---
SEED                   = 42
LR_ENCODER             = 5e-6
LR_HEAD                = 2e-5
LAMBDA_TOOL            = 1.0
LAMBDA_POINTER         = 1.5
LABEL_SMOOTHING        = 0.05
NUM_EPOCHS             = 3
MICRO_BATCH_SIZE       = 4 if _vram_gb >= 20 else 2
EFFECTIVE_BATCH        = 32
MAX_TOKENS_PER_BATCH   = 12288 if _vram_gb >= 20 else 6144
GRAD_CHECKPOINTING     = True
USE_LORA               = False    # Flip True if dev_replay drops > 1.0 pp
NUM_WORKERS            = min(4, os.cpu_count() or 2)

# --- Output & Optional HF Hub Push ---
EXPERIMENT_NAME        = f"spancall_v5_continual_{BACKBONE_PRESET}"
MIX_DIR                = Path(PROJECT_ROOT) / "data" / "processed_v5_continual"
TENSOR_DIR             = str(PROJECT_ROOT / "data" / f"tensors_v5_continual_{BACKBONE_PRESET}")
RESULTS_DIR            = str(PROJECT_ROOT / "results" / f"v5_continual_{BACKBONE_PRESET}")
COLAB_CFG_PATH         = str(Path(RESULTS_DIR) / "v5_continual_config.yaml")
PUSH_TO_HUB            = False
HF_PUSH_PRIVATE        = False
HF_TARGET_REPO         = _P["hf_repo"]

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("Hugging Face token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
print("HF_TOKEN:", "set" if HF_TOKEN else "not set (public read-only)")

assert N_DECIDE + N_AGENT + 2 * N_REPLAY_PER_SOURCE <= 3000, "Train mix must stay <= 3,000"

# Fix all seeds immediately
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
Path(TENSOR_DIR).mkdir(parents=True, exist_ok=True)
print(f"Preset={BACKBONE_PRESET} | Warm-Start={INIT_FROM} | Replay={HF_DATASET_ID}/{HF_DATASET_CONFIG} | Seed={SEED}")
"""
    ),
    _md("## 2. Verify `v5_manifest.json` & Build the 3K Continual Mix"),
    _code(
        """import hashlib
import json
import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from scripts.data.build_v5_continual_mix import build_continual_mix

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

# Load v5_train (used for *_calib calibration in Cell 5)
v5_train_ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, token=HF_TOKEN or None)

# Build <=3,000-sample continual mix (shared across backbones)
mix_manifest_path = MIX_DIR / "manifest.json"
if mix_manifest_path.is_file():
    print(f"Reusing existing continual mix at {MIX_DIR} (delete folder to rebuild).")
    mix_manifest = json.loads(mix_manifest_path.read_text(encoding="utf-8"))
else:
    mix_manifest = build_continual_mix(
        out_dir=MIX_DIR,
        decidebench_examples_path=Path("data/decidebench/data/v2/examples.jsonl"),
        decidebench_test_path=Path("data/decidebench/data/v2/test.jsonl"),
        local_v5_dir=Path("data/processed_v5"),
        hf_dataset_id=HF_DATASET_ID,
        hf_config=HF_DATASET_CONFIG,
        n_decide=N_DECIDE,
        n_agent=N_AGENT,
        n_replay_per_source=N_REPLAY_PER_SOURCE,
        n_dev_agent=N_DEV_AGENT,
        n_dev_replay_per_source=N_DEV_REPLAY_SRC,
        max_per_tool=MAX_PER_TOOL_AGENT,
        stream_limit_per_config=STREAM_LIMIT_AGENT,
        include_true_negatives=INCLUDE_TRUE_NEGATIVES,
        token=HF_TOKEN or None,
        seed=SEED,
    )

print(json.dumps({k: v for k, v in mix_manifest.items() if k != "sha256"}, indent=2))

with open(BASE_YAML, "r", encoding="utf-8") as fh:
    v5_cfg = yaml.safe_load(fh)
"""
    ),
    _md("## 3. Tensorize Continual Mix & Dev Splits (`spancall.workflows.tensorize`)"),
    _code(
        """from transformers import AutoTokenizer
from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.data.schema import UnifiedSample
from spancall.lean.tensorize import ToolPool
from spancall.workflows.tensorize import tensorize_jsonl_split

tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, trust_remote_code=TRUST_REMOTE_CODE)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})


def _read_lines(path: Path):
    return [(ln, 0) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


train_pairs = _read_lines(MIX_DIR / "train.jsonl")
# Build distractor ToolPool strictly from non-DecideBench train rows
pool_samples = [
    UnifiedSample.from_dict(json.loads(ln))
    for ln, _ in train_pairs
    if not json.loads(ln).get("metadata", {}).get("no_distractor_pack", False)
]
tool_pool = ToolPool([t for s in pool_samples for t in s.tools], seed=SEED)
print(f"ToolPool size (non-decision tools): {len(tool_pool.names)} | train_pairs={len(train_pairs)}")

st_train = tensorize_jsonl_split(
    "t2",
    train_pairs,
    out_dir=Path(TENSOR_DIR),
    tokenizer=tok,
    is_train=True,
    tool_pool=tool_pool,
    pack_tools=PACK_TOOLS,
    max_seq_len=MAX_SEQ_LEN,
    max_span_width=MAX_SPAN_WIDTH,
    max_cands=MAX_CANDS,
    max_pos=MAX_POS,
    context_budget_tokens=CONTEXT_BUDGET_TOK,
    seed=SEED,
    num_workers=NUM_WORKERS,
    include_abstain=INCLUDE_TRUE_NEGATIVES,
)
assert st_train["kept"] > 0, f"Training tensorization kept 0 rows: {st_train}"

EVAL_SPLITS = []
for sp in ("dev_decide_unseen", "dev_agent", "dev_replay"):
    sp_pairs = _read_lines(MIX_DIR / f"{sp}.jsonl")
    st = tensorize_jsonl_split(
        sp,
        sp_pairs,
        out_dir=Path(TENSOR_DIR),
        tokenizer=tok,
        is_train=False,
        max_seq_len=MAX_SEQ_LEN,
        max_span_width=MAX_SPAN_WIDTH,
        max_cands=MAX_CANDS,
        max_pos=MAX_POS,
        context_budget_tokens=CONTEXT_BUDGET_TOK,
        seed=SEED,
        num_workers=NUM_WORKERS,
        include_abstain=INCLUDE_TRUE_NEGATIVES,
    )
    if st["kept"] > 0:
        EVAL_SPLITS.append(sp)
print("Ready dev splits:", EVAL_SPLITS)
"""
    ),
    _md("## 4. Continual Training from v5 Checkpoint (`scripts/train/train_lean.py --init_from`)"),
    _code(
        """from scripts.train.train_lean import main as train_lean_main

v5_cfg["experiment"]["name"] = EXPERIMENT_NAME
v5_cfg["experiment"]["seed"] = SEED
v5_cfg["experiment"]["output_dir"] = RESULTS_DIR
v5_cfg["experiment"]["data_dir"] = TENSOR_DIR
v5_cfg["data"]["fraction"] = 1.0

v5_cfg["optimization"]["learning_rate_encoder"] = LR_ENCODER
v5_cfg["optimization"]["learning_rate_head"] = LR_HEAD
v5_cfg["optimization"]["lambda_tool"] = LAMBDA_TOOL
v5_cfg["optimization"]["lambda_pointer"] = LAMBDA_POINTER
v5_cfg["optimization"]["label_smoothing"] = LABEL_SMOOTHING
v5_cfg["optimization"]["num_epochs"] = NUM_EPOCHS
v5_cfg["optimization"]["batch_size"] = MICRO_BATCH_SIZE
v5_cfg["optimization"]["effective_batch_size"] = EFFECTIVE_BATCH
v5_cfg["optimization"]["max_tokens_per_batch"] = MAX_TOKENS_PER_BATCH
v5_cfg["optimization"]["mixed_precision"] = TORCH_DTYPE if TORCH_DTYPE in ("bf16", "fp16") else "fp32"
v5_cfg["optimization"]["early_stopping_agg"] = "macro_mean"

v5_cfg.setdefault("training", {})
v5_cfg["training"]["gradient_accumulation_steps"] = max(int(round(EFFECTIVE_BATCH / MICRO_BATCH_SIZE)), 1)
v5_cfg["training"]["gradient_checkpointing"] = GRAD_CHECKPOINTING
v5_cfg["training"]["eval_splits"] = EVAL_SPLITS or ["dev_decide_unseen", "dev_agent", "dev_replay"]
v5_cfg["training"]["use_lora"] = USE_LORA

with open(COLAB_CFG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(v5_cfg, fh, sort_keys=False)

cli_args = [
    "--config", COLAB_CFG_PATH,
    "--init_from", INIT_FROM,
    "--experiment_name", EXPERIMENT_NAME,
    "--output_dir", RESULTS_DIR,
    "--data_dir", TENSOR_DIR,
    "--stages", "T2",
    "--device", DEVICE,
    "--seed", str(SEED),
]
if HF_TOKEN:
    cli_args += ["--hf_token", HF_TOKEN]

rc = train_lean_main(cli_args)
assert rc == 0, f"train_lean failed with exit code {rc}"
"""
    ),
    _md("## 5. Persist `resolve_config.json` & Calibrate Router Threshold Strictly on `*_calib`"),
    _code(
        """import glob
from tqdm.auto import tqdm
from span_template.stamp import template_fingerprint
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
    "version": "v5_continual",
    "init_from": INIT_FROM,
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
    "template_stamp": template_fingerprint(),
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
    _md("## 6. Head-to-Head Eval: Frozen v5 vs. Continual v5 (`DecideBench v2` & Offline `τ-bench`)"),
    _code(
        """import math
from spancall.data.schema import ToolDefinition
from scripts.decidebench.decidebench_lib import (
    apply_pmi,
    build_request,
    compute_schema_priors_from_examples,
    evaluate_predictions,
    generate_option_orders,
    schema_key,
)
from scripts.eval.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite


def _load_db(name: str):
    lp = Path("data/decidebench/data/v2") / name
    p = lp if lp.is_file() else Path(hf_hub_download("choyiny/decidebench", f"data/v2/{name}", repo_type="dataset", token=HF_TOKEN or None))
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


db_examples = _load_db("examples.jsonl")
db_test = _load_db("test.jsonl")


def _score_decidebench(res, items, *, layout: str = "D_split_body_meta_q_rec", n_perms: int = 1):
    probs_list, logs_list = [], []
    for item in items:
        orders = [None] if n_perms <= 1 else generate_option_orders(len(item["options"]), n_perms, seed=42)
        agg_log = {o["key"]: 0.0 for o in item["options"]}
        for order in orders:
            req, n2k = build_request(item, layout=layout, desc_mode="choose_if", option_order=order)
            tools = [ToolDefinition(name=t["name"], description=t["description"], parameters=[]) for t in req["tools"]]
            pred = res.predict_tool(tools, req["utterance"], recent_context=req.get("recent_context"))
            seen = {o["key"]: 1e-9 for o in item["options"]}
            for tname, prob in (pred.get("tool_scores") or []):
                k = n2k.get(tname, tname)
                if k in seen:
                    seen[k] = max(1e-9, float(prob))
            for k, p in seen.items():
                agg_log[k] += math.log(p)
        # Match eval_decidebench.py perm_agg="mean_logprob"
        mean_logs = {k: v / len(orders) for k, v in agg_log.items()}
        probs = {k: math.exp(v) for k, v in mean_logs.items()}
        probs_list.append(probs)
        logs_list.append(mean_logs)
    return probs_list, logs_list


def _eval_db(label: str, res):
    _, te_raw_q = _score_decidebench(res, db_test, layout="raw_q_state", n_perms=1)
    ex_probs, _ = _score_decidebench(res, db_examples, layout="D_split_body_meta_q_rec", n_perms=1)
    priors = compute_schema_priors_from_examples(db_examples, ex_probs)
    _, te_logs1 = _score_decidebench(res, db_test, layout="D_split_body_meta_q_rec", n_perms=1)
    _, te_logs4 = _score_decidebench(res, db_test, layout="D_split_body_meta_q_rec", n_perms=4)
    pmi1 = [apply_pmi(ls, priors.get(schema_key(it)), alpha=1.0) for it, ls in zip(db_test, te_logs1)]
    tta4 = [apply_pmi(ls, priors.get(schema_key(it)), alpha=1.0) for it, ls in zip(db_test, te_logs4)]
    m_raw_q = evaluate_predictions(db_test, te_raw_q)
    m_raw = evaluate_predictions(db_test, te_logs1)
    m_pmi1 = evaluate_predictions(db_test, pmi1)
    m_tta4 = evaluate_predictions(db_test, tta4)
    print(f"[{label:<14}] RAW_Q Acc={m_raw_q['accuracy']:.2%} | PairAcc={m_raw_q['pair_accuracy']:.2%} | SamePred={m_raw_q['same_pred_rate']:.2%}")
    print(f"[{label:<14}] D_RAW Acc={m_raw['accuracy']:.2%} | PairAcc={m_raw['pair_accuracy']:.2%} | SamePred={m_raw['same_pred_rate']:.2%}")
    print(f"[{label:<14}] PMI1  Acc={m_pmi1['accuracy']:.2%} | PairAcc={m_pmi1['pair_accuracy']:.2%} | SamePred={m_pmi1['same_pred_rate']:.2%}")
    print(f"[{label:<14}] TTA4  Acc={m_tta4['accuracy']:.2%} | PairAcc={m_tta4['pair_accuracy']:.2%} | SamePred={m_tta4['same_pred_rate']:.2%}")
    return {"raw_q_state": m_raw_q, "d_split_raw": m_raw, "pmi1": m_pmi1, "dev_frozen_tta4": m_tta4}


v5_frozen_res = load_resolver(
    INIT_FROM,
    device=DEVICE,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    trust_remote_code=TRUST_REMOTE_CODE,
    token=HF_TOKEN or None,
)

db_compare = {
    "frozen_v5": _eval_db("Frozen v5", v5_frozen_res),
    "continual_v5": _eval_db("Continual v5", resolver),
}
(Path(RESULTS_DIR) / "decidebench_compare.json").write_text(json.dumps(db_compare, indent=2) + "\\n", encoding="utf-8")

tasks = build_extended_tau_retail_suite()
print("\\n=== Offline τ-bench (16 tasks): Frozen v5 ===")
tau_frozen, _ = run_simple_tau_retail(resolver=v5_frozen_res, backend=DeterministicTauRetailBackend(), modes=("llm_only", "router_schema", "prefetch_router"), tasks=tasks)
print(_format_markdown_table(tau_frozen))

print("\\n=== Offline τ-bench (16 tasks): Continual v5 ===")
tau_cont, _ = run_simple_tau_retail(resolver=resolver, backend=DeterministicTauRetailBackend(), modes=("llm_only", "router_schema", "prefetch_router"), tasks=tasks)
print(_format_markdown_table(tau_cont))
"""
    ),
    _md("## 7. Optional Push to Hugging Face Hub & Bundle Artifacts"),
    _code(
        """import tarfile
from huggingface_hub import HfApi

if PUSH_TO_HUB:
    api = HfApi(token=HF_TOKEN or None)
    api.create_repo(repo_id=HF_TARGET_REPO, repo_type="model", private=HF_PUSH_PRIVATE, exist_ok=True)
    api.upload_folder(
        folder_path=CHECKPOINT_DIR,
        repo_id=HF_TARGET_REPO,
        repo_type="model",
        commit_message=f"Upload SpanCall v5 continual {BACKBONE_PRESET} (seed={SEED}, init_from={INIT_FROM})",
    )
    train_log = exp_root / "train_log.jsonl"
    if train_log.is_file():
        api.upload_file(
            path_or_fileobj=str(train_log),
            path_in_repo="train_log.jsonl",
            repo_id=HF_TARGET_REPO,
            repo_type="model",
            commit_message="Upload v5 continual train_log.jsonl",
        )
    print(f"Pushed checkpoint + train_log.jsonl to https://huggingface.co/{HF_TARGET_REPO}")

bundle_path = Path(RESULTS_DIR) / f"{EXPERIMENT_NAME}_artifacts.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in (
        exp_root / "train_log.jsonl",
        exp_root / "summary.json",
        Path(CHECKPOINT_DIR) / "resolve_config.json",
        Path(CHECKPOINT_DIR) / "calib_thresholds.json",
        Path(RESULTS_DIR) / "decidebench_compare.json",
        MIX_DIR / "manifest.json",
    ):
        if p.is_file():
            tar.add(p, arcname=p.name)
print("Saved artifact bundle ->", bundle_path)
"""
    ),
]


PRESET_SPECS = {
    "modernbert_8k": {
        "title": "ModernBERT-8K (`answerdotai/ModernBERT-large`)",
        "out_name": "spancall_v5_continual_modernbert_8k_train.ipynb",
    },
    "ultrabert_32k": {
        "title": "UltraBERT-32K (`dmis-lab/UltraBERT-380M`)",
        "out_name": "spancall_v5_continual_ultrabert_32k_train.ipynb",
    },
}


def build_cells(preset: str) -> List[Dict[str, Any]]:
    title = PRESET_SPECS[preset]["title"]
    cells = [json.loads(json.dumps(c)) for c in CELLS]
    cells[0] = _md(
        f"""# SpanCall **v5 Continual** — Training & Calibration: {title}

Uses the exact **SpanCall v5** training & calibration flow, warm-starting strictly from `convoicon/spancall-lean-v5-{preset.replace('_', '-')}` on a **≤ 3,000-sample** continual mix to beat **DecideBench v2** and **τ²-bench**:

1. **Zero-Contamination v5 Provenance:** Verifies `convoicon/spancall` (`config="v5_train"`) `v5_manifest.json` SHA-256 and pulls replay + calibration strictly from `v5_train` (physically isolated from `v5_eval`).
2. **≤ 3,000-Sample Continual Mix:** `600` schema-disjoint DecideBench `examples.jsonl` (`D_split`, `≤ 4×` shuffles, `test.jsonl` leak-checked) + `1,050` trajectory-disjoint multi-hop agent trace turns (`kimi` + `glm-5.1`) + `1,350` `v5_train` replay (`675` Hermes + `675` xLAM).
3. **Strict v5 Warm-Start:** Trains via `scripts/train/train_lean.py --init_from` with low continual LRs (`5e-6` encoder / `2e-5` head, optional LoRA fallback).
4. **Calib-Only Threshold Tuning & Head-to-Head Eval:** Fits `calib_thresholds.json` strictly on `*_calib`, then compares **Frozen v5 vs. Continual v5** on DecideBench v2 (`raw`, `pmi1`, `dev_frozen_tta4`) and 16-task offline τ-bench."""
    )
    cells[4]["source"] = [
        line.replace('BACKBONE_PRESET = "modernbert_8k"', f'BACKBONE_PRESET = "{preset}"')
        for line in cells[4]["source"]
    ]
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
