"""Shared generator for SpanCall v4 continual-training Colab notebooks.

Generates clean, thin notebooks that delegate data building to
``scripts.data.build_v4_continual_mix``, tensorization to
``spancall.workflows.tensorize``, and warm-start training to
``scripts.train.train_lean`` (``--init_from`` strictly required).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from scripts.notebooks._notebook_guard import guard_code_cells


@dataclass(frozen=True)
class ContinualNotebookSpec:
    title: str
    slug: str
    backbone: str
    init_from: str
    trust_remote_code: bool
    config_relpath: str
    default_hf_repo: str
    max_seq_len: int
    context_budget_tokens: int
    out_relpath: str
    gpu_hint: str = "A100"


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


def build_continual_notebook(spec: ContinualNotebookSpec, repo_root: Path) -> Path:
    cells: List[Dict[str, Any]] = [
        _md(
            f"""# SpanCall **v4 Continual Training** — {spec.title}

Warm-starts strictly from **`{spec.init_from}`** (never from scratch) and adapts on a **≤ 3,000-sample** continual mix:
1. **DecideBench Decisions (`600` rows, 20%):** Schema-disjoint train split from `examples.jsonl` (`D_split`, `≤ 4×` option shuffles, `no_distractor_pack=True`). `test.jsonl` is strictly held out.
2. **Agent Traces (`1,050` rows, 35%):** Trajectory-disjoint `Stratum.F` turns from `lambda/hermes-agent-reasoning-traces` (`kimi` + `glm-5.1`, 70% multi-hop `recent_context`).
3. **v4 Replay Buffer (`1,350` rows, 45%):** `675` Hermes + `675` xLAM from `convoicon/spancall` (`config=v4`) to hold Tier-1 forgetting `≤ 1.0 pp`.
4. **Apples-to-Apples Eval:** Compares **Frozen v4 vs. Continual v4** on DecideBench v2 (`test.jsonl` raw `α=0.0` + `ex_pmi α=1.0`, `Acc` / `Pair Acc` / `SamePred ↓`), unseen-schema DecideBench dev, multi-hop agent dev, v4 replay dev, and 16-task offline τ-bench — then exports Candle `fp16`/`int8` ready for live `tau2-bench` (`notebooks/eval/spancall_tau2_bench_eval.ipynb`)."""
        ),
        _md("## 0. Clone / Pull Repo, Install Dependencies & Detect GPU"),
        _code(
            """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "feat/v4_continual_decide_agent"
INSTALL_FLASH_ATTN = False

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd / "spancall_core" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall_core"
elif (cwd / "spancall" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    print(f"Cloning {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "datasets", "huggingface_hub", "tqdm", "safetensors", "peft",
])
if INSTALL_FLASH_ATTN:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "flash-attn", "--no-build-isolation"])

import torch
import transformers

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _gpu_name = torch.cuda.get_device_name(0)
    _vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    _bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    DEVICE = "cuda"
else:
    _gpu_name, _vram_gb, _bf16_ok = "cpu", 0.0, False
    DEVICE = "cpu"

print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"Device: {DEVICE} | GPU: {_gpu_name} ({_vram_gb} GB) | bf16: {_bf16_ok}")
print(f"torch: {torch.__version__} | transformers: {transformers.__version__}")
"""
        ),
        _md("## 1. Configure Warm-Start Checkpoint, 3K Mix Budget & Hyperparameters"),
        _code(
            f"""from getpass import getpass

# --- Strict Warm-Start from SpanCall v4 (NEVER from scratch) ---
INIT_FROM           = {spec.init_from!r}
BACKBONE            = {spec.backbone!r}
TRUST_REMOTE_CODE   = {spec.trust_remote_code!r}
BASE_CONFIG_PATH    = {spec.config_relpath!r}
EXPERIMENT_NAME     = {spec.slug!r}
MAX_SEQ_LEN         = {spec.max_seq_len}
CONTEXT_BUDGET_TOK  = {spec.context_budget_tokens}
MIXED_PRECISION     = "bf16" if _bf16_ok else ("fp16" if DEVICE == "cuda" else "fp32")

# --- <= 3,000-Sample Continual Mix Budget (600 + 1,050 + 1,350 = 3,000) ---
N_DECIDE            = 600
N_AGENT             = 1050
N_REPLAY_PER_SOURCE = 675
N_DEV_AGENT         = 200
N_DEV_REPLAY_SRC    = 150
STREAM_LIMIT_AGENT  = 1200

# --- Continual Training Recipe ---
LR_ENCODER          = 5e-6
LR_HEAD             = 2e-5
LAMBDA_TOOL         = 1.0
LAMBDA_POINTER      = 1.5
LABEL_SMOOTHING     = 0.05
NUM_EPOCHS          = 3
MICRO_BATCH_SIZE    = 4 if _vram_gb >= 20 else 2
EFFECTIVE_BATCH     = 32
MAX_TOKENS_BATCH    = 12288 if _vram_gb >= 20 else 6144
USE_LORA            = False     # Flip True if dev_replay drops > 1.0 pp
SEED                = 42
NUM_WORKERS         = min(4, os.cpu_count() or 2)

# --- Output & Optional HF Hub Push ---
MIX_DIR             = Path("data/processed_v4_continual")
TENSOR_DIR          = Path(f"data/tensorized_{{EXPERIMENT_NAME}}")
RESULTS_DIR         = Path(f"results/{{EXPERIMENT_NAME}}")
HF_REPO_ID          = {spec.default_hf_repo!r}
HF_PUSH_PRIVATE     = True
PUSH_TO_HUB         = False

HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
if not HF_TOKEN and PUSH_TO_HUB:
    HF_TOKEN = getpass("HuggingFace token (for private checkpoint/push): ")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

assert N_DECIDE + N_AGENT + 2 * N_REPLAY_PER_SOURCE <= 3000, "Train mix must stay <= 3,000"
print(f"Warm-start: {{INIT_FROM}} | precision={{MIXED_PRECISION}} | micro_bs={{MICRO_BATCH_SIZE}} | eff_bs={{EFFECTIVE_BATCH}}")
"""
        ),
        _md(
            "## 2. Build the 3,000-Sample Continual Mix (`scripts/data/build_v4_continual_mix.py`)"
        ),
        _code(
            """import json
from scripts.data.build_v4_continual_mix import build_continual_mix

manifest_path = MIX_DIR / "manifest.json"
if manifest_path.is_file():
    print(f"Reusing existing mix at {MIX_DIR} (delete folder to rebuild).")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
else:
    manifest = build_continual_mix(
        out_dir=MIX_DIR,
        decidebench_examples_path=Path("data/decidebench/data/v2/examples.jsonl"),
        decidebench_test_path=Path("data/decidebench/data/v2/test.jsonl"),
        local_v4_dir=Path("data/processed_v4"),
        n_decide=N_DECIDE,
        n_agent=N_AGENT,
        n_replay_per_source=N_REPLAY_PER_SOURCE,
        n_dev_agent=N_DEV_AGENT,
        n_dev_replay_per_source=N_DEV_REPLAY_SRC,
        stream_limit_per_config=STREAM_LIMIT_AGENT,
        seed=SEED,
    )

print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))
"""
        ),
        _md("## 3. Tensorize Train & Dev Splits (`spancall.workflows.tensorize`)"),
        _code(
            """from transformers import AutoTokenizer
from spancall.data.schema import UnifiedSample
from spancall.lean.tensorize import ToolPool
from spancall.workflows.tensorize import tensorize_jsonl_split
from span_template.sanitize import SPECIAL_MARKER_TOKENS

tokenizer = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, trust_remote_code=TRUST_REMOTE_CODE)
tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})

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
print(f"ToolPool size (non-decision tools): {len(tool_pool.names)}")

tensorize_jsonl_split(
    "t2",
    train_pairs,
    out_dir=TENSOR_DIR,
    tokenizer=tokenizer,
    is_train=True,
    tool_pool=tool_pool,
    pack_tools=6,
    max_seq_len=MAX_SEQ_LEN,
    context_budget_tokens=CONTEXT_BUDGET_TOK,
    seed=SEED,
    num_workers=NUM_WORKERS,
)

EVAL_SPLITS = []
for sp in ("dev_decide_unseen", "dev_agent", "dev_replay"):
    sp_pairs = _read_lines(MIX_DIR / f"{sp}.jsonl")
    st = tensorize_jsonl_split(
        sp,
        sp_pairs,
        out_dir=TENSOR_DIR,
        tokenizer=tokenizer,
        is_train=False,
        max_seq_len=MAX_SEQ_LEN,
        context_budget_tokens=CONTEXT_BUDGET_TOK,
        seed=SEED,
        num_workers=NUM_WORKERS,
    )
    if st["kept"] > 0:
        EVAL_SPLITS.append(sp)
print("Ready eval splits:", EVAL_SPLITS)
"""
        ),
        _md("## 4. Continual Training from v4 (`scripts/train/train_lean.py --init_from`)"),
        _code(
            """import yaml
from scripts.train.train_lean import main as train_lean_main

with open(BASE_CONFIG_PATH, "r", encoding="utf-8") as fh:
    run_cfg = yaml.safe_load(fh)

run_cfg["experiment"]["name"] = EXPERIMENT_NAME
run_cfg["experiment"]["seed"] = SEED
run_cfg["experiment"]["output_dir"] = str(RESULTS_DIR)
run_cfg["experiment"]["data_dir"] = str(TENSOR_DIR)

run_cfg["optimization"]["learning_rate_encoder"] = LR_ENCODER
run_cfg["optimization"]["learning_rate_head"] = LR_HEAD
run_cfg["optimization"]["lambda_tool"] = LAMBDA_TOOL
run_cfg["optimization"]["lambda_pointer"] = LAMBDA_POINTER
run_cfg["optimization"]["label_smoothing"] = LABEL_SMOOTHING
run_cfg["optimization"]["num_epochs"] = NUM_EPOCHS
run_cfg["optimization"]["batch_size"] = MICRO_BATCH_SIZE
run_cfg["optimization"]["effective_batch_size"] = EFFECTIVE_BATCH
run_cfg["optimization"]["max_tokens_per_batch"] = MAX_TOKENS_BATCH
run_cfg["optimization"]["mixed_precision"] = MIXED_PRECISION

run_cfg["training"]["gradient_accumulation_steps"] = max(EFFECTIVE_BATCH // MICRO_BATCH_SIZE, 1)
run_cfg["training"]["eval_splits"] = EVAL_SPLITS
run_cfg["training"]["use_lora"] = USE_LORA

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_CFG_PATH = RESULTS_DIR / "continual_config.yaml"
with RUN_CFG_PATH.open("w", encoding="utf-8") as fh:
    yaml.safe_dump(run_cfg, fh, sort_keys=False)

cli_args = [
    "--config", str(RUN_CFG_PATH),
    "--init_from", INIT_FROM,
    "--experiment_name", EXPERIMENT_NAME,
    "--output_dir", str(RESULTS_DIR),
    "--data_dir", str(TENSOR_DIR),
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
        _md(
            "## 5. Save `resolve_config.json` & Compare Frozen v4 vs. Continual v4 on DecideBench v2"
        ),
        _code(
            """import math
from huggingface_hub import hf_hub_download
from span_template.stamp import template_fingerprint
from spancall.hub import load_resolver
from spancall.data.schema import ToolDefinition
from scripts.decidebench.decidebench_lib import (
    apply_pmi,
    build_request,
    compute_schema_priors_from_examples,
    evaluate_predictions,
    schema_key,
)

exp_root = RESULTS_DIR / f"{EXPERIMENT_NAME}_seed{SEED}"
best_cp = exp_root / "best_checkpoint"
stage_cp = exp_root / "T2" / "checkpoints"
CHECKPOINT_DIR = best_cp if (best_cp / "model.pt").is_file() else stage_cp
assert (CHECKPOINT_DIR / "model.pt").is_file(), f"Checkpoint not found in {exp_root}"

# Write v4-compatible resolve_config.json (identical contract to v4)
resolve_cfg = {
    "backbone_name": BACKBONE,
    "trust_remote_code": TRUST_REMOTE_CODE,
    "head_dim": 256,
    "max_seq_len": MAX_SEQ_LEN,
    "max_span_width": 16,
    "max_cands": 1024,
    "min_joint_margin": 0.02,
    "pad_token_id": tokenizer.pad_token_id,
    "max_tokens_per_batch": MAX_TOKENS_BATCH,
    "template_stamp": template_fingerprint(),
    "init_from": INIT_FROM,
}
(CHECKPOINT_DIR / "resolve_config.json").write_text(json.dumps(resolve_cfg, indent=2) + "\\n", encoding="utf-8")
tokenizer.save_pretrained(str(CHECKPOINT_DIR))
print(f"Saved resolve_config.json & tokenizer -> {CHECKPOINT_DIR}")

# Load DecideBench v2 examples (for PMI priors) and held-out test.jsonl (450 items / 225 pairs)
def _load_db(name: str):
    lp = Path("data/decidebench/data/v2") / name
    p = lp if lp.is_file() else Path(hf_hub_download("choyiny/decidebench", f"data/v2/{name}", repo_type="dataset"))
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

db_examples = _load_db("examples.jsonl")
db_test = _load_db("test.jsonl")

def _score_decidebench(resolver, items):
    probs_list = []
    logs_list = []
    for item in items:
        req, n2k = build_request(item, layout="D_split_body_meta_q_rec", desc_mode="choose_if")
        tools = [ToolDefinition(name=t["name"], description=t["description"], parameters=[]) for t in req["tools"]]
        pred = resolver.predict_tool(tools, req["utterance"], recent_context=req.get("recent_context"))
        raw_pairs = pred.get("tool_scores") or []
        probs = {o["key"]: 1e-9 for o in item["options"]}
        for tname, prob in raw_pairs:
            probs[n2k.get(tname, tname)] = max(1e-9, float(prob))
        logs = {k: math.log(v) for k, v in probs.items()}
        probs_list.append(probs)
        logs_list.append(logs)
    return probs_list, logs_list

def _eval_resolver_db(label: str, resolver):
    ex_probs, _ = _score_decidebench(resolver, db_examples)
    priors = compute_schema_priors_from_examples(db_examples, ex_probs)
    _, te_logs = _score_decidebench(resolver, db_test)
    pmi_logs = [
        apply_pmi(ls, priors.get(schema_key(it)), alpha=1.0)
        for it, ls in zip(db_test, te_logs)
    ]
    m_raw = evaluate_predictions(db_test, te_logs)
    m_pmi = evaluate_predictions(db_test, pmi_logs)
    print(f"[{label:<14}] RAW  Acc={m_raw['accuracy']:.2%} | PairAcc={m_raw['pair_accuracy']:.2%} | SamePred={m_raw['same_pred_rate']:.2%}")
    print(f"[{label:<14}] PMI1 Acc={m_pmi['accuracy']:.2%} | PairAcc={m_pmi['pair_accuracy']:.2%} | SamePred={m_pmi['same_pred_rate']:.2%}")
    return {"raw": m_raw, "pmi1": m_pmi}

v4_frozen_res = load_resolver(INIT_FROM, device=DEVICE, token=HF_TOKEN or None)
v4_cont_res = load_resolver(str(CHECKPOINT_DIR), device=DEVICE)

db_compare = {
    "frozen_v4": _eval_resolver_db("Frozen v4", v4_frozen_res),
    "continual_v4": _eval_resolver_db("Continual v4", v4_cont_res),
}
(RESULTS_DIR / "decidebench_compare.json").write_text(json.dumps(db_compare, indent=2) + "\\n", encoding="utf-8")
"""
        ),
        _md("## 6. Offline τ-Bench Sanity Check & Next Step for Live `tau2-bench`"),
        _code(
            """from scripts.eval.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite

tasks = build_extended_tau_retail_suite()
tau_rows, _ = run_simple_tau_retail(
    resolver=v4_cont_res,
    backend=DeterministicTauRetailBackend(),
    modes=("llm_only", "router_schema", "prefetch_router"),
    tasks=tasks,
)
print(_format_markdown_table(tau_rows))
print(
    "\\nTo run full live tau2-bench (20 retail + 20 airline, gemma-4-26b-a4b-it) "
    "identical to v4, open notebooks/eval/spancall_tau2_bench_eval.ipynb and point "
    f"CHECKPOINT at: {CHECKPOINT_DIR} (or HF repo {HF_REPO_ID})."
)
"""
        ),
        _md("## 7. (Optional) Export Candle `fp16`/`int8`, Push to HF Hub & Archive Artifacts"),
        _code(
            """from spancall.infer.export import export_candle_bundle

EXPORT_CANDLE = True
if EXPORT_CANDLE:
    for dtype in ("fp16", "int8"):
        out_c = RESULTS_DIR / f"candle_{dtype}"
        export_candle_bundle(
            v4_cont_res.model,
            tokenizer,
            out_c,
            resolve_config=resolve_cfg,
            backbone_dtype=dtype,
        )
        print(f"[candle] exported {dtype} -> {out_c}")

if PUSH_TO_HUB and HF_TOKEN and HF_REPO_ID:
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=HF_PUSH_PRIVATE, exist_ok=True)
    api.upload_folder(folder_path=str(CHECKPOINT_DIR), repo_id=HF_REPO_ID, repo_type="model")
    print(f"[hf] Pushed continual v4 checkpoint -> https://huggingface.co/{HF_REPO_ID}")
else:
    print("[hf] Skipped push (set PUSH_TO_HUB = True and HF_TOKEN to upload).")
"""
        ),
    ]

    guard_code_cells(cells)
    nb = {
        "cells": cells,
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
                "gpuType": spec.gpu_hint,
                "toc_visible": True,
                "provenance": [],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = repo_root / spec.out_relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells)")
    return out_path
