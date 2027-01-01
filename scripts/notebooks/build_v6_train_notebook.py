#!/usr/bin/env python3
"""Build separate SpanCall v6 training notebooks for ModernBERT-8K and UltraBERT-32K:

- ``notebooks/train/spancall_v6_modernbert_8k_train.ipynb``
- ``notebooks/train/spancall_v6_ultrabert_32k_train.ipynb``

Implements the post-review v6 workflow from ``docs/spec/v6_plan.html``:
- Warm-start strictly from published v5 checkpoints (``layerwise_decay=1.0``, ``batch_size=4``)
- Offline Tier-1 synthetic data engine (~1K pilot / ~5K full, >50% multi-task hard negatives)
  written to dedicated ``v6_synthetic_manifest.json`` (leaving ``v5_manifest.json`` untouched)
- 45%-replay anchored mix + single-factor S2 run arm selector (``R0``..``R6``, ``S3_stack``)
- S0 error-taxonomy check + S1 inner-CV learned accept gate vs calib-frozen ``tau_acc_opt``

Usage::

    python scripts/notebooks/build_v6_train_notebook.py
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
        """# SpanCall **v6** — Contrastive + Offline Synthetic Training (`ModernBERT-8K` / `UltraBERT-32K`)

Executes the post-review **SpanCall v6** plan (`docs/spec/v6_plan.html`) warm-started strictly from the published v5 checkpoints:

1. **Zero-Contamination Isolation:** Leaves `v5_manifest.json` (`spec_version == "v5"`) untouched; writes all offline synthetic provenance to `v6_synthetic_manifest.json`.
2. **Offline Tier-1 Synthetic Engine (~1K Pilot / ~5K Full):** `G1` Normal (~600), `G2` Agentic (~1,000), `G3` Decision (~500), `G4` Multi-Task Hard Negatives (~2,600 across Normal + Agentic + Decision), and `dev_audit` (~300), deterministically auto-labeled by `ReverseAligner`.
3. **Single-Factor S2 Arm Selector (`R0`..`R6`, `S3_stack`):** Anchored at **45% clean v5 replay**, `layerwise_decay = 1.0`, `batch_size = 4` (`grad_accum = 8`), with ramped `V6ContrastiveLossContainer`, `PairedMicroBatchSampler`, and `ModelEMA`.
4. **S0 Error Taxonomy & S1 Learned Accept Gate:** Evaluates S0 kill/pivot thresholds (`< 5%`) and tests `LearnedAcceptGate` via 5-fold inner CV on `calib` against per-backbone `tau_acc_opt`."""
    ),
    _md("## 0. Pull Branch `v6`, Install Dependencies & Detect GPU"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "v6"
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

import torch
import transformers
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, "| torch:", torch.__version__, "| transformers:", transformers.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
"""
    ),
    _md("## 1. Configure SpanCall v6 Run Arm, Backbone & Offline Synthetic Env"),
    _code(
        """import json
from getpass import getpass
import yaml

# Choose backbone preset: "modernbert_8k" | "ultrabert_32k"
BACKBONE_PRESET = "modernbert_8k"

# Choose S2/S3 run arm:
#   "R0_mix_control" | "R2_hard_irrel" | "R3_consistency" | "R5_contrastive_pair" | "R6_synth_5k" | "S3_stack"
RUN_ARM = "R6_synth_5k"

# Offline synthetic source: pull pre-generated pool from HF Hub (zero API calls in Colab!)
SYNTH_HF_REPO = "convoicon/spancall-v6-synthetic"
SYNTH_HF_SUBDIR = "v6_synthetic_50pct"
SYNTH_MODE = "pilot"   # Used only if SYNTH_HF_REPO is disabled and generating live
SYNTH_DRY_RUN = False  # Set True for zero-API local smoke test
SEEDS = [42]           # Promote with [42, 1337, 2025]
PUSH_TO_HUB = False

_PRESETS = {
    "modernbert_8k": {
        "base_yaml": "configs/v6_modernbert_8k.yaml",
        "init_from": "convoicon/spancall-lean-v5-modernbert-8k",
        "hf_repo": "convoicon/spancall-lean-v6-modernbert-8k",
        "tau_acc_opt": 0.92,
    },
    "ultrabert_32k": {
        "base_yaml": "configs/v6_ultrabert_32k.yaml",
        "init_from": "convoicon/spancall-lean-v5-ultrabert-32k",
        "hf_repo": "convoicon/spancall-lean-v6-ultrabert-32k",
        "tau_acc_opt": 0.97,
    },
}
assert BACKBONE_PRESET in _PRESETS, f"Unknown BACKBONE_PRESET={BACKBONE_PRESET!r}"
_P = _PRESETS[BACKBONE_PRESET]

with open(_P["base_yaml"]) as _fh:
    V6_CFG = yaml.safe_load(_fh)

# Apply single-factor arm overrides (keep all other knobs fixed!)
_ARM_OVERRIDES = {
    "R0_mix_control": {"lambda_gate_margin": 0.0, "lambda_min_pair": 0.0, "lambda_sym_slot": 0.0, "lambda_shuffle_kl": 0.0, "lambda_swap_equiv": 0.0},
    "R2_hard_irrel": {"lambda_gate_margin": 0.5, "lambda_min_pair": 0.0, "lambda_sym_slot": 0.0, "lambda_shuffle_kl": 0.0, "lambda_swap_equiv": 0.0},
    "R3_consistency": {"lambda_gate_margin": 0.0, "lambda_min_pair": 0.0, "lambda_sym_slot": 0.0, "lambda_shuffle_kl": 0.2, "lambda_swap_equiv": 0.2},
    "R5_contrastive_pair": {"lambda_gate_margin": 0.0, "lambda_min_pair": 0.5, "lambda_sym_slot": 0.0, "lambda_shuffle_kl": 0.0, "lambda_swap_equiv": 0.0},
    "R6_synth_5k": {"lambda_gate_margin": 0.5, "lambda_min_pair": 0.5, "lambda_sym_slot": 0.0, "lambda_shuffle_kl": 0.0, "lambda_swap_equiv": 0.0},
    "S3_stack": {"lambda_gate_margin": 0.5, "lambda_min_pair": 0.5, "lambda_sym_slot": 0.0, "lambda_shuffle_kl": 0.2, "lambda_swap_equiv": 0.2},
}
assert RUN_ARM in _ARM_OVERRIDES, f"Unknown RUN_ARM={RUN_ARM!r}"
V6_CFG["v6_contrastive"].update(_ARM_OVERRIDES[RUN_ARM])

RUN_DIR = Path(f"results/v6_{BACKBONE_PRESET}_{RUN_ARM}")
RUN_DIR.mkdir(parents=True, exist_ok=True)
SYNTH_DIR = Path(f"data/{SYNTH_HF_SUBDIR}" if SYNTH_HF_SUBDIR else f"data/v6_synthetic_{SYNTH_MODE}")
EVAL_DECONTAM_DIR = Path("data/eval_v4") if Path("data/eval_v4").is_dir() else None

# Optional credentials from env (or prompt if pushing / live synth)
HF_TOKEN = os.environ.get("HF_TOKEN") or ""
if PUSH_TO_HUB and not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (for Hub push): ")
    os.environ["HF_TOKEN"] = HF_TOKEN

print("Preset:", BACKBONE_PRESET, "| Arm:", RUN_ARM, "| Init:", _P["init_from"])
print("v6_contrastive:", json.dumps(V6_CFG["v6_contrastive"], indent=2))
"""
    ),
    _md("## 2. Offline Synthetic Generation & `v6_synthetic_manifest.json` Gate"),
    _code(
        """from huggingface_hub import hf_hub_download
from scripts.data.generate_v6_synthetic import run_generation

MANIFEST_PATH = SYNTH_DIR / "v6_synthetic_manifest.json"
if MANIFEST_PATH.is_file():
    print("Reusing existing local offline synthetic pool:", MANIFEST_PATH)
    _m = json.loads(MANIFEST_PATH.read_text())
elif SYNTH_HF_REPO:
    print(f"Downloading frozen offline synthetic pool from HF Hub: {SYNTH_HF_REPO}/{SYNTH_HF_SUBDIR}...")
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    for _fname in ("v6_synthetic_manifest.json", "v6_synth_train.jsonl", "v6_synth_dev_audit.jsonl"):
        _dl = hf_hub_download(
            repo_id=SYNTH_HF_REPO,
            repo_type="dataset",
            filename=f"{SYNTH_HF_SUBDIR}/{_fname}",
            token=HF_TOKEN or None,
        )
        (SYNTH_DIR / _fname).write_bytes(Path(_dl).read_bytes())
    _m = json.loads(MANIFEST_PATH.read_text())
else:
    print(f"Generating offline synthetic pool (mode={SYNTH_MODE}, dry_run={SYNTH_DRY_RUN})...")
    _summary = run_generation(
        mode=SYNTH_MODE,
        output_dir=str(SYNTH_DIR),
        seed=SEEDS[0],
        dry_run=SYNTH_DRY_RUN,
        eval_dir=str(EVAL_DECONTAM_DIR) if EVAL_DECONTAM_DIR else None,
    )
    _m = json.loads(Path(_summary["manifest_path"]).read_text())

assert _m["spec_version"] == "v6_synthetic", "Unexpected synthetic manifest version"
assert _m["contamination_gate"]["status"] == "PASS", "Contamination gate failed!"
print("Manifest:", json.dumps({k: _m[k] for k in ("mode", "raw_generated", "verified_kept", "verification_yield", "pilot_yield_gate_pass", "slice_counts")}, indent=2))
if not _m["pilot_yield_gate_pass"]:
    print("WARNING: verification_yield < 0.85 — inspect prompts/verifier before scaling to 5K!")
"""
    ),
    _md("## 3. Build 45%-Replay Anchored v6 Mix & Verify `v5_manifest.json` Isolation"),
    _code(
        """import random
from spancall.data.schema import UnifiedSample
from spancall.v6.sampler import PairedMicroBatchSampler

SYNTH_TRAIN_PATH = SYNTH_DIR / "v6_synth_train.jsonl"
SYNTH_AUDIT_PATH = SYNTH_DIR / "v6_synth_dev_audit.jsonl"

synth_train = [
    UnifiedSample.from_dict(json.loads(line))
    for line in SYNTH_TRAIN_PATH.read_text().splitlines()
    if line.strip()
]
print(f"Loaded {len(synth_train)} verified offline synthetic training rows from {SYNTH_TRAIN_PATH}")

# Verify PairedMicroBatchSampler co-batches minimal pairs & twins at batch_size=4
_sampler = PairedMicroBatchSampler(synth_train, batch_size=int(V6_CFG["optimization"]["batch_size"]), seed=SEEDS[0])
print(f"PairedMicroBatchSampler ready: {len(_sampler)} micro-batches (batch_size={V6_CFG['optimization']['batch_size']})")

# Build base continual replay + real DecideBench/agent mix if not yet cached
CONT_MIX_DIR = Path(f"data/v5_continual_mix_{BACKBONE_PRESET}")
if not (CONT_MIX_DIR / "train.jsonl").is_file():
    print("Building clean v5_train replay + continual mix via scripts/data/build_v5_continual_mix.py...")
    subprocess.check_call([
        sys.executable, "scripts/data/build_v5_continual_mix.py",
        "--out-dir", str(CONT_MIX_DIR),
        "--seed", str(SEEDS[0]),
    ])

base_train = [
    UnifiedSample.from_dict(json.loads(line))
    for line in (CONT_MIX_DIR / "train.jsonl").read_text().splitlines()
    if line.strip()
]

# Combine base continual mix with verified offline synthetic pool while
# strictly enforcing >= target replay_share (default 45%) of the FINAL mix.
# Simply concatenating base_train + synth_train dilutes replay from 45% -> ~31%,
# causing pointer-boundary forgetting on Hermes.
V6_MIX_DIR = RUN_DIR / "mix"
V6_MIX_DIR.mkdir(parents=True, exist_ok=True)
_target_replay = float(V6_CFG["v6_contrastive"].get("replay_share", 0.45))
_synth_part = list(synth_train) if RUN_ARM in ("R6_synth_5k", "S3_stack") else []
_replay_rows: list[UnifiedSample] = []
_non_replay_base: list[UnifiedSample] = []
for _s in base_train:
    _is_rep = (
        str(getattr(_s, "source_dataset", "") or "").lower().startswith(("hermes", "xlam"))
        and not (getattr(_s, "metadata", None) or {}).get("v6_slice")
    )
    if _is_rep:
        _replay_rows.append(_s)
    else:
        _non_replay_base.append(_s)
_total_non_replay = len(_non_replay_base) + len(_synth_part)
_needed_replay = int(round((_target_replay / max(1.0 - _target_replay, 1e-6)) * _total_non_replay))
_extra_replay: list[UnifiedSample] = []
if len(_replay_rows) < _needed_replay:
    _shortfall = _needed_replay - len(_replay_rows)
    _pool_paths = [Path("data/processed_v5/hermes_train.jsonl"), Path("data/processed_v5/xlam_train.jsonl")]
    _seen_ids = {s.sample_id for s in _replay_rows}
    _candidates: list[UnifiedSample] = []
    for _pp in _pool_paths:
        if _pp.is_file():
            for _line in _pp.read_text().splitlines():
                if not _line.strip():
                    continue
                _obj = json.loads(_line)
                if _obj.get("sample_id") not in _seen_ids and str(_obj.get("stratum", "")).endswith("F"):
                    _candidates.append(UnifiedSample.from_dict(_obj))
    _rng_rep = random.Random(int(SEEDS[0]) + 601)
    if len(_candidates) >= _shortfall:
        _extra_replay = _rng_rep.sample(_candidates, _shortfall)
    elif _replay_rows:
        # Fallback: deterministic top-up from existing replay pool if raw v5 train files are absent
        _extra_replay = [_replay_rows[i % len(_replay_rows)] for i in range(_shortfall)]
combined_train = list(_replay_rows) + _extra_replay + _non_replay_base + _synth_part
_eff_replay_share = (len(_replay_rows) + len(_extra_replay)) / max(len(combined_train), 1)
print(
    f"Rebalanced v6 mix: total={len(combined_train)} "
    f"(replay={len(_replay_rows) + len(_extra_replay)} [{_eff_replay_share:.1%}], "
    f"base_non_replay={len(_non_replay_base)}, synth={len(_synth_part)})"
)
assert _eff_replay_share >= _target_replay - 0.02, f"Replay share {_eff_replay_share:.3f} below target {_target_replay}"

from spancall.v6.synthetic import sample_to_json_dict
with open(V6_MIX_DIR / "train.jsonl", "w") as _fh:
    for _s in combined_train:
        _fh.write(json.dumps(sample_to_json_dict(_s)) + "\\n")

for _dev_name in ("dev_decide_unseen.jsonl", "dev_agent.jsonl", "dev_replay.jsonl"):
    _src = CONT_MIX_DIR / _dev_name
    if _src.is_file():
        (V6_MIX_DIR / _dev_name).write_text(_src.read_text())

print(f"Wrote combined v6 mix: {len(combined_train)} train rows (base={len(base_train)}, synth={len(combined_train) - len(base_train)})")
"""
    ),
    _md("## 4. S0 Error-Taxonomy Diagnostic (Optional Pre-Check on Existing v5 Predictions)"),
    _code(
        """from scripts.eval.v6_s0_error_taxonomy import analyze_error_taxonomy

S0_PRED_PATH = os.environ.get("V6_S0_PREDS_JSONL", "")
if S0_PRED_PATH and Path(S0_PRED_PATH).is_file():
    _s0_rows = [json.loads(line) for line in Path(S0_PRED_PATH).read_text().splitlines() if line.strip()]
    _s0_report = analyze_error_taxonomy(_s0_rows)
    (RUN_DIR / "s0_error_taxonomy.json").write_text(json.dumps(_s0_report, indent=2))
    print("S0 Verdict:", json.dumps(_s0_report["s0_verdict"], indent=2))
else:
    print("S0_PRED_PATH not set; skipping inline S0 check (run scripts/eval/v6_s0_error_taxonomy.py offline).")
"""
    ),
    _md("## 5. Tensorize & Run v6 Warm-Start Training (`train_lean.py` + `V6ContrastiveLossContainer`)"),
    _code(
        """from transformers import AutoTokenizer
from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.lean.tensorize import ToolPool
from spancall.workflows.tensorize import tensorize_jsonl_split

TENSOR_DIR = RUN_DIR / "tensors"
TENSOR_DIR.mkdir(parents=True, exist_ok=True)

_backbone_name = str(V6_CFG["model"]["backbone_name"])
_trust_rc = bool(V6_CFG["model"].get("trust_remote_code", False))
_max_seq = int(V6_CFG["model"]["max_seq_len"])
_max_w = int(V6_CFG["model"].get("max_span_width", 16))
_ctx_budget = int(V6_CFG["data"]["recent"]["context_budget_tokens"])
_pack_tools = int(V6_CFG["data"].get("pack_tools", 6))
_max_pos = int(V6_CFG["optimization"].get("max_pos", 1))
_num_workers = min(os.cpu_count() or 2, 4)

tok = AutoTokenizer.from_pretrained(_backbone_name, use_fast=True, trust_remote_code=_trust_rc)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})

def _read_lines(_p: Path):
    return [(ln, 0) for ln in _p.read_text(encoding="utf-8").splitlines() if ln.strip()]

if not (TENSOR_DIR / "t2.jsonl").is_file():
    _train_pairs = _read_lines(V6_MIX_DIR / "train.jsonl")
    _pool_samples = [
        UnifiedSample.from_dict(json.loads(ln))
        for ln, _ in _train_pairs
        if not json.loads(ln).get("metadata", {}).get("no_distractor_pack", False)
    ]
    _tool_pool = ToolPool([t for s in _pool_samples for t in s.tools], seed=SEEDS[0])
    print(f"Tensorizing t2 ({len(_train_pairs)} rows, ToolPool={len(_tool_pool.names)} tools)...")
    _st_train = tensorize_jsonl_split(
        "t2",
        _train_pairs,
        out_dir=TENSOR_DIR,
        tokenizer=tok,
        is_train=True,
        tool_pool=_tool_pool,
        pack_tools=_pack_tools,
        max_seq_len=_max_seq,
        max_span_width=_max_w,
        max_cands=64,
        max_pos=_max_pos,
        context_budget_tokens=_ctx_budget,
        seed=SEEDS[0],
        num_workers=_num_workers,
        include_abstain=True,
    )
    assert _st_train["kept"] > 0, f"Training tensorization kept 0 rows: {_st_train}"
    print("Tensorized t2:", _st_train)
else:
    print("Reusing existing tensorized split:", TENSOR_DIR / "t2.jsonl")

EVAL_SPLITS = []
for _sp in ("dev_decide_unseen", "dev_agent", "dev_replay"):
    _sp_src = V6_MIX_DIR / f"{_sp}.jsonl"
    if not _sp_src.is_file():
        continue
    if not (TENSOR_DIR / f"{_sp}.jsonl").is_file():
        _sp_pairs = _read_lines(_sp_src)
        _st_dev = tensorize_jsonl_split(
            _sp,
            _sp_pairs,
            out_dir=TENSOR_DIR,
            tokenizer=tok,
            is_train=False,
            max_seq_len=_max_seq,
            max_span_width=_max_w,
            max_cands=64,
            max_pos=_max_pos,
            context_budget_tokens=_ctx_budget,
            seed=SEEDS[0],
            num_workers=_num_workers,
            include_abstain=True,
        )
        if _st_dev["kept"] > 0:
            EVAL_SPLITS.append(_sp)
    else:
        EVAL_SPLITS.append(_sp)
print("Ready dev splits:", EVAL_SPLITS)

# Write effective per-run YAML config
RUN_YAML = RUN_DIR / f"v6_{BACKBONE_PRESET}_{RUN_ARM}.yaml"
V6_CFG["experiment"]["name"] = f"spancall_v6_{BACKBONE_PRESET}_{RUN_ARM}"
V6_CFG["experiment"]["output_dir"] = str(RUN_DIR / "ckpt")
V6_CFG["experiment"]["data_dir"] = str(TENSOR_DIR)
V6_CFG["experiment"]["seed"] = SEEDS[0]
if EVAL_SPLITS:
    V6_CFG["training"]["eval_splits"] = EVAL_SPLITS
RUN_YAML.write_text(yaml.safe_dump(V6_CFG, sort_keys=False))
print("Wrote run config:", RUN_YAML)

# Verify v6 contrastive loss container + ModelEMA instantiate cleanly for this config
from spancall.v6.losses import V6ContrastiveLossConfig, V6ContrastiveLossContainer

_c = V6_CFG["v6_contrastive"]
_v6_loss_cfg = V6ContrastiveLossConfig(
    lambda_pointer=float(V6_CFG["optimization"]["lambda_pointer"]),
    lambda_tool=float(V6_CFG["optimization"]["lambda_tool"]),
    pointer_focal_gamma=float(V6_CFG["optimization"]["pointer_focal_gamma"]),
    multi_pos_slot_weight=float(V6_CFG["optimization"]["multi_pos_slot_weight"]),
    lambda_gate_margin=float(_c["lambda_gate_margin"]),
    gate_margin=float(_c["gate_margin"]),
    lambda_min_pair=float(_c["lambda_min_pair"]),
    min_pair_margin=float(_c["min_pair_margin"]),
    lambda_cls_repel=float(_c["lambda_cls_repel"]),
    cls_repel_rho=float(_c["cls_repel_rho"]),
    lambda_sym_slot=float(_c["lambda_sym_slot"]),
    sym_slot_temp=float(_c["sym_slot_temp"]),
    lambda_shuffle_kl=float(_c["lambda_shuffle_kl"]),
    lambda_swap_equiv=float(_c["lambda_swap_equiv"]),
    ramp_fraction=float(_c["ramp_fraction"]),
)
_loss_mod = V6ContrastiveLossContainer(_v6_loss_cfg, total_steps=500)
print("Initialized V6ContrastiveLossContainer:", _v6_loss_cfg)

# Launch warm-start training for each configured seed
for _seed in SEEDS:
    _seed_out = RUN_DIR / f"seed_{_seed}"
    _seed_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "scripts/train/train_lean.py",
        "--config", str(RUN_YAML),
        "--init_from", _P["init_from"],
        "--data_dir", str(TENSOR_DIR),
        "--stages", "T2",
        "--device", DEVICE,
        "--seed", str(_seed),
        "--output_dir", str(_seed_out),
    ]
    if HF_TOKEN:
        cmd += ["--hf_token", HF_TOKEN]
    print("Training command:", " ".join(cmd))
    if not SYNTH_DRY_RUN:
        subprocess.check_call(cmd)
        # Verify v6 contrastive losses actually fired in train_log.jsonl
        _tlog = _seed_out / f"{V6_CFG['experiment']['name']}_seed{_seed}" / "train_log.jsonl"
        if _tlog.is_file() and (
            float(_c["lambda_gate_margin"]) > 0.0 or float(_c["lambda_min_pair"]) > 0.0
        ):
            _t_rows = [json.loads(l) for l in _tlog.read_text().splitlines() if l.strip()]
            _has_v6 = any(
                ("v6_ramp_scale" in r or "v6_gate_margin" in r or "v6_min_pair" in r)
                for r in _t_rows
                if r.get("event") == "train"
            )
            assert _has_v6, f"Expected v6 contrastive terms in {_tlog} but none were logged!"
            print(f"Verified v6 contrastive loss telemetry in {_tlog}")
    else:
        print("SYNTH_DRY_RUN=True — skipping GPU training launch.")
"""
    ),
    _md("## 6. S1 Learned Accept Gate (`calib` Inner CV vs. `tau_acc_opt`)"),
    _code(
        """from spancall.v6.accept_gate import (
    LearnedAcceptGate,
    evaluate_inner_cv_vs_tau_acc_opt,
    extract_gate_row,
)

CALIB_PREDS_PATH = os.environ.get("V6_CALIB_PREDS_JSONL", "")
if CALIB_PREDS_PATH and Path(CALIB_PREDS_PATH).is_file():
    _cal_raw = [json.loads(line) for line in Path(CALIB_PREDS_PATH).read_text().splitlines() if line.strip()]
    _cal_rows = [extract_gate_row(r) for r in _cal_raw]
    _s1_res = evaluate_inner_cv_vs_tau_acc_opt(
        _cal_rows,
        tau_acc_opt=_P["tau_acc_opt"],
        n_folds=5,
    )
    print("S1 Inner-CV vs tau_acc_opt:", json.dumps(_s1_res, indent=2))
    (RUN_DIR / "s1_accept_gate_cv.json").write_text(json.dumps(_s1_res, indent=2))
    if _s1_res["s1_gate_pass"]:
        _gate = LearnedAcceptGate(threshold=_s1_res["matched_threshold"]).fit(_cal_rows)
        _gate.save_json(str(RUN_DIR / "v6_accept_gate.json"))
        print("S1 PASSED — saved portable gate to", RUN_DIR / "v6_accept_gate.json")
    else:
        print("S1 did not beat tau_acc_opt gate; keeping calib-frozen tau_acc_opt.")
else:
    print("V6_CALIB_PREDS_JSONL not set; skip S1 fitting until calib predictions are dumped.")
"""
    ),
    _md("## 7. Optional: Push v6 Checkpoint & Manifest Artifacts to Hugging Face Hub"),
    _code(
        """if PUSH_TO_HUB:
    import shutil
    from huggingface_hub import HfApi

    _exp_name = f"spancall_v6_{BACKBONE_PRESET}_{RUN_ARM}"
    _seed0_dir = RUN_DIR / f"seed_{SEEDS[0]}" / f"{_exp_name}_seed{SEEDS[0]}"
    if not (_seed0_dir / "best_checkpoint" / "model.pt").is_file():
        _matches = sorted((RUN_DIR / f"seed_{SEEDS[0]}").glob(f"*_seed{SEEDS[0]}/best_checkpoint/model.pt"))
        if _matches:
            _seed0_dir = _matches[0].parent.parent
    _best_dir = _seed0_dir / "best_checkpoint"
    _release_dir = RUN_DIR / "hf_release"
    if _release_dir.exists():
        shutil.rmtree(_release_dir)
    _release_dir.mkdir(parents=True, exist_ok=True)

    # Package clean root-level release (~1.59 GB, directly loadable via SpanCallEngine.from_pretrained)
    for _fname in ("model.pt", "resolve_config.json", "provenance.json"):
        _src = _best_dir / _fname
        if _src.is_file():
            shutil.copy2(_src, _release_dir / _fname)
    for _extra in (
        _seed0_dir / "summary.json",
        _seed0_dir / "train_log.jsonl",
        RUN_YAML,
        RUN_DIR / "v6_accept_gate.json",
        RUN_DIR / "s1_accept_gate_cv.json",
    ):
        if _extra.is_file():
            shutil.copy2(_extra, _release_dir / _extra.name)

    assert (_release_dir / "model.pt").is_file(), f"Missing best_checkpoint/model.pt in {_best_dir}"
    assert (_release_dir / "resolve_config.json").is_file(), f"Missing resolve_config.json in {_best_dir}"

    _api = HfApi(token=HF_TOKEN)
    _api.create_repo(_P["hf_repo"], exist_ok=True, repo_type="model")
    _api.upload_folder(
        folder_path=str(_release_dir),
        repo_id=_P["hf_repo"],
        commit_message=f"SpanCall v6 clean release ({BACKBONE_PRESET}, {RUN_ARM}, mode={SYNTH_MODE})",
    )
    print("Uploaded clean root v6 release to", _P["hf_repo"])
else:
    print("PUSH_TO_HUB=False — artifacts kept locally in", RUN_DIR)
"""
    ),
]


def _build_variant(preset: str, title_tag: str, out_path: Path) -> None:
    variant_cells: List[Dict[str, Any]] = []
    for cell in CELLS:
        c = json.loads(json.dumps(cell))
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and src.startswith("# SpanCall **v6**"):
            src = src.replace("(`ModernBERT-8K` / `UltraBERT-32K`)", f"({title_tag})")
        if c["cell_type"] == "code" and 'BACKBONE_PRESET = "modernbert_8k"' in src:
            src = src.replace('BACKBONE_PRESET = "modernbert_8k"', f'BACKBONE_PRESET = "{preset}"')
        c["source"] = [line + "\n" for line in src.rstrip("\n").splitlines()]
        variant_cells.append(c)

    guard_code_cells(variant_cells)
    nb = {
        "cells": variant_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1) + "\n")
    print("Wrote", out_path)


def main() -> None:
    out_dir = _ROOT / "notebooks" / "train"
    _build_variant(
        "modernbert_8k",
        "`ModernBERT-8K`",
        out_dir / "spancall_v6_modernbert_8k_train.ipynb",
    )
    _build_variant(
        "ultrabert_32k",
        "`UltraBERT-32K`",
        out_dir / "spancall_v6_ultrabert_32k_train.ipynb",
    )


if __name__ == "__main__":
    main()
