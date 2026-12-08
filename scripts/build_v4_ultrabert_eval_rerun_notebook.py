#!/usr/bin/env python3
"""Build ``notebooks/spancall_v4_ultrabert_eval_rerun.ipynb``.

Isolated rerun notebook for ``spancall_v4_ultrabert_32k`` after fixing the
``span_template`` ``bad_boundary`` leading-delimiter check and the
``LeanResolver`` pre-error latency timer:

- **Completely isolated** from ``notebooks/spancall_v4_eval.ipynb`` and
  ``results/v4_eval/``: all outputs go to ``results/v4_ultrabert_rerun/`` and
  ``results/v4_ultrabert_rerun_pull.tar.gz``.
- **No ModernBERT or LLM re-runs:** runs ONLY ``spancall_v4_ultrabert_32k``
  across all 10 frozen ``data/eval_v4/`` Tier 1 + Tier 2 splits.
- **Pre-flight tokenizer guard:** verifies ``0`` ``bad_boundary`` errors on all
  1,735 ``fair_hermes_eval`` rows before loading the GPU model.
- **Optional non-destructive merge:** if ``PREV_EVAL_ARCHIVE`` points to the
  previous ``v4_eval_pull.tar.gz`` (or directory), copies ``spancall_v4_modernbert_8k``
  and ``llm/`` read-only into ``results/v4_ultrabert_rerun/`` and re-exports the
  complete multi-model report, bootstrap CIs, funnel, error taxonomy, and LaTeX
  tables without modifying any previous files.

Usage::

    python scripts/build_v4_ultrabert_eval_rerun_notebook.py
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
        """# SpanCall **v4** — Isolated UltraBERT-32K Evaluation Rerun (`bad_boundary` Fix)

Dedicated, non-destructive rerun notebook for **`spancall_v4_ultrabert_32k`** after fixing:
1. `span_template/template.py`: allow leading template delimiters (`' \\t\\r\\n"='`) on `start_tok` so UltraBERT's BPE tokenizer merging `="` with `<tool_call>` no longer triggers `sanitize: bad_boundary` on Hermes `recent_context`.
2. `spancall/lean/resolver.py`: record `(t_pre_end - t0) * 1000` on pre-encode errors instead of full chunk wall time.

### Isolation guarantees
- Does **not** touch `notebooks/spancall_v4_eval.ipynb` or `results/v4_eval/`.
- Writes exclusively to **`results/v4_ultrabert_rerun/`** and **`results/v4_ultrabert_rerun_pull.tar.gz`**.
- Runs **only** `spancall_v4_ultrabert_32k` (no ModernBERT-8K or LLM API re-runs).
- Optionally merges your previous `v4_eval_pull.tar.gz` (ModernBERT-8K + all 6 LLMs) read-only into `results/v4_ultrabert_rerun/` so `export_v4_results.py` emits a complete updated comparison report."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Configure Isolated Rerun"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"

# Try installing prebuilt FlashAttention-2 wheel on Ampere+ CUDA; falls back cleanly to SDPA.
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
    "transformers>=5.20", "datasets", "huggingface_hub", "tqdm",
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
import shutil

# --- 1. UltraBERT-32K Checkpoint Only ---
ULTRABERT_MODEL = {
    "slug": "spancall_v4_ultrabert_32k",
    "source": "convoicon/spancall-lean-v4-ultrabert",
    "trust_remote_code": True,
}

ATTN_IMPLEMENTATION = "auto"    # "auto" | "flash_attention_2" | "sdpa" | "eager"
TORCH_DTYPE         = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")

# --- 2. Frozen v4 Eval Dataset Config (exact same manifest as v4_eval) ---
HF_DATASET_ID       = "convoicon/spancall"
HF_DATASET_CONFIG   = "v4"
EVAL_V4_DIR         = str(PROJECT_ROOT / "data" / "eval_v4")
FORCE_REBUILD_EVAL  = False
ADV_LIMIT           = 0         # 0 = full adversarial splits (matches v4_eval_pull)
BOOTSTRAP_N         = 10000
SEED                = 42

# --- 3. Isolated Output Paths (NEVER touches results/v4_eval/) ---
RUN_LABEL           = "v4_ultrabert_rerun"
RESULTS_DIR         = str(PROJECT_ROOT / "results" / RUN_LABEL)
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

# Optional: path to previous v4_eval_pull.tar.gz or extracted v4_eval directory
# (copied read-only into RESULTS_DIR so export_v4_results.py merges ModernBERT + 6 LLMs).
# Auto-detects results/v4_eval_pull.tar.gz if present; set "" to export UltraBERT-only.
_default_prev = PROJECT_ROOT / "results" / "v4_eval_pull.tar.gz"
PREV_EVAL_ARCHIVE   = str(_default_prev) if _default_prev.is_file() else ""

# --- 4. Execution Toggles ---
RUN_PREFLIGHT_CHECK     = True   # Section 2: Verify 0 bad_boundary errors on fair_hermes_eval before GPU inference
SKIP_EXISTING_SPLITS    = False  # False = always write fresh UltraBERT preds in this isolated dir
RUN_TAU_OFFLINE         = True   # Section 6: 16-task extended τ-bench offline for UltraBERT-32K
EVAL_BATCH_SIZE         = 32
EVAL_WORKERS            = min(8, os.cpu_count() or 2)

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

HF_TOKEN = os.environ.get("HF_TOKEN") or getpass("Hugging Face Hub token (HF_TOKEN — Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

print(f"Device={DEVICE} | dtype={TORCH_DTYPE} | eval_dir={EVAL_V4_DIR}")
print(f"Isolated out dir  : {RESULTS_DIR}")
print(f"Prev eval archive : {PREV_EVAL_ARCHIVE or '(none — UltraBERT-only export)'}")
"""
    ),
    _md("## 1. Build & Verify Frozen `v4` Fair Eval Benchmark (`data/eval_v4/`)"),
    _code(
        """import json
import time
from datasets import load_dataset
from IPython.display import Markdown, display
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.eval.llm_parity import verify_eval_manifest

_manifest_path = Path(EVAL_V4_DIR) / "manifest.json"
if FORCE_REBUILD_EVAL or not _manifest_path.is_file():
    _v4_raw_dir = Path(PROJECT_ROOT) / "data" / "v4_raw_from_hf"
    _v4_raw_dir.mkdir(parents=True, exist_ok=True)
    _v4_src_splits = [
        "hermes_eval",
        "xlam_eval",
        "hermes_test_ood_schema",
        "xlam_test_ood_schema",
        "hermes_test_ood_para",
        "xlam_test_ood_para",
        "hermes_test_adversarial",
        "xlam_test_adversarial",
    ]
    for _sp in _v4_src_splits:
        _dst = _v4_raw_dir / f"{_sp}.jsonl"
        if _dst.is_file() and not FORCE_REBUILD_EVAL:
            continue
        _ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=_sp)
        with _dst.open("w", encoding="utf-8") as _fh:
            for _row in _ds:
                _fh.write(json.dumps(hf_row_to_sample_dict(_row), ensure_ascii=False) + "\\n")
        print(f"[v4-data] Exported {_sp:<26} n={len(_ds):>5} -> {_dst}")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "build_fair_eval_v4.py"),
            "--data-dir", str(_v4_raw_dir),
            "--out-dir", EVAL_V4_DIR,
            "--seed", str(SEED),
            "--adv-limit", str(ADV_LIMIT),
        ],
        check=True,
    )

EVAL_MANIFEST = verify_eval_manifest(EVAL_V4_DIR)
shutil.copy2(_manifest_path, Path(RESULTS_DIR) / "eval_manifest.json")
print(f"[v4-data] Verified frozen v4 eval manifest ({len(EVAL_MANIFEST['splits'])} splits):")
for _sname, _smeta in EVAL_MANIFEST["splits"].items():
    print(f"  {_sname:<32} tier={_smeta['tier']:<11} n={_smeta['n_rows']:>5} sha={_smeta['sha256'][:12]}")
"""
    ),
    _md("## 2. Pre-Flight Tokenizer Check (`0` `bad_boundary` Errors on `fair_hermes_eval`)"),
    _code(
        """from collections import Counter
from transformers import AutoTokenizer
from span_template.sanitize import SanitizeError
from span_template.template import build_input_multi, tokenize_offset_mapping
from spancall.lean.resolver import _to_date, _to_recent_rows, tooldef_to_template_tool

if not RUN_PREFLIGHT_CHECK:
    print("[preflight] Skipped (RUN_PREFLIGHT_CHECK=False).")
else:
    _tok = AutoTokenizer.from_pretrained(
        "dmis-lab/UltraBERT-380M",
        trust_remote_code=True,
        token=HF_TOKEN or None,
    )
    _hermes_p = Path(EVAL_V4_DIR) / EVAL_MANIFEST["splits"]["fair_hermes_eval"]["filename"]
    _errs = Counter()
    _examples = []
    _n_checked = 0
    with _hermes_p.open(encoding="utf-8") as _fh:
        for _line in _fh:
            if not _line.strip():
                continue
            _s = UnifiedSample.from_dict(json.loads(_line))
            _n_checked += 1
            try:
                _out = build_input_multi(
                    [tooldef_to_template_tool(t) for t in _s.tools],
                    _s.utterance,
                    recent_context=_to_recent_rows(_s.recent_context or []),
                    now=_to_date(_s.current_time_iso),
                )
                tokenize_offset_mapping(_out, _tok, max_len=16384)
            except SanitizeError as _exc:
                _errs[_exc.reason] += 1
                if len(_examples) < 5:
                    _examples.append((_s.sample_id, str(_exc)))
    print(f"[preflight] Checked {_n_checked:,} fair_hermes_eval rows with UltraBERT-380M tokenizer.")
    print(f"[preflight] SanitizeError counts: {dict(_errs)}")
    if _examples:
        print("[preflight] Sample errors:")
        for _sid, _msg in _examples:
            print(f"  {_sid}: {_msg}")
    assert _errs.get("bad_boundary", 0) == 0, (
        f"Expected 0 bad_boundary errors after fix, got {_errs.get('bad_boundary', 0)}! "
        "Verify span_template/template.py has the updated start_tok delimiter check."
    )
    print("[preflight] PASS — 0 bad_boundary errors on fair_hermes_eval!")
"""
    ),
    _md("## 3. UltraBERT-32K Two-Step Inference (All 10 Frozen `v4` Splits)"),
    _code(
        """import gc
import hashlib
from collections import Counter
from spancall.eval.llm_parity import latency_percentiles
from spancall.eval.toolcall.evaluator import ToolCallEvaluator
from spancall.hub import _resolve_file, load_resolver

TARGET_SPLITS = [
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


def _count_jsonl_lines(p: Path) -> int:
    if not p.is_file():
        return 0
    with p.open(encoding="utf-8") as _fh:
        return sum(1 for _l in _fh if _l.strip())


_split_samples = {}
_unique_items = []
_key_to_uidx = {}
_split_uidxs = {}

for _sp in TARGET_SPLITS:
    if _sp not in EVAL_MANIFEST["splits"]:
        continue
    _src = Path(EVAL_V4_DIR) / EVAL_MANIFEST["splits"][_sp]["filename"]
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
print(f"[ultrabert-rerun] Deduplicated {_total_rows:,} rows -> {len(_unique_items):,} unique inputs")

_slug = ULTRABERT_MODEL["slug"]
_src_id = ULTRABERT_MODEL["source"]
_model_out = Path(RESULTS_DIR) / _slug
_model_out.mkdir(parents=True, exist_ok=True)

_missing_splits = [
    _sp for _sp, _samps in _split_samples.items()
    if not (SKIP_EXISTING_SPLITS and _count_jsonl_lines(_model_out / f"preds_{_sp}_twostep.jsonl") == len(_samps))
]

if not _missing_splits:
    print(f"[{_slug}] All {len(_split_samples)} splits already cached in {_model_out}.")
else:
    print("=" * 72)
    print(f"[{_slug}] Loading {_src_id} ({len(_missing_splits)}/{len(_split_samples)} splits to infer)")
    print("=" * 72)
    _cfg_path = _resolve_file(_src_id, "resolve_config.json", HF_TOKEN or None)
    with open(_cfg_path, encoding="utf-8") as _fh:
        _rcfg = json.load(_fh)
    print(json.dumps(_rcfg, indent=2))
    with (_model_out / "resolve_config.json").open("w", encoding="utf-8") as _fh:
        json.dump(_rcfg, _fh, indent=2)
        _fh.write("\\n")

    _resolver = load_resolver(
        _src_id,
        device=DEVICE,
        token=HF_TOKEN or None,
        attn_implementation=ATTN_IMPLEMENTATION,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=ULTRABERT_MODEL.get("trust_remote_code"),
    )
    _needed_uidxs = sorted({u for _sp in _missing_splits for u in _split_uidxs[_sp]})
    _needed_items = [_unique_items[u] for u in _needed_uidxs]
    _t0 = time.perf_counter()
    _CHUNK = 4096
    _needed_res = []
    for _c0 in range(0, len(_needed_items), _CHUNK):
        _c1 = min(_c0 + _CHUNK, len(_needed_items))
        _ct0 = time.perf_counter()
        _needed_res.extend(
            _resolver.resolve_candidates_batch(
                _needed_items[_c0:_c1],
                batch_size=EVAL_BATCH_SIZE,
                num_workers=min(EVAL_WORKERS, 4),
                max_tokens_per_batch=65536,
            )
        )
        print(f"[{_slug}] chunk {_c0:>5}-{_c1:<5} / {len(_needed_items)} ({time.perf_counter() - _ct0:.1f}s)")
    print(f"[{_slug}] Total inference wall: {time.perf_counter() - _t0:.1f}s")
    _uidx_to_res = dict(zip(_needed_uidxs, _needed_res))

    for _sp in _missing_splits:
        _out_p = _model_out / f"preds_{_sp}_twostep.jsonl"
        _tmp_p = _out_p.with_suffix(".jsonl.tmp")
        with _tmp_p.open("w", encoding="utf-8") as _out_fh:
            for _s, _u in zip(_split_samples[_sp], _split_uidxs[_sp]):
                _out_fh.write(json.dumps(_res_to_pred_dict(_s, _uidx_to_res[_u]), default=str) + "\\n")
        os.replace(_tmp_p, _out_p)
        print(f"[{_slug}] wrote {_sp:<30} n={len(_split_samples[_sp]):>5} -> {_out_p}")

    del _resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Quick Tier-1 + abstain-reason sanity summary
_tc_eval = ToolCallEvaluator()
_quick_rows = [
    "| Model | Split | nF | Exact F | Tool Acc F | Params Right | Param F1 | Hit F | P@hit | FalseHit@A | p50/p90 ms | bad_boundary |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for _sp in ("fair_hermes_eval", "fair_xlam_eval"):
    _pred_p = _model_out / f"preds_{_sp}_twostep.jsonl"
    if not _pred_p.is_file():
        continue
    _preds = [json.loads(l) for l in _pred_p.open(encoding="utf-8") if l.strip()]
    _n_bb = sum(1 for p in _preds if "bad_boundary" in str(p.get("abstain_reason") or ""))
    _m = _tc_eval.evaluate(_split_samples[_sp], _preds)
    _f = _m.metrics_by_stratum.get("F", {})
    _lat = latency_percentiles([p.get("latency_ms", 0.0) for p in _preds])
    _c_p = int(_f.get("n_correct_params", 0))
    _g_p = int(_f.get("n_gt_params", 0))
    _p_str = f"{_c_p:,}/{_g_p:,} ({(_c_p / _g_p) * 100:.1f}%)" if _g_p else "—"
    _quick_rows.append(
        f"| `{_slug}` | `{_sp}` | {int(_f.get('n', 0))} | {_f.get('exact_payload_match', 0.0):.4f} | "
        f"{_f.get('tool_accuracy', 0.0):.4f} | {_p_str} | {_f.get('param_f1', 0.0):.4f} | "
        f"{_f.get('hit_rate', 0.0):.4f} | {_f.get('precision_at_hit', 0.0):.4f} | "
        f"{_m.false_hit_rate_on_a:.4f} | {_lat['p50']:.1f}/{_lat['p90']:.1f} | {_n_bb} |"
    )

display(Markdown("### UltraBERT-32K Rerun — Quick Tier-1 Summary\\n" + "\\n".join(_quick_rows)))
"""
    ),
    _md("## 4. Optional Merge With Previous `v4_eval` Results & Unified Audited Export"),
    _code(
        """import tarfile
import tempfile

SPANCALL_DIRS = {ULTRABERT_MODEL["slug"]: Path(RESULTS_DIR) / ULTRABERT_MODEL["slug"]}

# Non-destructive merge: copy ModernBERT-8K + all 6 LLMs from PREV_EVAL_ARCHIVE into RESULTS_DIR
if PREV_EVAL_ARCHIVE:
    _prev_p = Path(PREV_EVAL_ARCHIVE)
    if _prev_p.is_file() and _prev_p.name.endswith(".tar.gz"):
        with tempfile.TemporaryDirectory() as _tmpd:
            with tarfile.open(_prev_p, "r:gz") as _tf:
                _tf.extractall(_tmpd)
            _roots = [p for p in Path(_tmpd).iterdir() if p.is_dir()]
            _src_root = _roots[0] if len(_roots) == 1 else Path(_tmpd)
            for _sub in ("spancall_v4_modernbert_8k", "llm"):
                _sdir = _src_root / _sub
                if _sdir.is_dir():
                    shutil.copytree(_sdir, Path(RESULTS_DIR) / _sub, dirs_exist_ok=True)
                    print(f"[merge] Copied {_sub} from {_prev_p} -> {RESULTS_DIR}/{_sub}")
    elif _prev_p.is_dir():
        for _sub in ("spancall_v4_modernbert_8k", "llm"):
            _sdir = _prev_p / _sub
            if _sdir.is_dir():
                shutil.copytree(_sdir, Path(RESULTS_DIR) / _sub, dirs_exist_ok=True)
                print(f"[merge] Copied {_sub} from {_prev_p} -> {RESULTS_DIR}/{_sub}")
    else:
        print(f"[merge] PREV_EVAL_ARCHIVE not found ({_prev_p}) — exporting UltraBERT-32K only.")

_mb_dir = Path(RESULTS_DIR) / "spancall_v4_modernbert_8k"
if _mb_dir.is_dir():
    SPANCALL_DIRS = {
        "spancall_v4_modernbert_8k": _mb_dir,
        ULTRABERT_MODEL["slug"]: Path(RESULTS_DIR) / ULTRABERT_MODEL["slug"],
    }

EXPORT_DIR = Path(RESULTS_DIR) / "export"
_exp_cmd = [
    sys.executable,
    str(PROJECT_ROOT / "scripts" / "export_v4_results.py"),
    "--eval-dir", EVAL_V4_DIR,
    "--results-dir", RESULTS_DIR,
    "--out-dir", str(EXPORT_DIR),
    "--bootstrap-n", str(BOOTSTRAP_N),
    "--seed", str(SEED),
]
for _k, _v in SPANCALL_DIRS.items():
    _exp_cmd.extend(["--spancall-dir", f"{_k}={_v}"])

subprocess.run(_exp_cmd, check=True)

display(Markdown((EXPORT_DIR / "final_report.md").read_text(encoding="utf-8")))
print("\\n" + "=" * 72 + "\\nAUDIT REPORT\\n" + "=" * 72)
print((EXPORT_DIR / "audit_report.md").read_text(encoding="utf-8"))
"""
    ),
    _md("## 5. Diagnostics — Stratum F Resolution Funnel, 7-Bucket Errors & Refusal Sweep"),
    _code(
        """from spancall.eval.hybrid_fill import merge_router_schema
from spancall.eval.llm_parity import lean_pred_row, load_samples, merge_with_fallback
from spancall.eval.toolcall.evaluator import ToolCallEvaluator

_diag_ev = ToolCallEvaluator()
_funnel_rows = []
_error_rows = []
_refusal_sweep = {}

_llm_root = Path(RESULTS_DIR) / "llm"
_llm_slugs = sorted(p.name for p in _llm_root.iterdir() if p.is_dir()) if _llm_root.is_dir() else []

_funnel_md = [
    "| Split | System | nF | hitF | tool (Tool Acc) | keys | exHit | P@hit | Params Right (Rec) | Param F1 | wVal | swap |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
_err_md = [
    "| Split | System | wrong_tool | wrong_value | entity_swap | dup_span | date_misparse | extra_call | missing_call |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]

for _sp in ("fair_hermes_eval", "fair_xlam_eval"):
    _gold_p = Path(EVAL_V4_DIR) / f"{_sp}.jsonl"
    if not _gold_p.is_file():
        continue
    _samples, _ = load_samples(_gold_p)
    _ids = [s.sample_id for s in _samples]

    _sc_preds_map = {}
    _eval_entries = []
    for _k, _sc_dir in SPANCALL_DIRS.items():
        _pp = _sc_dir / f"preds_{_sp}_twostep.jsonl"
        if _pp.is_file():
            _pmap = {
                r["sample_id"]: lean_pred_row(r)
                for r in (json.loads(l) for l in _pp.open(encoding="utf-8") if l.strip())
            }
            _sc_preds_map[_k] = _pmap
            _eval_entries.append((_k, True, _pmap))

    for _lslug in _llm_slugs:
        _lp = _llm_root / _lslug / f"{_sp}_preds.jsonl"
        if not _lp.is_file():
            continue
        _lmap = {
            r["sample_id"]: r
            for r in (json.loads(l) for l in _lp.open(encoding="utf-8") if l.strip())
        }
        _eval_entries.append((f"llm:{_lslug}", False, _lmap))
        for _k, _pmap in _sc_preds_map.items():
            _rmap, _ = merge_with_fallback(_pmap, _lmap, _ids)
            _rsmap = merge_router_schema(_samples, _pmap, _lmap)
            _eval_entries.append((f"router:{_k}+{_lslug}", False, _rmap))
            _eval_entries.append((f"router_schema:{_k}+{_lslug}", False, _rsmap))

    for _sys_name, _is_sc, _preds in _eval_entries:
        _aligned_preds = [_preds.get(s.sample_id) or {"sample_id": s.sample_id, "hit": False, "payload": None} for s in _samples]
        _full_m = _diag_ev.evaluate(_samples, _aligned_preds)
        _f_m = _full_m.metrics_by_stratum.get("F", {})

        _nf = _hit = _tool_ok = _keys_ok = _ex_hit = _wval = _swap = 0
        _committed = []
        for _s in _samples:
            if _s.stratum.value != "F" or _s.sample_id not in _preds:
                continue
            _nf += 1
            _p = _preds[_s.sample_id]
            if not _p.get("hit"):
                continue
            _hit += 1
            _gt = _diag_ev._first_gt(_s)
            _r = _diag_ev._score_one(_s, _p, _gt)
            _is_ok = bool(_r.get("correct"))
            _committed.append((
                float(_p.get("confidence", 0.0) or 0.0),
                float(_p.get("joint_margin", 0.0) or 0.0),
                _is_ok,
            ))
            if _r.get("tool_correct"):
                _tool_ok += 1
                _gt_args = _gt.arguments if _gt else {}
                _pr_args = _p.get("payload") or {}
                if set(_pr_args.keys()) == set(_gt_args.keys()):
                    _keys_ok += 1
                    if _is_ok:
                        _ex_hit += 1
                    else:
                        _wval += 1
                        _gv = [str(v).lower() for v in _gt_args.values()]
                        _pv = [str(v).lower() for v in _pr_args.values()]
                        if sorted(_gv) == sorted(_pv) and _gv != _pv:
                            _swap += 1

        _p_at_hit = _ex_hit / max(_hit, 1)
        _hit_r = _hit / max(_nf, 1)
        _tool_r = _tool_ok / max(_nf, 1)
        _keys_r = _keys_ok / max(_nf, 1)
        _ex_r = _ex_hit / max(_nf, 1)
        _c_p = int(_f_m.get("n_correct_params", 0))
        _g_p = int(_f_m.get("n_gt_params", 0))
        _pf1 = float(_f_m.get("param_f1", 0.0))
        _p_str = f"{_c_p:,}/{_g_p:,} ({(_c_p / _g_p) * 100:.1f}%)" if _g_p else "—"

        _funnel_rows.append({
            "split": _sp, "system": _sys_name, "nF": _nf,
            "hitF": _hit, "hitF_rate": round(_hit_r, 4),
            "tool_ok": _tool_ok, "tool_acc_F": round(_tool_r, 4),
            "keys_ok": _keys_ok, "keys_rate": round(_keys_r, 4),
            "exHit": _ex_hit, "exHit_rate": round(_ex_r, 4),
            "P_at_hit": round(_p_at_hit, 4),
            "n_correct_params": _c_p, "n_gt_params": _g_p, "param_f1": round(_pf1, 4),
            "wVal": _wval, "swap": _swap,
        })
        _funnel_md.append(
            f"| `{_sp}` | `{_sys_name}` | {_nf} | {_hit_r:.3f} ({_hit}) | {_tool_r:.3f} ({_tool_ok}) | "
            f"{_keys_r:.3f} ({_keys_ok}) | {_ex_r:.3f} ({_ex_hit}) | {_p_at_hit:.3f} | {_p_str} | {_pf1:.3f} | {_wval} | {_swap} |"
        )

        _err_rec = {
            "split": _sp, "system": _sys_name,
            "wrong_tool": int(_full_m.error_wrong_tool),
            "wrong_value": int(_full_m.error_wrong_value),
            "entity_swap": int(_full_m.error_entity_swap),
            "duplicate_span": int(_full_m.error_duplicate_span),
            "date_misparse": int(_full_m.error_date_misparse),
            "extra_call": int(_full_m.error_extra_call),
            "missing_call": int(_full_m.error_missing_call),
        }
        _error_rows.append(_err_rec)
        _err_md.append(
            f"| `{_sp}` | `{_sys_name}` | {_err_rec['wrong_tool']} | {_err_rec['wrong_value']} | "
            f"{_err_rec['entity_swap']} | {_err_rec['duplicate_span']} | {_err_rec['date_misparse']} | "
            f"{_err_rec['extra_call']} | {_err_rec['missing_call']} |"
        )

        if _is_sc:
            _sweep = []
            for _tc, _tm in ((0.00, 0.05), (0.00, 0.20), (0.30, 0.10), (0.50, 0.10), (0.50, 0.20), (0.70, 0.00), (0.80, 0.00)):
                _dropped = [ok for c, m, ok in _committed if (c < _tc or m < _tm)]
                _kept = [ok for c, m, ok in _committed if (c >= _tc and m >= _tm)]
                _drop_ok = sum(1 for ok in _dropped if ok)
                _drop_bad = len(_dropped) - _drop_ok
                _kept_ok = sum(1 for ok in _kept if ok)
                _sweep.append({
                    "tau_conf": _tc,
                    "tau_margin": _tm,
                    "dropped": len(_dropped),
                    "drop_ok": _drop_ok,
                    "drop_bad": _drop_bad,
                    "bad_to_ok": round(_drop_bad / max(_drop_ok, 1), 2) if _drop_ok else (float("inf") if _drop_bad else 0.0),
                    "kept": len(_kept),
                    "precision_at_hit": round(_kept_ok / max(len(_kept), 1), 4) if _kept else 0.0,
                })
            _refusal_sweep[f"{_sys_name}|{_sp}"] = _sweep

with (Path(RESULTS_DIR) / "paper_funnel.json").open("w", encoding="utf-8") as _fh:
    json.dump(_funnel_rows, _fh, indent=2)
    _fh.write("\\n")
with (Path(RESULTS_DIR) / "paper_error_taxonomy.json").open("w", encoding="utf-8") as _fh:
    json.dump(_error_rows, _fh, indent=2)
    _fh.write("\\n")
with (Path(RESULTS_DIR) / "paper_refusal_sweep.json").open("w", encoding="utf-8") as _fh:
    json.dump(_refusal_sweep, _fh, indent=2)
    _fh.write("\\n")

display(Markdown("### Stratum F Resolution Funnel & Parameter Extraction\\n" + "\\n".join(_funnel_md)))
display(Markdown("### 7-Bucket Error Taxonomy\\n" + "\\n".join(_err_md)))
"""
    ),
    _md("## 6. 16-Task Extended τ-bench Agentic Evaluation (UltraBERT-32K Offline)"),
    _code(
        """from scripts.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite

if not RUN_TAU_OFFLINE:
    print("[tau-bench] Skipped (RUN_TAU_OFFLINE=False).")
else:
    ext_tasks = build_extended_tau_retail_suite()
    TAU_MODES = ["llm_only", "router_schema", "prefetch_router", "shadow"]
    _slug = ULTRABERT_MODEL["slug"]
    _resolver = load_resolver(
        ULTRABERT_MODEL["source"],
        device=DEVICE,
        token=HF_TOKEN or None,
        attn_implementation=ATTN_IMPLEMENTATION,
        torch_dtype=TORCH_DTYPE,
        trust_remote_code=ULTRABERT_MODEL.get("trust_remote_code"),
    )
    _off_sum, _ = run_simple_tau_retail(
        resolver=_resolver,
        backend=DeterministicTauRetailBackend(),
        modes=TAU_MODES,
        tasks=ext_tasks,
        skip_risk_tiers=("high",),
    )
    display(Markdown(f"### 16-Task Extended τ-bench Offline — `{_slug}`\\n" + _format_markdown_table(_off_sum)))
    with (Path(RESULTS_DIR) / "tau_bench_offline.json").open("w", encoding="utf-8") as _fh:
        json.dump({_slug: _off_sum}, _fh, indent=2, default=str)
        _fh.write("\\n")
    del _resolver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""
    ),
    _md("## 7. Artifact Checklist & Lightweight Pull Bundle (`results/v4_ultrabert_rerun_pull.tar.gz`)"),
    _code(
        """_expected = [
    ("v4 manifest snapshot", Path(RESULTS_DIR) / "eval_manifest.json", True),
    ("v4 final_report.md", Path(RESULTS_DIR) / "export" / "final_report.md", True),
    ("v4 audit_report.md", Path(RESULTS_DIR) / "export" / "audit_report.md", True),
    ("v4 final_report.json", Path(RESULTS_DIR) / "export" / "final_report.json", True),
    ("Paper funnel", Path(RESULTS_DIR) / "paper_funnel.json", True),
    ("7-bucket error taxonomy", Path(RESULTS_DIR) / "paper_error_taxonomy.json", True),
    ("Refusal sweep", Path(RESULTS_DIR) / "paper_refusal_sweep.json", True),
    ("τ-bench offline", Path(RESULTS_DIR) / "tau_bench_offline.json", RUN_TAU_OFFLINE),
]
print(f"=== Isolated UltraBERT Rerun Artifact Checklist ({RESULTS_DIR}) ===")
for _label, _path, _enabled in _expected:
    if not _enabled:
        _status = "SKIPPED"
    elif _path.is_file():
        _status = f"OK ({_path.stat().st_size:,} bytes)"
    else:
        _status = "MISSING"
    print(f"  {_label:<28} : {_status}")

PULL_DIR = f"{RESULTS_DIR}_pull"
subprocess.run(
    [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "collect_run_artifacts.py"),
        "--results-dir", RESULTS_DIR,
        "--out-dir", PULL_DIR,
    ],
    check=True,
)
"""
    ),
]


def build_notebook(out_path: Path) -> None:
    from scripts._notebook_guard import guard_code_cells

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
    build_notebook(Path("notebooks/spancall_v4_ultrabert_eval_rerun.ipynb"))
