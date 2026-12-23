#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_qwen35_zeroshot_eval.ipynb``.

Standalone **zero-shot (pre-training)** evaluation notebook for an externally
served **Qwen 3.5** model (e.g. ``vllm serve Qwen/Qwen3.5-2B`` on
``http://127.0.0.1:8000/v1``) using **standard OpenAI tool calling**
(``spancall.eval.llm_parity``: ``messages_for``, ``openai_tools``,
``call_openai_sdk``, ``llm_pred_row``):

- Connects directly to an already-running OpenAI-compatible endpoint
  (no ``vllm`` or training packages installed inside the notebook).
- Auto-discovers the served model ID from ``/v1/models`` (with optional
  manual override).
- Evaluates strictly on the 4 frozen ``convoicon/spancall`` ``v5_eval`` splits
  (``hermes_eval``, ``hermes_test_ood_schema``, ``xlam_eval``,
  ``xlam_test_ood_schema``) plus optional **BFCL v3** (``simple``, ``multiple``,
  ``irrelevance`` via official multi-candidate AST).
- Includes live 2-sample sanity check (1 Stratum F + 1 Stratum A), resumable
  JSONL caching, failure inspection, optional 10k cluster-paired bootstrap CIs
  against SpanCall v5 via ``export_v5_results.py``, and tarball export.

Usage::

    python scripts/notebooks/build_v5_qwen35_zeroshot_eval_notebook.py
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
        """# SpanCall **v5** — Qwen 3.5 Zero-Shot Pre-Training Eval (External vLLM / OpenAI API)

Lightweight **zero-shot evaluation** of a **Qwen 3.5** model running in an external `vllm serve` process (or any OpenAI-compatible endpoint) using **standard OpenAI tool calling** (`spancall.eval.llm_parity`: `messages_for`, `openai_tools`, `call_openai_sdk`, `llm_pred_row`).

### Start vLLM in a separate terminal first
```bash
TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 \\
vllm serve Qwen/Qwen3.5-2B \\
  --host 127.0.0.1 \\
  --port 8000 \\
  --dtype bfloat16 \\
  --max-model-len 8192 \\
  --gpu-memory-utilization 0.85 \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_coder \\
  --reasoning-parser qwen3 \\
  --trust-remote-code
```

- **Core `v5_eval` splits** (`convoicon/spancall`, `config="v5_eval"`): `hermes_eval`, `hermes_test_ood_schema`, `xlam_eval`, `xlam_test_ood_schema` scored with `ToolCallEvaluator`.
- **External BFCL v3:** `simple`, `multiple`, `irrelevance` scored with official multi-candidate AST (`evaluate_bfcl_predictions`).
- **No GPU / vLLM / training packages required inside the notebook kernel** — only `openai`, `datasets`, `huggingface_hub`, and `tqdm`."""
    ),
    _md("## 0. Setup & Dependencies"),
    _code(
        """import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tarfile
from getpass import getpass
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

GIT_REPO_URL = "https://github.com/eleluong/spancall_core.git"
GIT_BRANCH   = "main"

cwd = Path.cwd().resolve()
_candidates = [cwd, *cwd.parents[:2], cwd / "spancall_core", cwd / "spancall"]
PROJECT_ROOT = next((p for p in _candidates if (p / "spancall" / "__init__.py").is_file()), None)
if PROJECT_ROOT is None:
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall_core"
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--no-compile", "-e", ".[data,agent]",
    "openai", "datasets", "huggingface_hub", "tqdm",
])
print("PROJECT_ROOT:", PROJECT_ROOT)
"""
    ),
    _md("## 1. Connect to Running vLLM / OpenAI Endpoint & Configure Eval"),
    _code(
        """from openai import OpenAI

# Endpoint configuration (defaults to local vllm serve on :8000)
BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1").strip()
API_KEY  = os.environ.get("LLM_API_KEY", "EMPTY").strip() or "EMPTY"

# Leave MODEL_ID = "" to auto-detect the served model from GET /v1/models
MODEL_ID = os.environ.get("LLM_MODEL_ID", "").strip()

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
try:
    served_models = [m.id for m in client.models.list().data]
except Exception as exc:
    raise RuntimeError(
        f"Cannot reach OpenAI/vLLM server at {BASE_URL}. "
        "Start vllm serve in a terminal first (see top cell)."
    ) from exc

assert served_models, f"No models reported by {BASE_URL}/models"
if not MODEL_ID:
    MODEL_ID = served_models[0]

def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_").lower() or "qwen35"

SLUG = "zs_" + _slugify(MODEL_ID.split("/")[-1])

# OpenAI chat.completions request settings
ENABLE_THINKING       = False  # Passed via extra_body={"chat_template_kwargs": {"enable_thinking": ...}}
MAX_NEW_TOKENS        = 256    # Increase to e.g. 1024 if ENABLE_THINKING=True
CONCURRENCY           = 1      # 1 = true B=1 latency parity; increase (e.g. 8-16) for faster accuracy sweeps

# Eval scope
HF_DATASET_ID         = "convoicon/spancall"
EVAL_SPLITS           = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]
RUN_BFCL_V3           = True
BFCL_CATEGORIES       = ("simple", "multiple", "irrelevance")
MAX_SAMPLES_PER_SPLIT = None   # Set e.g. 100 for a quick smoke test; None = full frozen splits
RESUMABLE             = True   # Reuse existing JSONL predictions by sample_id

OUT_ROOT = Path(PROJECT_ROOT) / "results" / "v5_qwen35_zeroshot_eval"
MODEL_DIR = OUT_ROOT / SLUG
MODEL_DIR.mkdir(parents=True, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}}

print("Connected to:", BASE_URL)
print("Served models:", served_models)
print(
    "Active model:", MODEL_ID,
    "| slug:", SLUG,
    "| thinking:", ENABLE_THINKING,
    "| concurrency:", CONCURRENCY,
    "| max_samples:", MAX_SAMPLES_PER_SPLIT,
)
"""
    ),
    _md("## 2. Load Frozen `v5_eval` & Live 2-Sample Sanity Check"),
    _code(
        """from datasets import load_dataset
from spancall.data.schema import Stratum, UnifiedSample
from spancall.eval.llm_parity import call_openai_sdk, llm_pred_row, messages_for, openai_tools

v5_eval_ds = load_dataset(HF_DATASET_ID, "v5_eval", token=HF_TOKEN or None)
EVAL_SAMPLES = {}
for sp in EVAL_SPLITS:
    rows = [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]]
    if MAX_SAMPLES_PER_SPLIT is not None:
        rows = rows[:MAX_SAMPLES_PER_SPLIT]
    EVAL_SAMPLES[sp] = rows

print("Loaded v5_eval splits:", {k: len(v) for k, v in EVAL_SAMPLES.items()})


def call_one_sample(sample: UnifiedSample) -> dict:
    resp = call_openai_sdk(
        client,
        MODEL_ID,
        messages_for(sample),
        openai_tools(sample),
        temperature=0.0,
        max_tokens=MAX_NEW_TOKENS,
        extra_body=EXTRA_BODY,
    )
    row = llm_pred_row(sample.sample_id, resp, model=MODEL_ID)
    row["raw_text"] = resp.text
    return row


# Live 2-sample sanity check (1 Stratum F + 1 Stratum A)
_first_split = EVAL_SAMPLES[EVAL_SPLITS[0]]
_f_sample = next((s for s in _first_split if s.stratum == Stratum.F), None)
_a_sample = next((s for s in _first_split if s.stratum == Stratum.A), None)
print("\\n--- Live 2-Sample Sanity Check (OpenAI Tool Calling) ---")
for label, s in [("Stratum F (should call tool)", _f_sample), ("Stratum A (should abstain)", _a_sample)]:
    if s is None:
        continue
    rec = call_one_sample(s)
    gt = s.ground_truth_calls[0] if s.ground_truth_calls else None
    print(f"[{label}] ({rec['latency_ms']:.1f} ms | error={rec['features'].get('llm_error')})")
    print("  Utterance:", (s.utterance or "")[:160])
    print("  Gold     :", (gt.tool_name, gt.arguments) if gt else "NO_CALL")
    print("  Pred     :", (rec["hit"], rec["tool_name"], rec["payload"]))
    if rec.get("raw_text"):
        print("  Text     :", repr(rec["raw_text"][:220]))
"""
    ),
    _md("## 3. Run Zero-Shot Evaluation on `v5_eval` & `BFCL v3` (Resumable)"),
    _code(
        """from tqdm.auto import tqdm
from spancall.data.sources.bfcl import BFCLLoader, evaluate_bfcl_predictions
from spancall.eval.toolcall.evaluator import ToolCallEvaluator


def _load_existing_preds(path: Path) -> dict:
    if not RESUMABLE or not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if not (rec.get("features") or {}).get("llm_error"):
                out[str(rec["sample_id"])] = rec
    return out


def _run_split(samples: list, pred_path: Path, desc: str) -> dict:
    cached = _load_existing_preds(pred_path)
    todo = [s for s in samples if s.sample_id not in cached]
    if not todo:
        print(f"  [{desc}] loaded all {len(samples)} cached predictions.")
        return cached

    mode = "a" if cached else "w"
    with pred_path.open(mode, encoding="utf-8") as fh:
        if CONCURRENCY <= 1:
            for s in tqdm(todo, desc=desc):
                rec = call_one_sample(s)
                cached[s.sample_id] = rec
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\\n")
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                futs = {pool.submit(call_one_sample, s): s for s in todo}
                for fut in tqdm(concurrent.futures.as_completed(futs), total=len(todo), desc=desc):
                    rec = fut.result()
                    cached[rec["sample_id"]] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\\n")
    return cached


ev = ToolCallEvaluator()
CORE_SUMMARY = {}

for sp in EVAL_SPLITS:
    samples = EVAL_SAMPLES[sp]
    pred_path = MODEL_DIR / f"{sp}__{SLUG}.jsonl"
    cached = _run_split(samples, pred_path, desc=f"{SLUG}:{sp}")

    ordered_preds = [cached[s.sample_id] for s in samples]
    m = ev.evaluate(samples, ordered_preds)
    lats = sorted(float(r.get("latency_ms", 0.0)) for r in ordered_preds)
    n_err = sum(1 for r in ordered_preds if (r.get("features") or {}).get("llm_error"))

    CORE_SUMMARY[sp] = {
        "n": len(samples),
        "n_errors": n_err,
        "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
        "tool_F": m.metrics_by_stratum["F"]["tool_accuracy"],
        "A_wrong": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
        "exact_all": m.metrics_by_stratum["all"]["exact_payload_match"],
        "p50_ms": lats[len(lats) // 2],
        "p95_ms": lats[min(len(lats) - 1, int(0.95 * len(lats)))],
        "mean_ms": sum(lats) / max(len(lats), 1),
        "pred_path": str(pred_path),
    }
    st = CORE_SUMMARY[sp]
    print(
        f"  [{SLUG:<16} | {sp:<22}] "
        f"F_exact={st['exact_F']*100:5.1f}% Tool_F={st['tool_F']*100:5.1f}% "
        f"A_wrong={st['A_wrong']*100:5.1f}% All={st['exact_all']*100:5.1f}% | "
        f"p50={st['p50_ms']:5.1f}ms p95={st['p95_ms']:5.1f}ms | errs={n_err}"
    )

BFCL_SUMMARY = {}
if RUN_BFCL_V3:
    for cat in BFCL_CATEGORIES:
        bfcl_samples = list(BFCLLoader(category=cat, token=HF_TOKEN or None).load())
        if MAX_SAMPLES_PER_SPLIT is not None:
            bfcl_samples = bfcl_samples[:MAX_SAMPLES_PER_SPLIT]
        bfcl_pred_path = MODEL_DIR / f"bfcl_{cat}__{SLUG}.jsonl"
        cached = _run_split(bfcl_samples, bfcl_pred_path, desc=f"{SLUG}:bfcl:{cat}")
        ev_b = evaluate_bfcl_predictions(bfcl_samples, cached)
        ev_b.pop("per_row", None)
        BFCL_SUMMARY[cat] = ev_b
        print(
            f"  [{SLUG:<16} | bfcl:{cat:<11}] "
            f"AST={ev_b['accuracy']*100:5.1f}% | "
            f"p50={ev_b['p50_latency_ms']:5.1f}ms p95={ev_b['p95_latency_ms']:5.1f}ms"
        )

summary_payload = {
    "model_id": MODEL_ID,
    "slug": SLUG,
    "base_url": BASE_URL,
    "enable_thinking": ENABLE_THINKING,
    "concurrency": CONCURRENCY,
    "max_samples_per_split": MAX_SAMPLES_PER_SPLIT,
    "core": CORE_SUMMARY,
    "bfcl": BFCL_SUMMARY,
}
(MODEL_DIR / f"{SLUG}_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\\n", encoding="utf-8")
print(f"Saved summary -> {MODEL_DIR / f'{SLUG}_summary.json'}")
"""
    ),
    _md("## 4. Summary Table & Pre-Training Failure Inspection"),
    _code(
        """print(f"=== Summary: Core v5_eval ({MODEL_ID} Zero-Shot, OpenAI Tool Calling) ===")
header = f"{'Split':<24} {'F_exact':>8} {'Tool_F':>8} {'A_wrong':>8} {'All_EM':>8} {'p50_ms':>8} {'p95_ms':>8}"
print(header)
print("-" * len(header))
for sp, st in CORE_SUMMARY.items():
    print(
        f"{sp:<24} "
        f"{st['exact_F']*100:7.1f}% {st['tool_F']*100:7.1f}% "
        f"{st['A_wrong']*100:7.1f}% {st['exact_all']*100:7.1f}% "
        f"{st['p50_ms']:8.1f} {st['p95_ms']:8.1f}"
    )

if RUN_BFCL_V3:
    print("\\n=== Summary: BFCL v3 Official AST (Zero-Shot) ===")
    parts = [f"{cat}={d['accuracy']*100:.1f}%" for cat, d in BFCL_SUMMARY.items()]
    print(f"  {SLUG} | " + " | ".join(parts))

# Inspect up to 5 Stratum F misses and 3 Stratum A false hits on the first split
_inspect_sp = EVAL_SPLITS[0]
_inspect_preds = _load_existing_preds(MODEL_DIR / f"{_inspect_sp}__{SLUG}.jsonl")
_ev_diag = ToolCallEvaluator()

print(f"\\n=== Failure Samples [{SLUG} | {_inspect_sp}] ===")
f_shown = a_shown = 0
for s in EVAL_SAMPLES[_inspect_sp]:
    p = _inspect_preds.get(s.sample_id)
    if not p:
        continue
    gt = s.ground_truth_calls[0] if s.ground_truth_calls else None
    sc = _ev_diag._score_one(s, p, gt)
    if s.stratum == Stratum.F and not sc["correct"] and f_shown < 5:
        f_shown += 1
        print(f"[F-miss #{f_shown}] id={s.sample_id} | reason={p.get('abstain_reason')}")
        print("  Utterance:", (s.utterance or "")[:140])
        print("  Gold     :", (gt.tool_name, gt.arguments) if gt else None)
        print("  Pred     :", (p.get("hit"), p.get("tool_name"), p.get("payload")))
        if p.get("raw_text"):
            print("  Text     :", repr(p["raw_text"][:220]))
    elif s.stratum == Stratum.A and p.get("hit") and a_shown < 3:
        a_shown += 1
        print(f"[A-false-hit #{a_shown}] id={s.sample_id}")
        print("  Utterance:", (s.utterance or "")[:140])
        print("  Pred     :", (p.get("tool_name"), p.get("payload")))
    if f_shown >= 5 and a_shown >= 3:
        break
"""
    ),
    _md("## 5. Optional Cluster-Paired Bootstrap vs. SpanCall v5 & Bundle Export"),
    _code(
        """from spancall.data.schema import hf_row_to_sample_dict
from scripts.eval.export_v5_results import main as export_v5_main

if MAX_SAMPLES_PER_SPLIT is None:
    SPANCALL_REF_DIR = Path(PROJECT_ROOT) / "results" / "v5_continual_eval"
    GOLD_DIR = OUT_ROOT / "gold_splits"
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    for sp in EVAL_SPLITS:
        gold_p = GOLD_DIR / f"{sp}.jsonl"
        if not gold_p.is_file():
            with gold_p.open("w", encoding="utf-8") as fh:
                for r in v5_eval_ds[sp]:
                    fh.write(json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) + "\\n")

        pred_args = []
        p = Path((CORE_SUMMARY.get(sp) or {}).get("pred_path", ""))
        if p.is_file():
            pred_args.extend(["--pred", f"{SLUG}={p}"])

        for ref_name, fname in [
            ("rs:MB+gemma4", f"{sp}__router_schema__v5_continual_modernbert_8k__gemma4_26b_nr.jsonl"),
            ("rs:UB+gemma4", f"{sp}__router_schema__v5_continual_ultrabert_32k__gemma4_26b_nr.jsonl"),
        ]:
            rp = SPANCALL_REF_DIR / fname
            if rp.is_file():
                pred_args.extend(["--pred", f"{ref_name}={rp}"])

        if len(pred_args) > 2:
            out_json = MODEL_DIR / f"{sp}__qwen35_vs_spancall.json"
            export_v5_main([
                "--gold", str(gold_p),
                *pred_args,
                "--baseline", SLUG,
                "--n-boot", "10000",
                "--seed", "42",
                "--out", str(out_json),
            ])
            data = json.loads(out_json.read_text(encoding="utf-8"))
            print(f"\\n=== [Qwen3.5 Zero-Shot vs SpanCall] {sp} (baseline={SLUG}) ===")
            for cname, cres in data.get("comparisons", {}).items():
                print(
                    f"  {cname}: {cres['diff']*100:+.2f} pp "
                    f"[{cres['ci_lo']*100:+.2f}, {cres['ci_hi']*100:+.2f}] p={cres['p_two_sided']:.4f}"
                )
else:
    print("Skipping bootstrap comparison because MAX_SAMPLES_PER_SPLIT is set (smoke-test mode).")

bundle_path = Path(PROJECT_ROOT) / "results" / "v5_qwen35_zeroshot_eval_pull.tar.gz"
included = []
with tarfile.open(bundle_path, "w:gz") as tar:
    for p in sorted(OUT_ROOT.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".json", ".jsonl"} and "gold_splits" not in p.parts:
            arc = str(p.relative_to(OUT_ROOT.parent))
            tar.add(p, arcname=arc)
            included.append(arc)
print(f"\\nSaved bundle -> {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB, {len(included)} files)")
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_qwen35_zeroshot_eval.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
