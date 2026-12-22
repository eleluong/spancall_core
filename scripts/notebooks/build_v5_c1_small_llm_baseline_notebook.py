#!/usr/bin/env python3
"""Build ``notebooks/eval/spancall_v5_c1_small_llm_baseline.ipynb``.

Category 3 **C1** notebook from ``research_paper/ACCEPT_PLAN.md``:
- Uses the small LLM's **native ``tools=`` function-calling chat template**
  (``<tool_call>...</tool_call>`` via ``apply_chat_template(msgs, tools=...)``).
- Evaluates **both** on the exact same GPU via local **vLLM**:
  1. **Zero-shot native small LLM** (e.g., ``Qwen/Qwen3.5-2B``, ``enable_thinking=False``) —
     answers *"what if I deploy a modern 2B native tool-calling LLM locally?"*
  2. **LoRA fine-tuned native small LLM** on the **exact same**
     ``convoicon/spancall`` ``v5_train`` pool (``hermes_train`` + ``xlam_train``,
     ``n_calls in (0, 1)``) — isolates architecture from training data.
- Scores both on all 4 frozen ``v5_eval`` splits + **BFCL v3** (official
  multi-candidate AST) with p50/p95/mean same-hardware latency, and runs
  10k cluster-paired bootstrap CIs (``export_v5_results.py``) against SpanCall.

Usage::

    python scripts/notebooks/build_v5_c1_small_llm_baseline_notebook.py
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
        """# SpanCall **v5** — [C1] Native Small LLM Baselines (Zero-Shot + Fine-Tuned) on Local vLLM

Closes **W3** in `research_paper/ACCEPT_PLAN.md` using the model's **native `tools=` function-calling chat template** (`apply_chat_template(msgs, tools=...)`):
1. **Zero-shot native small LLM** (default `Qwen/Qwen3.5-2B`, non-thinking mode `enable_thinking=False`, local vLLM) — modern off-the-shelf native tool calling on the same GPU.
2. **Fine-tuned native small LLM** (LoRA on the exact same `convoicon/spancall` `v5_train` pool using the native `tools=` template, merged and served via local vLLM on the same GPU) — isolates architecture from training data.
3. **Apples-to-apples evaluation:** All 4 frozen `v5_eval` splits + **BFCL v3** (`simple`, `multiple`, `irrelevance` official AST) + 10k cluster-paired bootstrap CIs against SpanCall."""
    ),
    _md("## 0. Install Dependencies (`peft`, `trl`, `vllm`)"),
    _code(
        """import gc
import json
import os
import re
import subprocess
import sys
import time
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
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "peft>=0.13", "trl>=0.12", "vllm>=0.6.4", "accelerate", "bitsandbytes", "datasets", "tqdm",
])

import torch
assert torch.cuda.is_available(), "C1 requires a CUDA GPU for local vLLM serving and LoRA fine-tuning."
print("GPU:", torch.cuda.get_device_name(0), "| torch:", torch.__version__)
"""
    ),
    _md("## 1. Configure Native Small LLM, Toggles & Hyperparameters"),
    _code(
        """BASE_MODEL_ID       = "Qwen/Qwen3.5-2B"  # Alternatives: "Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B-Instruct-2507"
ZS_SLUG             = "zs_qwen35_2b_native"
FT_SLUG             = "ft_qwen35_2b_native_v5"
ENABLE_THINKING     = False  # Non-thinking mode for fast, low-latency tool calling
HF_DATASET_ID       = "convoicon/spancall"
EVAL_SPLITS         = ["hermes_eval", "hermes_test_ood_schema", "xlam_eval", "xlam_test_ood_schema"]

# Toggles
RUN_ZEROSHOT_NATIVE = True   # ~5 min on vLLM (zero training)
RUN_SFT_TRAIN       = True   # LoRA SFT on v5_train using native tools= template
RUN_BFCL_V3         = True   # Official AST scoring on BFCL v3 while vLLM is warm

# Training hyperparameters
NUM_EPOCHS          = 2
LR                  = 2e-4
LORA_R              = 32
LORA_ALPHA          = 64
BATCH_SIZE          = 4
GRAD_ACCUM          = 8
MAX_SEQ_LEN         = 4096
SEED                = 42

# Inference / vLLM config
MAX_NEW_TOKENS      = 192

OUT_DIR             = Path(PROJECT_ROOT) / "results" / "c1_small_llm_baseline" / FT_SLUG
ADAPTER_DIR         = OUT_DIR / "lora_adapter"
MERGED_DIR          = OUT_DIR / "merged_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    HF_TOKEN = getpass("HF_TOKEN (Enter to skip): ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

print("C1 output dir:", OUT_DIR, "| base:", BASE_MODEL_ID)
"""
    ),
    _md("## 2. Native `tools=` Prompt Formatting & `<tool_call>` Parser"),
    _code(
        """from datasets import Dataset, load_dataset
from spancall.data.schema import Stratum, UnifiedSample
from spancall.eval.llm_parity import openai_tools

_TOOL_CALL_RE = re.compile(r"<tool_call>\\s*(\\{.*?\\})\\s*</tool_call>", re.DOTALL)


def _user_text_for(sample: UnifiedSample) -> str:
    parts = [sample.utterance or ""]
    if sample.recent_context:
        parts.append("Known context: " + json.dumps(sample.recent_context, ensure_ascii=False, default=str))
    if sample.current_time_iso:
        parts.append(f"Current time: {sample.current_time_iso}")
    return "\\n".join(parts)


def _apply_template(tok, msgs, *, tools=None, add_generation_prompt: bool = False) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if tools is not None:
        kwargs["tools"] = tools
    try:
        return tok.apply_chat_template(msgs, enable_thinking=ENABLE_THINKING, **kwargs)
    except TypeError:
        return tok.apply_chat_template(msgs, **kwargs)


def _render_native_prompt(tok, sample: UnifiedSample, include_target: bool = False) -> str:
    tools_spec = openai_tools(sample)
    msgs = [{"role": "user", "content": _user_text_for(sample)}]
    if include_target:
        if sample.stratum == Stratum.F and sample.ground_truth_calls:
            gt = sample.ground_truth_calls[0]
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": gt.tool_name, "arguments": gt.arguments or {}},
                }],
            })
        else:
            msgs.append({"role": "assistant", "content": "I cannot fulfill this request with the available tools."})
        return _apply_template(tok, msgs, tools=tools_spec, add_generation_prompt=False)
    return _apply_template(tok, msgs, tools=tools_spec, add_generation_prompt=True)


def _parse_native_tool_call(text: str) -> tuple:
    raw = (text or "").strip()
    m = _TOOL_CALL_RE.search(raw)
    blob = m.group(1) if m else None
    if blob is None and raw.startswith("{") and raw.endswith("}"):
        blob = raw
    if blob is None:
        return False, None, None
    try:
        obj = json.loads(blob)
    except Exception:
        return False, None, None
    if not isinstance(obj, dict):
        return False, None, None
    tname = obj.get("name") or obj.get("tool_name")
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not tname:
        return False, None, None
    return True, str(tname), args if isinstance(args, dict) else {}


v5_eval_ds = load_dataset(HF_DATASET_ID, "v5_eval", token=HF_TOKEN or None)
EVAL_SAMPLES = {sp: [UnifiedSample.from_hf_row(r) for r in v5_eval_ds[sp]] for sp in EVAL_SPLITS}
print("Loaded v5_eval splits:", {k: len(v) for k, v in EVAL_SAMPLES.items()})
"""
    ),
    _md("## 3. Local vLLM Evaluator Helper (Core `v5_eval` + Official BFCL v3 AST)"),
    _code(
        """from tqdm.auto import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from spancall.data.sources.bfcl import BFCLLoader, evaluate_bfcl_predictions
from spancall.eval.toolcall.evaluator import ToolCallEvaluator


def run_vllm_eval(model_path: str, slug: str) -> tuple:
    tok = AutoTokenizer.from_pretrained(model_path, token=HF_TOKEN or None)
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=MAX_SEQ_LEN, gpu_memory_utilization=0.85)
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    ev = ToolCallEvaluator()

    # Warmup
    _ = llm.generate([tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)], sampling, use_tqdm=False)

    core_summary = {}
    for sp in EVAL_SPLITS:
        samples = EVAL_SAMPLES[sp]
        pred_path = OUT_DIR / f"{sp}__{slug}.jsonl"
        preds, lats = [], []
        with pred_path.open("w", encoding="utf-8") as fh:
            for s in tqdm(samples, desc=f"vllm:{slug}:{sp}"):
                prompt = _render_native_prompt(tok, s, include_target=False)
                t0 = time.perf_counter()
                out = llm.generate([prompt], sampling, use_tqdm=False)[0]
                wall_ms = (time.perf_counter() - t0) * 1000.0
                gen_text = out.outputs[0].text if out.outputs else ""
                hit, tname, args = _parse_native_tool_call(gen_text)
                rec = {"sample_id": s.sample_id, "hit": hit, "tool_name": tname, "payload": args, "latency_ms": wall_ms}
                preds.append(rec)
                lats.append(wall_ms)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")

        m = ev.evaluate(samples, preds)
        lats_s = sorted(lats)
        core_summary[sp] = {
            "n": len(samples),
            "exact_F": m.metrics_by_stratum["F"]["exact_payload_match"],
            "tool_F": m.metrics_by_stratum["F"]["tool_accuracy"],
            "A_wrong": m.metrics_by_stratum["A"]["stratum_a_wrong_call_rate"],
            "exact_all": m.metrics_by_stratum["all"]["exact_payload_match"],
            "p50_ms": lats_s[len(lats_s) // 2],
            "p95_ms": lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))],
            "mean_ms": sum(lats_s) / max(len(lats_s), 1),
            "pred_path": str(pred_path),
        }
        st = core_summary[sp]
        print(
            f"  [{slug:<22} | {sp:<22}] F={st['exact_F']*100:.1f}% A_wrong={st['A_wrong']*100:.1f}% "
            f"All={st['exact_all']*100:.1f}% | p50={st['p50_ms']:.1f}ms p95={st['p95_ms']:.1f}ms mean={st['mean_ms']:.1f}ms"
        )

    bfcl_summary = {}
    if RUN_BFCL_V3:
        for bfcl_cat in ("simple", "multiple", "irrelevance"):
            bfcl_samples = list(BFCLLoader(category=bfcl_cat, token=HF_TOKEN or None).load())
            preds_by_id = {}
            bfcl_pred_path = OUT_DIR / f"bfcl_{bfcl_cat}__{slug}.jsonl"
            with bfcl_pred_path.open("w", encoding="utf-8") as fh:
                for s in tqdm(bfcl_samples, desc=f"vllm:{slug}:bfcl:{bfcl_cat}"):
                    prompt = _render_native_prompt(tok, s, include_target=False)
                    t0 = time.perf_counter()
                    out = llm.generate([prompt], sampling, use_tqdm=False)[0]
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    gen_text = out.outputs[0].text if out.outputs else ""
                    hit, tname, args = _parse_native_tool_call(gen_text)
                    rec = {"sample_id": s.sample_id, "hit": hit, "tool_name": tname, "payload": args, "latency_ms": wall_ms}
                    preds_by_id[s.sample_id] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\\n")
            ev_b = evaluate_bfcl_predictions(bfcl_samples, preds_by_id)
            ev_b.pop("per_row", None)
            bfcl_summary[bfcl_cat] = ev_b
            print(
                f"  [{slug:<22} | bfcl:{bfcl_cat:<11}] AST={ev_b['accuracy']*100:.1f}% "
                f"p50={ev_b['p50_latency_ms']:.1f}ms p95={ev_b['p95_latency_ms']:.1f}ms mean={ev_b['mean_latency_ms']:.1f}ms"
            )

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return core_summary, bfcl_summary


ALL_CORE_SUMMARIES = {}
ALL_BFCL_SUMMARIES = {}

if RUN_ZEROSHOT_NATIVE:
    print(f"\\n=== [C1a] Zero-Shot Native Function Calling ({BASE_MODEL_ID}) ===")
    zs_core, zs_bfcl = run_vllm_eval(BASE_MODEL_ID, ZS_SLUG)
    ALL_CORE_SUMMARIES[ZS_SLUG] = zs_core
    ALL_BFCL_SUMMARIES[ZS_SLUG] = zs_bfcl
    (OUT_DIR / f"{ZS_SLUG}_summary.json").write_text(json.dumps({"core": zs_core, "bfcl": zs_bfcl}, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 4. LoRA Fine-Tuning on `v5_train` (Native `tools=` Template) & Local vLLM Eval"),
    _code(
        """from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

if RUN_SFT_TRAIN:
    if not (MERGED_DIR / "config.json").is_file():
        train_ds_dict = load_dataset(HF_DATASET_ID, "v5_train", token=HF_TOKEN or None)
        tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=HF_TOKEN or None)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        train_texts = []
        for sp_tr in ("hermes_train", "xlam_train"):
            if sp_tr not in train_ds_dict:
                continue
            for r in train_ds_dict[sp_tr]:
                if r.get("n_calls", 1) in (0, 1):
                    s = UnifiedSample.from_hf_row(r)
                    train_texts.append({"text": _render_native_prompt(tok, s, include_target=True)})
        train_ds = Dataset.from_list(train_texts)
        print(f"Prepared native-template SFT dataset (hermes_train+xlam_train): n={len(train_ds)}")

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=HF_TOKEN or None,
        )
        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        sft_cfg = SFTConfig(
            output_dir=str(ADAPTER_DIR),
            num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LR,
            bf16=True,
            logging_steps=50,
            save_strategy="epoch",
            seed=SEED,
            max_length=MAX_SEQ_LEN,
            dataset_text_field="text",
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_cfg,
            train_dataset=train_ds,
            peft_config=lora_cfg,
            processing_class=tok,
        )
        trainer.train()
        trainer.save_model(str(ADAPTER_DIR))
        tok.save_pretrained(str(ADAPTER_DIR))

        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(MERGED_DIR))
        tok.save_pretrained(str(MERGED_DIR))
        del trainer, merged, model
        gc.collect()
        torch.cuda.empty_cache()
        print("Merged fine-tuned native small LLM ->", MERGED_DIR)

    print(f"\\n=== [C1b] Fine-Tuned Native Function Calling ({MERGED_DIR}) ===")
    ft_core, ft_bfcl = run_vllm_eval(str(MERGED_DIR), FT_SLUG)
    ALL_CORE_SUMMARIES[FT_SLUG] = ft_core
    ALL_BFCL_SUMMARIES[FT_SLUG] = ft_bfcl
    (OUT_DIR / f"{FT_SLUG}_summary.json").write_text(json.dumps({"core": ft_core, "bfcl": ft_bfcl}, indent=2) + "\\n", encoding="utf-8")
"""
    ),
    _md("## 5. Cluster-Paired Bootstrap Comparison vs. SpanCall (`export_v5_results.py`)"),
    _code(
        """from spancall.data.schema import hf_row_to_sample_dict
from scripts.eval.export_v5_results import main as export_v5_main

SPANCALL_REF_DIR = Path(PROJECT_ROOT) / "results" / "v5_continual_eval"
GOLD_DIR = OUT_DIR / "gold_splits"
GOLD_DIR.mkdir(parents=True, exist_ok=True)

for sp in EVAL_SPLITS:
    gold_p = GOLD_DIR / f"{sp}.jsonl"
    if not gold_p.is_file():
        with gold_p.open("w", encoding="utf-8") as fh:
            for r in v5_eval_ds[sp]:
                fh.write(json.dumps(hf_row_to_sample_dict(r), ensure_ascii=False) + "\\n")

    pred_args = []
    for slug in (ZS_SLUG, FT_SLUG):
        p = Path((ALL_CORE_SUMMARIES.get(slug) or {}).get(sp, {}).get("pred_path", ""))
        if p.is_file():
            pred_args.extend(["--pred", f"{slug}={p}"])
    for ref_name, fname in [
        ("rs:MB+gemma4", f"{sp}__router_schema__v5_continual_modernbert_8k__gemma4_26b_nr.jsonl"),
        ("rs:UB+gemma4", f"{sp}__router_schema__v5_continual_ultrabert_32k__gemma4_26b_nr.jsonl"),
    ]:
        rp = SPANCALL_REF_DIR / fname
        if rp.is_file():
            pred_args.extend(["--pred", f"{ref_name}={rp}"])

    baseline_slug = FT_SLUG if FT_SLUG in ALL_CORE_SUMMARIES else ZS_SLUG
    if len(pred_args) <= 2 or baseline_slug not in ALL_CORE_SUMMARIES:
        continue
    out_json = OUT_DIR / f"{sp}__c1_vs_spancall.json"
    export_v5_main([
        "--gold", str(gold_p),
        *pred_args,
        "--baseline", baseline_slug,
        "--n-boot", "10000",
        "--seed", str(SEED),
        "--out", str(out_json),
    ])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    print(f"\\n=== [C1 vs SpanCall] {sp} (baseline={baseline_slug}) ===")
    for cname, cres in data.get("comparisons", {}).items():
        print(f"  {cname}: {cres['diff']*100:+.2f} pp [{cres['ci_lo']*100:+.2f}, {cres['ci_hi']*100:+.2f}] p={cres['p_two_sided']:.4f}")
"""
    ),
]


def main() -> int:
    guard_code_cells(CELLS)
    out_path = _ROOT / "notebooks" / "eval" / "spancall_v5_c1_small_llm_baseline.ipynb"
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
