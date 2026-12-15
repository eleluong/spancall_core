#!/usr/bin/env python3
"""Generate notebooks/eval/spancall_tau_bench_agentic_eval.ipynb.

Colab/local notebook for:
1. Benchmarking SpanCall v3.3 ModernBERT-large attention kernels (sdpa vs flash_attention_2).
2. Running Stage 2 Simple τ-bench Retail evaluation (LLM-only, Router+Schema, HybridFill+Schema, Shadow).
3. Running Stage 3 per-turn failure-mode diagnosis to guide Stage 4 training.
4. Optional hook for official `tau-bench` evaluation via TauBenchAgentAdapter.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _md(source: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


def _code(source: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }


CELLS: List[Dict[str, Any]] = [
    _md(
        """# SpanCall v3.3 — Optimized Attention & Simple τ-bench Agentic Eval

This notebook implements **Stage 1 → Stage 2 → Stage 3** of `plans/agent_tau_bench_plan.md`:
1. **Environment & Kernel Check:** Verify GPU/MPS, optionally install `flash-attn` on Ampere+ CUDA, and confirm `resolve_attn_implementation("auto")`.
2. **Kernel Micro-Benchmark:** Compare `sdpa` vs `flash_attention_2` latency & peak VRAM on `convoicon/spancall-lean-v3-3` (`ModernBERT-large`).
3. **Stage 2 — Simple τ-bench Retail (10 Multi-Turn Tasks):** Run paired `llm_only`, `router_schema`, `hybrid_fill_schema`, and `shadow` evaluations and export per-turn JSONL traces.
4. **Stage 3 — Failure-Mode Diagnosis:** Inspect concrete failure turns (`shadow_false_hit_on_prose`, `duplicate_blocked`, `context_overflow_seq`, `tool_exec_error`) to guide Stage 4 training.
5. **Optional Official `tau-bench` Hook:** Ready-to-run cell for official `tau_bench` (`retail` / `airline`) via `TauBenchAgentAdapter`.
"""
    ),
    _md("## 1. Pull Code from Git, Install Dependencies & Check GPU"),
    _code(
        """import os
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"

# Set to True on Colab A100/L4/H100 (SM >= 8.0) if you want FlashAttention-2 unpadding.
INSTALL_FLASH_ATTN = False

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
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]", "huggingface_hub", "openai"])

if INSTALL_FLASH_ATTN:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "flash-attn", "--no-build-isolation"])

import torch
import transformers
from spancall.model.encoder import (
    _cuda_supports_flash_attn,
    _flash_attn_available,
    resolve_attn_implementation,
    resolve_torch_dtype,
)

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), "SM:", torch.cuda.get_device_capability(0))
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
print("flash_attn installed:", _flash_attn_available(), "| cuda_supports_flash_attn:", _cuda_supports_flash_attn(device=device))
print("auto attn_implementation:", resolve_attn_implementation("auto", device=device))
print("auto torch_dtype:", resolve_torch_dtype("auto", attn_implementation=resolve_attn_implementation("auto", device=device), device=device))
"""
    ),
    _md("## 2. Configuration, Credentials & Pull Model from Hugging Face"),
    _code(
        """from getpass import getpass
from huggingface_hub import snapshot_download

# --- SpanCall checkpoint & kernel config ---
DEFAULT_HF_REPO     = "convoicon/spancall-lean-v3-3"
ATTN_IMPLEMENTATION = "auto"   # "auto" | "flash_attention_2" | "sdpa" | "eager"
TORCH_DTYPE         = None     # None keeps fp32 heads (v3.3 parity); FA2 auto-uses bf16 on encoder only

# --- Agent & τ-bench evaluation config ---
BACKEND        = "openai"      # "openai" (live LLM) | "deterministic" (offline smoke)
MODES          = ["llm_only", "router_schema", "hybrid_fill_schema", "prefetch_router", "shadow"]
SUITE          = "extended"    # "simple" (10 tasks) | "extended" (16 diverse tasks)
SKIP_HIGH_RISK = True          # Route risk_tier='high' write tools to LLM for confirmation/policy
VIRTUAL_ROUTING_TOOLS = False  # Set True to A/B test reply_to_user / delegate_to_llm virtual tools
MAX_TURNS      = 12
TASK_LIMIT     = 0             # 0 = all 10 Simple τ-bench Retail tasks
OUT_DIR        = Path("results/agentic/tau_retail_v3_3")

# Defaults matching .env.example: Hugging Face Inference Providers router.
# The router authenticates with the Hugging Face token, so API_KEY falls back
# to HF_TOKEN when left blank.
DEFAULT_BASE_URL  = "https://router.huggingface.co/v1"
DEFAULT_LLM_MODEL = "google/gemma-4-26B-A4B-it"

SPANCALL_CHECKPOINT = input(f"HF model repo ID or local dir [{DEFAULT_HF_REPO}]: ").strip() or DEFAULT_HF_REPO
HF_TOKEN = getpass("Hugging Face token [optional — Enter to skip]: ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

if BACKEND == "openai":
    BASE_URL = input(f"BASE_URL [{DEFAULT_BASE_URL}]: ").strip() or DEFAULT_BASE_URL
    LLM_MODEL = input(f"LLM_MODEL [{DEFAULT_LLM_MODEL}]: ").strip() or DEFAULT_LLM_MODEL
    API_KEY = getpass("API_KEY [Enter = reuse HF token]: ").strip() or HF_TOKEN or ""
else:
    BASE_URL = DEFAULT_BASE_URL
    LLM_MODEL = DEFAULT_LLM_MODEL
    API_KEY = ""

# Pull SpanCall model from Hugging Face Hub if not already a local directory.
if Path(SPANCALL_CHECKPOINT).is_dir():
    MODEL_PATH = str(Path(SPANCALL_CHECKPOINT).resolve())
else:
    local_dir = PROJECT_ROOT / "checkpoints" / SPANCALL_CHECKPOINT.replace("/", "__")
    print(f"Downloading {SPANCALL_CHECKPOINT} from Hugging Face to {local_dir}...")
    MODEL_PATH = snapshot_download(
        repo_id=SPANCALL_CHECKPOINT,
        local_dir=str(local_dir),
        token=HF_TOKEN or None,
    )

print(f"Model={MODEL_PATH} | attn={ATTN_IMPLEMENTATION} | dtype={TORCH_DTYPE} | backend={BACKEND} | model={LLM_MODEL or 'deterministic'}")
"""
    ),
    _md("## 3. Attention Kernel Micro-Benchmark (`sdpa` vs `flash_attention_2`)"),
    _code(
        """import statistics
import time
from spancall.agent.tools.tau_retail import make_tau_retail_tools
from spancall.hub import load_resolver

# Compare available kernels on the 9-tool τ-bench retail schema.
kernels_to_test = ["sdpa"]
if _cuda_supports_flash_attn(device=device):
    kernels_to_test.append("flash_attention_2")

retail_tools = make_tau_retail_tools()
bench_utterance = "Hi, I'm Yusuf Rossi (zip 10003). Can you check the status of my order #W1001?"
bench_recent = [
    {"key": "t0_find_user_id_by_name_zip_user_id", "value": "yusuf_rossi_9620", "source": "tool_output"},
]

bench_rows = []
for kernel in kernels_to_test:
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    res_obj = load_resolver(
        MODEL_PATH,
        device=device,
        token=HF_TOKEN or None,
        attn_implementation=kernel,
        torch_dtype=TORCH_DTYPE,
    )
    # Warmup
    for _ in range(3):
        _ = res_obj.try_resolve_candidates(retail_tools, bench_utterance, recent_context=bench_recent)
    if device == "cuda":
        torch.cuda.synchronize()

    latencies = []
    last_out = None
    for _ in range(15):
        t0 = time.perf_counter()
        last_out = res_obj.try_resolve_candidates(retail_tools, bench_utterance, recent_context=bench_recent)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
    bench_rows.append({
        "kernel": res_obj.encoder.attn_implementation,
        "dtype": str(res_obj.encoder.resolved_torch_dtype),
        "mean_ms": round(statistics.mean(latencies), 2),
        "p50_ms": round(statistics.median(latencies), 2),
        "peak_vram_mb": round(peak_mb, 1),
        "hit": last_out.hit,
        "tool": last_out.tool_name,
        "payload": last_out.payload,
    })
    del res_obj

for r in bench_rows:
    print(r)

if len(bench_rows) >= 2:
    assert bench_rows[0]["hit"] == bench_rows[1]["hit"], f"Hit mismatch: {bench_rows}"
    assert bench_rows[0]["tool"] == bench_rows[1]["tool"], f"Tool mismatch: {bench_rows}"
    assert bench_rows[0]["payload"] == bench_rows[1]["payload"], f"Payload mismatch: {bench_rows}"
    print("Parity OK: sdpa and flash_attention_2 produced identical hit/tool/payload.")
"""
    ),
    _md("## 4. Stage 2 — Run Simple τ-bench Retail Suite (Live Progress & Trace Export)"),
    _code(
        """import json
import time
from tqdm.auto import tqdm
from IPython.display import Markdown, display
from scripts.eval.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
    serialize_trace,
)
from spancall.agent.backends.openai_adapter import OpenAIAPIBackend
from spancall.agent.tools.tau_retail import (
    build_extended_tau_retail_suite,
    build_simple_tau_retail_suite,
)
from spancall.agent.trace import RoutingDecision
from spancall.hub import load_resolver

resolver = load_resolver(
    MODEL_PATH,
    device=device,
    token=HF_TOKEN or None,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
)
print(
    f"Loaded resolver: attn={resolver.encoder.attn_implementation}, "
    f"dtype={resolver.encoder.resolved_torch_dtype}, max_seq_len={resolver.max_seq_len}"
)

if BACKEND == "openai":
    backend = OpenAIAPIBackend(
        model_id=LLM_MODEL,
        api_base=BASE_URL or None,
        api_key=API_KEY or None,
    )
else:
    backend = DeterministicTauRetailBackend()

tasks = build_extended_tau_retail_suite() if SUITE == "extended" else build_simple_tau_retail_suite()
if TASK_LIMIT and TASK_LIMIT > 0:
    tasks = tasks[:TASK_LIMIT]
print(f"Suite={SUITE} ({len(tasks)} tasks)")

total_runs = len(MODES) * len(tasks)
pbar = tqdm(total=total_runs, desc="Evaluating τ-bench", unit="task")
t_suite_start = time.perf_counter()


def _on_mode_start(mode_name, n_tasks):
    pbar.write(f"\\n>>> Starting mode `{mode_name}` ({n_tasks} tasks)...")


def _on_task_complete(mode_name, idx, n_tasks, tr):
    hits = sum(1 for s in tr.steps if s.decision == RoutingDecision.SPANCALL_HIT)
    pf_hits = sum(1 for s in tr.steps if (s.spancall_features or {}).get("prefetch"))
    ch_hits = sum(1 for s in tr.steps if (s.spancall_features or {}).get("event_chained"))
    pf_disc = int(tr.metadata.get("prefetch_discarded") or 0)
    status = "PASS" if tr.task_success else "FAIL"
    hit_detail = f"{hits}"
    if pf_hits or ch_hits or pf_disc:
        hit_detail = f"{hits} (pf={pf_hits}, ch={ch_hits}, disc={pf_disc})"
    pbar.set_postfix_str(f"{mode_name} {idx}/{n_tasks} {status}")
    pbar.update(1)
    pbar.write(
        f"  [{mode_name}] ({idx:02d}/{n_tasks:02d}) {tr.task_id:<44} | {status} | "
        f"steps={len(tr.steps):2d} | hits={hit_detail:<17} | llm={tr.total_llm_calls:2d} | "
        f"tok={tr.total_tokens_prompt}+{tr.total_tokens_completion} | {tr.total_latency_ms / 1000:.2f}s"
    )


def _on_mode_complete(mode_name, summary):
    diag = ", ".join(f"{k}={v}" for k, v in sorted((summary.get("diagnostic_buckets") or {}).items())) or "-"
    pbar.write(
        f"<<< Finished `{mode_name}` | success={summary['success_rate']:.3f} | "
        f"hits={summary['total_spancall_hits']} | llm_calls={summary['total_llm_calls']} | "
        f"prompt_tok={summary['total_tokens_in']} | mean_lat={summary['mean_task_latency_ms']:.1f}ms | {diag}"
    )


try:
    summaries, traces_by_mode = run_simple_tau_retail(
        resolver=resolver,
        backend=backend,
        modes=MODES,
        tasks=tasks,
        skip_risk_tiers=("high",) if SKIP_HIGH_RISK else (),
        virtual_routing_tools=VIRTUAL_ROUTING_TOOLS,
        max_turns=MAX_TURNS,
        on_mode_start=_on_mode_start,
        on_task_complete=_on_task_complete,
        on_mode_complete=_on_mode_complete,
    )
finally:
    pbar.close()

elapsed_s = time.perf_counter() - t_suite_start
print(f"\\nCompleted {total_runs} runs in {elapsed_s:.1f}s.")

table_md = _format_markdown_table(summaries)
display(Markdown("### Summary Table\\n" + table_md))

# Delta comparison vs llm_only baseline
base_row = next((s for s in summaries if s["mode"] == "llm_only"), None)
if base_row is not None:
    delta_lines = [
        "| Mode | Success | SpanCall Hits | LLM Calls (Δ vs llm_only) | Prompt Tok (Δ) | Mean Lat ms (Δ) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        b_llm = max(1, base_row["total_llm_calls"])
        b_tok = max(1, base_row["total_tokens_in"])
        b_lat = max(0.1, base_row["mean_task_latency_ms"])
        d_llm = (s["total_llm_calls"] - base_row["total_llm_calls"]) / b_llm * 100.0
        d_tok = (s["total_tokens_in"] - base_row["total_tokens_in"]) / b_tok * 100.0
        d_lat = (s["mean_task_latency_ms"] - base_row["mean_task_latency_ms"]) / b_lat * 100.0
        delta_lines.append(
            f"| `{s['mode']}` | {s['success_rate']:.3f} | {s['total_spancall_hits']} | "
            f"{s['total_llm_calls']} ({d_llm:+.1f}%) | "
            f"{s['total_tokens_in']} ({d_tok:+.1f}%) | "
            f"{s['mean_task_latency_ms']:.1f} ({d_lat:+.1f}%) |"
        )
    display(Markdown("### Efficiency Delta vs `llm_only`\\n" + "\\n".join(delta_lines)))

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
(OUT_DIR / "summary.md").write_text(table_md + "\\n", encoding="utf-8")
for mode, m_traces in traces_by_mode.items():
    p = OUT_DIR / f"traces_{mode}.jsonl"
    with p.open("w", encoding="utf-8") as fh:
        for tr in m_traces:
            fh.write(json.dumps(serialize_trace(tr), ensure_ascii=False) + "\\n")
print(f"Saved traces & summary to {OUT_DIR}")
"""
    ),
    _md("## 5. Per-Task × Mode Comparison Matrix"),
    _code(
        """# Side-by-side matrix: for each task, show PASS/FAIL, SpanCall hits, and LLM calls per mode.
mode_names = list(traces_by_mode.keys())
header = "| Task | Category | " + " | ".join(f"`{m}` (hits/llm)" for m in mode_names) + " |"
sep = "| :--- | :--- | " + " | ".join(":---:" for _ in mode_names) + " |"
matrix_lines = [header, sep]

n_tasks_run = len(next(iter(traces_by_mode.values()), []))
for i in range(n_tasks_run):
    first_tr = traces_by_mode[mode_names[0]][i]
    cells = []
    for m in mode_names:
        tr = traces_by_mode[m][i]
        hits = sum(1 for s in tr.steps if s.decision == RoutingDecision.SPANCALL_HIT)
        icon = "PASS" if tr.task_success else "FAIL"
        cells.append(f"{icon} `{hits}/{tr.total_llm_calls}` ({tr.total_latency_ms/1000:.1f}s)")
    matrix_lines.append(
        f"| `{first_tr.task_id}` | {first_tr.metadata.get('category', '-')} | " + " | ".join(cells) + " |"
    )

display(Markdown("\\n".join(matrix_lines)))
"""
    ),
    _md("## 6. Stage 3 — Detailed Failure-Mode, Routing & Trajectory Diagnostics"),
    _code(
        """from collections import Counter

for mode, m_traces in traces_by_mode.items():
    failed = [t for t in m_traces if not t.task_success]
    decisions = Counter()
    gates = Counter()
    abstains = Counter()
    prefetched_tools = Counter()
    chained_tools = Counter()
    exec_errors = []

    for t in m_traces:
        for s in t.steps:
            decisions[s.decision.value] += 1
            feats = s.spancall_features or {}
            if feats.get("router_gate_reason"):
                gates[feats["router_gate_reason"]] += 1
            if feats.get("spancall_abstain_reason"):
                abstains[feats["spancall_abstain_reason"]] += 1
            if feats.get("prefetch") and s.selected_tool:
                prefetched_tools[s.selected_tool] += 1
            if feats.get("event_chained") and s.selected_tool:
                chained_tools[s.selected_tool] += 1
            if s.selected_tool and not s.tool_execution_success:
                exec_errors.append((t.task_id, s.turn_index, s.decision.value, s.selected_tool, s.tool_arguments, s.tool_output))

    print(f"\\n==================== Mode: {mode} | Failed: {len(failed)}/{len(m_traces)} ====================")
    print("  Decisions:       ", dict(decisions))
    if gates:
        print("  Router gates:    ", dict(gates))
    if abstains:
        print("  Abstain reasons: ", dict(abstains.most_common(8)))
    if prefetched_tools:
        print("  Prefetched tools:", dict(prefetched_tools))
    if chained_tools:
        print("  Chained tools:   ", dict(chained_tools))

    if exec_errors:
        print(f"  Tool execution errors ({len(exec_errors)}):")
        for tid, tidx, dec, tool, targs, tout in exec_errors[:10]:
            print(f"    [{tid} turn={tidx} {dec}] {tool}({targs}) -> {str(tout)[:120]!r}")

    for t in failed:
        print(f"  FAILED {t.task_id} ({t.metadata.get('category')}):")
        for s in t.steps:
            feats = s.spancall_features or {}
            print(
                f"    turn={s.turn_index} decision={s.decision.value} tool={s.selected_tool} "
                f"ok={s.tool_execution_success} gate={feats.get('router_gate_reason')} "
                f"abstain={feats.get('spancall_abstain_reason')} args={s.tool_arguments}"
            )

    if mode == "shadow":
        false_hits = [
            (t.task_id, s.turn_index, s.user_input, s.spancall_features)
            for t in m_traces
            for s in t.steps
            if (s.spancall_features or {}).get("shadow_false_hit_on_prose")
        ]
        print(f"  Shadow false_hit_on_prose turns: {len(false_hits)}")
        for tid, tidx, utt, feats in false_hits[:10]:
            print(f"    [{tid} turn={tidx}] utt={utt[:80]!r}")

# Inspect sample turn-by-turn trajectory for prefetch_router (first 2 tasks)
if "prefetch_router" in traces_by_mode:
    print("\\n==================== Sample `prefetch_router` Trajectories ====================")
    for tr in traces_by_mode["prefetch_router"][:2]:
        print(f"\\nTask: {tr.task_id} | success={tr.task_success} | hits={sum(1 for s in tr.steps if s.decision == RoutingDecision.SPANCALL_HIT)} | llm_calls={tr.total_llm_calls}")
        for s in tr.steps:
            feats = s.spancall_features or {}
            tags = [k for k in ("prefetch", "event_chained") if feats.get(k)]
            if feats.get("virtual_route"):
                tags.append(f"virtual={feats['virtual_route']}")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            print(
                f"  step={s.turn_index} {s.decision.value:<22}{tag_str} | "
                f"tool={s.selected_tool} | args={s.tool_arguments} | ok={s.tool_execution_success} | "
                f"tok={s.llm_tokens_in}+{s.llm_tokens_out} | {s.latency_ms:.1f}ms"
            )
"""
    ),
    _md("## 7. (Optional) Official `tau-bench` Runner Hook"),
    _code(
        """# Uncomment to install official tau-bench and run TauBenchAgentAdapter on retail/airline:
# !pip install -q git+https://github.com/sierra-research/tau-bench.git
#
# from tau_bench.envs import get_env
# from spancall.agent.router import IntegrationVariant, RouterMode, ToolCallRouter
# from spancall.agent.tools.tau_retail import TauBenchAgentAdapter
#
# env = get_env(
#     env_name="retail",
#     user_strategy="llm",
#     user_model=LLM_MODEL,
#     user_provider="openai",
#     task_split="test",
# )
# router = ToolCallRouter(
#     resolver=resolver,
#     llm_backend=backend,
#     mode=RouterMode.ROUTER_SCHEMA,
#     variant=IntegrationVariant.S_INJECT,
#     skip_risk_tiers=("high",),
# )
# agent = TauBenchAgentAdapter(router=router, tools_info=env.tools_info, wiki=env.wiki)
# for task_idx in range(10):
#     res = agent.solve(env=env, task_index=task_idx)
#     print(f"task={task_idx} reward={res.reward} steps={len(agent.last_traces)}")
"""
    ),
]


def build_notebook(out_path: Path) -> None:
    # Verify every code cell compiles and all referenced names resolve across cells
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
                "version": "3.10",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    build_notebook(Path("notebooks/eval/spancall_tau_bench_agentic_eval.ipynb"))
