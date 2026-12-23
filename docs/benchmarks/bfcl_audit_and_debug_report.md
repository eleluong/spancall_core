# BFCL V4 Leaderboard Audit & SpanCall v5 Benchmark Debug Report

*Date: 2026-12-20*  
*Scope: (1) Audit of the live Berkeley Function Calling Leaderboard (BFCL V4), (2) Validity & fairness audit of SpanCall v5 and SpanCall+LLM benchmarks, and (3) Line-by-line code debug comparing official `ShishirPatil/gorilla` AST evaluation against `spancall/data/sources/bfcl.py`.*

---

## Executive Summary

1. **Public BFCL V4 Leaderboard (`gorilla.cs.berkeley.edu/leaderboard.html`, updated `2026-04-12`, 109 models):**
   - The numbers are internally consistent with the pinned code (`commit f7cf735` / `bfcl-eval==2025.12.17`, max rounding diff `0.007%`), **but the webpage misstates the formula** as an *"unweighted average"* when it actually uses `[10, 10, 10, 30, 40]` weights (`# TODO: @HuanzhiMao adjust the weights`).
   - **89.2% of Top-30 ranking variance** comes from Multi-Turn (36.8%), Memory (28.2%), and live non-deterministic Web Search (24.2%).
   - `Relevance Detection` (16 samples) receives **0% weight** while `Irrelevance Detection` gets **10%**, creating a refusal-bias loophole compounded by an official `eval_runner.py` quirk that rewards decode crashes as correct abstentions.
   - Several flagship models suffer from severe harness/handler bugs on the public board (e.g., `o3 (FC)` and `o4-mini (FC)` score **0.00%** on all four parallel categories; `DeepSeek-V3.2-Exp (FC)` and `Qwen3-235B (FC)` collapse on Non-Live AST).

2. **SpanCall v5 & SpanCall+LLM Benchmark Validity:**
   - **Core frozen splits** (Hermes & xLAM ID/OOD, $n=8{,}400$) and **Base DecideBench v2** ($n=450$) are **valid and fair** to report as-is.
   - **Critical bug in v5 BFCL v3 evaluation (`results/spancall_v5_external_eval.ipynb`):** The v5 notebook scored BFCL with `ToolCallEvaluator` (strict single-candidate EM against `_first_canonical_value()`) instead of `evaluate_bfcl_predictions` (multi-candidate BFCL AST matcher in `spancall/data/sources/bfcl.py`). This depressed `simple` and `multiple` scores in `research_paper/sections/05_results.tex` (Table 2) by **22.8–32.5 percentage points** across every system.
   - Re-scoring the saved v5 continual predictions with BFCL's AST matcher shows that **`Router+Schema (MB-8K + gpt-oss-120b)` ties `gpt-oss-120b` on `multiple` (`88.00%` vs. `88.00%`)** and **`Router+Schema (MB-8K + gemma-4-26b)` reaches `88.50%` vs. `89.50%`** while serving **43.5%** of turns locally.
   - **Extended $\tau^2$-bench** (16 tasks, single run) is valid only as a preliminary efficiency study (not for accuracy claims or external leaderboard comparison).

3. **Code-Level Debug (`ShishirPatil/gorilla` vs. `spancall/data/sources/bfcl.py`):**
   - `spancall/data/sources/bfcl.py` agrees with official `ast_checker.py` within **0.25–0.75 pp**, with **3 minor bugs** identified in `bfcl.py` (space preservation in string normalization, `simple_363` key lookup, missing `len(calls) != 1` count check) and **2 quirks/bugs** identified in official BFCL itself (missing nested `int -> float` promotion in float arrays on 4 `simple` items, and decode errors counting as correct on `irrelevance`).

---

## Part 1 — Audit of the Live BFCL V4 Leaderboard

### 1.1 Snapshot & Exact Formula Verification
- **Source:** `https://gorilla.cs.berkeley.edu/leaderboard.html` (`data_overall.csv`, 109 models, Last Updated `2026-04-12`).
- **Pinned evaluation code:** `ShishirPatil/gorilla` commit `f7cf7359b7ac615a0b294831c5ba2bc95ee4a000` (`bfcl-eval==2025.12.17`), `bfcl_eval/eval_checker/eval_runner_helper.py` lines 508–519.
- **Documentation contradiction:** `leaderboard.html` (line 154) states:
  > *"Overall Accuracy is the **unweighted** average of all the sub-categories."*
- **Actual formula in `eval_runner_helper.py`:**
  $$\text{Overall Acc} = 0.20\cdot\text{WebSearch} + 0.20\cdot\text{Memory} + 0.30\cdot\text{MultiTurn} + 0.10\cdot\text{NonLive} + 0.10\cdot\text{Live} + 0.10\cdot\text{Irrelevance}$$
  - Verified across all 109 rows: max absolute discrepancy is **`0.007%`** (pure 2-decimal rounding).
  - Compared to an unweighted 7-column mean, the discrepancy reaches **`22.92%`**.

### 1.2 Structural Weighting & Refusal-Bias Flaws
1. **`Relevance Detection` has 0% weight; `Irrelevance Detection` has 10% weight.**
   - Both columns are displayed side by side, yet `total_relevance` ($n=16$; all scores are multiples of `6.25%`) is omitted from `Overall Acc`.
   - Models with strong refusal bias receive free points on `Irrelevance` without paying any penalty on `Relevance`:
     | Rank | Model | Irrelevance (10% wt) | Relevance (0% wt) | Gap |
     | :---: | :--- | :---: | :---: | :---: |
     | #19 | `DeepSeek-V3.2-Exp (FC)` | 93.18% | 37.50% | +55.68 pp |
     | #49 | `Mistral-Medium-2505 (FC)` | 91.95% | 62.50% | +29.45 pp |
     | #36 | `BitAgent-Bounty-8B` | 97.48% | 68.75% | +28.73 pp |
     | #26 | `Gemini-2.5-Flash (Prompt)` | 91.09% | 62.50% | +28.59 pp |
     | #17 | `GPT-5-mini-2025-08-07 (FC)` | 91.01% | 62.50% | +28.51 pp |
     | #1 | `Claude-Opus-4-5-20251101 (FC)` | 84.72% | 62.50% | +22.22 pp |

2. **Asymmetric internal weighting (`Live` vs. `Non-Live`):**
   - `Non-Live AST` is **unweighted** across 4 sub-categories (25% each; `Simple` is unweighted across Python/Java/JS).
   - `Live AST` is **sample-count weighted** across `(258, 1053, 16, 24)` (`total = 1351`, max diff `0.0086%`), making `Live Multiple` **78.0%** of `Live Acc` while `Live Parallel` is **1.2%** and `Live Parallel Multiple` is **1.8%**.
   - Per-sample weight disparity: one `Web Search Base` question (`n=100`, 10% overall weight) carries **`0.10%`** of Overall Acc — **13.5x** the weight of one `Live Multiple` question (`0.0074%`).

3. **Variance decomposition (Top 30 models):**
   | Component | Nominal Weight | Mean | Std | Corr with Overall ($r$) | Share of Top-30 Variance |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | Multi-Turn | 30% | 46.22% | 16.45% | +0.619 | **36.8%** |
   | Memory | 20% | 41.35% | 15.17% | +0.771 | **28.2%** |
   | Web Search | 20% | 64.08% | 19.84% | +0.506 | **24.2%** |
   | Non-Live AST | 10% | 80.00% | 15.26% | +0.361 | 6.6% |
   | Live AST | 10% | 74.02% | 7.37% | +0.493 | 4.4% |
   | Irrelevance | 10% | 83.46% | 5.92% | -0.033 | -0.2% |
   | Relevance | 0% | 76.46% | 11.91% | -0.224 | 0.0% |
   - Because `Web Search` queries live search APIs (SerpAPI/DuckDuckGo), models evaluated across different months (2025 vs. April 2026) face different search indices, snippet availability, and rate-limit behavior across **20%** of their final score.

### 1.3 Handler Bugs & Anomalies on the Public Leaderboard
- **0.00% Parallel tool-calling failures:** Both `o4-mini-2025-04-16 (FC)` (#21) and `o3-2025-04-16 (FC)` (#30) score **0.00%** on all 4 parallel categories (`Non-Live Parallel`, `Non-Live Parallel Multiple`, `Live Parallel`, `Live Parallel Multiple`), while their Prompt modes score `62.5%–84.5%`.
- **FC Non-Live collapses:** `DeepSeek-V3.2-Exp (FC)` (#19) drops to `34.85%` Non-Live AST vs. `85.52%` in Prompt mode; `Qwen3-235B-A22B-Instruct-2507 (FC)` (#31) drops to `37.40%` vs. `90.33%` in Prompt mode.
- **Large FC vs. Prompt swings:** 25 models appear in both modes with gaps up to **48.34 pp** (`Claude-Sonnet-4-5`: `73.24%` FC vs. `24.90%` Prompt; `GPT-5.2`: Multi-Turn `28.12%` FC vs. `43.75%` Prompt; `o3`: Multi-Turn `14.75%` FC vs. `62.25%` Prompt).
- **Format Sensitivity asymmetry:** Evaluated only on the 40 Prompt models; `N/A` for all 69 FC models.
- **Ranking sensitivity (pure tool calling vs. V4 Agentic):** Re-weighting to pure tool calling (`40% Multi-Turn + 25% Live + 25% Non-Live + 10% Rel/Irrel`) moves `xLAM-2-70b-fc-r` from **#22 → #1** (highest Multi-Turn on the board at `77.38%`), `xLAM-2-32b-fc-r` **#18 → #3**, `GPT-5.2 (FC)` **#16 → #40**, and `DeepSeek-V3.2-Exp (FC)` **#19 → #89**.

### 1.4 Comparison with Peer Benchmarks
| Benchmark | Focus | Determinism / Environment | Key Strength vs. BFCL V4 |
| :--- | :--- | :--- | :--- |
| **BFCL V4** | AST syntax + Multi-turn + Web Search & Memory | Frozen mocks (V1–V3) + live web search (V4) | Broadest model coverage (109), cost/latency tracking |
| **$\tau$-bench / $\tau^2$-bench** | Policy-following multi-turn workflows | Deterministic mock DBs + simulated user | Final DB state verification + `pass^k` reliability |
| **ToolSandbox** | Stateful conversational API execution | Persistent world state + simulated user | Implicit state dependencies & milestone trajectories |
| **ACEBench** | Fine-grained parameter & constraint tool use | Controlled single- & multi-turn execution | Granular diagnostics without live-web drift |
| **MCP-Bench / MCP-Universe** | Multi-server MCP workflows | Live/containerized MCP servers | Realistic cross-server tool discovery & orchestration |

---

## Part 2 — Validity & Fairness Audit of SpanCall v5 Benchmarks

### 2.1 Overall Validity Matrix
| Suite | Internal Fairness (SpanCall vs. Matched LLM) | External / Leaderboard Comparability | Status |
| :--- | :---: | :---: | :--- |
| **Core Frozen Splits** (Hermes & xLAM ID/OOD, $n=8{,}400$) | **Valid** (zero-contamination gate, hit-gated EM, symmetric dotted re-nesting, 10k cluster bootstrap + Holm–Bonferroni) | N/A (custom frozen splits) | Keep as-is; keep local-A100 vs. hosted-API latency caveated alongside API token/call savings. |
| **BFCL v3** (`simple`, `multiple`, `irrelevance`, $n=840$) | Same scorer across systems, **but wrong scorer** (depressed all scores by 23–32.5 pp) | **Invalid until re-scored with BFCL AST** | **Must fix** (see §2.2). |
| **DecideBench v2** ($n=450$) | **Valid** | **Base: Valid** (strictly zero-shot). **Continual: Not comparable** | Already accurately disclosed in paper (`examples.jsonl` canary overlap). |
| **Extended $\tau^2$-bench** (16 tasks, single run) | **Efficiency only** (1 task = 6.25 pp) | **Not comparable** (no `pass^k`, single run) | Keep framed as preliminary efficiency study + keep `Router+Schema` tool-error bucket (22–25 vs. 1) disclosed. |

### 2.2 Root Cause of the v5 BFCL v3 Scorer Bug
In `results/spancall_v5_external_eval.ipynb` (lines 676 & 693), BFCL v3 was scored via:
```python
ev = ToolCallEvaluator()
m = ev.evaluate(samples, preds)
```
rather than `evaluate_bfcl_predictions()` in `spancall/data/sources/bfcl.py`.

Because `BFCLLoader` builds `ground_truth_calls` via `_bfcl_gt_to_calls()` -> `_first_canonical_value()`, it collapses BFCL's multi-candidate `possible_answer` lists into a **single canonical value** and turns **optional parameters** (lists containing `""`) into mandatory parameters. Any valid omission of an optional parameter or valid paraphrase was marked **wrong**.

### 2.3 Re-Scored v5 Continual BFCL v3 Results (`evaluate_bfcl_predictions`)
Re-scoring the saved JSONL predictions in `results/v5_continual_external_eval/bfcl_v3/` (no re-inference required):

| System (v5 Continual) | `simple` (Paper → **BFCL AST**) | `multiple` (Paper → **BFCL AST**) | `irrelevance` | Local Cov (`simple` / `mult`) |
| :--- | :---: | :---: | :---: | :---: |
| `gemma-4-26b` (LLM) | 57.50% → **88.75%** (+31.25) | 57.00% → **89.50%** (+32.50) | 73.75% | — |
| `gpt-oss-120b` (LLM) | 57.50% → **89.25%** (+31.75) | 59.50% → **88.00%** (+28.50) | 74.58% | — |
| `MB-8K` (standalone) | 35.00% → **57.75%** (+22.75) | 37.50% → **61.50%** (+24.00) | 42.08% | 86.3% / 88.0% |
| `UB-32K` (standalone) | 35.25% → **59.25%** (+24.00) | 39.00% → **64.00%** (+25.00) | 41.67% | 87.3% / 90.0% |
| `rt:MB-8K + gemma4` | 51.00% → **80.00%** (+29.00) | 55.50% → **86.50%** (+31.00) | 69.58% | 48.8% / 49.0% |
| `rs:MB-8K + gemma4` | 53.00% → **82.50%** (+29.50) | 56.50% → **88.50%** (+32.00) | 70.42% | 44.0% / 43.5% |
| `rt:MB-8K + gptoss` | 51.25% → **80.25%** (+29.00) | 56.00% → **86.00%** (+30.00) | 69.58% | 48.8% / 49.0% |
| `rs:MB-8K + gptoss` | 53.25% → **83.50%** (+30.25) | 57.00% → **88.00%** (+31.00) | 70.83% | 44.0% / 43.5% |
| `rt:UB-32K + gemma4` | 49.00% → **78.25%** (+29.25) | 53.50% → **83.00%** (+29.50) | 68.33% | 60.5% / 62.0% |
| `rs:UB-32K + gemma4` | 50.75% → **80.50%** (+29.75) | 53.50% → **84.50%** (+31.00) | 68.75% | 55.5% / 55.0% |
| `rt:UB-32K + gptoss` | 49.50% → **79.50%** (+30.00) | 54.50% → **83.50%** (+29.00) | 67.50% | 60.5% / 62.0% |
| `rs:UB-32K + gptoss` | 51.25% → **82.25%** (+31.00) | 55.00% → **85.50%** (+30.50) | 68.33% | 55.5% / 55.0% |

*Note: Base v5 BFCL runs (`results/v5_external_eval/bfcl_v3/`) only saved summary JSONs (not per-row `.jsonl` predictions), so re-scoring base v5 requires re-running inference or reporting continual v5 with saved predictions.*

### 2.4 Exact Rules for Fair Comparison Against Public BFCL V4 Columns
- **`multiple` ($n=200$):** Directly comparable to `Non-Live Multiple AST` on the BFCL leaderboard (`rs:MB-8K + gptoss` at **88.0%** and `rs:MB-8K + gemma4` at **88.5%** match `GPT-5.2 (FC)` at `88.0%` and approach `GPT-4.1 (FC)` / `o3 (Prompt)` at `89.0%`).
- **`simple` ($n=400$):** Python-only (`simple_python`); **not** directly comparable to the leaderboard's `Non-Live Simple AST` column (which averages Python + Java + JS). Label explicitly as `simple_python`.
- **`irrelevance` ($n=240$):** Non-Live only; **not** directly comparable to the leaderboard's `Irrelevance Detection` column (which averages `irrelevance` + `live_irrelevance`). Label explicitly as `Non-Live irrelevance`.
- **No Overall V4 composite:** Do not compute a BFCL V4 Overall score from 3 single-call categories.

---

## Part 3 — Line-by-Line Code Debug: Official `ast_checker.py` vs. `spancall/data/sources/bfcl.py`

Running the verbatim official Python `simple_function_checker` from `ShishirPatil/gorilla/main` (`bfcl_eval/eval_checker/ast_eval/ast_checker.py`) on all saved continual predictions yields:

| Model (v5 Continual) | Category | `bfcl.py` AST | Official `ast_checker.py` | Diff | `bfcl.py`-only passes | Official-only passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4_26b_nr` | `simple` | 88.75% | 89.00% | +0.25% | 4 | 5 |
| `gemma4_26b_nr` | `multiple` | 89.50% | 89.00% | -0.50% | 2 | 1 |
| `gptoss_120b_r` | `simple` | 89.25% | 89.75% | +0.50% | 4 | 6 |
| `gptoss_120b_r` | `multiple` | 88.00% | 88.50% | +0.50% | 0 | 1 |
| `v5_continual_modernbert_8k` | `simple` | 57.75% | 58.25% | +0.50% | 0 | 2 |
| `v5_continual_modernbert_8k` | `multiple` | 61.50% | 62.00% | +0.50% | 0 | 1 |
| `v5_continual_ultrabert_32k` | `simple` | 59.25% | 60.00% | +0.75% | 0 | 3 |
| `v5_continual_ultrabert_32k` | `multiple` | 64.00% | 64.50% | +0.50% | 0 | 1 |

### 3.1 Three Bugs Found in `spancall/data/sources/bfcl.py`
1. **`standardize_bfcl_string` keeps spaces** (`bfcl.py` lines 349–352):
   - Official `ast_checker.py` (line 181): `re.sub(r"[ \,\.\/\-\_\*\^]", "", input_string).lower().replace("'", '"')` (strips all spaces).
   - `bfcl.py`: preserves spaces (`" ".join(out.split())`), causing false negatives on `simple_126` (`"engine size"` vs. `"engine_size"`), `simple_274`, `simple_307`, `multiple_29` (`"3x+2"` vs. `"3x + 2"`), and `multiple_171`.
2. **Function-name check fails on BFCL's `simple_363` ground-truth typo** (`bfcl.py` lines 506–518):
   - In `simple_363`, the schema defines `restaurant_search.find_closest`, while `possible_answer` has key `find_closest`.
   - Official `ast_checker.py` (lines 340–356) validates against `func_description["name"]` (`restaurant_search.find_closest`) and ignores the `possible_answer` key name; `bfcl.py` checks `pred_tool in gt_entry`, falsely failing all models on `simple_363`.
3. **Missing multi-call count check on `simple`/`multiple`** (`bfcl.py` lines 448–450):
   - Official `ast_checker.py` (lines 52 & 630) rejects `len(model_output) != 1` (`wrong_count`).
   - `bfcl.py` inspects only `pred["tool_name"]`/`pred["payload"]`, falsely passing `gemma4_26b_nr` on `multiple_7` where the LLM emitted 2 calls.

### 3.2 Two Bugs/Quirks Found in Official BFCL (`ShishirPatil/gorilla`)
1. **Nested `int -> float` promotion bug in `ast_checker.py` (lines 443–448):**
   - Official BFCL promotes `int` to `float` for top-level `float` arguments, **but omits promotion inside `array`/`tuple` of `float`**.
   - Valid JSON like `{"function": "x^2", "interval": [1, 3]}` fails with `type_error:nested` on 4 `simple` items (`simple_13`, etc.) because JSON integers parse as Python `int`.
2. **Decode exceptions count as correct on `irrelevance` in `eval_runner.py` (lines 285–294):**
   - Any AST decode exception sets `contain_func_call = False` → `success = True` on `irrelevance`, artificially inflating broken Prompt-mode models on the public leaderboard.

---

## Part 4 — Recommended Remediation Checklist

1. **Patch `spancall/data/sources/bfcl.py`:**
   - Update `standardize_bfcl_string` to match official BFCL (`re.sub(r"[ \,\.\/\-\_\*\^]", "", str(s)).lower().replace("'", '"')`).
   - Match `pred_tool` against `sample.tools[0].name` (for `simple`) or suffix/exact schema match so `simple_363` (`restaurant_search.find_closest`) does not false-fail.
   - Add `if isinstance(pred.get("calls"), list) and len(pred["calls"]) != 1: return wrong_count` for `simple`/`multiple`.
2. **Switch BFCL evaluation in `results/spancall_v5_external_eval.ipynb` (and any eval scripts)** from `ToolCallEvaluator` to `evaluate_bfcl_predictions`.
3. **Regenerate `bfcl_v5_summary.json` and `bfcl_v5_router_summary.json`** from the saved continual `.jsonl` predictions (with paired bootstrap 95% CIs) and update Table 2 and §5.3 in `research_paper/sections/05_results.tex`, labeling categories explicitly as `simple_python`, `multiple`, and `Non-Live irrelevance`.
