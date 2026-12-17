# SpanCall Research Experiment Ledger

This document tracks hypotheses, configurations, verification gates, and decisions across all experimental phases.

**Reading rule:** every section is a *reporting contract*, and a number is only
comparable to another number produced under the same contract. §I covers the
Lean Phases A–J upgrade; §II covers the Lean **v3** upgrade, which retires an
arm rather than adding one. A v2.x `single_pass` number and a v3 `two_step`
number are different experiments, not two readings of the same quantity.

## Experiment Tracker

| Exp ID | Question | Hypothesis | Metric / Gate | Baseline | Status |
| --- | --- | --- | --- | --- | --- |
| **E0** | Traffic probe (D7) | >=80% of live calls are stratum F (fully groundable by the current template) | Per-workload F-share >= cost-model floor (default 0.5); abstain-reason mix; scope-cut deltas; retriever R@T | No fast path (LLM-only) | Planned |
| **E1** | Ceiling on Stratum F | Pointer head achieves >=90% exact payload on groundable calls | Dev Exact Payload >= 90% | Zero-shot LLM | Planned |
| **E2** | Precision Gating | Calibrated conjunction gate reaches >=95% precision | Precision-at-Hit >= 95% at Coverage >= 60% of F | Ungated Argmax | Planned |
| **E3** | Swap Resistance | Entity swap hard negatives reduce swap errors by >= 2x | Swap Error Rate <= 2% | Model w/o swaps | Planned |
| **E4** | Delta_joint Utility | Joint assignment margin detects ambiguous entity bindings | Delta-AUROC on swap errors | Per-param margin | Planned |
| **E5** | Generalization | Head generalizes to unseen schemas with <=5 pt drop | Held-out Schema Exact Payload | In-distribution | Planned |
| **E6** | Compute Savings | Speculative fast path yields >=5x latency win over 0.5B generator | p50 latency, TFLOPs | 0.5B LM, 7B LM | Planned |
| **E7** | Non-harm on Stratum A | Stratum A calls false-hit <= 1-2% | False-hit rate on A <= 2% | Ungated Model | Planned |
| **E8** | Multi-schema Selection | Batched encoder scoring selects correct tool schema | Wrong-tool hit <= 1% | LLM Tool Choice | Planned |
| **E9** | Agent Non-inferiority | Agent + SpanCall matches Normal Agent success within 2% margin | Task Success Delta >= -2% (p < 0.05) | Normal Agent (B0) | Planned |
| **E10** | History Consistency | S-inject maintains context coherence on later multi-turn steps | Turn N>1 call accuracy | S-skip variant | Planned |
| **E11** | Context Scaling | Recent context rows beyond 5 rows yield diminishing returns | Precision vs latency curve | Full history | Planned |
| **E12** | Backbone Comparison | ModernBERT outperforms DeBERTa-v3 at lower inference latency | Latency vs exact match | DeBERTa-v3 | Planned |
| **E13** | Quantization Shift | INT8 post-training quantization preserves calibrated precision | Post-quant Precision >= 94.5% | BF16 baseline | Planned |
| **E14** | Shadow Mode Transfer | Calibration on logged user traffic transfers across domains | Precision on Target Domain | Static calibration | Planned |
| **E15** | Head Ablations | Dedicated [PARAM] query vectors outperform pooled CLS query | Per-param Exact Match | CLS-only pointer | Planned |

---

## Metrics Delta — Lean Workflow Upgrade (Phases A–J)

Phases A–J changed **what the model sees** (prompt layout, tool coverage, recent
context, call axis) and **how a prediction is scored** (every GT call instead of
call 0). Numbers produced before the upgrade are therefore **not comparable** to
numbers produced after it. This section fixes the reporting contract: the same
keys, read off the same artifacts, so two runs can be diffed without guessing
which definition moved.

### I.1 Where each number now lives

**There is no `tensorize_stats.json`.** The tensorize pass accumulates a `stats`
dict and the notebook *prints* it (`"Lean tensorize summary:"`); nothing writes
it to disk. So the "Artifact" column below says **printed report** wherever that
is the truth rather than inventing a filename. Verified against
`spancall/lean/tensorize.py`, `spancall/lean/trainer.py`,
`spancall/lean/eval_p1.py`, and the v2.2 builder that holds the notebook-side
aggregation.

| Quantity | Artifact | Key(s) |
| --- | --- | --- |
| Train prompt layout | **printed report** — `stats` dict built in `spancall/lean/tensorize.py` | `render_T_hist`, `render_T_sum`, `render_T_rows`, `jittered_rows`, `jitter_draw_hist`. Note `render_T_t1_share` is **not** a tensorize key — it is computed in `eval_p1.py`; the notebook derives its own share from `render_T_hist` |
| Train H1 job size | **split two ways** | `mean_n_candidates` comes from `LeanTrainer.evaluate` (`trainer.py`); `n_candidates_hist` and `rows_with_h1_supervision` / `rows_without_h1_supervision` are **notebook-computed** in the v2.2/v2.4 builders and are **absent from the v3 notebook**, which no longer builds that histogram |
| Train supervision losses | **printed report** | `dropped_over_length`, `tool_snap_misses`, `param_snap_misses`, `multi_call_ambiguous_anchors`, `multi_call_anchor_missing_calls`, `tool_truncated_rows`, `abstain_rows`. The drop-reason split lives under the nested `param_drop_reasons` dict whose **actual values** are `unresolved_target` / `unaligned_target` / `null_slot_missing` / `absent_from_gt` / `match_missed`; the flat `param_drop_match_missed` / `param_drop_unresolved` / `param_drop_other` names are a **notebook-side regrouping** of those five, not keys any module emits |
| Train recent-context budget | **printed report** | `n_recent_rows`, `recent_truncated_rows` |
| Part 1 param extraction | `p1_metrics` (in-notebook dict) | `extraction_recall` / `extraction_precision` / `extraction_f1`, `fast_path_param_coverage`, `fast_path_call_coverage`, `mean_render_T`, `render_T_hist`, `render_T_t1_share`, `recent_budget_effective` |
| Part 1 call axis (J6) | `p1_metrics` | `call_exact_set_match`, `call_exact_set_match_F`, `call_count_acc`, `n_calls_hist`, `pred_n_calls_hist`, `n_multi_call_samples` |
| Part 2 H1 | printed report | Top-1 tool accuracy, `mean_n_candidates` + histogram, `mean_n_candidates`-vs-1.5 vacuity warning |
| Part 3 end-to-end | **v3:** `results_lean_v3/toolcall_metrics_{split}_{bucket}_{system}.json` — **v2.x:** `results_lean/toolcall_metrics_{split}_lean.json`. The v3 lean arm is named `lean_twostep`, since `single_pass` is retired | `exact_payload_match`, `hit_rate`, `param_f1`, `metrics_by_stratum.F.*`, `errors_by_sample` |
| Part 3 call axis (J6) | same file | `call_exact_set_match`, `call_count_acc`, `n_calls_hist`, `pred_n_calls_hist`, `metrics_by_stratum.F.call_exact_set_match`, `metrics_by_stratum.F.call_count_acc`, plus per-row `n_gt_calls` / `n_pred_calls` / `call_set_equal` / `call_count_equal` in the scored row set |
| Part 3 latency | per-row `latency_ms` in `preds_eval.jsonl` | now **additive** across stages (R5) |

### I.2 What each change does to the number

- **`render_T` (R1c, G).** Training now jitters `pack_tools` down to 1, so the
  train histogram develops mass at `T=1` instead of being `T>=3` only. The
  eval side renders the oracle tool (Part 1) or the candidate packet (Part 3).
  Read the **T=1 share on both sides**: if train is 0% at `T=1`, the eval layout
  is out of distribution and Part 1 numbers are optimistic; if eval is 100% at
  `T=1`, H1 is a single-class softmax and its accuracy is vacuous. Both cases
  are now printed as explicit warnings.
- **Tool coverage (R0.1, B).** `pack_tools` is a **floor**, never a cap, so a
  sample with 5 native tools renders 5 tool blocks. `mean_render_T` and
  `mean_n_candidates` both rise; a `tool_truncated_rows > 0` means an explicit
  `max_tools` still cut a native tool and H1 can never select it.
- **Context (R0.2/R1b, D).** Part 1 passes `context_schemas=s.tools`, so the
  prompt it scores is the same packet inference will see. Part 1 recall is
  therefore **lower and honest** where it used to be measured on a `T=1`
  oracle-only prompt.
- **Recent budget (R8/R2, E).** Training now selects recent rows with the same
  `select_recent_context` the resolver uses. `n_recent_rows` and
  `recent_truncated_rows` quantify how much of the block the model actually saw;
  Part 1 reports `recent_budget_effective` so a clamped budget is visible.
- **Call axis (R0.4, J1–J6).** The headline changes in two ways at once:
  - Part 1 scores **every** GT call's parameters (per-param rows tagged
    `call_index::param`) instead of silently dropping calls 1..n.
  - `exact_payload_match` / `exact_payload_match_F` remain **call-0 only**, by
    design, so their historical series stays continuous. The new
    `call_exact_set_match` requires every GT call exact **and** matching call
    counts, so `set < call-0` is the expected signature of dropped or invented
    calls. Report both; never replace one with the other.
- **Tie to Phase I denominator.** `n_multi_call_samples` is the base rate that
  decides how much any of this can move: with 0 multi-call rows the two
  exactness numbers must be identical, and a gap there is a bug.

### I.3 Expected direction (gate, not a result)

These are predictions to falsify, not measurements. Record actual values in the
rows below once a post-upgrade run exists.

| Quantity | Pre-upgrade expectation | Post-upgrade expectation | Why |
| --- | --- | --- | --- |
| Part 1 `extraction_recall` | measured on `T=1` oracle prompt | **lower** | scored on the real multi-tool packet, all calls |
| Part 1 `fast_path_param_coverage` | under-counted | **higher** | every call's params now counted |
| Part 2 tool accuracy | optimistic (T=1 rows included) | **closer to reality** | `mean_n_candidates` reported beside it |
| Part 3 `exact_payload_match` | call-0 only | unchanged definition | series stays comparable |
| Part 3 `call_exact_set_match` | n/a (did not exist) | **<= call-0 number** | it also requires call count agreement |
| `multi_call_ambiguous_anchors` | invisible | **non-zero allowed** | honest failure count on shared anchors |

### I.4 Post-upgrade run log

| Run ID | Date | Split(s) | Part 1 recall / coverage | Part 1 set-exact / count-acc | Part 2 tool acc (cands/row) | Part 3 exact / set-exact / count-acc | train T=1 share | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| _(pending)_ | | | | | | | | run the notebook end-to-end and fill from the printed report |

---

## Metrics Delta — Lean v3 Upgrade (Two-Step-Only, Stratified Eval, W&B, Three-Mode Agentic)

v3 differs from the A–J upgrade in kind. A–J changed **what was measured** while
keeping one resolution arm. v3 **deletes an arm** (`single_pass`), **changes the
eval design** (per-corpus, per-tool-count-bucket instead of one aggregate),
**changes eval cadence** (every 1000 optimiser steps on a small disjoint probe,
not once per epoch), and **adds a serving comparison** (three agentic modes).
Any of the four alone breaks comparability; together they make v2.x and v3
different experiments.

### II.1 Where each number now lives

| Quantity | Artifact | Key(s) |
| --- | --- | --- |
| Resolution arm | `resolve_config.json` (HF export) | `resolve_mode` must be `two_step`; `single_pass` is retired. `LeanResolver.__init__` still defaults to `single_pass`, so a run that did not pin the arm is a `single_pass` run regardless of what it is called |
| Pointer-head geometry | `resolve_config.json` | `head_dim`, `max_span_width`, `max_calls` — a consumer rebuilding without `head_dim` silently gets the 256 default |
| Mid-training probe curve (trainer) | `train_log.jsonl` in the run's `exp_root` | records with `event == "probe_eval"`; also `LeanTrainer.history["probe_eval"]` |
| Mid-training probe curve (W&B) | W&B run (`WANDB_PROJECT`) | `probe/eval_loss`, `probe/exact_call`, `probe/span_acc`, `probe/tool_acc`, `probe/epoch` — logged every `probe_every_steps` (1000) **optimiser** steps. Note the W&B names are `exact_call` / `span_acc`, not `exact_payload` / `hit_rate` |
| Probe-set integrity | printed by the probe-build cell | `overlap_with_dev` (printed, not asserted — must be 0 to trust the curve), `PROBE_SOURCES`, `PROBE_N`, `PROBE_PERCENT` (fallback cadence when no step count is set) |
| Train/val loss curves | W&B, distinct from `probe/*` | `train/*` at log cadence, `dev/<split>/*` per **epoch** — `probe/` and `dev/` must not share an axis |
| Per-corpus metrics | **separate eval runs per split** | corpus separation is at the *file* level, not a nested key: `hermes_eval` and `xlam_eval` are scored independently (`results_lean_v3/toolcall_metrics_<split>_*.json`). There is no `by_corpus` dict to read |
| Per-tool-count metrics | `results_lean_v3/toolcall_metrics_<split>_<bucket>_<system>.json` | bucket is in the **filename** (`1-2`, `3-5`, `6-10`, `11+`); metrics under `metrics_by_stratum.F` (`n`, `exact_payload_match`, `hit_rate`, `param_f1`) |
| Eval-set composition | notebook §4.0b printed table | corpus × bucket **row counts**. Read before any metric table: an `exact_F` that moved because the slice gained 20-distractor-tool rows is not a model improvement. Empty buckets are named explicitly |
| Corpus × bucket pivot | notebook §5c printed table | `split × corpus × bucket × system`; a bucket absent from a split is **skipped**, not reported as 0 |
| LLM vs SpanCall parity | `scripts/compare_llm_spancall.py` stdout + `--out` JSON (default `results/llm_parity.json`) | four arms: `llm_only`, `lean_fast_path`, `lean_plus_fallback` (SpanCall with LLM backfill), `b1a_regex`. Per arm `exact_payload_match`, `hit_rate`, `param_f1`, `call_exact_set_match`, plus cost (`fallback_rate`, `usd`) and a `pivot` keyed `"<corpus>|<bucket>"` → `exact_payload_match` |
| Agentic mode comparison | `results_lean_v3_2/agentic/agentic_mode_table.json` → `rows` | per (`suite`, `mode`): `success`, `turns_per_task`, `spancall_hit_rate`, `wrong_hit_rate`, `llm_calls`, `delta_llm_calls`, `tok_in`, `tok_out`, `delta_tokens`, `wall_ms`, `usd`, `decisions` histogram. Envelope also records `resolver` (incl. `max_cands`, `collapse_guard`, `prevent_param_collapse`), `backend`, `llm_model_id`, `num_seeds`, `max_turns` |
| Agentic honesty flag | same file → `resolver.kind`, `backend` | `resolver.kind != "lean"` means modes 2–3 abstained every turn and are indistinguishable from mode 1 by construction; `backend == "deterministic"` means the LLM arm tests plumbing, not LLM quality. Both cases print a caveat beside the table |
| Agentic hybrid-fill behavior | same → `decisions` histogram | `HYBRID_FILL` count, params filled vs resolved; a fill that fails schema validation must appear as a full `LLM_FALLBACK`, never as a partial payload |

### II.2 What each change does to the number

- **`single_pass` → `two_step` (retired arm).** This is not a tuning
  preference. The two arms produce *different predictions on the same input*,
  so pre-v3 numbers cannot be reused as a baseline column and must be
  re-measured. `LeanResolver.__init__` still defaults to `single_pass`, so a
  number produced by a consumer that forgot to pin `two_step` is a
  **`single_pass` number mislabelled as v3** — the train/eval notebook, the
  agentic rebuild, and `resolve_config.json` all pin it, and
  [`archive/tests/test_notebook_v3_fixes.py`](../../archive/tests/test_notebook_v3_fixes.py) fails if
  a fourth site appears.
- **Eval cadence: per-epoch → per-1000-optimiser-steps.** The probe curve is
  more informative *and* less final: it is measured on 300 rows drawn from
  `PROBE_SOURCES` with dev `sample_id`s removed, so it can move on a
  comparatively small sample. Read it as a **trend**, and check the printed
  `overlap_with_dev` first — it is **reported, not asserted**, so a non-zero
  value will not fail the run; it means the curve is tracking the dev set and
  the early-stopping signal is contaminated. Probe eval fires only on an
  accumulation-window boundary, so the weights scored are exactly the ones the
  next micro-batch trains from.
- **Stratification: aggregate → corpus × bucket.** Aggregate exact-payload can
  be unchanged while `11+` degrades and `1-2` improves, because the aggregate
  weights by sample count. A bucket with fewer than a handful of samples
  reports `n` beside every metric; do not quote a bucket whose `n` is in the
  noise floor. The pivot is the point: it is the only view in which a
  bucket-specific regression is visible at all.
- **LLM parity: separate evaluations → same-sample comparison.** The parity
  script scores both systems with the same `ToolCallEvaluator` on the same
  `sample_id` set, so a difference is a difference in prediction quality, not a
  difference in scoring. The `lean_plus_fallback` arm answers the serving
  question the pure arms cannot: what the *deployed* system's payload accuracy
  is once abstains are backfilled.
- **Three agentic modes: `LLM_ONLY` / `ROUTER` / `HYBRID_FILL`.** `ROUTER` moves
  the whole call between SpanCall and the LLM; `HYBRID_FILL` splits a single
  call — SpanCall commits the tool and the resolvable arguments, the LLM fills
  only `unresolved_param_names`, and `merge_filled_arguments` never overwrites a
  resolved value. So `HYBRID_FILL` cuts LLM tokens **and** is the mode where a
  wrong SpanCall argument is guaranteed to survive into the payload; its
  success rate is a direct measure of SpanCall argument precision, not a
  measure of the LLM's ability to recover. A scripted/`DeterministicBackend`
  run measures **mode wiring only** and prints that caveat next to its numbers.
- **`selected_tool` is a hypothesis, not a fact.** `ToolCallRouter` records the
  tool it would use even on `LLM_FALLBACK`, so per-turn accuracy must be read
  off `tool_output is not None` (the call actually executed) — the agentic
  table keys on that, and a mode that reports high accuracy with low executions
  is reporting hypotheses.

### II.3 Post-v3 run log

| Run ID | Date | Arm pinned | Probe every | Probe overlap w/ dev | Eval slice (corpus rows / empty buckets) | Part 3 exact / set-exact / count-acc | LLM parity (Δ exact on `lean_plus_fallback`) | Agentic: mode1 / mode2 / mode3 success | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v3.3` | 2026-11-20 | `two_step` | 2000 optimiser steps | 0 (313-row disjoint probe) | Tier 1 Fair Eval (`n=1,735` per corpus) + Tier 2 Full Splits (`34,969` rows) | Macro `exact_F`: `0.755` (`0.743` H / `0.766` X) | `Router+Schema`: `0.857` (Gemma 4) / `0.855` (`gpt-oss-120b`); +11.1–11.2 pp over LLMs on xLAM | Offline Tier 1 `Router` / `Router+Schema` / `HybridFill` / `HybridFill+Schema` complete; multi-turn agentic suites (BFCL / $\tau$-bench) are future work | Full audited report in [`results/v3_3/export/final_report.md`](../../results/v3_3/export/final_report.md) and §III below |

---

## Section III — Lean v3.3 Paper Benchmark Results (Completed)

Aligned with [`research_paper/sections/05_results.tex`](../../research_paper/sections/05_results.tex) and [`07_appendix.tex`](../../research_paper/sections/07_appendix.tex).

- **Model & Training:** `answerdotai/ModernBERT-large` (395M, $d=1024$, $L_{\max}=4096$, $W_{\max}=16$, $C \le 1024$, $d_h=256$), 1:1 balanced Hermes V1 (19,096 → 69,412) + xLAM-60k (69,412) = 138,824 records → 117,760 tensorized instances, 3 epochs `bf16`, effective batch 128, cosine decay with 10% floor, seed 42. Macro dev `exact_call`: `0.857 → 0.868 → 0.874` (Epoch 3 restored).
- **Tier 1 Matched Fair Eval (`data/eval_v3_3/`, $n=1{,}735$ per corpus, $n_F=1{,}277$ [1,108 Normal + 169 Complex], $n_A=458$, 10,000-resample paired bootstrap CIs):**

| System | Hermes `exact_F` | xLAM `exact_F` | **Macro `exact_F`** | Macro Complex `exact_F` | `false_hit_A` ↓ | Mean Lat. (ms) | Mean API Tok / Turn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpanCall v3.3** | `.743` | `.766` | **`.755`** | `.331` | **`.664`** | **77.0** | **0** |
| `gemma-4-26b-a4b-it` | `.390` | `.778` | `.584` | **`.754`** | `.895` | 7025.6 | 443 |
| Router (Gemma 4) | `.801` | `.815` | `.808` | `.379` | `.975` | **1364.0** | **88** |
| **Router+Schema (Gemma 4)** | **`.826`** | **`.889`** | **`.857`** | **`.754`** | `.956` | 2565.6 | 179 |
| HybridFill (Gemma 4) | `.805` | `.796` | `.800` | `.364` | `.927` | 2958.7 | 225 |
| HybridFill+Schema (Gemma 4) | `.822` | `.866` | `.844` | `.698` | **`.853`** | 4721.4 | 345 |
| `gpt-oss-120b` | `.420` | `.777` | `.598` | **`.746`** | `.879` | 2986.7 | 500 |
| Router (gpt-oss-120b) | `.800` | `.814` | `.807` | `.376` | `.965` | **657.2** | 102 |
| **Router+Schema (gpt-oss-120b)** | `.821` | **`.889`** | **`.855`** | **`.746`** | `.936` | 1151.1 | 200 |
| HybridFill (gpt-oss-120b) | `.805` | `.797` | `.801` | `.367` | `.931` | 809.0 | **100** |
| HybridFill+Schema (gpt-oss-120b) | **`.823`** | `.871` | `.847` | `.710` | **`.862`** | 1446.5 | 177 |

- **Normal vs. Complex (`exact_F`):** SpanCall leads decisively on all-scalar `Normal` calls (`0.798` Hermes vs. `0.360`/`0.397`; `0.840` xLAM vs. `0.755`/`0.755`), while LLMs dominate `Complex` (`array`/`object`) calls (`0.586`/`0.568` Hermes, `0.923` xLAM vs. SpanCall `0.385`/`0.278`).
- **Tier 2 Full Splits (34,969 rows, standalone SpanCall):** ID eval (`0.708` H / `0.757` X), OOD-Schema (`0.711` H / `0.799` X), OOD-Para (`0.735` H / `0.793` X), Adversarial `false_hit_A` (`0.816` H / `0.788` X).

---

## Section IV — SpanCall v4 Benchmarks (Historical — Superseded by v5)

> **Audit Notice:** The v4 benchmark numbers below were affected by five data/scoring bugs identified in the v4 audit (Hermes multi-turn first-call leakage, swap augmentation `g is gt` identity bug, abstention credit in `exact_payload_match`, pre-split augmentation, and Stratum A false-hit aggregation). They are preserved here strictly as an archival record; all active reporting must follow **Section VI (SpanCall v5)** and [`docs/spec/v5_spec.md`](../spec/v5_spec.md).

Evaluated on the frozen v4 suite (`data/eval_v4/`, manifest SHA256 `c7c28753...`, template stamp `f44eb59a...`, 10,000-resample paired bootstrap CIs; full report in [`results/v4_eval/export/final_report.md`](../../results/v4_eval/export/final_report.md)).

- **Models:** `convoicon/spancall-lean-v4-ultrabert` (`dmis-lab/UltraBERT-380M`, 380M, `max_seq_len=16384`, `context_budget_tokens=12288`) and `convoicon/spancall-lean-v4-modernbert-8k` (`answerdotai/ModernBERT-large`, 395M, `max_seq_len=8192`, `context_budget_tokens=5120`), trained on HF `convoicon/spancall` (`config="v4"`, 1:1 Hermes + xLAM, `bf16`, seed `42`).
- **Tier 1 Matched Fair Eval ($n=1{,}735$ per corpus, $n_F=1{,}277$ [1,108 Normal + 169 Complex], $n_A=458$):**

| System | Hermes `exact_F` | xLAM `exact_F` | **Macro `exact_F`** | Macro `param_F1` | `false_hit_A` ↓ | Mean Lat. (ms) | Mean API Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpanCall v4 UltraBERT-32K** | **68.6%** | 76.6% | **72.6%** | **79.8%** | **65.9%** | 78.3 | **0** |
| **SpanCall v4 ModernBERT-8K** | 60.1% | **79.1%** | 69.6% | 77.1% | 66.8% | **35.8** | **0** |
| `gemma-4-26b-a4b-it` (no reas.) | 41.7% | 79.7% | 60.7% | 71.8% | 93.9% | 778.2 | 475.3 |
| Router (UB + Gemma-4 no reas.) | 71.7% | 81.9% | 76.8% | 83.9% | 98.7% | 231.2 | 96.3 |
| **R+Schema (UB + Gemma-4 no reas.)** | **74.4%** | 88.7% | **81.6%** | **87.2%** | 98.3% | 378.3 | 189.9 |
| **R+Schema (MB + Gemma-4 no reas.)** | 69.5% | **90.9%** | 80.2% | 86.3% | 98.1% | 339.9 | 192.0 |
| `gpt-oss-120b` (reas.) | 42.7% | 76.0% | 59.3% | 70.9% | 90.3% | 1166.9 | 517.4 |
| **R+Schema (UB + gpt-oss-120b reas.)** | **74.7%** | 87.3% | **81.0%** | **86.9%** | 94.4% | 563.2 | 208.4 |
| `qwen4-35b-a3b` (reas.) | 41.5% | 79.6% | 60.5% | 71.7% | 93.7% | 949.2 | 663.5 |
| **R+Schema (UB + Qwen4-35B reas.)** | **74.0%** | 89.3% | **81.6%** | **87.2%** | 98.1% | 454.1 | 256.0 |
| **R+Schema (MB + Qwen4-35B reas.)** | 68.9% | **91.5%** | 80.2% | 86.1% | 98.3% | 412.9 | 258.2 |

- **Tier 2 Full Splits:** Hermes ID (`57.9%` MB / `65.7%` UB), xLAM ID (`77.5%` MB / `75.9%` UB), Hermes OOD-Schema (`63.3%` MB / `67.8%` UB), xLAM OOD-Schema (`81.0%` MB / `81.9%` UB), Hermes OOD-Para (`63.2%` MB / `71.7%` UB), xLAM OOD-Para (`80.5%` MB / `80.2%` UB), Adversarial `false_hit_A` (`81.4%`/`82.1%` Hermes; `80.0%`/`79.8%` xLAM).
- **Zero-Shot BFCL v3 ([`results/bfcl_eval/bfcl_report.md`](../../results/bfcl_eval/bfcl_report.md)):** 840 rows (`simple` 400, `multiple` 200, `irrelevance` 240). `H1` reaches `99.3%–99.7%` (`20–22 ms`). Confidence-gated `Router+Schema` (`MB-8K + gemma-4-26b`) sweeps from `0.744` Pos Macro (`conf >= 0`, `+62.2%` token savings) to `0.847` (`conf >= 0.90`, `+29.2%` savings) to `0.895` (`conf >= 0.995`, `+10.6%` savings).
- **Live $\tau^2$-Bench Pilot ([`results/tau2_bench_eval/tau2_summary.csv`](../../results/tau2_bench_eval/tau2_summary.csv)):** 20 `retail` + 20 `airline` tasks (`gemma-4-26b-a4b-it`). `router_schema` lifts `pass^1` from `30.0%` → `45.0%` (`retail`, MB-8K) and `35.0%` → `45.0%` (`airline`, UB-32K).
- **Inference Runtimes:**
  - CTranslate2 `4.9.2` (`ct2_float16` on Tesla T4, 1,000 `convoicon/spancall` v4 turns): `+0.00 pp` `exact_F` delta vs PyTorch FP32 (`100.0%` xLAM / `97.4%` Hermes agreement) at `2.99×–3.72×` speedup (`131 ms` Hermes / `52 ms` xLAM; [`ctranslate2_comparison.md`](../runtime/ctranslate2_comparison.md)).
  - Rust/Candle (`spancall-server`, Metal FP16): `268.3 ms` mean (`two_step`, `100.0%` agreement vs CT2 CPU FP32), `<1.8 ms` CPU pre/post overhead.

---

## Section V — SpanCall v4.1 Prefix-Causal KV-Cache Pilot (In Progress)

- **Branch & Scope:** `exp/v4_1_modernbert_kv_cache` (`spancall/v4_1/`, `rust/crates/spancall-model/src/kv_cache.rs`, [`v4_1_kv_cache_training.md`](../runtime/v4_1_kv_cache_training.md)).
- **Runtime KV-Cache Speedups (Completed in Rust `spancall-bench`, Metal FP16, `ModernBERT-8K`, `S=128`):**
  - `P = 512` (`56.0 MB` KV): `294.23 -> 105.11 ms` (**2.80×**; `2.61×` via `compare_v4_vs_v4_1_rust.py`).
  - `P = 1024` (`112.0 MB` KV): `563.71 -> 146.74 ms` (**3.84×**; `3.98×` via `compare_v4_vs_v4_1_rust.py`).
  - `P = 2048` (`224.0 MB` KV): `1187.70 -> 232.46 ms` (**5.11×**).
- **Continual Finetuning Pilot:** Colab notebook [`notebooks/spancall_v4_1_modernbert_kv_train.ipynb`](../notebooks/spancall_v4_1_modernbert_kv_train.ipynb) (20% data, 2 epochs, `template_mode="prefix_causal"`, target checkpoint `convoicon/spancall-lean-v4-1-modernbert-kv`) ready for Colab execution & `eval_v4` accuracy verification.

---

## Section VI — SpanCall v5 Reporting Contract (Active Standard)

Canonical specification: [`docs/spec/v5_spec.md`](../spec/v5_spec.md). Numbers produced under v5 are **not** comparable to v4.

- **Splits (5 canonical splits):** `train`, `dev`, `calib`, `test_id`, `test_ood_schema` — split-before-augment on `gt_tool` + `source_conversation_id` connected components, with train-only `shuffle_f` + fixed `swap_f`, 0% augmented eval rows, and blocking contamination gate (`v5_manifest.json`).
- **Scoring (`spancall/eval/toolcall/evaluator.py`, `scripts/eval/export_v5_results.py`):**
  - `exact_payload_match` requires `hit=True` (uncommitted payload match logged separately).
  - Stratum A reported via `stratum_a_correct_call_rate`, `stratum_a_wrong_call_rate`, and `stratum_a_no_call_rate`.
  - Dotted nested parameter keys re-nested symmetrically in `payload_equal`.
  - `test_ood_schema` reported overall and stratified by argument count (`0_arg`, `1_arg`, `2_arg`, `3plus_arg`).
  - Cluster-resampled paired bootstrap (`n_boot=10,000`) exports both 95% CIs (`ci_lo`, `ci_hi`) and two-sided p-values (`p_two_sided`).
- **External benchmarks:**
  - **DecideBench v2** ([`docs/benchmarks/decidebench_full_report.md`](decidebench_full_report.md)): Canary-verified zero training overlap, dev-frozen headline (`examples.jsonl`) alongside pure zero-shot `raw_q_state`, measured `B=1` latency only.
  - **BFCL v3:** No abstention credit in tool accuracy; multi-tool accuracy reported separately from single-tool rows.
  - **$\tau^2$-bench:** Pre-locked guardrails, multi-run variance, and explicit tool-error rates.
- **Verification gate:** Every v5 report must pass `python scripts/eval/verify_paper_claims.py --manifest <v5_manifest.json> --results <summary.json>`.

| Run ID | Date | Backbone | Manifest SHA-256 | Hermes `test_id` | xLAM `test_id` | Hermes `test_ood_schema` | xLAM `test_ood_schema` | DecideBench v2 (dev-frozen) | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v5-ultrabert-32k-s42` | 2026-12-16 | `v5-ultrabert-32k` | — | — | — | — | — | — | Trained + `*_calib` sweep complete (§VI.1); awaiting held-out `v5_eval` & matched LLM eval |
| `v5-modernbert-8k-s42` | 2026-12-16 | `v5-modernbert-8k` | — | — | — | — | — | — | Trained + `*_calib` sweep complete (§VI.1); awaiting held-out `v5_eval` & matched LLM eval |

### VI.1 — `v5_train` Calibration Sweeps (`hermes_calib`, `xlam_calib`, seed 42)

Measured strictly on the 100% natural, disjoint-tool `*_calib` splits (`hermes_calib`: $n_F = 245$, $n_A = 235$; `xlam_calib`: $n_F = 857$, $n_A = 482$; `two_step` resolver, `min_joint_margin = 0.02`).

#### `calib:hermes` (Multi-Turn, Unseen Tools + Natural No-Tool Turns)

| `tau` | MB `hit_rate_F` | MB `prec@hit_F` | MB `exact_F` | MB `A_wrong` ↓ | UB `hit_rate_F` | UB `prec@hit_F` | UB `exact_F` | UB `A_wrong` ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 82.4% | 37.1% | 30.6% | 54.5% | 80.0% | 40.8% | 32.7% | 56.6% |
| 0.50 | 75.1% | 39.1% | 29.4% | 40.4% | 74.3% | 42.3% | 31.4% | 52.8% |
| 0.70 | 54.3% | 51.1% | 27.8% | 24.7% | 61.2% | 50.0% | 30.6% | 40.0% |
| 0.80 | 39.2% | 61.5% | 24.1% | 13.6% | 49.8% | 59.0% | 29.4% | 26.0% |
| 0.90 | 28.6% | 75.7% | 21.6% | 7.2% | 35.9% | 73.9% | 26.5% | 19.1% |
| 0.95 | 21.6% | **86.8%** | 18.8% | **4.7%** | 30.6% | 81.3% | **24.9%** | 15.3% |

#### `calib:xlam` (Single-Turn, Unseen Tools)

| `tau` | MB `hit_rate_F` | MB `prec@hit_F` | MB `exact_F` | MB `A_wrong` ↓ | UB `hit_rate_F` | UB `prec@hit_F` | UB `exact_F` | UB `A_wrong` ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 94.5% | 91.2% | 86.2% | 79.5% | 93.5% | 92.0% | 86.0% | 79.0% |
| 0.50 | 93.1% | 91.7% | 85.4% | 73.0% | 93.0% | 92.3% | 85.9% | 74.7% |
| 0.70 | 90.4% | 92.9% | 84.0% | 60.0% | 91.5% | 93.5% | 85.5% | 67.0% |
| 0.80 | 87.0% | 94.2% | 82.0% | 50.0% | 90.2% | 93.8% | 84.6% | 58.3% |
| 0.90 | 82.6% | 95.2% | 78.6% | 34.2% | 88.4% | 94.3% | 83.4% | 50.0% |
| 0.95 | 76.9% | **96.1%** | 73.9% | **24.5%** | 87.3% | 94.5% | **82.5%** | 42.3% |

- **Key Comparison (ModernBERT-8K vs. UltraBERT-32K):**
  - **Ungated (`tau=0.0`):** UltraBERT leads slightly on unseen Hermes tools (`32.7%` vs. `30.6%` `exact_F`) and ties ModernBERT on unseen xLAM tools (`86.0%` vs. `86.2%` `exact_F`).
  - **Calibration sharpness:** UltraBERT's confidence distribution is sharper/more overconfident near `1.0`, retaining higher coverage at `tau=0.95` (`+9.0 pp` on Hermes, `+10.4 pp` on xLAM) at the cost of lower precision (`-5.5 pp` Hermes, `-1.6 pp` xLAM) and substantially higher Stratum A wrong-call rates (`15.3%` vs. `4.7%` Hermes; `42.3%` vs. `24.5%` xLAM). ModernBERT's confidence scores separate errors and Stratum A abstentions more cleanly across `[0.7, 0.95]`; UltraBERT likely benefits from temperature scaling or a higher gate (`tau > 0.95`) for matched safety.

---

## Experiment Execution Protocol

1. **Config-First**: Every experiment must be runnable via `python scripts/... --config configs/experiments/<exp_id>.yaml`.
2. **Deterministic Seeds**: Run experiments with at least 3 random seeds (e.g. 42, 43, 44).
3. **Artifact Logging**: Results, metrics, predictions, and calibration curves stored in `results/<run_id>/`.
4. **Kill Criteria (floors)**: Kill floors are deliberately set **below** the success gates in the tracker above, so a "passed gate" and a "killed" result can never overlap:
   - **E0 floor**: per-workload F-share < cost-model floor `F_floor = h_min / 0.6` (default 0.5). F-share is a coverage *upper bound* on hit rate, so F=0.5 under E2's 60%-of-F coverage target implies achievable `h ≈ 0.3`. Below the floor => stop and write up the negative result.
   - **E1 floor**: exact payload < 80% on F dev (success gate is >= 90%).
   - **E2 floor**: cannot reach >= 95% precision-at-hit at **any** coverage >= 40% of F (success gate is >= 95% at coverage >= 60% of F).
   - Between gate and floor = *stalled experiment*: investigate before continuing. At/below the floor, stop and write up the negative result.
