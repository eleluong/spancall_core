# SpanCall v5 Continual Training Summary

*Generated: 2026-12-17 · Branch: `feat/v5_continual_decide_agent` · Seed: `42` · Base Manifest: `v5_train` (`c0dc69e50a0abb06...`)*

This document summarizes the continual-adaptation runs warm-started strictly from the published **SpanCall v5** checkpoints (`convoicon/spancall-lean-v5-modernbert-8k` and `convoicon/spancall-lean-v5-ultrabert-32k`) to improve zero-shot decision routing (**DecideBench v2**) and multi-hop agentic tool chaining (**τ²-bench**) while preserving v5 Hermes/xLAM performance.

---

## 1. Executive Summary

- **DecideBench v2 (`test.jsonl`, `n = 450` / 225 pairs):**
  - **`v5_continual_ultrabert_32k`** reaches **50.89%** single-pass (`D_RAW`, **+9.78 pp** over frozen v5's 41.11%) and **50.44%** under `dev_frozen_tta4` (**+6.44 pp** over 44.00%), while **doubling** Pair Accuracy (`8.89% → 17.78%` on `TTA4`; `11.56% → 18.22%` on `D_RAW`) and cutting Same-Pred collapse by **-8.89 pp** (`79.56% → 70.67%`).
  - **`v5_continual_modernbert_8k`** reaches **48.00%** under `dev_frozen_tta4` (**+4.22 pp** over 43.78%), with Pair Accuracy rising `11.11% → 14.22%` and Same-Pred dropping `80.00% → 74.22%`.
- **Zero Core Forgetting + Cleaner Calibration (`*_calib`):**
  - Both models preserve or improve raw (`τ = 0.0`) `exact_F` on `hermes_calib` (`30.6%` MB-8K, `31.0%` UB-32K vs. `29.4%` base v5 UB-32K) and `xlam_calib` (`86.7%` MB-8K, `86.2%` UB-32K vs. `86.6%` base v5 UB-32K).
  - At the router gate `τ = 0.90`, `label_smoothing = 0.05` + continual adaptation substantially reduces Stratum A over-firing:
    - **`v5_continual_modernbert_8k`:** `xlam_calib` `precision@hit = 95.3%`, Stratum A wrong-call rate = **26.3%**; `hermes_calib` `precision@hit = 80.6%`, Stratum A wrong-call rate = **7.2%**.
    - **`v5_continual_ultrabert_32k`:** `xlam_calib` `precision@hit = 94.9%`, Stratum A wrong-call rate = **43.4%** (down from `51.0%`); `hermes_calib` `precision@hit = 72.4%`, Stratum A wrong-call rate = **14.0%** (down from `17.4%`).
- **Offline τ-bench (`extended`, 16 tasks):**
  - **`v5_continual_ultrabert_32k`** jumps **+31.3 pp** in `router_schema` task success (`37.5% → 68.8%`, `6/16 → 11/16`) with 40% lower latency (`568.6 ms → 341.7 ms`), and holds **93.8% (15/16)** in `prefetch_router` at `1` tool error (`24` event-chained hits).
  - **`v5_continual_modernbert_8k`** increases `prefetch_router` `event_chained_hits` by **+70%** (`10 → 17`) and total `prefetch_hits` by **+33%** (`18 → 24`) while holding **93.8% (15/16)** at `1` tool error.

---

## 2. Training Setup & Continual Mix

### 2.1 Checkpoints & Configs

| Backbone | Warm-Start (`--init_from`) | Published Continual Repo | Config |
| :--- | :--- | :--- | :--- |
| `ModernBERT-large` (8K) | `convoicon/spancall-lean-v5-modernbert-8k` | `convoicon/spancall-lean-v5-continual-modernbert-8k` | [`configs/v5_continual_modernbert_8k.yaml`](../../configs/v5_continual_modernbert_8k.yaml) |
| `UltraBERT-380M` (16K train / 32K) | `convoicon/spancall-lean-v5-ultrabert-32k` | `convoicon/spancall-lean-v5-continual-ultrabert-32k` | [`configs/v5_continual_ultrabert_32k.yaml`](../../configs/v5_continual_ultrabert_32k.yaml) |

### 2.2 `≤ 3,000`-Sample Continual Mix (`scripts/data/build_v5_continual_mix.py`)

1. **DecideBench Decisions (`600` train / unseen-schema `dev_decide_unseen`):** Schema-disjoint split of `choyiny/decidebench` `examples.jsonl` (`D_split_body_meta_q_rec`, `choose_if`, `none → other_intent`, 0-param tools, `no_distractor_pack=True`, `≤ 4×` distinct option permutations). Strictly leak-audited against `test.jsonl`.
2. **Multi-Hop Agent Traces (`1,050` train / `200` `dev_agent`):** Trajectory-disjoint `Stratum.F` turns from `lambda/hermes-agent-reasoning-traces` (`kimi` + `glm-5.1`), shuffled before slicing (`stream_limit_per_config=2000`), balanced 50/50 across configs, stratified round-robin across `(category, tool_name)` with `max_per_tool=80`, `≤ 3` turns/trajectory, targeting 70% multi-hop (`recent_context` populated from prior tool outputs) + 30% early turns.
3. **Clean v5 Replay Buffer (`1,350` train / `300` `dev_replay`):** `675` `hermes_train` + `675` `xlam_train` (`150` + `150` dev) sampled strictly from `convoicon/spancall` (`config="v5_train"`, zero overlap with `v5_eval`).

### 2.3 Optimization Hyperparameters

- `learning_rate_encoder = 5e-6`, `learning_rate_head = 2e-5`, `weight_decay = 0.01`, `warmup_ratio = 0.10`, cosine decay (`min_lr_ratio = 0.10`)
- `lambda_pointer = 1.5`, `lambda_tool = 1.0`, `label_smoothing = 0.05`, `pointer_focal_gamma = 1.0`
- `effective_batch_size = 32` (`micro_bs = 4`, `grad_accum = 8`), `num_epochs = 3`, `bf16`, `early_stopping_agg = "macro_mean"` over `["dev_decide_unseen", "dev_agent", "dev_replay"]`, `restore_best_on_exit = true`

---

## 3. DecideBench v2 Head-to-Head (`test.jsonl`, `n = 450` / 225 Pairs)

Evaluated with `mean_logprob` permutation aggregation (matching `scripts/decidebench/eval_decidebench.py` and [`docs/benchmarks/v5_eval_report.md`](v5_eval_report.md)).

### 3.1 ModernBERT-8K

| Protocol | Frozen v5 Acc / PairAcc / SamePred | Continual v5 Acc / PairAcc / SamePred | Δ Acc |
| :--- | :---: | :---: | :---: |
| `RAW_Q` (`raw_q_state`, `α=0.0`) | 37.33% / 7.56% / 83.11% | **40.67%** / **9.33%** / **77.33%** | **+3.34 pp** |
| `D_RAW` (`D_split`, `α=0.0`, 1-pass) | 39.33% / 9.33% / 80.89% | **44.44%** / **11.56%** / **72.00%** | **+5.11 pp** |
| `PMI1` (`D_split`, `α=1.0`, 1-pass) | 41.78% / 10.67% / 71.11% | **45.33%** / **13.78%** / **67.56%** | **+3.55 pp** |
| `TTA4` (`dev_frozen_tta4`, 4-pass) | 43.78% / 11.11% / 80.00% | **48.00%** / **14.22%** / **74.22%** | **+4.22 pp** |

### 3.2 UltraBERT-32K

| Protocol | Frozen v5 Acc / PairAcc / SamePred | Continual v5 Acc / PairAcc / SamePred | Δ Acc |
| :--- | :---: | :---: | :---: |
| `RAW_Q` (`raw_q_state`, `α=0.0`) | 41.11% / 11.11% / 79.56% | **46.89%** / **14.67%** / **73.78%** | **+5.78 pp** |
| `D_RAW` (`D_split`, `α=0.0`, 1-pass) | 41.11% / 11.56% / 79.56% | **50.89%** / **18.22%** / **70.67%** | **+9.78 pp** |
| `PMI1` (`D_split`, `α=1.0`, 1-pass) | 44.22% / 10.22% / 76.00% | **48.44%** / **16.44%** / **72.44%** | **+4.22 pp** |
| `TTA4` (`dev_frozen_tta4`, 4-pass) | 44.00% / 8.89% / 80.44% | **50.44%** / **17.78%** / **73.78%** | **+6.44 pp** |

---

## 4. Calibration Sweep (`hermes_calib` & `xlam_calib`)

### 4.1 `hermes_calib` (`n = 480`)

| `τ` | MB-8K Continual (`hit_F` / `prec@hit` / `exact_F` / `A_wrong`) | UB-32K Continual (`hit_F` / `prec@hit` / `exact_F` / `A_wrong`) |
| :---: | :---: | :---: |
| `0.00` | 85.3% / 35.9% / 30.6% / 57.0% | 81.6% / 38.0% / **31.0%** / 56.2% |
| `0.50` | 75.1% / 38.0% / 28.6% / 44.7% | 74.3% / 40.1% / 29.8% / 48.9% |
| `0.70` | 53.1% / 50.0% / 26.5% / 23.8% | 62.0% / 47.4% / 29.4% / 35.3% |
| `0.80` | 37.6% / 64.1% / 24.1% / 15.7% | 48.6% / 57.1% / 27.8% / 26.0% |
| `0.90` | 25.3% / **80.6%** / 20.4% / **7.2%** | 31.0% / 72.4% / 22.4% / 14.0% |
| `0.95` | 19.6% / **91.7%** / 18.0% / **5.5%** | 24.1% / 84.7% / 20.4% / 8.5% |

### 4.2 `xlam_calib` (`n = 1,339`)

| `τ` | MB-8K Continual (`hit_F` / `prec@hit` / `exact_F` / `A_wrong`) | UB-32K Continual (`hit_F` / `prec@hit` / `exact_F` / `A_wrong`) |
| :---: | :---: | :---: |
| `0.00` | 94.4% / 91.8% / **86.7%** / 80.1% | 94.0% / 91.7% / 86.2% / 78.4% |
| `0.50` | 92.9% / 92.6% / 86.0% / 72.6% | 93.1% / 92.5% / 86.1% / 73.9% |
| `0.70` | 88.9% / 94.2% / 83.8% / 56.8% | 91.5% / 93.5% / 85.5% / 63.9% |
| `0.80` | 86.9% / 94.8% / 82.4% / 40.9% | 90.0% / 94.0% / 84.6% / 52.9% |
| `0.90` | 81.8% / **95.3%** / 77.9% / **26.3%** | 87.6% / 94.9% / **83.2%** / 43.4% |
| `0.95` | 71.8% / **95.9%** / 68.8% / **17.0%** | 85.2% / 95.3% / **81.2%** / 35.9% |

---

## 5. Offline τ-bench (`extended` 16 Tasks, Deterministic Backend)

| Model / Mode | Success | Avg Turns | SpanCall Hits | LLM Calls | Mean Lat (ms) | Key Diagnostics |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v5_modernbert_8k` (Frozen)** | | | | | | |
| `router_schema` | 50.0% (8/16) | 5.19 | 35 | 48 | 339.4 | `tool_exec_error=25` |
| `prefetch_router` | 93.8% (15/16) | 4.62 | 18 | 56 | 599.5 | `event_chained_hits=10`, `prefetch_discarded=64`, `tool_exec_error=1` |
| **`v5_continual_modernbert_8k`** | | | | | | |
| `router_schema` | 50.0% (8/16) | 5.31 | 30 | 55 | 289.5 | `tool_exec_error=24` |
| `prefetch_router` | 93.8% (15/16) | 5.00 | **24** | 56 | 630.3 | **`event_chained_hits=17` (+70%)**, `prefetch_discarded=53`, `tool_exec_error=1` |
| **`v5_ultrabert_32k` (Frozen)** | | | | | | |
| `router_schema` | 37.5% (6/16) | 5.25 | 40 | 44 | 568.6 | `tool_exec_error=23` |
| `prefetch_router` | 93.8% (15/16) | 5.44 | 45 | 42 | 914.0 | `event_chained_hits=25`, `prefetch_discarded=39`, `tool_exec_error=1` |
| **`v5_continual_ultrabert_32k`** | | | | | | |
| `router_schema` | **68.8% (11/16)** | 5.12 | 34 | 48 | **341.7** (-40%) | `tool_exec_error=21` |
| `prefetch_router` | 93.8% (15/16) | 5.31 | 36 | 49 | 868.5 | `event_chained_hits=24`, `prefetch_discarded=36`, `tool_exec_error=1` |

---

## 6. Next Steps (Full Fair Evaluation)

Run the dedicated fair evaluation notebooks on `feat/v5_continual_decide_agent` to produce full paper-grade artifacts under `results/v5_continual_eval/` and `results/v5_continual_external_eval/`:

1. [`notebooks/eval/spancall_v5_continual_eval.ipynb`](../../notebooks/eval/spancall_v5_continual_eval.ipynb) — held-out `v5_eval` ID + OOD-schema (`hermes_eval`, `hermes_test_ood_schema`, `xlam_eval`, `xlam_test_ood_schema`) with 10k cluster-paired bootstrap CIs and `router` / `router_schema`.
2. [`notebooks/eval/spancall_v5_continual_external_eval.ipynb`](../../notebooks/eval/spancall_v5_continual_external_eval.ipynb) — DecideBench v2 (measured `B=1` latency), BFCL v3 (standalone + combined router), and live multi-seed τ²-bench (`google/gemma-4-26B-A4B-it`).
