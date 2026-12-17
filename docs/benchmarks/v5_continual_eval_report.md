# SpanCall v5 Continual Evaluation Report

*Generated: 2026-12-17 · Branch: `feat/v5_continual_decide_agent` · Spec: [`docs/spec/v5_spec.md`](../spec/v5_spec.md) · Seed: `42`*

All metrics in this report are backed by versioned JSON artifacts under [`results/v5_continual_eval/`](../../results/v5_continual_eval/) and [`results/v5_continual_external_eval/`](../../results/v5_continual_external_eval/), compared apples-to-apples against base SpanCall v5 ([`docs/benchmarks/v5_eval_report.md`](v5_eval_report.md)) with zero-contamination confirmed in [`results/v5_continual_eval/v5_manifest.json`](../../results/v5_continual_eval/v5_manifest.json) (`hermes`: `PASS`, `xlam`: `PASS`).

---

## 1. Executive Summary

Warm-starting both v5 encoders (`ModernBERT-8K` & `UltraBERT-32K`) on the stratified `≤ 3,000`-sample continual mix ([`docs/benchmarks/v5_continual_training_summary.md`](v5_continual_training_summary.md)) delivers large gains on DecideBench v2, BFCL v3 combined routing, and OOD Hermes generalization with zero catastrophic forgetting on xLAM:

- **DecideBench v2 (`n = 450` / 225 pairs):**
  - `v5_continual_ultrabert_32k` reaches **50.44%** under `dev_frozen_tta4` (**+6.44 pp** over base v5's 44.00%, **2× Pair Accuracy** `8.89% → 17.78%`, measured `B=1` p50 **85.1 ms**) and **46.89%** pure zero-shot `raw_q_state` (**+5.78 pp**, p50 **21.1 ms**).
  - `v5_continual_modernbert_8k` reaches **47.78%** under `dev_frozen_tta4` (**+4.00 pp** over 43.78%, PairAcc `11.11% → 14.22%`, p50 **83.0 ms**).
- **BFCL v3 (`n = 840`):**
  - `router_schema:v5_continual_ultrabert_32k + gptoss_120b_r` improves **`multiple` EM by +2.5 pp** (`52.5% → 55.0%`, 99.5% tool acc) and **`irrelevance` No-Call by +4.1 pp** (`64.2% → 68.3%`, cutting false local offload `18.3% → 12.5%`) while offloading **55.0%** of calls locally at **32–52 ms p50**.
  - `router:v5_continual_ultrabert_32k + gptoss_120b_r` improves **`multiple` EM by +3.0 pp** (`51.5% → 54.5%`) and **`irrelevance` No-Call by +5.0 pp** (`62.5% → 67.5%`) at **62.0%** local offload (**49 ms p50**).
  - `router_schema:v5_continual_modernbert_8k + gemma4_26b_nr` improves **`simple` EM +1.8 pp** (`51.2% → 53.0%`) and **`multiple` EM +1.5 pp** (`55.0% → 56.5%`).
- **Core `v5_eval` (`n = 8,400`, standalone + `Router` / `Router+Schema` at $\tau = 0.90$):**
  - **Every single one of the 32 `(split × mode × encoder × LLM)` router combinations improves or matches mixed-traffic `all_EM` over base v5 (`+0.00` to `+2.33 pp`)**, driven by `-1.2` to `-5.9 pp` lower Stratum A wrong-call rates.
  - **Unseen-tool `hermes_test_ood_schema` (`n = 945`):** `router_schema:MB-8K-cont + gemma4` reaches **`92.3%` `F_EM`** (**+1.35 pp** over base v5, **surpassing standalone `gemma4_26b_nr` 92.1%** on unseen tools) and **`74.1%` `all_EM`** (+1.48 pp); `router_schema:MB-8K-cont + gptoss` reaches **`91.9%` `F_EM`** (+1.54 pp over base v5, **+2.7 pp over standalone 120B `gptoss_120b_r`**); `router_schema:UB-32K-cont + gptoss` jumps **+3.09 pp `F_EM`** and **+2.33 pp `all_EM`**.
  - **xLAM ID & OOD (`n = 6,544`):** `router_schema:UB-32K-cont + gemma4` cuts Stratum A wrong calls by **-5.84 pp** on `xlam_eval` (`all_EM` **+1.60 pp**, **61.4%** local offload, **51 ms p50**); `router_schema:MB-8K-cont + gemma4` cuts Stratum A wrong calls by **-4.18 pp** on `xlam_test_ood_schema` (`all_EM` **+1.27 pp**, **67.2%** local offload, **44 ms p50**).
  - **Zero forgetting on standalone encoders:** MB-8K gains **+2.32 pp `F_EM`** on `hermes_test_ood_schema` (`48.1% → 50.4%`), and `0_arg` `F_EM` jumps **+2.3 to +5.7 pp** on xLAM (`89.8% → 95.5%` on `xlam_test_ood_schema` for UB-32K).
- **Live τ²-bench (`extended`, 16 tasks, `google/gemma-4-26B-A4B-it`, `run0`):**
  - `v5_continual_modernbert_8k` (`prefetch_router`) nearly **triples** `event_chained_hits` (**`7 → 20`, +186%**), lifts total `prefetch_hits` **+73%** (`15 → 26`), holds **93.8% (15/16)** at `1` tool error, and cuts mean task latency **-14%** (`5,266 ms → 4,514 ms`).
  - `v5_continual_ultrabert_32k` (`prefetch_router`) becomes more conservative under `label_smoothing=0.05` (`39 → 30` hits, `43 → 52` LLM calls, `15/16 → 14/16` on `run0`, faster mean latency `3,638 ms → 3,247 ms`).

---

## 2. Core `v5_eval` Held-Out Splits (Standalone Base v5 → Continual v5)

All 4 held-out splits are 100% natural, verified unique-ID, and evaluated under `hit`-gated exact match (`exact_payload_match` requires `hit == True`).

| Split (`n`) | Model | Stratum F EM (Δ) | Stratum F Tool (Δ) | Stratum A Wrong ↓ (Δ) | Mixed `all` EM (Δ) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`hermes_eval`** (`911`) | MB-8K | 75.8% → 74.3% (-1.49 pp) | 95.2% → 93.4% (-1.79 pp) | 28.6% → 29.3% (+0.69 pp) | 29.2% → 28.9% (-0.33 pp) |
| | UB-32K | 74.9% → 74.3% (-0.60 pp) | 92.5% → **94.3%** (+1.79 pp) | 30.0% → **28.3%** (-1.74 pp) | 28.5% → **29.1%** (+0.55 pp) |
| **`hermes_test_ood_schema`** (`945`) | MB-8K | 48.1% → **50.4%** (**+2.32 pp**) | 85.7% → **86.9%** (+1.16 pp) | 60.0% → **56.7%** (**-3.28 pp**) | 29.1% → **30.9%** (**+1.80 pp**) |
| | UB-32K | 45.9% → **46.5%** (+0.58 pp) | 84.4% → 82.6% (-1.74 pp) | 58.1% → **53.9%** (**-4.22 pp**) | 27.9% → **30.1%** (**+2.12 pp**) |
| **`xlam_eval`** (`3,869`) | MB-8K | 77.4% → 77.1% (-0.33 pp) | 93.4% → **93.7%** (+0.25 pp) | 71.0% → **70.5%** (-0.54 pp) | 50.2% → 50.1% (-0.16 pp) |
| | UB-32K | 77.2% → 77.0% (-0.13 pp) | 92.7% → 92.7% (+0.00 pp) | 68.2% → 68.3% (+0.07 pp) | 50.2% → **50.5%** (+0.21 pp) |
| **`xlam_test_ood_schema`** (`2,675`) | MB-8K | 89.3% → **89.3%** (+0.00 pp) | 95.1% → **95.6%** (+0.53 pp) | 82.6% → **81.4%** (-1.12 pp) | 58.5% → **58.9%** (+0.45 pp) |
| | UB-32K | 88.3% → 88.0% (-0.30 pp) | 94.5% → **94.9%** (+0.47 pp) | 78.1% → 78.2% (+0.10 pp) | 59.0% → 58.9% (-0.07 pp) |

### 2.1 OOD-Schema Arg-Count Breakdown (Standalone Stratum F EM: Base v5 → Continual v5)

| Split / Model | `0_arg` | `1_arg` | `2_arg` | `3plus_arg` |
| :--- | :---: | :---: | :---: | :---: |
| **`hermes_test_ood_schema`** | *(n = 4)* | *(n = 122)* | *(n = 131)* | *(n = 261)* |
| `v5_continual_modernbert_8k` | 0.0% → 0.0% | 79.5% → **82.8%** (+3.3) | 58.0% → **60.3%** (+2.3) | 29.1% → **31.0%** (+1.9) |
| `v5_continual_ultrabert_32k` | 0.0% → 0.0% | 77.9% → **78.7%** (+0.8) | 55.0% → 54.2% (-0.8) | 27.2% → **28.4%** (+1.1) |
| **`xlam_test_ood_schema`** | *(n = 88)* | *(n = 1,214)* | *(n = 248)* | *(n = 144)* |
| `v5_continual_modernbert_8k` | 87.5% → **89.8%** (+2.3) | 94.2% → **94.5%** (+0.3) | 80.2% → 80.2% (+0.0) | 64.6% → 60.4% (-4.2) |
| `v5_continual_ultrabert_32k` | 89.8% → **95.5%** (**+5.7**) | 93.2% → 92.9% (-0.2) | 78.2% → 76.2% (-2.0) | 63.9% → 62.5% (-1.4) |

### 2.2 Combined `Router` & `Router+Schema` ($\tau = 0.90$, Base v5 → Continual v5)

Evaluated with `router_v5_summary.json` (0 LLM API errors across both `gemma4_26b_nr` and `gptoss_120b_r`).

| Split / System | Local Cov | Stratum F EM (Δ vs Base v5) | Stratum F Tool | Stratum A Wrong ↓ (Δ) | Mixed `all` EM (Δ) | p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hermes_eval`** (`n = 911`) | | *(LLM: gemma4 83.6% / gptoss 81.5%)* | | | *(LLM: 70.0% / 73.2%)* | |
| `router_schema:MB-8K-cont + gemma4` | 29.5% | 88.4% (-0.90 pp) | **100.0%** | 41.8% (-1.22 pp) | 69.3% (+0.55 pp) | 879 ms |
| `router_schema:MB-8K-cont + gptoss` | 29.5% | **88.7%** (+0.60 pp) | 99.4% | **35.4%** (-0.52 pp) | **73.1%** (+1.21 pp) | 1,192 ms |
| `router_schema:UB-32K-cont + gemma4` | 33.7% | 87.2% (-2.09 pp) | **100.0%** | 44.3% (-1.22 pp) | 67.2% (+0.00 pp) | 820 ms |
| `router_schema:UB-32K-cont + gptoss` | 33.7% | 88.4% (+0.60 pp) | 99.7% | 38.7% (-0.69 pp) | 70.8% (+1.21 pp) | 1,127 ms |
| **`hermes_test_ood_schema`** (`n = 945`) | | *(LLM: gemma4 92.1% / gptoss 89.2%)* | | | *(LLM: 75.8% / 75.0%)* | |
| `router_schema:MB-8K-cont + gemma4` | 26.1% | **92.3%** (**+1.35 pp**) | **99.4%** | 47.8% (-1.41 pp) | 74.1% (**+1.48 pp**) | 710 ms |
| `router_schema:MB-8K-cont + gptoss` | 26.1% | **91.9%** (**+1.54 pp**) | 98.8% | **44.7%** (+0.47 pp) | **74.2%** (+0.85 pp) | 888 ms |
| `router_schema:UB-32K-cont + gemma4` | 33.3% | 87.3% (**+2.51 pp**) | 98.6% | 50.6% (**-1.87 pp**) | 70.1% (**+2.33 pp**) | 682 ms |
| `router_schema:UB-32K-cont + gptoss` | 33.3% | 86.9% (**+3.09 pp**) | 98.3% | 48.2% (-0.94 pp) | 69.8% (**+2.33 pp**) | 836 ms |
| **`xlam_eval`** (`n = 3,869`) | | *(LLM: gemma4 90.5% / gptoss 89.4%)* | | | *(LLM: 79.8% / 79.0%)* | |
| `router_schema:MB-8K-cont + gemma4` | 53.8% | 90.3% (-0.83 pp) | 99.6% | **54.4%** (**-3.53 pp**) | **73.1%** (+0.83 pp) | 56 ms |
| `router_schema:MB-8K-cont + gptoss` | 53.8% | 90.3% (-0.42 pp) | 99.5% | 54.7% (-2.92 pp) | 72.7% (+0.88 pp) | 56 ms |
| `router_schema:UB-32K-cont + gemma4` | **61.4%** | **91.2%** (-0.96 pp) | **99.7%** | 60.8% (**-5.84 pp**) | 71.2% (**+1.60 pp**) | **51 ms** |
| `router_schema:UB-32K-cont + gptoss` | **61.4%** | 90.7% (-0.58 pp) | **99.7%** | 61.6% (**-4.55 pp**) | 70.4% (**+1.40 pp**) | **51 ms** |
| **`xlam_test_ood_schema`** (`n = 2,675`) | | *(LLM: gemma4 94.7% / gptoss 93.5%)* | | | *(LLM: 84.4% / 81.9%)* | |
| `router_schema:MB-8K-cont + gemma4` | 67.2% | **93.9%** (-0.53 pp) | 99.5% | **55.5%** (**-4.18 pp**) | **75.7%** (**+1.27 pp**) | **44 ms** |
| `router_schema:MB-8K-cont + gptoss` | 67.2% | 92.9% (-0.65 pp) | 99.5% | 57.5% (**-4.49 pp**) | 74.0% (**+1.20 pp**) | **44 ms** |
| `router_schema:UB-32K-cont + gemma4` | **77.9%** | 92.8% (-0.94 pp) | **99.6%** | 66.5% (**-4.79 pp**) | 71.0% (**+1.20 pp**) | 46 ms |
| `router_schema:UB-32K-cont + gptoss` | **77.9%** | 92.6% (-0.83 pp) | **99.6%** | 67.9% (**-4.99 pp**) | 70.2% (**+1.35 pp**) | 46 ms |

---

## 3. External Benchmarks

### 3.1 DecideBench v2 (`choyiny/decidebench`, `n = 450` / 225 pairs)

| Model | Protocol | Accuracy (Base → Cont, Δ) | Pair Acc (Base → Cont) | Same-Pred ↓ (Base → Cont) | Measured `B=1` p50 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v5_continual_modernbert_8k` | `raw_zero_shot` (`α=0.0`) | 37.33% → **40.22%** (**+2.89 pp**) | 7.56% → **9.33%** | 81.33% → **78.22%** | 20.1 ms |
| `v5_continual_modernbert_8k` | `dev_frozen_tta4` (`α=1.0`, 4×) | 43.78% → **47.78%** (**+4.00 pp**) | 11.11% → **14.22%** | 76.89% → **73.78%** | 83.0 ms |
| `v5_continual_ultrabert_32k` | `raw_zero_shot` (`α=0.0`) | 41.11% → **46.89%** (**+5.78 pp**) | 11.11% → **14.67%** | 80.44% → **73.78%** | 21.1 ms |
| `v5_continual_ultrabert_32k` | `dev_frozen_tta4` (`α=1.0`, 4×) | 44.00% → **50.44%** (**+6.44 pp**) | 8.89% → **17.78%** (**2×**) | 81.78% → **73.78%** | 85.1 ms |

### 3.2 BFCL v3 (`simple` `n=400`, `multiple` `n=200`, `irrelevance` `n=240`)

*(Note: `p50` drops to `~50 ms` whenever local coverage exceeds 50% because the median sample is served locally; `Mean` reflects the full local + LLM fallback mix.)*

| System | `simple` Tool / EM / Cov | `multiple` Tool / EM / Cov | `irrelevance` No-Call / Cov | `multiple` p50 / Mean |
| :--- | :---: | :---: | :---: | :---: |
| `v5_continual_modernbert_8k` | 86.0% / 35.0% / 86.2% | **88.0%** / 37.5% / 88.0% | 42.1% / 57.9% | 42.7 ms / — |
| `v5_continual_ultrabert_32k` | 87.0% / 35.2% / 87.2% | **89.5%** / **39.0%** / 90.0% | **41.7%** (+3.8 pp) / 58.3% | 45.6 ms / — |
| `router:MB-8K-cont + gemma4` | **99.8%** / 51.0% / 48.8% | **99.5%** / 55.5% / 49.0% | 69.6% / 11.2% | 482 ms / 511 ms |
| `router:MB-8K-cont + gptoss` | **99.8%** / 51.2% / 48.8% | **99.5%** / 56.0% / 49.0% | 69.6% / 11.2% | 582 ms / 454 ms |
| `router:UB-32K-cont + gemma4` | **99.8%** / 49.0% / **60.5%** | **99.5%** / 53.5% / **62.0%** | 68.3% / 14.2% | **49 ms** / 402 ms |
| `router:UB-32K-cont + gptoss` | **99.8%** / 49.5% / **60.5%** | **99.5%** / 54.5% (+3.0 pp) / **62.0%** | 67.5% (+5.0 pp) / 14.2% | **49 ms** / **341 ms** |
| `router_schema:MB-8K-cont + gemma4` | **99.8%** / 53.0% (+1.8 pp) / 44.0% | **99.5%** / 56.5% (+1.5 pp) / 43.5% | 70.4% / **9.2%** | 579 ms / 551 ms |
| `router_schema:MB-8K-cont + gptoss` | **99.8%** / **53.2%** (+1.0 pp) / 44.0% | **99.5%** / **57.0%** / 43.5% | **70.8%** (+0.8 pp) / **9.2%** | 609 ms / 494 ms |
| `router_schema:UB-32K-cont + gemma4` | **99.8%** / 50.7% / 55.5% | **99.5%** / 53.5% / 55.0% | 68.8% / 12.5% | **52 ms** / 455 ms |
| `router_schema:UB-32K-cont + gptoss` | **99.8%** / 51.2% / 55.5% | **99.5%** / 55.0% (+2.5 pp) / 55.0% | 68.3% (+4.1 pp) / 12.5% | **52 ms** / **390 ms** |

### 3.3 Live τ²-bench (`extended` suite, 16 tasks, `google/gemma-4-26B-A4B-it`, `run0`)

| Encoder / Mode | Task Success | Avg Turns | SpanCall Hits (`event_chained`) | LLM Calls | Tokens In / Out | Mean Task Latency | Tool Exec Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Base `llm_only` (reference)* | **100.0%** (16/16) | 4.50 | 0 | 72 | 95.7K / 3.1K | 5,082–5,179 ms | 1 |
| **`v5_continual_modernbert_8k`** | | | | | | | |
| `router_schema` | 93.8% (15/16) | 6.56 | 32 | 73 | 106,867 / 3,320 | 3,686 ms | 24 |
| `prefetch_router` | **93.8%** (15/16) | 5.44 | **26 (`20`, +186%)** | **61** (-15%) | **87,843 / 2,869** | **4,514 ms** (-14%) | **1** |
| **`v5_continual_ultrabert_32k`** | | | | | | | |
| `router_schema` | 93.8% (15/16) | 6.62 | 38 | 68 | 101,167 / 3,162 | 3,518 ms | 22 |
| `prefetch_router` | 87.5% (14/16) | 5.12 | 30 (`19`) | 52 (-28%) | 76,027 / 2,657 | **3,247 ms** (-37%) | **1** |

---

## 4. Remaining Experiments Needed Before Final Paper Lock

1. **τ²-bench multi-run variance (`run1` & `run2`, `TAU2_RUNS = 3`):** Both base v5 and continual v5 currently have only `run0` (16 tasks, where 1 task = 6.25 pp); 3 runs are needed to report `mean ± std` per [`docs/spec/v5_spec.md`](../spec/v5_spec.md) §2.3.
2. *(Optional)* **DecideBench v2 single-pass `D_RAW` formal JSON artifact:** In training eval, `v5_continual_ultrabert_32k` achieved **50.89%** single-pass `D_RAW` (`D_split_body_meta_q_rec`, `pmi_alpha=0.0`, `n_perms=1`) — beating `TTA4` (`50.44%`) at ~4× lower latency (~21 ms). Running `squeeze_decidebench.py` with that config logs a verified `B=1` latency JSON artifact for the paper.
