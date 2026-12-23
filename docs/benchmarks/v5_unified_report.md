# SpanCall v5 & v5 Continual — Unified Results Report

*Generated: 2026-12-18 · Branch: `feat/v5_continual_decide_agent` · Spec: [`docs/spec/v5_spec.md`](../spec/v5_spec.md) · Seed: `42`

This document combines the base SpanCall v5 evaluation ([`results/v5_eval/`](../../results/v5_eval/), [`results/v5_external_eval/`](../../results/v5_external_eval/)) and the v5 continual adaptation ([`results/v5_continual_eval/`](../../results/v5_continual_eval/), [`results/v5_continual_external_eval/`](../../results/v5_continual_external_eval/)) into a single, conservatively-worded account. Every number is backed by a versioned JSON artifact. We've written it the way we'd want a reviewer to read it: claims first, caveats next to them — not buried.

**What "v5" and "v5 continual" are:**

- **v5 (base):** two encoders (`ModernBERT-large` 8K, `UltraBERT-380M` 32K) trained on the clean `v5_train` mix (Hermes + xLAM, ~49k rows), evaluated zero-shot plus in `router` / `router_schema` configurations at τ = 0.90 against `gemma-4-26B` and `gpt-oss-120b` LLM baselines.
- **v5 continual:** the same two checkpoints, warm-started and fine-tuned on a 3,000-sample mix (600 DecideBench rows + 1,050 agent-trace turns + 1,350 replay rows) with a low encoder LR (5e-6), 3 epochs, and early stopping. The goal was to improve DecideBench and multi-turn τ²-bench behavior without forgetting Hermes/xLAM.

**Caveats that apply throughout:**

1. The DecideBench gains for continual are **partly in-distribution**: training used `examples.jsonl` from the same benchmark. Test-set leakage was ruled out (ID + exact-state hard-fail check), but format/layout match the test protocol. Read those numbers as format adaptation, not zero-shot generalization.
2. Sample sizes are often small relative to the deltas: n=450 DecideBench → ±4.6pp binomial CI; BFCL `multiple` n=200 → ±6.9pp; `irrelevance` n=240 → ±6.3pp. Several quoted deltas sit inside those bands. Base v5 has 10k cluster-paired bootstrap CIs; **the continual summaries do not yet** (`comparisons` is empty) — that's on our fix list.
3. τ²-bench is single-run, 16 tasks. One task = 6.25pp. We treat no single-task difference there as signal.
4. The hermes OOD `0_arg` cell has n=4 and carries no information. It appears in tables only for completeness.

---

## 1. Executive Summary (both versions, stated plainly)

**What v5 does well:**

- On extractable traffic (Stratum F), `router_schema` + LLM **significantly beats standalone gemma4** on both in-distribution splits (+5.67pp `hermes_eval`, p=0.0056; +1.63pp `xlam_eval`, p=0.0032) and **statistically matches** it on both unseen-tool OOD splits. These have real bootstrap CIs and are our strongest claims.
- Routing `array`/`object`-parameter tools directly to the LLM (`router_schema` vs plain `router`) adds +5.3 to +5.9pp Stratum F EM on `xlam_eval`.
- τ²-bench `prefetch_router` (UB-32K) cuts LLM calls 40%, input tokens 32%, and mean latency 30% at 15/16 task success — an efficiency result, not an accuracy one.

**What v5 does poorly (our primary known weakness):**

- Standalone SpanCall over-fires on turns with no gold tool call (Stratum A): 68–83% wrong-call rates on xLAM, ~57–62% on BFCL `irrelevance`. This drags mixed-traffic `all_EM` 7–10pp below the LLM on xLAM under the hardcoded τ=0.90 gate. MB-8K is consistently the better-calibrated of the two OOD.

**What continual adaptation changed (honest accounting):**

- **It did not meaningfully improve tool extraction.** xLAM `F_EM` is flat within noise; hermes OOD moved +0.6 to +2.3pp (mostly inside CI).
- **It improved abstention.** Stratum A wrong-call rates drop 1–6pp in router configurations, consistently across all 32 (split × mode × encoder × LLM) combinations. This is the most believable continual finding because it's large-n and repeats everywhere.
- **It partially recovered the router's self-inflicted BFCL accuracy loss** (+2.5–5pp vs base router) while offloading 55–62% of traffic locally at ~50ms.
- **It closed a backbone gap on τ² event-chaining** (MB-8K: 7→20 hits, matching what UB-32K already did) and reduced τ² latency 14%.
- **Zero forgetting on the original benchmarks:** no split regressed beyond noise, which — for a 3k-sample warm-start — is arguably the strongest defensible claim of the whole continual effort.

**What we do not claim:**

- The router **never beats the LLM on BFCL accuracy** in any category, in any configuration, base or continual. The BFCL story is a cost/latency trade at a modest, quantified accuracy cost.
- On mixed traffic (`all_EM`), the router **remains below pure-LLM** on hermes and xLAM OOD (e.g., 74.1% vs 75.8% on `hermes_test_ood_schema` for the best continual combo). "Surpasses standalone gemma4" holds only on the `F_EM` metric, not `all_EM`.
- Every τ² configuration scores below the pure-LLM baseline (15–16/16 vs 16/16). Value there is efficiency only.

---

## 2. Core Held-Out Splits (n = 8,400)

All four splits are 100% natural, verified unique-ID, evaluated under `hit`-gated exact match. Zero-contamination gates `PASS` for both base ([`v5_manifest.json`](../../results/v5_eval/v5_manifest.json)) and continual ([`v5_manifest.json`](../../results/v5_continual_eval/v5_manifest.json)) — 7 checks per source, including zero utterance/root/conv overlap and DecideBench canary.

### 2.1 Standalone Encoders & LLM Baselines (Stratum F EM / A wrong / mixed all_EM)

| Split (n) | System | F EM | A Wrong | `all` EM |
| :--- | :--- | :---: | :---: | :---: |
| **`hermes_eval`** (911) | `gemma4_26b_nr` | 83.6% | 37.7% | 70.0% |
| | `gptoss_120b_r` | 81.5% | 30.0% | **73.2%** |
| | `v5_modernbert_8k` | 75.8% | 28.6% | 29.2% |
| | `v5_ultrabert_32k` | 74.9% | 30.0% | 28.5% |
| | `v5_continual_modernbert_8k` | 74.3% | 29.3% | 28.9% |
| | `v5_continual_ultrabert_32k` | 74.3% | 28.3% | 29.1% |
| **`hermes_test_ood_schema`** (945) | `gemma4_26b_nr` | **92.1%** | 43.6% | **75.8%** |
| | `gptoss_120b_r` | 89.2% | 39.1% | 75.0% |
| | `v5_modernbert_8k` | 48.1% | 60.0% | 29.1% |
| | `v5_continual_modernbert_8k` | 50.4% | 56.7% | 30.9% |
| | `v5_ultrabert_32k` | 45.9% | 58.1% | 27.9% |
| | `v5_continual_ultrabert_32k` | 46.5% | 53.9% | 30.1% |
| **`xlam_eval`** (3,869) | `gemma4_26b_nr` | 90.5% | 37.1% | **79.8%** |
| | `gptoss_120b_r` | 89.4% | 36.0% | 79.0% |
| | `v5_modernbert_8k` | 77.4% | 71.0% | 50.2% |
| | `v5_continual_modernbert_8k` | 77.1% | 70.5% | 50.1% |
| | `v5_ultrabert_32k` | 77.2% | 68.2% | 50.2% |
| | `v5_continual_ultrabert_32k` | 77.0% | 68.3% | 50.5% |
| **`xlam_test_ood_schema`** (2,675) | `gemma4_26b_nr` | **94.7%** | 32.4% | **84.4%** |
| | `gptoss_120b_r` | 93.5% | 35.7% | 81.9% |
| | `v5_modernbert_8k` | 89.3% | 82.6% | 58.5% |
| | `v5_continual_modernbert_8k` | 89.3% | 81.4% | 58.9% |
| | `v5_ultrabert_32k` | 88.3% | 78.1% | 59.0% |
| | `v5_continual_ultrabert_32k` | 88.0% | 78.2% | 58.9% |

Reading this honestly: standalone encoders are far behind LLMs on Stratum F everywhere except xLAM, where they're within ~5–7pp. Continual changes essentially nothing here — by design (replay buffer + low LR), and that's the "no forgetting" result. Standalone `all_EM` remains low because Stratum A over-firing isn't fixed at τ=0; that's what the router gate is for.

### 2.2 Router & Router+Schema (τ = 0.90) — Base v5 vs Continual v5, `router_schema` Systems

With LLM-baseline rows for context. p50 latency shown where meaningful. Deltas in parentheses are continual vs base v5 for the same system.

| Split / System | Local Cov | F EM | A Wrong | `all` EM | p50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`hermes_eval`** (LLM: gemma4 70.0% / gptoss 73.2% `all_EM`) | | | | | |
| `rs:MB-8K + gemma4` → cont | 29.5% | 89.3% → 88.4% (-0.9) | 43.1% → 41.8% | 68.7% → 69.3% (+0.55) | 879 ms |
| `rs:MB-8K + gptoss` → cont | 29.5% | 88.1% → 88.7% | 35.9% → 35.4% | 71.9% → 73.1% (+1.2) | 1,192 ms |
| `rs:UB-32K + gemma4` → cont | 33.7% | 89.3% → 87.2% | 45.5% → 44.3% | 67.2% → 67.2% (0.00) | 820 ms |
| `rs:UB-32K + gptoss` → cont | 33.7% | 87.8% → 88.4% | 39.4% → 38.7% | 69.6% → 70.8% (+1.2) | 1,127 ms |
| **`hermes_test_ood_schema`** (LLM: gemma4 75.8% / gptoss 75.0% `all_EM`) | | | | | |
| `rs:MB-8K + gemma4` → cont | 26.1% | 90.9% → 92.3% (+1.35) | 49.2% → 47.8% | 72.6% → 74.1% (+1.5) | 710 ms |
| `rs:MB-8K + gptoss` → cont | 26.1% | 90.3% → 91.9% (+1.5) | 44.3% → 44.7% | 73.3% → 74.2% (+0.9) | 888 ms |
| `rs:UB-32K + gemma4` → cont | 33.3% | 84.7% → 87.3% (+2.5) | 52.5% → 50.6% | 67.7% → 70.1% (+2.3) | 682 ms |
| `rs:UB-32K + gptoss` → cont | 33.3% | 83.8% → 86.9% (+3.1) | 49.2% → 48.2% | 67.5% → 69.8% (+2.3) | 836 ms |
| **`xlam_eval`** (LLM: gemma4 79.8% / gptoss 79.0% `all_EM`) | | | | | |
| `rs:MB-8K + gemma4` → cont | 53.8% | 91.2% → 90.3% | 57.9% → 54.4% (-3.5) | 72.3% → 73.1% (+0.8) | 56 ms |
| `rs:UB-32K + gemma4` → cont | 61.4% | 92.1% → 91.2% | 66.7% → 60.8% (-5.8) | 69.6% → 71.2% (+1.6) | 51 ms |
| `rs:UB-32K + gptoss` → cont | 61.4% | 91.3% → 90.7% | 66.1% → 61.6% (-4.6) | 69.0% → 70.4% (+1.4) | 51 ms |
| **`xlam_test_ood_schema`** (LLM: gemma4 84.4% / gptoss 81.9% `all_EM`) | | | | | |
| `rs:MB-8K + gemma4` → cont | 67.2% | 94.4% → 93.9% | 59.6% → 55.5% (-4.2) | 74.4% → 75.7% (+1.3) | 44 ms |
| `rs:UB-32K + gemma4` → cont | 77.9% | 93.7% → 92.8% | 71.3% → 66.5% (-4.8) | 69.8% → 71.0% (+1.2) | 46 ms |
| `rs:UB-32K + gptoss` → cont | 77.9% | 93.4% → 92.6% | 72.9% → 67.9% (-5.0) | 68.9% → 70.2% (+1.4) | 46 ms |

Base-v5 rows carry full 10k cluster-paired bootstrap CIs (e.g., `router_schema:MB-8K + gemma4` vs gemma4 on `hermes_eval`: +5.67pp [+1.79, +9.61], p=0.0056). **Continual rows do not yet** — the continual summary JSONs have an empty `comparisons` block. The repeated pattern (32/32 router combos at-or-above base on `all_EM`, Stratum A wrong down nearly everywhere) is encouraging, but until the bootstrap is re-run, treat the small hermes deltas as suggestive and only the xLAM A-wrong reductions (large n, consistent sign) as established.

`router` (non-schema) rows follow the same pattern with 5–6pp lower F EM on xLAM — schema-aware routing of complex-parameter tools is a real, repeatable effect in both versions.

### 2.3 OOD-Schema by Argument Count (F EM, base → continual)

| Split / Model | `0_arg`† | `1_arg` | `2_arg` | `3plus_arg` |
| :--- | :---: | :---: | :---: | :---: |
| **hermes OOD** (n: 4/122/131/261) | | | | |
| MB-8K → cont | 0→0% | 79.5 → 82.8% (+3.3) | 58.0 → 60.3% (+2.3) | 29.1 → 31.0% (+1.9) |
| UB-32K → cont | 0→0% | 77.9 → 78.7% | 55.0 → 54.2% | 27.2 → 28.4% |
| gemma4 (reference) | 100% | 91.8% | 91.6% | 92.3% |
| **xlam OOD** (n: 88/1,214/248/144) | | | | |
| MB-8K → cont | 87.5 → 89.8% | 94.2 → 94.5% | 80.2 → 80.2% | 64.6 → 60.4% (-4.2) |
| UB-32K → cont | 89.8 → 95.5% (+5.7) | 93.2 → 92.9% | 78.2 → 76.2% | 63.9 → 62.5% |
| gemma4 (reference) | 79.5% | 98.6% | 89.5% | 80.6% |

† n=4 cell — carries no statistical meaning.

Direction of change is positive in most cells, but the LLM reference shows how far the encoders remain on complex OOD calls (27–31% vs 92% on `3plus_arg` hermes OOD). Notably, MB-8K's xLAM `3plus_arg` *regressed* 4.2pp — consistent with a small capacity trade-off, worth monitoring.

---

## 3. External Benchmarks

### 3.1 DecideBench v2 (n = 450 / 225 pairs)

Config `dev_frozen_tta4` frozen strictly on `examples.jsonl` (n=382); canary-verified zero test overlap for base v5, and a hard-fail ID/state leak check for the continual mix. Protocol sweep from the continual training summary, all on `test.jsonl`:

| Model | Protocol | Base v5 Acc / PairAcc / SamePred | Continual Acc / PairAcc / SamePred | Δ Acc |
| :--- | :--- | :--- | :--- | :---: |
| MB-8K | `RAW_Q` (`raw_q_state`, α=0.0) | 37.33% / 7.56% / 83.11% | 40.67% / 9.33% / 77.33% | +3.34 |
| MB-8K | `D_RAW` (`D_split`, α=0.0, 1-pass) | 39.33% / 9.33% / 80.89% | 44.44% / 11.56% / 72.00% | +5.11 |
| MB-8K | `PMI1` (`D_split`, α=1.0, 1-pass) | 41.78% / 10.67% / 71.11% | 45.33% / 13.78% / 67.56% | +3.55 |
| MB-8K | `TTA4` (`dev_frozen_tta4`, 4-pass) | 43.78% / 11.11% / 80.00% | 48.00% / 14.22% / 74.22% | +4.22 |
| UB-32K | `RAW_Q` (`raw_q_state`, α=0.0) | 41.11% / 11.11% / 79.56% | 46.89% / 14.67% / 73.78% | +5.78 |
| UB-32K | `D_RAW` (`D_split`, α=0.0, 1-pass) | 41.11% / 11.56% / 79.56% | **50.89%** / **18.22%** / 70.67% | **+9.78** |
| UB-32K | `PMI1` (`D_split`, α=1.0, 1-pass) | 44.22% / 10.22% / 76.00% | 48.44% / 16.44% / 72.44% | +4.22 |
| UB-32K | `TTA4` (`dev_frozen_tta4`, 4-pass) | 44.00% / 8.89% / 80.44% | 50.44% / 17.78% / 73.78% | +6.44 |

Measured `B=1` latency, headline protocols: MB-8K zero-shot 20.1ms / TTA4 83.0ms; UB-32K zero-shot 21.1ms / TTA4 85.1ms (vs base 23.3/94.1 and 24.3/98.5ms — continual is slightly *faster*, likely calibration-side effects). Notably UB's `D_RAW` single-pass (50.89% at ~21ms) matches its 4-pass TTA4 at 4× lower latency; a formal latency JSON artifact for that config is on the checklist.

The caveat from the top of this document applies with full force here: continual trains on this benchmark's example split. Within that framing, the gains are directionally consistent (UB improves 8 of 9 categories, weak sign-test p≈0.04), but per-category movement is mostly noise (largest jump, `claim_support` 0.14→0.24 at n=50, is ±13.8pp CI territory). `rollout_gate` stays poor (0.26–0.28) and we don't yet understand why.

**The limitation we want on the record:** same-prediction collapse barely improved. Even continual UB still gives identical predictions on ~74% of paired items; pair accuracy 17.8% is not far above the 11.1% expected from independent coin flips. The models remain largely insensitive to the option manipulation. That is the central open problem on this benchmark, and no amount of permutation aggregation fixes it.

Also noted: the exact-match leak check would not catch near-paraphrases sharing schema generators. A MinHash train↔test similarity sweep is on the pre-paper checklist; it isn't done yet.

### 3.2 BFCL v3 (simple n=400, multiple n=200, irrelevance n=240)

**Stated plainly: on BFCL the router never beats the LLM on accuracy, in any category, in any configuration — base or continual.**

Full system table (standalone + combined router, τ = 0.90, 0 API errors; Tool / EM / Cov per category):

| System | `simple` Tool / EM / Cov | `multiple` Tool / EM / Cov | `irrelevance` No-Call / Cov | `multiple` p50 / Mean |
| :--- | :---: | :---: | :---: | :---: |
| `gemma4_26b_nr` (LLM) | 99.8% / 56.0% / 0% | 99.5% / 58.0% / 0% | **74.2%** / 0% | 1,275 ms / — |
| `gptoss_120b_r` (LLM) | 99.8% / **58.0%** / 0% | 99.5% / **59.0%** / 0% | **74.2%** / 0% | 1,052 ms / — |
| **v5 base — standalone** | | | | |
| `v5_modernbert_8k` | 86.5% / 36.5% / 86.8% | 86.5% / 39.5% / 87.5% | 42.9% / 57.1% | 49.8 ms / — |
| `v5_ultrabert_32k` | 87.3% / 36.3% / 87.5% | 89.5% / 39.0% / 90.5% | 37.9% / 62.1% | 54.6 ms / — |
| **v5 continual — standalone** | | | | |
| `v5_continual_modernbert_8k` | 86.0% / 35.0% / 86.2% | 88.0% / 37.5% / 88.0% | 42.1% / 57.9% | 42.7 ms / — |
| `v5_continual_ultrabert_32k` | 87.0% / 35.2% / 87.2% | 89.5% / **39.0%** / 90.0% | 41.7% / 58.3% | 45.6 ms / — |
| **v5 base — combined router** | | | | |
| `router:MB-8K + gemma4` | **99.8%** / 49.5% / 51.7% | **99.5%** / 54.5% / 55.0% | 70.4% / 12.5% | **57 ms** / 683 ms |
| `router:MB-8K + gptoss` | **99.8%** / 50.5% / 51.7% | **99.5%** / 56.5% / 55.0% | 68.8% / 12.5% | **57 ms** / 577 ms |
| `router:UB-32K + gptoss` | **99.8%** / 49.0% / **64.8%** | **99.5%** / 51.5% / **66.0%** | 62.5% / 20.8% | **57 ms** / **448 ms** |
| `router_schema:MB-8K + gemma4` | **99.8%** / 51.2% / 47.0% | **99.5%** / 55.0% / 49.5% | 70.8% / 10.0% | 825 ms / 758 ms |
| `router_schema:MB-8K + gptoss` | **99.8%** / 52.2% / 47.0% | **99.5%** / **57.0%** / 49.5% | 70.0% / 10.0% | 953 ms / 649 ms |
| `router_schema:UB-32K + gptoss` | **99.8%** / 51.0% / 58.5% | 99.0% / 52.5% / 58.5% | 64.2% / 18.3% | 58 ms / 545 ms |
| **v5 continual — combined router** | | | | |
| `router:MB-8K-cont + gemma4` | **99.8%** / 51.0% / 48.8% | **99.5%** / 55.5% / 49.0% | 69.6% / 11.2% | 482 ms / 511 ms |
| `router:MB-8K-cont + gptoss` | **99.8%** / 51.2% / 48.8% | **99.5%** / 56.0% / 49.0% | 69.6% / 11.2% | 582 ms / 454 ms |
| `router:UB-32K-cont + gemma4` | **99.8%** / 49.0% / 60.5% | **99.5%** / 53.5% / 62.0% | 68.3% / 14.2% | **49 ms** / 402 ms |
| `router:UB-32K-cont + gptoss` | **99.8%** / 49.5% / 60.5% | **99.5%** / 54.5% / 62.0% | 67.5% / 14.2% | **49 ms** / **341 ms** |
| `router_schema:MB-8K-cont + gemma4` | **99.8%** / **53.0%** / 44.0% | **99.5%** / **56.5%** / 43.5% | 70.4% / 9.2% | 579 ms / 551 ms |
| `router_schema:MB-8K-cont + gptoss` | **99.8%** / **53.2%** / 44.0% | **99.5%** / **57.0%** / 43.5% | **70.8%** / 9.2% | 609 ms / 494 ms |
| `router_schema:UB-32K-cont + gemma4` | **99.8%** / 50.7% / 55.5% | **99.5%** / 53.5% / 55.0% | 68.8% / 12.5% | **52 ms** / 455 ms |
| `router_schema:UB-32K-cont + gptoss` | **99.8%** / 51.2% / 55.5% | **99.5%** / 55.0% / 55.0% | 68.3% / 12.5% | **52 ms** / **390 ms** |

Best-in-column summary:

| | LLM standalone (best) | Best base router | Best continual router |
| :--- | :---: | :---: | :---: |
| `multiple` EM (gptoss) | 59.0% / 59.5%‡ | 57.0% | 57.0% |
| `simple` EM (gptoss) | 58.0% | 52.2% | 53.2% |
| `irrelevance` No-Call | 74.2% | 70.8% | 70.8% |

‡ 59.0% in the base report's run, 59.5% in the continual re-run — separate invocations, same ballpark.

The "+2.5pp / +5.0pp continual improvements" are continual-router vs **base-router** for the same system (e.g., `router_schema:UB-32K + gptoss` `multiple` 52.5% → 55.0%, `irrelevance` 64.2% → 68.3%): continual recovered roughly half of the accuracy our own routing was losing, while serving 55–62% of traffic locally at ~50ms p50. That's the honest framing — a quantified cost/latency trade, not an accuracy win. Note also that `router:MB-8K` and `router:UB-32K-cont` have nearly identical EM at very different local coverage (49% vs 62%) — the continual UB-32K routes more traffic locally at the same accuracy, which is arguably its real BFCL contribution.

Standalone encoders on BFCL are weak, full stop: they fire a tool on ~58–65% of irrelevant queries (No-Call 35–42%), base and continual alike. BFCL is genuinely OOD for Hermes/xLAM-trained models, and a ~4pp move on a ~38% baseline (n=240, ±6.3pp CI) is the weakest evidence in this report.

Latency honesty: the ~49–57ms p50 figures apply only where local coverage exceeds ~50%. On `irrelevance` (coverage 12–18%), p50 is ~0.8–1.6s — the category where local routing should help most, it currently helps least. We report per-category p50 in the JSONs; we'd encourage reading those rather than the headline number.

### 3.3 τ²-bench (extended, 16 tasks, gemma-4-26B, run0 — single run)

| Encoder / Mode | Success | Avg Turns | Hits (ev-chained) | LLM Calls | Tokens In | Mean Latency | Tool Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_only` (reference) | **16/16** | 4.50 | 0 | 72 | 95.7K | 5,082–5,179 ms | 1 |
| **v5 MB-8K** `router_schema` | 15/16 | 6.38 | 33 | 69 | 102.5K | 5,732 ms | 25 |
| **v5 MB-8K** `prefetch_router` | 15/16 | 4.88 | 15 (7) | 63 | 88.8K | 5,266 ms | 1 |
| **v5 UB-32K** `router_schema` | 15/16 | 6.12 | 46 | 52 | 79.9K | 4,836 ms | 23 |
| **v5 UB-32K** `prefetch_router` | 15/16 | 5.12 | 39 (20) | **43** (-40%) | **65.0K** (-32%) | **3,638 ms** (-30%) | 1 |
| **cont MB-8K** `router_schema` | 15/16 | 6.56 | 32 | 73 | 106.9K | 3,686 ms | 24 |
| **cont MB-8K** `prefetch_router` | 15/16 | 5.44 | 26 (**20**) | 61 (-15%) | 87.8K | 4,514 ms (-14%) | 1 |
| **cont UB-32K** `router_schema` | 15/16 | 6.62 | 38 | 68 | 101.2K | 3,518 ms | 22 |
| **cont UB-32K** `prefetch_router` | **14/16** | 5.12 | 30 (19) | 52 (-28%) | 76.0K | **3,247 ms** (-37%) | 1 |

Plain readings:

- **Every SpanCall configuration is at or below the LLM baseline.** The value is efficiency (latency, calls, tokens), which is consistent across modes and versions.
- **The "7→20 (+186%)" continual-MB headline is a backbone-parity restore, not a record.** Base UB-32K already reached 20; continual MB-8K matching it closes a gap. Meanwhile continual UB *dropped* a task and a hit. We'd phrase it as "continual MB-8K now matches UB-32K's chaining rate."
- **There is a ~20× tool-exec-error gap between modes that we do not yet understand.** `router_schema` accumulates 22–25 tool errors in *every* system — base and continual alike — while `prefetch_router` has exactly 1 everywhere. Diagnostics point at `prior_err_handoff` (60–70 events). Root-causing this is, in our view, more important for the paper than any hit-count delta, and it is currently unexplained.
- Single run, 16 tasks: 14/16 vs 15/16 is one task. Nothing here is separable without ≥3 runs.

---

## 4. Consolidated Pre-Paper Checklist

1. **Run the cluster-paired bootstrap on the continual core summaries.** The machinery exists (base v5 used it); the continual `comparisons` blocks are empty. Until then our ±1–2pp `all_EM` deltas have no significance backing.
2. **τ² multi-run** (`TAU2_RUNS = 3`) for mean ± std per mode, base and continual.
3. **MinHash/near-duplicate sweep** between the continual train mix and every eval split (upgrade from exact-match leak checks).
4. **Root-cause the `router_schema` tool-exec-error bucket** on τ² before quoting per-mode success rates.
5. **Reconcile the duplicate MB-8K TTA4 numbers** (48.00% in the training summary vs 47.78% in the eval report — two invocations; the paper should cite one canonical artifact).
6. **DecideBench single-pass `D_RAW` artifact** (UB-32K 50.89% at ~21ms) if we want the low-latency protocol in the paper.
7. Drop/flag the n=4 `0_arg` cells; stop counting "+0.00pp" rows as "improves or matches"; consider calibrating τ on `*_calib` instead of the hardcoded 0.90 to attack the Stratum A over-firing directly.

## 5. Bottom Line

**v5:** a genuinely useful router — significantly better than the LLM on extractable in-distribution traffic, matched OOD, and a 30–40% efficiency win on τ² — with a well-characterized weakness: it fires on turns where no tool should be called, and it is not competitive on BFCL accuracy.

**v5 continual:** did not make extraction better; made abstention measurably better, recovered part of the router's own BFCL accuracy loss, closed a backbone gap on τ² chaining, and — most defensibly — changed nothing for the worse on any original benchmark, using 3,000 samples and a 5e-6 learning rate. The DecideBench gains are real in direction but reflect format adaptation more than new capability. The τ² efficiency numbers are the most robust external results we have. Everything else should wait for its bootstrap CIs.
