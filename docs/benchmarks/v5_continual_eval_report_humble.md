# SpanCall v5 Continual — Results (Conservative Read)

*Generated: 2026-12-18 · Branch: `feat/v5_continual_decide_agent` · Seed: `42`

This is a deliberately cautious companion to [`v5_continual_eval_report.md`](v5_continual_eval_report.md). Same numbers, same JSON artifacts — but stated with the caveats we'd want a reviewer to see up front rather than discover later.

## What we actually did

We fine-tuned the two published SpanCall v5 encoders on 3,000 samples: 600 DecideBench-formatted rows, 1,050 multi-hop agent-trace turns, and 1,350 replay rows from the original v5 training split. We then re-ran the v5 evaluation suite.

We want to be upfront about what that means:

- **The DecideBench gains are partly in-distribution.** We trained on `examples.jsonl` from the same benchmark we report on. The test set itself was never touched and is ID/state-leak-checked (hard-fail in [`build_v5_continual_mix.py`](../../scripts/data/build_v5_continual_mix.py)), but the format, layout (`D_split_body_meta_q_rec`), and schema generators are the same as at test time. So "+6.4pp on DecideBench" should be read as *adaptation to a trained format*, not as zero-shot generalization.
- **Most deltas are small relative to noise.** With n=450 on DecideBench, a 95% binomial CI is roughly ±4.6pp. On BFCL `multiple` (n=200) it's ±6.9pp. Several of the deltas we quote are inside those bands. Where we think something is real, we say why; where we don't, we say that too.
- **The τ²-bench numbers are single-run, 16 tasks.** One task = 6.25pp. We do not treat any single-task difference there as signal.

## 1. Core held-out splits (n = 8,400)

**The honest summary: extraction quality basically didn't move; abstention behavior improved a bit.**

Standalone `F_EM` on xLAM is flat within noise (77.4 → 77.1 MB-8K; 77.2 → 77.0 UB-32K). The hermes OOD gains for MB-8K (+2.3pp `F_EM` at n=945, CI ±4.3pp) are directionally consistent — 8 of 9 DecideBench categories also improve — but individually most cells are not statistically separable from zero.

What did move: Stratum A (no-tool turns) wrong-call rates, especially in the router configuration at τ=0.90 — e.g., −5.8pp on `xlam_eval` (UB-32K + gemma4) and −4.2pp on `xlam_test_ood_schema` (MB-8K + gemma4). We consider these the most believable standalone finding, because n is large (2,675–3,869) and the pattern repeats across all 32 router combinations. That said, we have **not yet re-run the cluster-paired bootstrap on the continual summaries** (`comparisons` is empty in the continual JSONs; the base v5 summaries have it). Until that's done, treat the ±1–2pp `all_EM` deltas as suggestive, not established.

**A correction to our own earlier framing:** `router_schema:MB-8K-cont + gemma4` "surpasses standalone gemma4" only on `F_EM` (92.3 vs 92.1). On the mixed `all_EM` metric the router is still behind the pure LLM (74.1% vs 75.8%). Base v5's own bootstrap shows `router_schema:UB+gptoss − gemma4` at **−8.3pp, p=0.0001** on `all_EM`. Continual training narrows that gap; it does not close it.

Also: the `0_arg` cell on hermes OOD has n=4. It's in the tables for completeness, but it means nothing and we won't cite it.

## 2. DecideBench v2 (n = 450)

Reported numbers reproduce exactly from the artifacts (UB-32K: 50.44% TTA4 / 46.89% zero-shot; MB-8K: 47.78% / 40.22%). Per-category, UB improves 8 of 9 categories in the raw protocol — which is itself weakly significant by sign test (p≈0.04) — but the biggest single jump (`claim_support`, 0.14→0.24, n=50) is entirely within noise. `rollout_gate` remains poor (0.26–0.28) and we don't currently understand why; it's a limitation, not a footnote.

Two things we want on the record:

- **Same-prediction collapse barely improved.** ~74% of paired items still get identical predictions; pair accuracy of 17.8% is not far off what independent coin flips would give (11.1%). The model remains largely insensitive to the option manipulation. We think this is the central open problem on this benchmark and we'd rather say so than lead with "+2× pair accuracy."
- **The leak check is exact-match only** (test IDs and exact state strings). It would not catch near-paraphrases from shared schema generators. Schema-disjoint dev splits (14/70 schemas held out) mitigate this, but a row-level similarity sweep (e.g., MinHash) between train and test would make the claim airtight. It's not done yet.

## 3. BFCL v3 (n = 840)

**The plain statement: on BFCL, the router never beats the LLM on accuracy, in any category, in any configuration.**

| | LLM standalone (best) | Best continual router | Δ |
| :--- | :---: | :---: | :---: |
| `multiple` EM (gptoss) | 59.5% | 57.0% | −2.5pp |
| `simple` EM (LLMs) | 57.5% | 53.2% | −4.3pp |
| `irrelevance` No-Call (gptoss) | 74.6% | 70.8% | −3.8pp |

The "+2.5pp" and "+5.0pp" improvements we report elsewhere are continual-router vs base-router — i.e., we recovered roughly half of the accuracy our own routing was losing, while serving 55–62% of traffic locally at ~50ms. That's a cost/latency trade at a modest accuracy cost, and that's how we'd ask for it to be characterized.

Standalone encoders on BFCL are weak, full stop: they fire a tool on ~65% of irrelevant queries (No-Call ~35–42%). BFCL is genuinely out-of-distribution for our Hermes/xLAM-trained models, and a ~4pp move on a 38% baseline (n=240, ±6.3pp CI) is the weakest evidence in this report.

On latency: the ~49ms p50 figures apply only to categories where local coverage exceeds 50%. On `irrelevance`, coverage is 12–18% and p50 is ~1.2s — i.e., exactly the category where local routing should help most, it currently helps least. We report p50 per category in the JSONs and would encourage reading those rather than the headline number.

## 4. τ²-bench (extended, 16 tasks, run0 — single run)

| System | router_schema | prefetch_router | event-chained hits | tool_exec_error (schema mode) |
| :--- | :---: | :---: | :---: | :---: |
| base MB-8K | 15/16 | 15/16 | 7 | 25 |
| cont MB-8K | 15/16 | 15/16 | 20 | 24 |
| base UB-32K | 15/16 | 15/16 | 20 | 23 |
| cont UB-32K | 15/16 | 14/16 | 19 | 22 |
| *llm_only* | *16/16* | — | — | *1* |

Things we think are worth saying plainly:

- **Every SpanCall configuration scores below the pure-LLM baseline.** The system's value here is efficiency (−14% mean latency, −15% LLM calls, −18% input tokens for cont MB-8K prefetch), not accuracy. One task difference (14/16 vs 15/16) is meaningless at this sample size.
- **The "+186% event-chained hits" headline is less impressive than it sounds.** Base UB-32K already reached 20; continual MB-8K reaching 20 closes a backbone gap rather than setting a new record. Meanwhile continual UB actually drops a task and a hit. We'd phrase it as: "continual MB-8K now matches UB-32K's chaining rate."
- **There's a 20× tool-exec-error gap between modes that we don't yet understand.** `router_schema` accumulates 22–25 tool errors in *every* system, base and continual alike, while `prefetch_router` has exactly 1 everywhere. The diagnostics point at `prior_err_handoff` (60–70 events). We think root-causing this matters more for the paper than any of the hit-count deltas, and it is currently unexplained.

## 5. What we'd want done before anyone trusts these numbers

1. **Run the cluster-paired bootstrap on the continual summaries.** The infrastructure exists (base v5 used it); the continual JSONs have an empty `comparisons` block. Without it, our ±1–2pp claims have no significance backing.
2. **τ² multi-run** (`TAU2_RUNS = 3`) for mean ± std. Already planned; not done.
3. **MinHash/near-duplicate sweep** between the continual train mix and every eval split, to upgrade the exact-match leak check.
4. **Reconcile the two MB-8K TTA4 numbers** (48.00% in the training summary vs 47.78% in the eval report — two eval invocations, but the paper should cite one canonical artifact).
5. **Root-cause the router_schema tool-exec-error bucket** on τ² before reporting per-mode success rates.
6. Drop or clearly flag the n=4 `0_arg` cells, and stop counting "+0.00pp" rows as "improves or matches."

## Bottom line

We didn't make the encoders meaningfully better at extracting tool calls. We made them somewhat less likely to fire on turns where no tool is called, we recovered part of the accuracy our own router was losing, and we kept everything from regressing on the original benchmarks — which, for a 3,000-sample warm-start with LR 5e-6, is arguably the strongest defensible claim. The DecideBench gains are real in direction but reflect format adaptation more than general capability. The τ² efficiency numbers are the most robust external result. Everything else deserves the bootstrap CIs before it goes in the paper.
