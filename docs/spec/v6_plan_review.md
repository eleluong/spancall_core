# Review — `docs/spec/v6_plan.html` (SpanCall v6 Accuracy-Maximization Plan)

**Reviewer:** code review (two rounds)
**Date:** 2026-12-31
**Scope:** every claim in the plan that references the codebase, configs, or benchmark reports was checked against source. Line numbers refer to `docs/spec/v6_plan.html`.

---

## Verdict

The plan is well structured and honest about uncertainty. Its evidence base is real: the §1 numbers match `docs/benchmarks/*`, the levers map to existing code (`shuffle_f`, `swap_f`, `abstention_a`, `distractor_f`, `ambiguous_a`, `call_tool_targets`, `spancall/data/align.py`, `write_v5_manifest`, `verify_paper_claims.py`), and the staged S0→S4 protocol with single-factor ablations is the right shape.

It is **not yet executable as written**, because:

1. Three baseline facts are wrong and propagate into S1/S2 (τ=0.90, `layer_decay = 0.85`, batch size 8).
2. Two levers are built on augmentation semantics that do not do what the plan says (`swap_f` for L5, `distractor_f` for L3).
3. The "unchanged evaluation contract" cannot carry the synthetic provenance §4 requires.
4. The S2 ablation set is not orthogonal (R6 subsumes R1/R2/R5), and the recipe bakes in two unannounced new variables.
5. Most gates are unquantified and there is no owner, compute estimate, or stopping rule.

Fixing these is mostly editing, not redesign.

---

## 1. What checks out (verified)

| Plan claim | Where verified |
|---|---|
| 95.2% → 85.7% Hermes ID → OOD tool accuracy (ModernBERT) | `docs/benchmarks/v5_eval_report.md` (UltraBERT is 92.5 → 84.4) |
| 68–83% wrong-call on xLAM Stratum A | `docs/benchmarks/v5_eval_report.md` |
| 79.5 → 29.1% Hermes OOD `1_arg` → `3plus_arg` | `docs/benchmarks/v5_eval_report.md` |
| +9.8 pp DecideBench (UB-32K) from ≤3K continual mix | `docs/benchmarks/v5_continual_training_summary.md` |
| Stratum A wrong-call 51.0 → 43.4% | same report (measured on `xlam_calib`, not an eval split) |
| Resolver gates on `hit` via `joint_margin` / `min_confidence` / `min_posterior`; `confidence` capped at 0.903 precision | `spancall/lean/resolver/core.py` (W2 comments), `finalize.py` |
| `res.features` / `accept_score` exist and are logged | `spancall/infer/base.py`, `spancall/agent/router.py` |
| Augmentations `shuffle_f`, `swap_f`, `distractor_f`, `ambiguous_a`, `abstention_a` exist | `spancall/data/augment.py`, `spancall/data/mix.py` |
| Multi-call supervision `call_tool_targets` exists | `spancall/lean/loss.py`, `spancall/lean/tensorize/core.py` |
| `router_schema` offloads `array`/`object` tools (`complex_schema`) | `spancall/sdk/router/core.py` |
| Aligner, manifest writer, claim verifier exist | `spancall/data/align.py`, `spancall/data/contamination.py::write_v5_manifest`, `scripts/eval/verify_paper_claims.py` |
| Recipe hyperparameters (lr 5e-6 / 2e-5, label smoothing 0.05, λ_ptr 1.5, λ_tool 1.0, focal γ 1.0, `init_from`) | `configs/v5_continual_modernbert_8k.yaml` |
| Proven continual mix: 600 DecideBench + 1,050 agent + 1,350 replay | config header; `scripts/data/build_v5_continual_mix.py` |

---

## 2. Blocking factual errors

### 2.1 The "single hand-set τ=0.90" baseline does not exist — and S1's gate compares against it

- **Plan:** L1 "Replaces the single hand-set τ=0.90" (line 157); S1 gate "Beats fixed τ=0.90 at matched coverage" (line 378).
- **Reality:** the only `CALIB_TAU = 0.90` in the repo is a hardcoded constant in `scripts/notebooks/build_v5_table1_full_eval_notebook.py:166`. Real thresholds are calib-tuned per checkpoint (`tau_acc_opt`), with fallbacks `modernbert 0.94 / ultrabert 0.997` for the base models and `0.92 / 0.97` for continual eval (`build_v5_b1_calibration_notebook.py`, `build_v5_continual_eval_notebook.py`, Rust eval).
- **Also:** the plan's own locked decision (line 52) says "`calib`-tuned gates", so the document contradicts itself.
- **Fix:** restate S1 as "beats the calib-frozen per-backbone `tau_acc_opt` at matched coverage, refit only on inner CV folds of `calib`".

### 2.2 L1 replaces an unidentified gate, and it is a router code change

- Searching `spancall/` for `CALIB_TAU` / `tau_acc_opt` returns **nothing**. The SDK router (`spancall/sdk/router/core.py`) reads `min_joint_margin` from policy and `res.hit` from the resolver; it has **no confidence-threshold gate**. The `confidence >= CALIB_TAU` decision exists only inside the Table-1 eval notebook (line 431) as an offline simulation.
- Therefore a learned accept gate has **no production insertion point today**: it needs a new policy field, a new router code path, feature computation at serving time, and export + Rust/CT2/Candle parity coverage of that path.
- The plan lists two different targets for L1: "Stratum A wrong-call" (resolver `hit` gate, standalone) and "router coverage vs precision" (router confidence gate). It must name which gate(s) L1 replaces.
- "Zero inference cost" (line 110) and "same heads, so export and parity fixtures stay valid" (line 50) are both false for L1 as specified.
- **Also:** `accept_score` is `overall_conf` = mean per-parameter confidence (`finalize.py`), i.e. collinear with `confidence`; `res.features` holds latency/diagnostic fields, not the "min span prob / entity class / #tools / #params" predictors L1 lists. Those need new aggregation code.

### 2.3 `layer_decay = 0.85 (existing LLRD)` — LLRD is disabled today

- Every config sets `layerwise_decay: 1.0` (`configs/v5_continual_modernbert_8k.yaml:40`, same in all v4/v5 configs). The trainer does read it (`spancall/lean/trainer/core.py:114`, per-layer groups in `optim.py`), so 0.85 would materially change every encoder update.
- Presenting it as "existing" hides a new variable that breaks "change one thing per run" (line 346).
- **Fix:** keep `layerwise_decay: 1.0` as the S2 baseline; if LLRD is wanted, make it an explicit factor with its own gate.

### 2.4 Batch size is 4, not 8

- `batch_size: 4`, `effective_batch_size: 32` via `gradient_accumulation_steps: 8` (`configs/v5_continual_modernbert_8k.yaml:41,61`). Accumulation yields no in-batch negatives.
- Lines 165 (L9) and 404 (C3) say "about 8". The real number strengthens the plan's own conclusion (prefer constructed hard negatives) — state it correctly.

### 2.5 Replay share cut from the proven 45% to 35% while adding negatives

- Proven continual mix: 1,350 / 3,000 = **45%** replay, **0%** hard negatives.
- Figure 3 (line 359): **35%** replay + **25%** hard negatives + 10% twins + 10% pairs, captioned "replay-heavy".
- That is two simultaneous changes relative to the run whose +9.8 pp v6 must beat, and it contradicts the plan's own anti-forgetting rationale.
- **Fix:** make the S2 base mix the proven 45% mix, or add an explicit "R0: mix only, no lever" control run.

### 2.6 The `<|none|>` correction is a half-truth

- Line 87: "The v5 template deliberately omits `<|none|>`."
- Only the single-tool `build_input` omits it (`span_template/template.py`, `spancall/data/align.py`). The packed multi-tool `build_input_multi` includes `<|none|>`, and that is the grammar used in training and inference (`pack_tools: 6`).
- B2's drop rationale ("changes the template; breaks parity") can still stand, but the stated premise cannot.

---

## 3. Lever mechanics that do not hold

### 3.1 L5: `swap_f` is not an invariance twin

- `spancall/data/augment.py` documents `swap_f` as swapping two same-typed entity mentions **in the utterance and their gold values** — it produces a *different gold call*.
- Only `shuffle_f` (order permutation with re-aligned offsets) is a true label-preserving view.
- A symmetric KL between a row and its `swap_f` twin "after un-permuting" would pull the model toward contradicting labels.
- **Fix:** restrict the invariance term to `shuffle_f`; treat `swap_f` as an equivariance pair (predict the swapped target) or drop it from L5.
- Also: twin pairing requires both rows in the same micro-batch; with `batch_size: 4` the current sampler/tensorizer does not guarantee that. L5 needs a sampler change, not "no new data" alone.

### 3.2 L3: `distractor_f` rows are still callable

- Per `augment.py`, `distractor_f` injects irrelevant `recent_context` rows and the sample **stays Stratum F**. Only `ambiguous_a` (and `adversarial_r7`) are true abstain targets.
- Training `distractor_f` rows as "must abstain" would inject false negatives into the accept-gate objective — the exact risk the plan flags.
- **Fix:** separate "robust-to-distractor positive" (`distractor_f`) from "must-abstain negative" (`ambiguous_a`, drop-gold-tool) in the L3 data spec.

### 3.3 L4 premise is asserted, not measured

- "v5 fits train, so train errors are scarce" (line 160). S0 should report the actual train error rate; if it is not near zero, plain out-of-fold error mining is cheaper than flip-mining.

### 3.4 L7 cross-backbone distillation is under-specified

- ModernBERT-large (8K, standard tokenizer) and UltraBERT-380M (32K, `trust_remote_code`) have different tokenizers. H3 span logits are token-indexed and cannot be aligned across them; only the H1 tool-anchor distribution (indexed by tool) is portable.
- The "same basin → uniform averaging is valid" claim for seed soup should be checked with a loss-barrier / linear-interpolation test before relying on it.

### 3.5 Trainer features the recipe assumes but that do not exist

- `lambda` ramp 0 → target over ~20% of steps (line 350): `LeanLossContainer` reads `lambda_pointer`/`lambda_tool` once at construction; there is no schedule.
- EMA (L7): no EMA state in the trainer.
- Both are engineering tasks with owners, not recipe lines.

---

## 4. Evaluation contract vs. synthetic provenance

- `write_v5_manifest` (`spancall/data/contamination.py:185`) hard-codes `"spec_version": "v5"` with only `files`, `seed`, `contamination_gate`. There is no slot for `generator_model`, `prompt_version`, `domain`, `capability`, `verify_flags`, `pair_id` that §4.2 (line 286) requires.
- `spec_version == "v5"` is **asserted** in `scripts/eval/verify_paper_claims.py:27`, `scripts/eval/audit_v5_results.py:199`, `scripts/train/train_lean.py:243`, and every eval notebook. A v6 manifest with new fields would be rejected or mislabelled by all of them.
- **Decision needed:** either (a) write a separate `v6_synthetic_manifest.json` and leave v5 artifacts untouched (matches line 286 "adds new splits only"; recommended), or (b) bump `spec_version` and update all consumers. The plan currently promises both "unchanged" and "new provenance".

---

## 5. Experiment design

| # | Issue | Fix |
|---|---|---|
| 5.1 | R6 (L8) "subsumes L2 and L3/L9" (line 164) yet R1 (L2), R2 (L3), R5 (L9) run as separate single-factor runs (lines 115–120) | Drop R1/R2/R5 once the engine is live, or define them as "non-synthetic implementation" and compare against R6 to attribute gains to data volume vs. construction |
| 5.2 | Recipe selection uses `[target dev, dev_replay]` (line 352); the config uses three splits `dev_decide_unseen`, `dev_agent`, `dev_replay` with `macro_mean` over `exact_call` | Keep the three-way macro-mean; state which target dev each S2 run adds; state the probe split (`probe_split: dev_replay`, every 30 steps) |
| 5.3 | "Same base mix" (line 379) conflicts with the 0/25/50/75% synthetic-share sweep in Figure 3 | Make the sweep a separate post-S2 stage, or label R6 as a grid |
| 5.4 | Loss ramp and LLRD are global across S2 | Scope the ramp to runs with new loss terms; LLRD is its own factor (§2.3) |
| 5.5 | S0 says "Drop L6 or A1" (line 377); A1 is a §7 method folded into L9, not a §3 lever | "Drop the A1 slot↔span component of L9" |
| 5.6 | N6 (line 303) depends on B3, which §7 defers (line 401) | Gate N6 on B3 promotion or drop N6 from Tier 2 |
| 5.7 | Sweep is 0/25/50/75% × 3 seeds × 2 backbones = 24 extra runs on top of S2's 36, with no stopping rule | Pre-register 0/25/50% on one backbone; expand only on a positive trend |
| 5.8 | R6 is "5K" but runs "after the pilot" (1K) and the pilot also runs a 1K/2.5K/5K scaling check (lines 120, 287, 379) | State whether R6 is the 5K point or the curve endpoint; do not spend the pilot twice |
| 5.9 | Multiple comparisons across R1–R6 × 3 seeds with no correction | Pre-register the primary metric per run (§8 line 415) and a correction rule |

---

## 6. Unquantified gates and missing operational fields

| Gate | Current text | Needed |
|---|---|---|
| Locked decision (line 54) | "explicit pass/fail thresholds" | Only S2 has one; either quantify the rest or soften the claim |
| S1 (line 378) | beats τ=0.90 | beats calib-frozen `tau_acc_opt` at matched coverage on held-out calib folds; reserve a held-out fold (`hermes_calib` n=480 is small) |
| Pilot (lines 284, 379) | "label-error gate" | a number, e.g. ≤2% audited label error and ≥85% verification yield |
| Tier 1 (line 320) | "no regression on v5 splits" | the same −0.5 pp bound as S2 |
| S3 (line 380) | "stack beats the best single run" | fine; add ≥2σ |
| — | no owner, timeline, GPU-hour estimate, kill/pivot condition | one owner per stage; compute per run; "if S0 shows error class X < N%, skip lever Y" |

---

## 7. Attribution and small accuracy issues

- Line 81: `95.2% → 85.7%` lacks the backbone (ModernBERT). Add it, and include UltraBERT `92.5 → 84.4`.
- Line 83: `51.0 → 43.4%` is on `xlam_calib`; say so.
- Line 299 (N2): "`router_schema` gained +5.3 to +5.9 pp" has no citation; cite the report or mark unverified like line 84.
- Line 286: "the existing five splits" is imprecise; say "the frozen v5 manifest splits".
- Line 53 / 273 / 416: generator IDs are unresolved ("qwen 3.8 flash", `gemma4`, `gpt-oss`). Pin exact HF IDs; generation cost, licensing and the circular-evaluation guarantee depend on them.
- Line 420 (template freedom) re-opens the locked decision on line 50; label it as such.
- Line 75 and line 416 ask the same "5K raw vs verified" question; consolidate with a proposed default.

---

## 8. Editorial

- Figure numbering is out of order: Figures 4 and 5 (lines 276, 339) precede Figure 3 (line 369).
- N4 (line 301) duplicates G2 (line 295) and is tagged Tier 1 inside the N-series.
- Duplicate empty comment lines 197–198.
- Figure 2 places L1 in the "zero inference cost" quadrant; conflicts with §2.2.
- Line 343 (~300 audited rows *per capability*) vs. line 72 (~300 *total* dev/audit): reconcile.

---

## 9. Priority fix list

1. **Manifest/contract:** decide `v6_synthetic_manifest.json` vs. `spec_version` bump; list the six consumers that assert `v5` (§4).
2. **L1/S1:** name the replaced gate; acknowledge router code change + export/parity work; rewrite the gate against `tau_acc_opt` (§2.1, §2.2).
3. **L5:** restrict invariance KL to `shuffle_f`; treat `swap_f` as equivariance; add a paired sampler (§3.1).
4. **L3:** separate `distractor_f` positives from `ambiguous_a` / drop-gold negatives (§3.2).
5. **Recipe:** `layerwise_decay: 1.0` baseline; move loss-ramp and EMA to an engineering task list; keep three-split `macro_mean` selection; batch size 4 (§2.3, §2.4, §3.5, §5.2).
6. **Mix:** start from the proven 45% replay; add an "R0 mix-only" control (§2.5).
7. **Design:** reconcile R1/R2/R5 vs. R6; numeric gates for S1, pilot, Tier 1; owners, compute, stopping rule (§5, §6).
8. **Editorial:** renumber figures; delete N4; delete duplicate comments; correct the `<|none|>` sentence (§2.6, §8).

---

*No source or config files were modified during this review.*
