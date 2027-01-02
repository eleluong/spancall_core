# Audit the v5 core evaluation

Run from the repository root with Python 3.10 or later. The audit reads existing artifacts and prints the checks it ran. A missing input or a discrepancy returns a nonzero exit code. No model inference, API calls or file changes occur during the audit.

## Check saved summaries

```bash
python -m scripts.eval.audit_v5_results
```

This uses only the standard library. It expects the four Hermes and xLAM splits in each of the following directories. Use `--results-dir PATH` for another copy of the results tree.

| Run | Directory under `results/` |
| --- | --- |
| `base` | `v5_eval` |
| `continual` | `v5_continual_eval` |
| `rust` | `v5_continual_rust_float16_eval` |

The audit checks manifest agreement and gate status, system and split coverage, stratum totals, the three A outcomes, and F exact match by argument count. It compares router scores with the system summaries, checks thresholds against `b1_calibration_all/calib_params_all.json`, and checks that both LLM baselines agree across runs.

The report shows Router+Schema minus standalone Gemma on Stratum F in percentage points. It verifies each exported difference against the two system scores. Holm adjustment uses the four unrounded, stored two-sided p-values for each backbone within each run. The audit checks the reported confidence interval bounds and sample counts. Reproducing the bootstrap draws requires the predictions and [the exporter](../../scripts/eval/export_v5_results.py).

## Check the paper tables

```bash
python -m scripts.eval.audit_v5_results --paper-dir research_paper
```

This compares F EM, A wrong and All EM in `tab:headline` and `tab:app_router_v5` against full-precision exports, allowing half a unit in the last displayed decimal place (0.05 percentage points). Each difference includes the source line and the run used. Repeated values in the two tables are checked separately.

The parser targets the current LaTeX layout. In the headline, `cont.` selects continual PyTorch and `(Rust)` selects continual Rust. The appendix arrows run from base PyTorch to continual Rust. If the layout or the selected rows change, review [the mappings](../../scripts/eval/audit_v5_tables.py). Prose, latency and coverage columns are outside this check.

## Verify gold and replay predictions

Install the project's base dependencies. Point `--gold-dir` at the notebook's four JSONLs, named `hermes_eval`, `hermes_test_ood_schema`, `xlam_eval` and `xlam_test_ood_schema`, each with extension `.jsonl`.

```bash
python -m scripts.eval.audit_v5_results --gold-dir data/eval_v5_hf
```

To recreate those files separately, the v5 evaluation notebook uses the `v5_eval` configuration of [convoicon/spancall](https://huggingface.co/datasets/convoicon/spancall) and converts each record with `spancall.data.schema.hf_row_to_sample_dict`. The audit checks SHA-256 against the manifest. For notebook JSONL written with literal Unicode characters it also tries the split writer's default JSON escaping, keeping row and field order. It checks unique IDs, argument counts and the number of F clusters. It does not recheck training contamination.

**No-call credit.** Stratum A includes both rows with gold calls and true negatives. The audit reports bounds when the summaries prove that some correct no-call decisions received no exact-match credit. For a given system, let `x` count abstentions on negatives, `U` count all abstentions, `P` count positive rows, and `T` count tool-correct decisions. The evaluator credits `x` plus right-tool hits in `T`. At most `P - (U - x)` positive rows had a hit, so `x >= ceil((T + U - P) / 2)`. At least the exact calls were right-tool hits. Subtract already credited abstentions (A exact matches minus A correct calls) to obtain bounds on missed credit. A zero lower bound leaves the actual count unresolved.

With saved predictions, add one or more `--pred RUN/SPLIT/SYSTEM=JSONL` arguments. Use system keys from the split summary.

```bash
python -m scripts.eval.audit_v5_results --gold-dir data/eval_v5_hf \
  --pred base/hermes_eval/v5_modernbert_8k=results/v5_eval/hermes_eval__v5_modernbert_8k.jsonl
```

Replay requires one boolean `hit` per gold ID and rejects missing, duplicate or extra IDs. The exporter recomputes each system's metrics by stratum and argument count. Once these match, the audit counts exact no-call credit and measures how many F matches depend on string prefixes. This diagnostic keeps whitespace trimming and the original prefix rule for strings beginning with `YYYY-MM-DD`. It includes punctuation differences, so a lost match does not by itself prove a truncated argument. The diagnostic temporarily substitutes a comparison function inside the single-threaded CLI. The production scorer and saved exports are unchanged.
