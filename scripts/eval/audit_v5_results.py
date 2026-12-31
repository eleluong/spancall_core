"""Cross-check the three frozen v5 core runs. Run from the repository root.

    python -m scripts.eval.audit_v5_results --help

Summary mode uses only the standard library. See docs/benchmarks/v5_audit.md
for the optional notebook JSONL replay and manuscript checks.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.eval.audit_v5_rows import Gold

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

SPLITS = {
    "hermes_eval": "hermes/test_id",
    "hermes_test_ood_schema": "hermes/test_ood_schema",
    "xlam_eval": "xlam/test_id",
    "xlam_test_ood_schema": "xlam/test_ood_schema",
}
# Directory, checkpoint set, export suffix
RUNS = {
    "base": ("v5_eval", "v5_base", "v5"),
    "continual": ("v5_continual_eval", "v5_continual", "v5"),
    "rust": ("v5_continual_rust_float16_eval", "v5_continual", "v5_rust"),
}
BACKBONES = {"modernbert_8k": "mb_8k", "ultrabert_32k": "ub_32k"}
GEMMA, GPTOSS = "gemma4_26b_nr", "gptoss_120b_r"
LLMS = (GEMMA, GPTOSS)
EM = "exact_payload_match"
WRONG = "stratum_a_wrong_call_rate"


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def equal(actual: float, expected: float, label: str) -> None:
    check(
        math.isclose(actual, expected, abs_tol=1e-9, rel_tol=0),
        f"{label}: got {actual}, expected {expected}",
    )


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down adjustment within one run and backbone, before rounding."""
    adjusted = {}
    largest = 0.0
    for i, (key, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        check(0 <= p <= 1, f"{key}: invalid p-value {p}")
        largest = max(largest, (len(p_values) - i) * p)
        adjusted[key] = min(1.0, largest)
    return adjusted


def scores(system: dict) -> tuple[float, float, float]:
    m = system["metrics_by_stratum"]
    return m["F"][EM], m["A"][WRONG], m["all"][EM]


def check_rate(rate: float, n: int, label: str) -> None:
    check(0 <= rate <= 1, f"{label} out of range")
    equal(n * rate, round(n * rate), f"{label} count")


def check_system(system: dict, n: int, counts: dict, label: str) -> None:
    m = system["metrics_by_stratum"]
    f, a = m["F"], m["A"]
    nf, na = f["n"], a["n"]
    check(nf > 0 and na > 0 and int(na) == na, f"{label} invalid stratum size")
    equal(nf + na, n, f"{label} F + A")
    equal(m["all"]["n"], n, f"{label} all.n")
    for metric in (EM, "hit_rate", "tool_accuracy"):
        for key in ("F", "A", "all"):
            check_rate(m[key][metric], m[key]["n"], f"{label} {key}.{metric}")
        equal(nf * f[metric] + na * a[metric], n * m["all"][metric], f"{label} weighted {metric}")
    check(f[EM] <= f["tool_accuracy"] <= f["hit_rate"], f"{label} impossible F outcomes")
    correct, wrong, abstain = (
        a[f"stratum_a_{k}_rate"] for k in ("correct_call", "wrong_call", "no_call")
    )
    check_rate(correct, na, f"{label} A correct calls")
    check(
        correct <= a[EM] <= correct + abstain + 1e-9 and wrong >= 0,
        f"{label} impossible A outcomes",
    )
    equal(correct + wrong, a["hit_rate"], f"{label} A calls")
    equal(abstain, 1 - a["hit_rate"], f"{label} A no calls")
    buckets = system["by_arg_count"]
    check({key: b["n"] for key, b in buckets.items()} == counts, f"{label} argument counts")
    for key, bucket in buckets.items():
        check_rate(bucket[EM], bucket["n"], f"{label} {key} EM")
    equal(sum(counts.values()), nf, f"{label} F.n")
    equal(sum(b["n"] * b[EM] for b in buckets.values()), nf * f[EM], f"{label} bucket F EM")


def check_split(
    summary: dict,
    routers: dict,
    thresholds: dict,
    gate: dict,
    split: str,
    label: str,
    gold: Gold | None = None,
) -> None:
    systems = summary["systems"]
    part = SPLITS[split].split("/")[1]
    n = gate["splits"][part]
    check(
        summary["spec_version"] == "v5" and Path(summary["gold"]).name == f"{split}.jsonl",
        f"{label} unexpected version or gold split",
    )
    equal(summary["n_samples"], n, f"{label} n_samples")
    buckets = systems[GEMMA]["by_arg_count"]
    counts = {k: v["n"] for k, v in buckets.items()}
    check(
        set(counts) == {"0_arg", "1_arg", "2_arg", "3plus_arg"}
        and all(v >= 0 and int(v) == v for v in counts.values()),
        f"{label} invalid buckets",
    )
    if part == "test_ood_schema":
        check(counts == gate["test_ood_schema_arg_breakdown"], f"{label} OOD argument counts")
    if gold:
        equal(len(gold.samples), n, f"{label} gold count")
        check(gold.counts == counts, f"{label} gold argument counts")
    nf = sum(counts.values())
    expected = {
        f"{mode}:{sc}+{llm}"
        for mode in ("router", "router_schema")
        for sc in thresholds
        for llm in LLMS
    }
    check(set(routers) == expected, f"{label} missing or unexpected router")
    check(set(systems) == expected.union(thresholds, LLMS), f"{label} unexpected system set")
    comparisons = summary["comparisons"]
    expected_comparisons = {f"{name}_minus_{GEMMA}" for name in systems if name != GEMMA}
    check(set(comparisons) == expected_comparisons, f"{label} unexpected comparison set")
    clusters = gold.clusters if gold else comparisons[f"{GPTOSS}_minus_{GEMMA}"]["n_clusters"]
    check(1 <= clusters <= nf and int(clusters) == clusters, f"{label} invalid clusters")
    for name, system in systems.items():
        key = f"{label}/{name}"
        check_system(system, n, counts, key)
        if name in routers:
            row = routers[name]
            sc = name.split(":")[1].split("+")[0]
            equal(row["calib_tau"], thresholds[sc], f"{key} calib_tau")
            check_rate(row["local_coverage_all"], n, f"{key} local coverage")
            for metric, value in zip(("exact_F", WRONG, "exact_all_mixed"), scores(system)):
                equal(row[metric], value, f"{key} {metric}")
        if name == GEMMA:
            continue
        stat = comparisons[f"{name}_minus_{GEMMA}"]
        equal(stat["diff"], scores(system)[0] - scores(systems[GEMMA])[0], f"{key} diff")
        equal(stat["n_rows"], nf, f"{key} n_rows")
        equal(stat["n_clusters"], clusters, f"{key} n_clusters")
        check(
            -1 <= stat["ci_lo"] <= stat["ci_hi"] <= 1 and 0 <= stat["p_two_sided"] <= 1,
            f"{key} invalid bootstrap statistics",
        )


def report_primary(run: str, summaries: dict, encoders: dict) -> None:
    for sc, short in encoders.items():
        key = f"router_schema:{sc}+{GEMMA}_minus_{GEMMA}"
        stats = {sp: summary["comparisons"][key] for sp, summary in summaries.items()}
        adjusted = holm({sp: s["p_two_sided"] for sp, s in stats.items()})
        for sp, s in stats.items():
            print(
                f"{run:10} {short:6} {sp:24} {100 * s['diff']:+6.2f}  "
                f"[{100 * s['ci_lo']:+6.2f}, {100 * s['ci_hi']:+6.2f}]  "
                f"{s['p_two_sided']:.4f}  {adjusted[sp]:.4f}"
            )


def audit(
    results: Path, gold_dir: Path | None = None, predictions: list[str] | None = None
) -> dict:
    manifest = read_json(results / RUNS["base"][0] / "v5_manifest.json")
    check(manifest["spec_version"] == "v5", "Expected v5 manifest")
    for sp, key in SPLITS.items():
        info = manifest["files"][key]
        check(
            info["path"] == f"{sp}.jsonl" and len(info["sha256"]) == 64,
            f"{sp}: invalid manifest file entry",
        )
        gate = manifest["contamination_gate"][key.split("/")[0]]
        check(
            gate["status"] == "PASS"
            and gate["checks"]
            and all(value is True for value in gate["checks"].values()),
            f"{sp}: failed manifest gate",
        )
    calibration = read_json(results / "b1_calibration_all/calib_params_all.json")
    gold = {}
    if gold_dir:
        from scripts.eval.audit_v5_rows import load_gold

        for sp, key in SPLITS.items():
            gold[sp] = load_gold(gold_dir / f"{sp}.jsonl", manifest["files"][key]["sha256"])
    bundles = {}
    print("Router+Schema vs Gemma, Stratum F          delta pp   95% CI (pp)       p       Holm")
    for run, (dirname, checkpoint, suffix) in RUNS.items():
        directory = results / dirname
        check(read_json(directory / "v5_manifest.json") == manifest, f"{run} manifest differs")
        calibration_set = calibration[checkpoint]
        check(calibration_set["weighting"] == "macro_50_50_hermes_xlam", f"{run} weighting")
        prefix = "v5" if run == "base" else "v5_continual"
        encoders = {f"{prefix}_{name}": short for name, short in BACKBONES.items()}
        thresholds = {sc: calibration_set[k]["tau_acc_opt"] for sc, k in encoders.items()}
        check(all(0 <= tau <= 1 for tau in thresholds.values()), f"{run} invalid thresholds")
        routers = read_json(directory / f"router_{suffix}_summary.json")
        summaries = {}
        for sp, key in SPLITS.items():
            label = f"{run}/{sp}"
            gate = manifest["contamination_gate"][key.split("/")[0]]
            summary = read_json(directory / f"{sp}__{suffix}_summary.json")
            check_split(summary, routers[sp], thresholds, gate, sp, label, gold.get(sp))
            if run != "base":
                for llm in LLMS:
                    check(
                        summary["systems"][llm] == bundles["base"][sp]["systems"][llm],
                        f"{label} {llm} baseline differs from base",
                    )
            summaries[sp] = summary
        report_primary(run, summaries, encoders)
        bundles[run] = summaries
    if gold:
        from scripts.eval.audit_v5_rows import check_predictions, report_no_calls

        report_no_calls(gold, bundles)
        for spec in predictions or []:
            check_predictions(spec, gold, bundles)
    return bundles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
        help="Parent of the v5 runs and b1_calibration_all (default: results/)",
    )
    parser.add_argument("--gold-dir", type=Path, help="Verify the four notebook gold JSONLs")
    parser.add_argument(
        "--pred",
        action="append",
        default=[],
        metavar="RUN/SPLIT/SYSTEM=JSONL",
        help="Replay a saved prediction file (repeatable, requires --gold-dir)",
    )
    parser.add_argument("--paper-dir", type=Path, help="Check the core tables in research_paper")
    args = parser.parse_args(argv)
    if args.pred and not args.gold_dir:
        parser.error("--pred requires --gold-dir")
    try:
        bundles = audit(args.results_dir, args.gold_dir, args.pred)
        print("Verified v5 summary consistency. Holm adjustment uses stored bootstrap p-values.")
        if not args.pred:
            print("No prediction replay requested.")
        if args.paper_dir:
            from scripts.eval.audit_v5_tables import check_tables

            check_tables(args.paper_dir, bundles)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, ImportError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: all requested checks completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
