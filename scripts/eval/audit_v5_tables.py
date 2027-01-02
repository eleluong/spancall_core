"""Compare the three score columns of the two core LaTeX tables with v5 exports."""

from __future__ import annotations

import re
from pathlib import Path

from scripts.eval.audit_v5_results import GEMMA, GPTOSS, check, scores

# The headline selects individual systems. The appendix shows all four pairs.
GROUPS = {
    "Hermes ID": ("hermes_eval", 5),
    "Hermes OOD-Schema": ("hermes_test_ood_schema", 5),
    "xLAM ID": ("xlam_eval", 4),
    "xLAM OOD-Schema": ("xlam_test_ood_schema", 4),
}
METRICS = ("F EM", "A wrong", "All EM")


def system_name(label: str, run: str) -> str:
    if label == "gemma-4-26b":
        return GEMMA
    check(label.startswith("rs:"), f"Unknown router label {label}")
    backbone, fallback = label.removeprefix("rs:").split("+")
    encoder = {"MB": "modernbert_8k", "UB": "ultrabert_32k"}[backbone]
    llm = {"gemma4": GEMMA, "gptoss": GPTOSS}[fallback]
    prefix = "v5" if run == "base" else "v5_continual"
    return f"router_schema:{prefix}_{encoder}+{llm}"


def compare_table(path: Path, table: str, bundles: dict) -> list[str]:
    """Parse only the labelled table. Fail on missing rows or unfamiliar syntax."""
    appendix = table == "tab:app_router_v5"
    text = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
    marker = r"\label{" + table + "}"
    check(text.count(marker) == 1, f"{path}: expected one {marker}")
    end = text.index(marker)
    start = text.rindex(r"\begin{tabular}", 0, end)
    stop = text.index(r"\end{tabular}", start, end)
    seen = {name: set() for name in GROUPS}
    group = None
    differences = []
    for number, line in enumerate(text[start:stop].splitlines(), text.count("\n", 0, start) + 1):
        where = f"{path.name}:{number}"
        if r"\multicolumn" in line:
            match = re.search(r"\\textit\{(.+?) \(([\d,]+)\)\}", line)
            if not match or match[1] not in GROUPS:
                raise ValueError(f"{where}: unknown split header")
            group = match[1]
            split, _ = GROUPS[group]
            n = bundles["base"][split]["n_samples"]
            check(int(match[2].replace(",", "")) == n, f"{where}: expected {n} samples")
        elif group and "&" in line:
            cells = line.split("&")
            check(len(cells) == (6 if appendix else 4), f"{where}: unexpected column count")
            label = cells[0].strip()
            if appendix:
                runs = ("base", "rust")
            else:
                match = re.fullmatch(r"(cont\.\\ )?\\texttt\{([^}]+)\}( \(Rust\))?", label)
                if not match:
                    raise ValueError(f"{where}: unknown system {label}")
                label = match[2]
                runs = ("rust" if match[3] else "continual" if match[1] else "base",)
            check((label, runs) not in seen[group], f"{where}: duplicate {label}")
            seen[group].add((label, runs))
            for i, run in enumerate(runs):
                name = system_name(label, run)
                expected = scores(bundles[run][split]["systems"][name])
                for metric, cell, value in zip(METRICS, cells[1:4], expected):
                    numbers = re.findall(r"(?<![\d.])-?\d+\.\d(?!\d)", cell)
                    check(len(numbers) == len(runs), f"{where}: cannot parse {cell.strip()}")
                    if abs(float(numbers[i]) - 100 * value) > 0.05 + 1e-9:
                        differences.append(
                            f"{where} {group} {run}/{label} {metric}: "
                            f"paper {numbers[i]}, export {100 * value:.1f}"
                        )
    for group, (_, count) in GROUPS.items():
        check(len(seen[group]) == (4 if appendix else count), f"{table}: incomplete {group}")
    return differences


def check_tables(paper: Path, bundles: dict) -> None:
    sections = paper / "sections"
    differences = compare_table(sections / "05_results.tex", "tab:headline", bundles)
    differences += compare_table(sections / "07_appendix.tex", "tab:app_router_v5", bundles)
    if differences:
        raise ValueError(f"{len(differences)} paper score mismatches\n" + "\n".join(differences))
    print("PASS: core F EM, A wrong and All EM in the headline and appendix tables")
