#!/usr/bin/env python3
"""Run the dev (examples.jsonl) squeeze lever sweep for a backbone and save summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from squeeze_decidebench import DEFAULT_CONFIG, run_config

from scripts.decidebench.decidebench_lib import PyTorchBackend, RustUnixBackend, load_jsonl


def make_levers() -> list[tuple[str, dict[str, Any]]]:
    def cfg(**overrides: Any) -> dict[str, Any]:
        c = dict(DEFAULT_CONFIG)
        c.update(overrides)
        return c

    levers: list[tuple[str, dict[str, Any]]] = [
        ("L0_baseline_D_ex0.5", cfg()),
        ("L6_D_raw_a0.0", cfg(pmi_mode="none", pmi_alpha=0.0)),
        ("L6_D_ex0.25", cfg(pmi_alpha=0.25)),
        ("L6_D_ex0.75", cfg(pmi_alpha=0.75)),
        ("L6_D_ex1.0", cfg(pmi_alpha=1.0)),
        ("L6_D_ex1.25", cfg(pmi_alpha=1.25)),
        ("L2_B_sig_yaml_ex0.5", cfg(layouts=["B_sig_yaml_q_recent"])),
        (
            "L2_ens_BD_mean_ex0.5",
            cfg(
                layouts=["B_sig_yaml_q_recent", "D_split_body_meta_q_rec"],
                layout_agg="mean_logprob",
            ),
        ),
        (
            "L2_ens_BD_max_ex0.5",
            cfg(
                layouts=["B_sig_yaml_q_recent", "D_split_body_meta_q_rec"], layout_agg="max_logprob"
            ),
        ),
        ("L1_tta4_mean_ex0.5", cfg(n_perms=4, perm_agg="mean_logprob")),
        ("L1_tta4_max_ex0.5", cfg(n_perms=4, perm_agg="max_logprob")),
        ("L5_desc_raw_ex0.5", cfg(desc_mode="raw")),
        ("L5_desc_key_only_ex0.5", cfg(desc_mode="key_only")),
        ("L5_desc_short_ex0.5", cfg(desc_mode="short")),
        ("L6_masked_state_pmi_a0.5", cfg(pmi_mode="masked_state_pmi", pmi_alpha=0.5)),
        (
            "L3_win900_max_ex0.5",
            cfg(window_chars=900, window_overlap=300, window_agg="max_logprob"),
        ),
        ("L3_win900_lse_ex0.5", cfg(window_chars=900, window_overlap=300, window_agg="logsumexp")),
        ("L4_evidence_2pass_ex0.5", cfg(evidence_two_pass=True)),
    ]
    return levers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone-name", required=True)
    ap.add_argument("--backend", choices=["rust", "pytorch", "cache_only"], default="rust")
    ap.add_argument("--unix-socket", default=None)
    ap.add_argument("--torch-source", default=None)
    ap.add_argument("--torch-device", default="mps")
    ap.add_argument("--torch-dtype", default="fp32")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument(
        "--dev-path", type=Path, default=Path("data/decidebench/data/v2/examples.jsonl")
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--only", type=str, default="", help="Comma-separated lever name prefixes to run"
    )
    args = ap.parse_args()

    examples = load_jsonl(args.dev_path)
    backend = None
    if args.backend == "rust":
        backend = RustUnixBackend(args.unix_socket)
        print("Health:", backend.health())
    elif args.backend == "pytorch":
        backend = PyTorchBackend(
            args.torch_source,
            device=args.torch_device,
            dtype=args.torch_dtype,
            trust_remote_code=True if args.trust_remote_code else None,
        )
        print("Health:", backend.health())

    cache_dir = Path("results/decidebench_eval/squeeze") / args.backbone_name
    levers = make_levers()
    if args.only:
        prefixes = tuple(x.strip() for x in args.only.split(",") if x.strip())
        levers = [(n, c) for n, c in levers if n.startswith(prefixes)]

    results: dict[str, Any] = {}
    print(f"\n{'Lever':<30} | {'Dev Acc':>7} | {'p50 ms':>7}")
    print("-" * 52)
    for name, cfg in levers:
        res = run_config(backend, examples, examples, "dev", cache_dir, cfg)
        summary = {k: v for k, v in res.items() if k != "preds"}
        results[name] = summary
        print(f"{name:<30} | {summary['accuracy'] * 100:6.2f}% | {summary.get('p50_ms', 0.0):7.1f}")

    out_path = args.out or (
        Path("results/decidebench_eval/squeeze") / f"{args.backbone_name}_dev_sweep.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
