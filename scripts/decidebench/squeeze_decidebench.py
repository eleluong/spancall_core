#!/usr/bin/env python3
"""Unified DecideBench v2 squeeze harness (no LLM, no training, cached inference)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.decidebench.decidebench_lib import (
    Backend,
    PyTorchBackend,
    RustUnixBackend,
    aggregate_scores,
    apply_pmi,
    build_request,
    compute_loo_schema_priors,
    compute_schema_priors_from_examples,
    evaluate_predictions,
    generate_option_orders,
    load_jsonl,
    mask_state_for_prior,
    schema_key,
    split_state_windows,
)

DEFAULT_CONFIG: dict[str, Any] = {
    "layouts": ["D_split_body_meta_q_rec"],
    "desc_mode": "choose_if",
    "resolve_mode": "single_pass",
    "n_perms": 1,
    "perm_agg": "mean_logprob",
    "layout_agg": "mean_logprob",
    "window_chars": 0,
    "window_overlap": 300,
    "window_agg": "max_logprob",
    "evidence_two_pass": False,
    "pmi_mode": "ex_pmi",
    "pmi_alpha": 0.5,
}


def _cache_path(
    cache_dir: Path,
    dataset_tag: str,
    layout: str,
    desc_mode: str,
    resolve_mode: str,
    perm_idx: int,
    window_chars: int,
    window_overlap: int,
    extra_tag: str = "",
) -> Path:
    eff_overlap = window_overlap if window_chars > 0 else 0
    spec = f"{dataset_tag}|{layout}|{desc_mode}|{resolve_mode}|p{perm_idx}|w{window_chars}_{eff_overlap}|{extra_tag}"
    h = hashlib.sha1(spec.encode("utf-8")).hexdigest()[:12]
    safe = f"{dataset_tag}__{layout}__{desc_mode}__{resolve_mode}__p{perm_idx}_w{window_chars}_{h}.jsonl"
    return cache_dir / safe


def _score_items_cached(
    backend: Backend | None,
    items: list[dict[str, Any]],
    cache_file: Path,
    layout: str,
    desc_mode: str,
    resolve_mode: str,
    perm_idx: int,
    window_chars: int,
    window_overlap: int,
    window_agg: str,
    masked_state: bool = False,
) -> tuple[list[dict[str, float]], list[float]]:
    existing_rows: list[dict[str, Any]] = []
    if cache_file.exists():
        try:
            existing_rows = load_jsonl(cache_file)
        except Exception:
            existing_rows = []
        if len(existing_rows) == len(items):
            return [r["probs"] for r in existing_rows], [float(r["ms"]) for r in existing_rows]

    if backend is None:
        raise RuntimeError(f"Cache miss at {cache_file} and no backend provided")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    probs_out: list[dict[str, float]] = [r["probs"] for r in existing_rows]
    latencies: list[float] = [float(r["ms"]) for r in existing_rows]
    start_idx = len(existing_rows)

    mode = "a" if start_idx > 0 else "w"
    with cache_file.open(mode, encoding="utf-8") as f:
        for item in items[start_idx:]:
            opt_keys = [o["key"] for o in item["options"]]
            orders = generate_option_orders(len(opt_keys), perm_idx + 1, seed=42)
            order = orders[perm_idx]

            base_state = mask_state_for_prior(item["state"]) if masked_state else item["state"]
            windows = (
                split_state_windows(
                    base_state, window_chars=window_chars, overlap_chars=window_overlap
                )
                if window_chars > 0
                else [base_state]
            )

            win_prob_maps: list[dict[str, float]] = []
            total_ms = 0.0
            for w_state in windows:
                req, n2k = build_request(
                    item,
                    layout=layout,
                    desc_mode=desc_mode,
                    resolve_mode=resolve_mode,
                    option_order=order,
                    state_override=w_state,
                )
                p, ms = backend.score(req, n2k)
                win_prob_maps.append(p)
                total_ms += ms

            if len(win_prob_maps) == 1:
                agg_probs = win_prob_maps[0]
            else:
                agg_lp = aggregate_scores(win_prob_maps, opt_keys, method=window_agg)
                m = max(agg_lp.values())
                exps = {k: math.exp(v - m) for k, v in agg_lp.items()}
                z = sum(exps.values())
                agg_probs = {k: max(1e-9, v / z) for k, v in exps.items()}

            probs_out.append(agg_probs)
            latencies.append(total_ms)
            f.write(json.dumps({"id": item["id"], "probs": agg_probs, "ms": total_ms}) + "\n")

    return probs_out, latencies


def _evidence_two_pass_cached(
    backend: Backend | None,
    items: list[dict[str, Any]],
    cache_file: Path,
    layout: str,
    desc_mode: str,
    resolve_mode: str,
) -> tuple[list[dict[str, float]], list[float]]:
    if cache_file.exists():
        rows = load_jsonl(cache_file)
        if len(rows) == len(items):
            return [r["probs"] for r in rows], [float(r["ms"]) for r in rows]

    if backend is None:
        raise RuntimeError(f"Cache miss at {cache_file} and no backend provided")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    probs_out: list[dict[str, float]] = []
    latencies: list[float] = []
    ev_params = [
        {
            "name": "evidence",
            "description": "Exact short span in the input supporting this option, or null if not applicable.",
            "param_type": "string",
            "required": False,
        }
    ]

    with cache_file.open("w", encoding="utf-8") as f:
        for item in items:
            # Pass 1: single_pass with evidence param to extract candidate spans
            req1, n2k1 = build_request(
                item,
                layout=layout,
                desc_mode=desc_mode,
                resolve_mode="single_pass",
                extra_params=ev_params,
            )
            res1, ms1 = backend.resolve(req1)
            spans: list[str] = []
            for call in res1.get("calls") or []:
                ev = (call.get("arguments") or {}).get("evidence")
                if isinstance(ev, str) and ev.strip():
                    spans.append(ev.strip())

            if spans:
                focused_state = " | ".join(dict.fromkeys(spans))
            else:
                focused_state = item["state"][:600]

            # Pass 2: re-score H1 on focused evidence
            req2, n2k2 = build_request(
                item,
                layout="D_split_body_meta_q_rec",
                desc_mode=desc_mode,
                resolve_mode=resolve_mode,
                state_override=focused_state,
            )
            probs2, ms2 = backend.score(req2, n2k2)
            total_ms = ms1 + ms2
            probs_out.append(probs2)
            latencies.append(total_ms)
            f.write(
                json.dumps({"id": item["id"], "probs": probs2, "ms": total_ms, "spans": spans})
                + "\n"
            )

    return probs_out, latencies


def run_config(
    backend: Backend | None,
    items: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    dataset_tag: str,
    cache_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    layouts: list[str] = list(cfg["layouts"])
    desc_mode: str = cfg["desc_mode"]
    resolve_mode: str = cfg["resolve_mode"]
    n_perms: int = int(cfg["n_perms"])
    perm_agg: str = cfg["perm_agg"]
    layout_agg: str = cfg["layout_agg"]
    window_chars: int = int(cfg["window_chars"])
    window_overlap: int = int(cfg["window_overlap"])
    window_agg: str = cfg["window_agg"]
    evidence_two_pass: bool = bool(cfg.get("evidence_two_pass", False))
    pmi_mode: str = cfg["pmi_mode"]
    pmi_alpha: float = float(cfg["pmi_alpha"])

    total_latencies = [0.0 for _ in items]
    per_layout_probs: list[list[dict[str, float]]] = []

    for layout in layouts:
        if evidence_two_pass:
            cf = _cache_path(
                cache_dir, dataset_tag, layout, desc_mode, resolve_mode, 0, 0, 0, "ev2p"
            )
            probs, lats = _evidence_two_pass_cached(
                backend, items, cf, layout, desc_mode, resolve_mode
            )
            per_layout_probs.append(probs)
            for i, ms in enumerate(lats):
                total_latencies[i] += ms
        else:
            perm_prob_lists: list[list[dict[str, float]]] = []
            for p_idx in range(n_perms):
                cf = _cache_path(
                    cache_dir,
                    dataset_tag,
                    layout,
                    desc_mode,
                    resolve_mode,
                    p_idx,
                    window_chars,
                    window_overlap,
                )
                probs, lats = _score_items_cached(
                    backend,
                    items,
                    cf,
                    layout,
                    desc_mode,
                    resolve_mode,
                    p_idx,
                    window_chars,
                    window_overlap,
                    window_agg,
                )
                perm_prob_lists.append(probs)
                for i, ms in enumerate(lats):
                    total_latencies[i] += ms

            merged_layout: list[dict[str, float]] = []
            for i, item in enumerate(items):
                opt_keys = [o["key"] for o in item["options"]]
                lp = aggregate_scores([pl[i] for pl in perm_prob_lists], opt_keys, method=perm_agg)
                m = max(lp.values())
                exps = {k: math.exp(v - m) for k, v in lp.items()}
                z = sum(exps.values())
                merged_layout.append({k: max(1e-9, v / z) for k, v in exps.items()})
            per_layout_probs.append(merged_layout)

    # Combine across layouts
    raw_log_scores: list[dict[str, float]] = []
    combined_probs: list[dict[str, float]] = []
    for i, item in enumerate(items):
        opt_keys = [o["key"] for o in item["options"]]
        lp = aggregate_scores(
            [lp_list[i] for lp_list in per_layout_probs], opt_keys, method=layout_agg
        )
        raw_log_scores.append(lp)
        m = max(lp.values())
        exps = {k: math.exp(v - m) for k, v in lp.items()}
        z = sum(exps.values())
        combined_probs.append({k: max(1e-9, v / z) for k, v in exps.items()})

    # PMI prior calibration
    final_scores: list[dict[str, float]] = []
    if pmi_mode == "none" or pmi_alpha <= 0.0:
        final_scores = raw_log_scores
    elif pmi_mode in ("ex_pmi", "masked_state_pmi"):
        masked = pmi_mode == "masked_state_pmi"
        if dataset_tag == "dev":
            # Strict leave-one-out on dev
            if masked:
                pri_probs_list = []
                for layout in layouts:
                    cf = _cache_path(
                        cache_dir, "dev", layout, desc_mode, resolve_mode, 0, 0, 0, "masked_prior"
                    )
                    pr, _ = _score_items_cached(
                        backend,
                        items,
                        cf,
                        layout,
                        desc_mode,
                        resolve_mode,
                        0,
                        0,
                        0,
                        window_agg,
                        masked_state=True,
                    )
                    pri_probs_list.append(pr)
                merged_pri = []
                for i, item in enumerate(items):
                    opt_keys = [o["key"] for o in item["options"]]
                    lp = aggregate_scores(
                        [pl[i] for pl in pri_probs_list], opt_keys, method=layout_agg
                    )
                    m = max(lp.values())
                    exps = {k: math.exp(v - m) for k, v in lp.items()}
                    z = sum(exps.values())
                    merged_pri.append({k: max(1e-9, v / z) for k, v in exps.items()})
                priors = compute_loo_schema_priors(items, merged_pri)
            else:
                priors = compute_loo_schema_priors(items, combined_probs)
            for i, lp in enumerate(raw_log_scores):
                final_scores.append(apply_pmi(lp, priors[i], alpha=pmi_alpha))
        else:
            # Test: compute priors from examples.jsonl using the primary layout
            ex_pri_lists: list[list[dict[str, float]]] = []
            for layout in layouts:
                tag = "masked_prior" if masked else ""
                cf = _cache_path(cache_dir, "dev", layout, desc_mode, resolve_mode, 0, 0, 0, tag)
                pr, _ = _score_items_cached(
                    backend,
                    examples,
                    cf,
                    layout,
                    desc_mode,
                    resolve_mode,
                    0,
                    0,
                    0,
                    window_agg,
                    masked_state=masked,
                )
                ex_pri_lists.append(pr)
            ex_merged = []
            for i, ex in enumerate(examples):
                opt_keys = [o["key"] for o in ex["options"]]
                lp = aggregate_scores([pl[i] for pl in ex_pri_lists], opt_keys, method=layout_agg)
                m = max(lp.values())
                exps = {k: math.exp(v - m) for k, v in lp.items()}
                z = sum(exps.values())
                ex_merged.append({k: max(1e-9, v / z) for k, v in exps.items()})
            pri_map = compute_schema_priors_from_examples(examples, ex_merged)
            for i, item in enumerate(items):
                final_scores.append(
                    apply_pmi(raw_log_scores[i], pri_map.get(schema_key(item)), alpha=pmi_alpha)
                )
    else:
        raise ValueError(f"Unknown pmi_mode: {pmi_mode}")

    metrics = evaluate_predictions(items, final_scores, latencies_ms=total_latencies)
    metrics["config"] = cfg
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone-name", required=True)
    ap.add_argument("--backend", choices=["rust", "pytorch", "cache_only"], default="rust")
    ap.add_argument("--unix-socket", default=None)
    ap.add_argument("--torch-source", default=None)
    ap.add_argument("--torch-device", default="mps")
    ap.add_argument("--torch-dtype", default="fp32")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--dataset", choices=["dev", "test"], default="dev")
    ap.add_argument(
        "--dev-path", type=Path, default=Path("data/decidebench/data/v2/examples.jsonl")
    )
    ap.add_argument("--test-path", type=Path, default=Path("data/decidebench/data/v2/test.jsonl"))
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    if args.config:
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))

    examples = load_jsonl(args.dev_path)
    items = examples if args.dataset == "dev" else load_jsonl(args.test_path)

    backend: Backend | None = None
    if args.backend == "rust":
        if not args.unix_socket:
            raise ValueError("--unix-socket required for rust backend")
        backend = RustUnixBackend(args.unix_socket)
        print("Health:", backend.health())
    elif args.backend == "pytorch":
        if not args.torch_source:
            raise ValueError("--torch-source required for pytorch backend")
        backend = PyTorchBackend(
            args.torch_source,
            device=args.torch_device,
            dtype=args.torch_dtype,
            trust_remote_code=True if args.trust_remote_code else None,
        )
        print("Health:", backend.health())

    cache_dir = Path("results/decidebench_eval/squeeze") / args.backbone_name
    res = run_config(backend, items, examples, args.dataset, cache_dir, cfg)
    summary = {k: v for k, v in res.items() if k != "preds"}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
