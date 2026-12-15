#!/usr/bin/env python3
"""One-command runner for ALL SpanCall + LLM combinations with a new LLM.

Given a new OpenAI-compatible LLM (via ``--model``, ``--config``, or ``.env``),
this script orchestrates the full SpanCall Lean v3.3 evaluation pipeline:

1. **Stage 1 — Full LLM baseline** (``scripts/eval/eval_llm_local.py``):
   Evaluates the LLM standalone on the frozen Tier 1 Fair Eval splits
   (``fair_hermes_eval``, ``fair_xlam_eval``). Resumable and fault-tolerant;
   writes ``<results_dir>/llm/<slug>/<split>_preds.jsonl``.

2. **Stage 2 — All SpanCall + LLM combinations** (``scripts/eval/eval_hybrid_fill.py``):
   Combines frozen SpanCall v3.3 predictions with the new LLM across every
   zero-training collaboration policy:
   - ``SpanCall`` (standalone)
   - ``LLM-only``
   - ``Router`` (abstention fallback)
   - ``Router+Schema`` (post-H1 schema gate)
   - ``HYBRID_FILL`` (plain-JSON partial fill on abstention)
   - ``HYBRID_FILL+Schema`` (plain-JSON partial fill on abstention + complex schemas)
   Writes ``<results_dir>/hybrid_fill/<slug>/summary.json`` and prints both
   per-split and macro-average comparison tables.

3. **Stage 3 — Unified audited export** (``scripts/export_v3_3_results.py``):
   Regenerates ``<results_dir>/export/`` (``final_report.json``,
   ``final_report.md``, ``audit_report.md``, CSVs, LaTeX tables). Automatically
   skipped on ``--limit`` smoke runs unless ``--force-export`` is passed.

4. **Stage 4 (optional) — Multi-turn agentic τ-bench** (``scripts/eval/eval_tau_bench.py``):
   Enabled via ``--with-tau-bench``. Runs ``llm_only``, ``router``,
   ``router_schema``, ``hybrid_fill_schema``, and ``shadow`` on Simple τ-bench
   Retail and writes traces to ``<tau_out_dir>``.

Examples
--------
Run all SpanCall + LLM combinations for a new model (using ``BASE_URL`` and
``API_KEY`` from ``.env``)::

    .venv/bin/python scripts/eval/run_spancall_llm_suite.py \\
        --model Qwen/Qwen3-32B

Preview resolved commands without making any API calls::

    .venv/bin/python scripts/eval/run_spancall_llm_suite.py \\
        --model Qwen/Qwen3-32B --dry-run

Run with explicit endpoint & env var names, plus multi-turn τ-bench::

    .venv/bin/python scripts/eval/run_spancall_llm_suite.py \\
        --model gpt-4o-mini \\
        --base-url https://api.openai.com/v1 \\
        --api-key-env OPENAI_API_KEY \\
        --reasoning-effort none \\
        --with-tau-bench

Run all enabled models from a YAML config::

    .venv/bin/python scripts/eval/run_spancall_llm_suite.py \\
        --config configs/llm_eval_v3_3.yaml --only qwen3-32b

Retry only failed API rows from an interrupted run::

    .venv/bin/python scripts/eval/run_spancall_llm_suite.py \\
        --model Qwen/Qwen3-32B --retry-errors
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_llm_local import _load_dotenv, _resolve_model_specs  # noqa: E402
from spancall.eval.hybrid_fill import HYBRID_MODES  # noqa: E402

DEFAULT_SPLITS = ["fair_hermes_eval", "fair_xlam_eval"]
DEFAULT_TAU_MODES = ["llm_only", "router", "router_schema", "hybrid_fill_schema", "shadow"]
SYSTEM_ORDER = [
    "SpanCall",
    "LLM-only",
    "Router",
    "Router+Schema",
    "HYBRID_FILL",
    "HYBRID_FILL+Schema",
]


def _fmt_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


def _run_stage(
    title: str,
    cmd: List[str],
    *,
    dry_run: bool = False,
    env: Optional[Dict[str, str]] = None,
) -> int:
    print(f"\n{'=' * 76}", flush=True)
    print(f"[{title}]", flush=True)
    print(f"  $ {_fmt_cmd(cmd)}", flush=True)
    print(f"{'=' * 76}", flush=True)
    if dry_run:
        return 0
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(
            f"[{title}] FAILED (exit={proc.returncode}, elapsed={elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        return proc.returncode
    print(f"[{title}] OK ({elapsed:.1f}s)", flush=True)
    return 0


def _build_llm_cmd(
    python_bin: str,
    spec: Dict[str, Any],
    args: argparse.Namespace,
    eval_dir: str,
    results_dir: str,
    splits: Sequence[str],
) -> List[str]:
    cmd = [
        python_bin,
        str(REPO_ROOT / "scripts" / "eval" / "eval_llm_local.py"),
        "--model",
        str(spec["model"]),
        "--slug",
        str(spec["slug"]),
        "--eval-dir",
        eval_dir,
        "--results-dir",
        results_dir,
        "--splits",
        *splits,
    ]
    if spec.get("base_url"):
        cmd += ["--base-url", str(spec["base_url"])]
    if spec.get("base_url_env"):
        cmd += ["--base-url-env", str(spec["base_url_env"])]
    if spec.get("api_key_env"):
        cmd += ["--api-key-env", str(spec["api_key_env"])]
    if spec.get("default_api_key"):
        cmd += ["--default-api-key", str(spec["default_api_key"])]
    if spec.get("temperature") is not None:
        cmd += ["--temperature", str(spec["temperature"])]
    llm_max_tok = args.llm_max_tokens if args.llm_max_tokens is not None else spec.get("max_tokens")
    if llm_max_tok is not None:
        cmd += ["--max-tokens", str(llm_max_tok)]
    if spec.get("timeout") is not None:
        cmd += ["--timeout", str(spec["timeout"])]
    if spec.get("concurrency") is not None:
        cmd += ["--concurrency", str(spec["concurrency"])]
    if spec.get("max_retries") is not None:
        cmd += ["--max-retries", str(spec["max_retries"])]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.retry_errors:
        cmd.append("--retry-errors")
    if args.fake_responses:
        cmd += ["--fake-responses", str(args.fake_responses)]
    if args.quiet:
        cmd.append("--quiet")
    return cmd


def _build_hybrid_cmd(
    python_bin: str,
    spec: Dict[str, Any],
    args: argparse.Namespace,
    eval_dir: str,
    results_dir: str,
    splits: Sequence[str],
) -> List[str]:
    cmd = [
        python_bin,
        str(REPO_ROOT / "scripts" / "eval" / "eval_hybrid_fill.py"),
        "--model",
        str(spec["model"]),
        "--slug",
        str(spec["slug"]),
        "--eval-dir",
        eval_dir,
        "--results-dir",
        results_dir,
        "--splits",
        *splits,
        "--modes",
        *args.hybrid_modes,
    ]
    if spec.get("base_url"):
        cmd += ["--base-url", str(spec["base_url"])]
    if spec.get("base_url_env"):
        cmd += ["--base-url-env", str(spec["base_url_env"])]
    if spec.get("api_key_env"):
        cmd += ["--api-key-env", str(spec["api_key_env"])]
    if spec.get("default_api_key"):
        cmd += ["--default-api-key", str(spec["default_api_key"])]
    if spec.get("temperature") is not None:
        cmd += ["--temperature", str(spec["temperature"])]
    if args.fill_max_tokens is not None:
        cmd += ["--max-tokens", str(args.fill_max_tokens)]
    if spec.get("timeout") is not None:
        cmd += ["--timeout", str(spec["timeout"])]
    if spec.get("concurrency") is not None:
        cmd += ["--concurrency", str(spec["concurrency"])]
    if spec.get("max_retries") is not None:
        cmd += ["--max-retries", str(spec["max_retries"])]
    if args.reasoning_effort is not None:
        cmd += ["--reasoning-effort", str(args.reasoning_effort)]
    if args.no_json_mode:
        cmd.append("--no-json-mode")
    if args.fill_optional:
        cmd.append("--fill-optional")
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.retry_errors:
        cmd.append("--retry-errors")
    if args.overwrite_cache:
        cmd.append("--overwrite-cache")
    if args.fake_responses:
        cmd += ["--fake-responses", str(args.fake_responses)]
    if args.quiet:
        cmd.append("--quiet")
    return cmd


def _build_export_cmd(
    python_bin: str,
    args: argparse.Namespace,
    eval_dir: str,
    results_dir: str,
) -> List[str]:
    export_dir = args.export_dir or str(Path(results_dir) / "export")
    export_script = (
        REPO_ROOT / "archive" / "scripts" / "export_v3_3_results.py"
        if "v3_3" in str(eval_dir)
        else REPO_ROOT / "scripts" / "eval" / "export_v4_results.py"
    )
    cmd = [
        python_bin,
        str(export_script),
        "--eval-dir",
        eval_dir,
        "--results-dir",
        results_dir,
        "--out-dir",
        export_dir,
        "--bootstrap-n",
        str(args.bootstrap_n),
    ]
    if args.allow_partial or (args.limit is not None and args.limit > 0):
        cmd.append("--allow-partial")
    if args.quiet:
        cmd.append("--quiet")
    return cmd


def _build_tau_cmd(
    python_bin: str,
    spec: Dict[str, Any],
    args: argparse.Namespace,
) -> List[str]:
    out_dir = args.tau_out_dir or str(Path("results/agentic") / f"tau_retail_{spec['slug']}")
    cmd = [
        python_bin,
        str(REPO_ROOT / "scripts" / "eval" / "eval_tau_bench.py"),
        "--backend",
        args.tau_backend,
        "--model",
        str(spec["model"]),
        "--spancall-checkpoint",
        str(args.spancall_checkpoint),
        "--modes",
        *args.tau_modes,
        "--out-dir",
        out_dir,
    ]
    if args.tau_device:
        cmd += ["--device", str(args.tau_device)]
    if args.tau_skip_high_risk:
        cmd.append("--skip-high-risk")
    if args.tau_limit and args.tau_limit > 0:
        cmd += ["--limit", str(args.tau_limit)]
    return cmd


def _tau_subprocess_env(spec: Dict[str, Any]) -> Dict[str, str]:
    env = dict(os.environ)
    if spec.get("base_url"):
        env["BASE_URL"] = str(spec["base_url"])
    elif spec.get("base_url_env") and os.environ.get(str(spec["base_url_env"])):
        env["BASE_URL"] = os.environ[str(spec["base_url_env"])]
    api_key_env = spec.get("api_key_env")
    if api_key_env and os.environ.get(str(api_key_env)):
        env["API_KEY"] = os.environ[str(api_key_env)]
    elif spec.get("default_api_key") and not env.get("API_KEY"):
        env["API_KEY"] = str(spec["default_api_key"])
    env["BASE_LLM_MODEL"] = str(spec["model"])
    return env


def format_macro_summary_markdown(report: Dict[str, Any]) -> str:
    """Build a markdown macro-average comparison table across all evaluated splits."""
    splits_map: Dict[str, Dict[str, Any]] = report.get("splits") or {}
    split_names = list(splits_map.keys())
    if not split_names:
        return ""

    # Preserve canonical order, then any extra systems
    seen: List[str] = []
    for s in SYSTEM_ORDER:
        if any(s in splits_map[sp] for sp in split_names):
            seen.append(s)
    for sp in split_names:
        for s in splits_map[sp]:
            if s not in seen:
                seen.append(s)

    rows_data: List[Dict[str, Any]] = []
    llm_only_tok: Optional[float] = None

    for sys_name in seen:
        per_sp = [splits_map[sp][sys_name] for sp in split_names if sys_name in splits_map[sp]]
        if not per_sp:
            continue
        k = float(len(per_sp))
        ex_f = sum(float(r.get("exact_F") or 0.0) for r in per_sp) / k
        nrm = (
            sum(
                float(((r.get("by_complexity") or {}).get("normal") or {}).get("exact_F") or 0.0)
                for r in per_sp
            )
            / k
        )
        cmp_ = (
            sum(
                float(((r.get("by_complexity") or {}).get("complex") or {}).get("exact_F") or 0.0)
                for r in per_sp
            )
            / k
        )
        pf1 = sum(float(r.get("param_F1") or 0.0) for r in per_sp) / k
        fala = sum(float(r.get("false_hit_on_A") or 0.0) for r in per_sp) / k
        lat = sum(float((r.get("latency_ms") or {}).get("mean") or 0.0) for r in per_sp) / k
        tok = (
            sum(
                float((r.get("tokens") or {}).get("prompt_tokens_mean") or 0.0)
                + float((r.get("tokens") or {}).get("completion_tokens_mean") or 0.0)
                for r in per_sp
            )
            / k
        )
        llm_pct = (
            sum(
                100.0
                * float((r.get("tokens") or {}).get("n_llm_calls") or 0.0)
                / max(int(r.get("n") or 1), 1)
                for r in per_sp
            )
            / k
        )
        if sys_name == "LLM-only":
            llm_only_tok = tok
        rows_data.append(
            {
                "system": sys_name,
                "exact_F": ex_f,
                "normal": nrm,
                "complex": cmp_,
                "param_F1": pf1,
                "false_hit_A": fala,
                "lat_ms": lat,
                "tok": tok,
                "llm_pct": llm_pct,
            }
        )

    title_splits = " + ".join(split_names)
    lines = [
        f"## Macro-Average Summary — `{report.get('slug')}` (`{report.get('model')}`)",
        f"Splits: `{title_splits}`",
        "",
        "| System | exact_F | Normal | Complex | param_F1 | false_hit_A | Lat (ms) | Tok/row | Tok Saved | LLM % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows_data:
        if llm_only_tok and llm_only_tok > 0:
            saved = 100.0 * (1.0 - r["tok"] / llm_only_tok)
            saved_str = f"{saved:+.1f}%" if r["system"] != "LLM-only" else "0.0%"
        else:
            saved_str = "—"
        lines.append(
            f"| {r['system']} | {r['exact_F']:.3f} | {r['normal']:.3f} | {r['complex']:.3f} | "
            f"{r['param_F1']:.3f} | {r['false_hit_A']:.3f} | {r['lat_ms']:.1f} | "
            f"{r['tok']:.1f} | {saved_str} | {r['llm_pct']:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run ALL SpanCall + LLM combinations (LLM-only, Router, Router+Schema, HYBRID_FILL, HYBRID_FILL+Schema, plus optional export & τ-bench) for a new LLM."
    )
    # Model / config selection (mirrors scripts/eval/eval_llm_local.py)
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML model config (e.g. configs/llm_eval_v3_3.yaml)",
    )
    p.add_argument(
        "--only", nargs="+", default=None, help="Subset of model slugs when using --config"
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="New LLM model ID (falls back to --model-env / .env)",
    )
    p.add_argument(
        "--model-env",
        type=str,
        default="BASE_LLM_MODEL",
        help="Env var holding model ID when --model is omitted",
    )
    p.add_argument(
        "--slug", type=str, default=None, help="Output folder slug (default: slugified model ID)"
    )
    p.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (overrides --base-url-env)",
    )
    p.add_argument("--base-url-env", type=str, default="BASE_URL", help="Env var holding base URL")
    p.add_argument("--api-key-env", type=str, default="API_KEY", help="Env var holding API key")
    p.add_argument(
        "--default-api-key",
        type=str,
        default=None,
        help="Fallback API key (e.g. EMPTY for local vLLM)",
    )

    # Dataset & paths
    p.add_argument(
        "--eval-dir", type=str, default=None, help="Frozen eval dir (default: data/eval_v3_3)"
    )
    p.add_argument(
        "--results-dir", type=str, default=None, help="Results root (default: results/v3_3)"
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Splits to evaluate (default: fair_hermes_eval fair_xlam_eval)",
    )
    p.add_argument(
        "--hybrid-modes", nargs="+", choices=list(HYBRID_MODES), default=list(HYBRID_MODES)
    )

    # LLM inference controls
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument(
        "--llm-max-tokens",
        type=int,
        default=None,
        help="max_tokens for Stage 1 full LLM calls (default: 1024)",
    )
    p.add_argument(
        "--fill-max-tokens",
        type=int,
        default=10000,
        help="max_tokens for Stage 2 partial-fill calls (default: 10000)",
    )
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument(
        "--reasoning-effort",
        type=str,
        default="medium",
        help="Reasoning effort for Stage 2 fill calls ('none' to omit)",
    )
    p.add_argument(
        "--no-json-mode", action="store_true", help="Disable response_format=json_object in Stage 2"
    )
    p.add_argument(
        "--fill-optional",
        action="store_true",
        help="Also ask LLM to fill optional params in Stage 2",
    )

    # Stage toggles & resumability
    p.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip Stage 1 (use existing results_dir/llm/<slug>/)",
    )
    p.add_argument(
        "--skip-hybrid", action="store_true", help="Skip Stage 2 (HYBRID_FILL / Router+Schema)"
    )
    p.add_argument("--skip-export", action="store_true", help="Skip Stage 3 (unified audit export)")
    p.add_argument(
        "--force-export", action="store_true", help="Run Stage 3 export even when --limit is set"
    )
    p.add_argument("--export-dir", type=str, default=None, help="Override export output directory")
    p.add_argument(
        "--bootstrap-n",
        type=int,
        default=10000,
        help="Bootstrap resamples in Stage 3 export (0 to skip)",
    )
    p.add_argument(
        "--allow-partial", action="store_true", help="Pass --allow-partial to Stage 3 export"
    )
    p.add_argument(
        "--retry-errors", action="store_true", help="Re-run cached rows that previously errored"
    )
    p.add_argument(
        "--overwrite-cache", action="store_true", help="Clear Stage 2 fill cache before running"
    )

    # Optional Stage 4: multi-turn agentic τ-bench
    p.add_argument(
        "--with-tau-bench",
        action="store_true",
        help="Also run Stage 4 Simple τ-bench Retail agentic eval",
    )
    p.add_argument("--tau-backend", choices=["openai", "deterministic"], default="openai")
    p.add_argument("--tau-modes", nargs="+", default=DEFAULT_TAU_MODES)
    p.add_argument("--spancall-checkpoint", type=str, default="convoicon/spancall-lean-v3-3")
    p.add_argument("--tau-device", type=str, default=None)
    p.add_argument("--tau-skip-high-risk", action="store_true")
    p.add_argument("--tau-limit", type=int, default=0)
    p.add_argument("--tau-out-dir", type=str, default=None)

    # Smoke / debugging
    p.add_argument("--limit", type=int, default=None, help="Row cap per split for fast smoke runs")
    p.add_argument(
        "--fake-responses",
        type=str,
        default=None,
        help="Offline JSONL of canned responses (no network)",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print resolved commands and exit without executing"
    )
    p.add_argument("--quiet", action="store_true")
    # Alias used internally by _resolve_model_specs
    p.set_defaults(max_tokens=1024)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)

    cfg_eval_dir = "data/eval_v3_3"
    cfg_results_dir = "results/v3_3"
    cfg_splits = list(DEFAULT_SPLITS)
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            raw_cfg = yaml.safe_load(fh) or {}
        cfg_eval_dir = str(raw_cfg.get("eval_dir") or cfg_eval_dir)
        cfg_results_dir = str(raw_cfg.get("results_dir") or cfg_results_dir)
        if raw_cfg.get("splits"):
            cfg_splits = list(raw_cfg["splits"])

    eval_dir = str(args.eval_dir or cfg_eval_dir)
    results_dir = str(args.results_dir or cfg_results_dir)
    splits = list(args.splits or cfg_splits)

    specs = _resolve_model_specs(args)
    if not specs:
        print("[run_spancall_llm_suite] no enabled models to run.", file=sys.stderr)
        return 2

    python_bin = sys.executable

    print(
        f"[run_spancall_llm_suite] models={[s['slug'] for s in specs]} | "
        f"splits={splits} | results_dir={results_dir} | dry_run={args.dry_run}",
        flush=True,
    )

    for spec in specs:
        slug = spec["slug"]

        # Stage 1: Full LLM baseline
        if not args.skip_llm:
            cmd1 = _build_llm_cmd(python_bin, spec, args, eval_dir, results_dir, splits)
            rc = _run_stage(f"Stage 1/3 — Full LLM ({slug})", cmd1, dry_run=args.dry_run)
            if rc != 0:
                return rc

        # Stage 2: All SpanCall + LLM combination modes
        if not args.skip_hybrid:
            cmd2 = _build_hybrid_cmd(python_bin, spec, args, eval_dir, results_dir, splits)
            rc = _run_stage(
                f"Stage 2/3 — SpanCall+LLM Combine ({slug})", cmd2, dry_run=args.dry_run
            )
            if rc != 0:
                return rc

            if not args.dry_run:
                summary_path = Path(results_dir) / "hybrid_fill" / slug / "summary.json"
                if summary_path.is_file():
                    report = json.loads(summary_path.read_text(encoding="utf-8"))
                    macro_md = format_macro_summary_markdown(report)
                    macro_path = summary_path.parent / "macro_summary.md"
                    macro_path.write_text(macro_md, encoding="utf-8")
                    if not args.quiet:
                        print("\n" + macro_md, flush=True)
                        print(f"Wrote {macro_path}", flush=True)

        # Stage 4 (optional): Multi-turn agentic τ-bench
        if args.with_tau_bench:
            cmd4 = _build_tau_cmd(python_bin, spec, args)
            rc = _run_stage(
                f"Stage 4 — Agentic τ-bench ({slug})",
                cmd4,
                dry_run=args.dry_run,
                env=_tau_subprocess_env(spec),
            )
            if rc != 0:
                return rc

    # Stage 3: Unified audited export (once after all models finish)
    is_smoke = args.limit is not None and args.limit > 0
    should_export = (not args.skip_export) and (not is_smoke or args.force_export)
    if should_export:
        cmd3 = _build_export_cmd(python_bin, args, eval_dir, results_dir)
        rc = _run_stage("Stage 3/3 — Unified Audit Export", cmd3, dry_run=args.dry_run)
        if rc != 0:
            return rc
    elif is_smoke and not args.skip_export and not args.quiet:
        print(
            "\n[Stage 3/3 — Unified Audit Export] Skipped on --limit smoke run "
            "(pass --force-export to run partial export).",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
