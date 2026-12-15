#!/usr/bin/env python3
"""Compare Python ``LeanResolver`` (PyTorch) against Rust ``spancall-server`` (Candle).

Runs Stage 1 neural logit parity (``/v1/forward/step1``, ``/v1/forward/step2``),
Stage 2 end-to-end resolution parity (``/v1/resolve``), optional batched resolution
(``/v1/resolve/batch``), latency/stage breakdowns, and optional ``ToolCallEvaluator``
metric deltas against ground-truth eval JSONL splits.

Usage examples:
    # 1. Offline synthetic smoke test (auto-exports bundle & auto-spawns server):
    .venv/bin/python scripts/runtime/compare_rust_python.py --synthetic --batch-size 2 --strict

    # 2. Real checkpoint against Fair Eval (200 samples):
    .venv/bin/python scripts/runtime/compare_rust_python.py \\
        --checkpoint convoicon/spancall-lean-v3-3 \\
        --data data/eval_v3_3/fair_eval_combined.jsonl \\
        --limit 200 --strict

    # 3. Connect to an already-running spancall-server (TCP or Unix socket):
    .venv/bin/python scripts/runtime/compare_rust_python.py \\
        --checkpoint ./my_ckpt --server-url http://127.0.0.1:8080 --limit 200
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.runtime.export_parity_fixtures import (  # noqa: E402
    _build_synthetic_resolver,
    _compute_neural_traces,
    _default_synthetic_samples,
)
from spancall.data.schema import ToolDefinition, UnifiedSample  # noqa: E402
from spancall.eval.toolcall.evaluator import ToolCallEvaluator  # noqa: E402
from spancall.infer.export import export_candle_bundle  # noqa: E402
from spancall.infer.remote import RemoteModelClient, RemoteResolver  # noqa: E402

_STAGE_KEYS = ("pre_ms", "mask_ms", "enc_ms", "heads_ms", "decode_ms", "post_ms")
_DEFAULT_EVAL_DATA_V4 = "data/eval_v4/fair_eval_combined.jsonl"
_DEFAULT_EVAL_DATA = "data/eval_v3_3/fair_eval_combined.jsonl"

V4_DEFAULT_MODELS: List[Dict[str, Any]] = [
    {
        "slug": "spancall_v4_modernbert_8k",
        "source": "convoicon/spancall-lean-v4-modernbert-8k",
        "trust_remote_code": False,
    },
    {
        "slug": "spancall_v4_ultrabert_32k",
        "source": "convoicon/spancall-lean-v4-ultrabert",
        "trust_remote_code": True,
    },
]


def _default_eval_data_path() -> str:
    if (_PROJECT_ROOT / _DEFAULT_EVAL_DATA_V4).is_file():
        return _DEFAULT_EVAL_DATA_V4
    return _DEFAULT_EVAL_DATA


def _slugify_checkpoint(checkpoint: str) -> str:
    for m in V4_DEFAULT_MODELS:
        if checkpoint.rstrip("/") == m["source"]:
            return str(m["slug"])
    raw = Path(checkpoint.rstrip("/")).name or checkpoint
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw)
    return cleaned.strip("_") or "model"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _locate_server_bin(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"--server-bin not found: {p}")
        return p
    for candidate in (
        _PROJECT_ROOT / "rust" / "target" / "release" / "spancall-server",
        _PROJECT_ROOT / "rust" / "target" / "debug" / "spancall-server",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find `spancall-server` binary in rust/target/{release,debug}/spancall-server. "
        "Build it with `cd rust && cargo build -p spancall-server` (or pass --server-bin / --server-url)."
    )


def _spawn_server(
    server_bin: Path,
    bundle_dir: Path,
    *,
    device: str,
    dtype: str,
    port: int,
    startup_timeout_s: float = 30.0,
) -> Tuple[subprocess.Popen[str], str]:
    cmd = [
        str(server_bin),
        "--model-dir",
        str(bundle_dir),
        "--device",
        device,
        "--dtype",
        dtype,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    client = RemoteModelClient(base_url=base_url, timeout_s=2.0)
    deadline = time.monotonic() + startup_timeout_s
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            _out, err = proc.communicate(timeout=2.0)
            raise RuntimeError(
                f"spancall-server exited early with code {rc}.\nstderr:\n{err.strip()}"
            )
        try:
            health = client.health()
            if health.get("model_loaded"):
                return proc, base_url
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.15)
    proc.terminate()
    try:
        _out, err = proc.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        _out, err = proc.communicate()
    raise TimeoutError(
        f"spancall-server did not become healthy within {startup_timeout_s:.1f}s "
        f"(last error: {last_err}).\nstderr:\n{err.strip()}"
    )


def _stop_server(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _sample_from_unified(s: UnifiedSample) -> Dict[str, Any]:
    return {
        "sample_id": s.sample_id,
        "utterance": s.utterance,
        "now": s.current_time_iso or "2026-01-01",
        "recent_context": list(s.recent_context or []),
        "tools": [
            {
                "name": t.name,
                "description": t.description,
                "risk_tier": t.risk_tier,
                "object_paths": t.object_paths,
                "parameters": [
                    {
                        "name": p.name,
                        "description": p.description,
                        "param_type": p.param_type,
                        "required": p.required,
                        "enum": p.enum,
                        "default": p.default,
                        "items_type": p.items_type,
                        "entity_class": p.entity_class,
                    }
                    for p in t.parameters
                ],
            }
            for t in s.tools
        ],
    }


def _load_samples(
    data_path: Optional[str],
    *,
    hf_dataset: Optional[str] = None,
    hf_config: Optional[str] = None,
    hf_split: Optional[str] = None,
    max_calls: int = 1,
    synthetic: bool = False,
    limit: int = 0,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Optional[List[UnifiedSample]], str]:
    if hf_split:
        from datasets import load_dataset

        ds_id = hf_dataset or "convoicon/spancall"
        ds_cfg = hf_config or "v4"
        split_names = [sp.strip() for sp in hf_split.split(",") if sp.strip()]
        unified_all: List[UnifiedSample] = []
        for sp in split_names:
            ds = load_dataset(ds_id, ds_cfg, split=sp)
            if "n_calls" in getattr(ds, "column_names", ()):
                ds = ds.filter(lambda x: x["n_calls"] <= max_calls)
            for row in ds:
                unified_all.append(UnifiedSample.from_hf_row(row))
        if limit > 0 and len(unified_all) > limit:
            rng = random.Random(seed)
            idxs = sorted(rng.sample(range(len(unified_all)), limit))
            unified = [unified_all[i] for i in idxs]
        else:
            unified = unified_all
        source_desc = f"hf://{ds_id}/{ds_cfg}[{','.join(split_names)}]"
        return [_sample_from_unified(s) for s in unified], unified, source_desc

    if data_path:
        path = Path(data_path)
        if not path.is_file():
            raise FileNotFoundError(f"Eval data file not found: {path}")
        unified_all = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    unified_all.append(UnifiedSample.from_dict(json.loads(line)))
        if limit > 0 and len(unified_all) > limit:
            rng = random.Random(seed)
            idxs = sorted(rng.sample(range(len(unified_all)), limit))
            unified = [unified_all[i] for i in idxs]
        else:
            unified = unified_all
        return [_sample_from_unified(s) for s in unified], unified, str(path)

    if synthetic:
        rows = _default_synthetic_samples()
        if limit > 0:
            rows = rows[:limit]
        return rows, None, "synthetic_default"

    raise ValueError("No dataset available; provide --data, --hf-split, or use --synthetic")


def _normalize_value(obj: Any) -> Any:
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()[:10] if type(obj) is date else obj.isoformat()
    if isinstance(obj, Mapping):
        return {str(k): _normalize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_value(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return "NaN"
    return obj


def _to_pred_dict(sample_id: str, res: Any) -> Dict[str, Any]:
    calls = [c.as_dict() for c in (getattr(res, "calls", None) or ())]
    return {
        "sample_id": sample_id,
        "hit": bool(res.hit),
        "status": str(res.status),
        "tool_name": res.tool_name,
        "payload": _normalize_value(res.payload) if res.payload is not None else None,
        "payload_partial": _normalize_value(getattr(res, "payload_partial", None) or {}),
        "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
        "accept_probability": float(getattr(res, "accept_score", 0.0) or 0.0),
        "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
        "abstain_reason": getattr(res, "abstain_reason", None),
        "calls": _normalize_value(calls),
        "features": dict(getattr(res, "features", None) or {}),
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _latency_summary(latencies_ms: Sequence[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "total_ms": 0.0}
    total = float(sum(latencies_ms))
    return {
        "count": len(latencies_ms),
        "mean_ms": total / len(latencies_ms),
        "p50_ms": _percentile(latencies_ms, 50.0),
        "p95_ms": _percentile(latencies_ms, 95.0),
        "total_ms": total,
    }


def _stage_averages(results: Sequence[Any]) -> Dict[str, float]:
    sums: Dict[str, float] = {k: 0.0 for k in _STAGE_KEYS}
    counts: Dict[str, int] = {k: 0 for k in _STAGE_KEYS}
    for res in results:
        feats = getattr(res, "features", None) or {}
        for k in _STAGE_KEYS:
            val = feats.get(k)
            if isinstance(val, (int, float)):
                sums[k] += float(val)
                counts[k] += 1
    return {k: (sums[k] / counts[k] if counts[k] else 0.0) for k in _STAGE_KEYS}


def _max_abs_diff_1d(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    return max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)


def _max_abs_diff_2d(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    if len(a) != len(b):
        return float("inf")
    return max((_max_abs_diff_1d(r1, r2) for r1, r2 in zip(a, b)), default=0.0)


def _effective_py_dtype_label(resolver: Any) -> str:
    try:
        param = next(resolver.model.parameters())
        return str(param.dtype).replace("torch.", "").lower()
    except Exception:  # noqa: BLE001
        return "unknown"


def _is_f32_label(label: str) -> bool:
    return label.strip().lower() in ("f32", "fp32", "float32")


def _evenly_spaced_slice(items: Sequence[Any], limit: int) -> List[Any]:
    if limit <= 0 or len(items) <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    step = (len(items) - 1) / (limit - 1)
    idxs = [round(i * step) for i in range(limit)]
    return [items[i] for i in idxs]


def _max_allclose_violation_1d(
    a: Sequence[float], b: Sequence[float], *, atol: float, rtol: float
) -> float:
    if len(a) != len(b):
        return float("inf")
    return max(
        (max(0.0, abs(float(x) - float(y)) - (atol + rtol * abs(float(y)))) for x, y in zip(a, b)),
        default=0.0,
    )


def _max_allclose_violation_2d(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], *, atol: float, rtol: float
) -> float:
    if len(a) != len(b):
        return float("inf")
    return max(
        (_max_allclose_violation_1d(r1, r2, atol=atol, rtol=rtol) for r1, r2 in zip(a, b)),
        default=0.0,
    )


def _compare_stage1_logits(
    py_resolver: Any,
    model_client: RemoteModelClient,
    samples: Sequence[Mapping[str, Any]],
    *,
    logits_limit: int = 0,
    atol: float = 1e-3,
    rtol: float = 1e-3,
) -> Dict[str, Any]:
    subset = _evenly_spaced_slice(samples, logits_limit)
    step1_diffs: List[Tuple[str, float, float]] = []
    step2_diffs: List[Tuple[str, float, float]] = []
    skipped = 0

    for sample in subset:
        sid = str(sample["sample_id"])
        try:
            traces = _compute_neural_traces(py_resolver, dict(sample))
        except Exception:  # noqa: BLE001 - e.g. sanitize/overflow under tiny synthetic max_seq_len
            skipped += 1
            continue

        s1 = traces.get("step1")
        if s1 and s1.get("tool_positions"):
            rust_s1 = model_client.forward_step1(
                [s1["input_ids"]],
                [s1["attention_mask"]],
                [s1["tool_positions"]],
                [s1["cls_position"]],
            )
            diff1 = _max_abs_diff_1d(rust_s1["tool_logits"][0], s1["tool_logits"])
            viol1 = _max_allclose_violation_1d(
                rust_s1["tool_logits"][0], s1["tool_logits"], atol=atol, rtol=rtol
            )
            step1_diffs.append((sid, diff1, viol1))

        s2 = traces["step2"]
        if s2.get("param_positions") and s2.get("cand_starts"):
            rust_s2 = model_client.forward_step2(
                [s2["input_ids"]],
                [s2["attention_mask"]],
                [s2["param_positions"]],
                [s2["cand_starts"]],
                [s2["cand_ends"]],
            )
            diff2 = _max_abs_diff_2d(rust_s2["span_logits"][0], s2["span_logits"])
            viol2 = _max_allclose_violation_2d(
                rust_s2["span_logits"][0], s2["span_logits"], atol=atol, rtol=rtol
            )
            step2_diffs.append((sid, diff2, viol2))

    worst_s1 = max(step1_diffs, key=lambda x: x[1], default=(None, 0.0, 0.0))
    worst_s2 = max(step2_diffs, key=lambda x: x[1], default=(None, 0.0, 0.0))
    return {
        "sampled": len(subset),
        "skipped": skipped,
        "step1_checked": len(step1_diffs),
        "step1_max_abs_diff": float(worst_s1[1]),
        "step1_max_violation": max((x[2] for x in step1_diffs), default=0.0),
        "step1_worst_sample": worst_s1[0],
        "step2_checked": len(step2_diffs),
        "step2_max_abs_diff": float(worst_s2[1]),
        "step2_max_violation": max((x[2] for x in step2_diffs), default=0.0),
        "step2_worst_sample": worst_s2[0],
    }


def _extract_eval_summary(metrics: Any) -> Dict[str, Any]:
    f_metrics = metrics.metrics_by_stratum.get("F", {})
    return {
        "exact_F": float(f_metrics.get("exact_payload_match", 0.0)),
        "hit_F": float(f_metrics.get("hit_rate", 0.0)),
        "prec_at_hit_F": float(f_metrics.get("precision_at_hit", 0.0)),
        "exact_all": float(metrics.exact_payload_match),
        "tool_accuracy": float(metrics.tool_accuracy),
        "param_f1": float(getattr(metrics, "param_f1", 0.0)),
        "hit_rate": float(metrics.hit_rate),
        "precision_at_hit": float(metrics.precision_at_hit),
        "false_hit_rate_on_a": float(metrics.false_hit_rate_on_a),
        "ece": float(metrics.ece),
        "errors": {
            "wrong_tool": int(metrics.error_wrong_tool),
            "wrong_value": int(metrics.error_wrong_value),
            "entity_swap": int(metrics.error_entity_swap),
            "duplicate_span": int(metrics.error_duplicate_span),
            "date_misparse": int(metrics.error_date_misparse),
            "extra_call": int(metrics.error_extra_call),
            "missing_call": int(metrics.error_missing_call),
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Python LeanResolver (PyTorch) against Rust spancall-server (Candle)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--synthetic", action="store_true", help="Use offline synthetic ModernBERT model"
    )
    src.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Local checkpoint dir or HF Hub repo id (repeat to compare multiple models)",
    )
    src.add_argument(
        "--both-v4",
        action="store_true",
        help="Compare both v4 checkpoints (ModernBERT-8K and UltraBERT-32K) side by side",
    )

    parser.add_argument("--token", default=None, help="Optional HF Hub token")
    parser.add_argument(
        "--attn-implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        help="PyTorch attention implementation when loading --checkpoint",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override trust_remote_code when loading --checkpoint",
    )
    parser.add_argument(
        "--data",
        default=None,
        help=f"Eval JSONL path (defaults to {_DEFAULT_EVAL_DATA} when --checkpoint is set without --hf-split)",
    )
    parser.add_argument(
        "--hf-dataset",
        default="convoicon/spancall",
        help="HF dataset repo ID when --hf-split is used",
    )
    parser.add_argument(
        "--hf-config",
        default="v4",
        help="HF dataset config name when --hf-split is used",
    )
    parser.add_argument(
        "--hf-split",
        default=None,
        help="Optional HF split(s), comma-separated (e.g. 'hermes_eval,xlam_eval')",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max samples to compare (0 = all)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed when --limit < total")
    parser.add_argument(
        "--max-calls", type=int, default=1, help="max_calls option on both resolvers"
    )

    parser.add_argument(
        "--py-device",
        default="auto",
        choices=["cpu", "cuda", "mps", "auto"],
        help="Python PyTorch device (default: auto -> GPU if available)",
    )
    parser.add_argument(
        "--py-dtype",
        default="auto",
        choices=["fp32", "fp16", "bf16", "auto"],
        help="Python PyTorch dtype (default: auto)",
    )
    parser.add_argument(
        "--rust-device",
        default="auto",
        choices=["cpu", "cuda", "metal", "auto"],
        help="Rust Candle device when auto-spawning spancall-server (default: auto -> GPU if available)",
    )
    parser.add_argument(
        "--rust-dtype",
        default="auto",
        choices=["fp32", "fp16", "bf16", "auto"],
        help="Rust Candle dtype when auto-spawning spancall-server (default: auto)",
    )

    parser.add_argument("--bundle-dir", default=None, help="Pre-exported Candle bundle directory")
    parser.add_argument("--out", default=None, help="Output directory to persist bundle & report")
    parser.add_argument("--report", default=None, help="Write JSON comparison report to this path")
    parser.add_argument("--server-url", default=None, help="Existing spancall-server HTTP URL")
    parser.add_argument("--unix-socket", default=None, help="Existing spancall-server Unix socket")
    parser.add_argument("--server-bin", default=None, help="Path to spancall-server executable")
    parser.add_argument("--timeout-s", type=float, default=120.0, help="HTTP/startup timeout (s)")

    parser.add_argument(
        "--check-logits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Stage 1 /v1/forward/step1 and /v1/forward/step2 logit parity checks",
    )
    parser.add_argument(
        "--logits-limit",
        type=int,
        default=50,
        help="Max evenly-spaced samples for Stage 1 logit check (0 = all samples)",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Unmeasured warmup calls per side")
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
        help="If > 1, run Stage 2 full-eval using resolve_candidates_batch in chunks of this size",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=min(8, os.cpu_count() or 2),
        help="Worker threads for Python resolve_candidates_batch preprocessing",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="If > 0, also benchmark and verify /v1/resolve/batch vs single-call parity",
    )
    parser.add_argument("--show-diffs", type=int, default=10, help="Max sample diffs to print")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any parity gate fails",
    )
    return parser.parse_args(argv)


def _run_single_comparison(
    args: argparse.Namespace,
    *,
    samples: List[Dict[str, Any]],
    unified_samples: Optional[List[UnifiedSample]],
    data_source: str,
    checkpoint: Optional[str],
    trust_remote_code: Optional[bool],
    out_dir: Optional[Path],
    report_path_override: Optional[Path],
    slug: Optional[str] = None,
) -> Tuple[Dict[str, Any], int]:
    if args.synthetic:
        eff_py_device = "cpu" if args.py_device == "auto" else args.py_device
        eff_rust_device = "cpu" if args.rust_device == "auto" else args.rust_device
        eff_rust_dtype = "fp32" if args.rust_dtype == "auto" else args.rust_dtype
        py_resolver, rc = _build_synthetic_resolver(seed=args.seed)
        if eff_py_device in ("cuda", "mps") and py_resolver.model is not None:
            py_resolver.model.to(eff_py_device)
    else:
        assert checkpoint is not None
        from spancall.hub import _resolve_file, load_resolver

        hf_token = args.token or os.environ.get("HF_TOKEN") or None
        with open(
            _resolve_file(checkpoint, "resolve_config.json", hf_token), encoding="utf-8"
        ) as fh:
            rc = json.load(fh)
        eff_py_device = args.py_device
        eff_rust_device = args.rust_device
        eff_rust_dtype = args.rust_dtype
        py_device_arg = None if args.py_device == "auto" else args.py_device
        py_resolver = load_resolver(
            checkpoint,
            device=py_device_arg,
            token=hf_token,
            attn_implementation=args.attn_implementation,
            torch_dtype=args.py_dtype,
            trust_remote_code=trust_remote_code,
        )

    py_resolver.max_calls = max(1, int(args.max_calls))
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    proc: Optional[subprocess.Popen[str]] = None
    temp_ctx = (
        tempfile.TemporaryDirectory(prefix="spancall_cmp_")
        if (
            args.bundle_dir is None
            and out_dir is None
            and not args.server_url
            and not args.unix_socket
        )
        else nullcontext()
    )

    try:
        with temp_ctx as tmp_dir:
            if args.server_url or args.unix_socket:
                server_url = args.server_url
                unix_socket = args.unix_socket
                bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None
            else:
                if args.bundle_dir:
                    bundle_dir = Path(args.bundle_dir)
                else:
                    bundle_dir = (out_dir / "bundle") if out_dir else (Path(tmp_dir) / "bundle")
                    export_dtype = "fp32" if eff_rust_dtype == "auto" else eff_rust_dtype
                    export_candle_bundle(
                        py_resolver.model,
                        py_resolver.tokenizer,
                        bundle_dir,
                        resolve_config=rc,
                        backbone_dtype=export_dtype,
                    )
                server_bin = _locate_server_bin(args.server_bin)
                port = _find_free_port()
                proc, server_url = _spawn_server(
                    server_bin,
                    bundle_dir,
                    device=eff_rust_device,
                    dtype=eff_rust_dtype,
                    port=port,
                    startup_timeout_s=max(10.0, args.timeout_s),
                )
                unix_socket = None

            model_client = RemoteModelClient(
                base_url=server_url,
                unix_socket=unix_socket,
                timeout_s=args.timeout_s,
            )
            health = model_client.health()
            info = model_client.info()

            rust_resolver = RemoteResolver(
                base_url=server_url,
                unix_socket=unix_socket,
                timeout_s=args.timeout_s,
                max_calls=py_resolver.max_calls,
                call_min_prob=float(getattr(py_resolver, "call_min_prob", 0.25)),
                call_min_prob_ratio=float(getattr(py_resolver, "call_min_prob_ratio", 0.5)),
                min_joint_margin=getattr(py_resolver, "min_joint_margin", None),
                min_confidence=getattr(py_resolver, "min_confidence", None),
                min_posterior=getattr(py_resolver, "min_posterior", None),
                collapse_guard=bool(getattr(py_resolver, "collapse_guard", True)),
                prevent_param_collapse=bool(getattr(py_resolver, "prevent_param_collapse", True)),
                list_decode=bool(getattr(py_resolver, "list_decode", True)),
                temperature=float(getattr(py_resolver, "temperature", 1.0)),
                candidate_pack_fill=str(getattr(py_resolver, "candidate_pack_fill", "stratified")),
            )

            # Warmup
            for s in samples[: max(0, args.warmup)]:
                w_tools = [ToolDefinition.from_dict(t) for t in s["tools"]]
                py_resolver.try_resolve_candidates(
                    w_tools,
                    s["utterance"],
                    recent_context=s.get("recent_context"),
                    now=s.get("now"),
                )
                rust_resolver.try_resolve_candidates(
                    w_tools,
                    s["utterance"],
                    recent_context=s.get("recent_context"),
                    now=s.get("now"),
                )

            py_eff_dtype = _effective_py_dtype_label(py_resolver)
            rust_eff_dtype = str(health.get("dtype", eff_rust_dtype))
            both_f32 = _is_f32_label(py_eff_dtype) and _is_f32_label(rust_eff_dtype)
            logit_tol = 1e-3 if both_f32 else 1e-2

            # Stage 1 neural logit parity
            stage1_summary: Optional[Dict[str, Any]] = None
            if args.check_logits:
                stage1_summary = _compare_stage1_logits(
                    py_resolver,
                    model_client,
                    samples,
                    logits_limit=args.logits_limit,
                    atol=logit_tol,
                    rtol=logit_tol,
                )

            # Stage 2 end-to-end comparison
            n = len(samples)
            py_results: List[Any] = []
            rust_results: List[Any] = []
            py_latencies: List[float] = []
            rust_latencies: List[float] = []
            mismatches: List[Dict[str, Any]] = []

            exact_counts = {"hit": 0, "status": 0, "tool_name": 0, "payload": 0}
            margin_diffs: List[float] = []
            conf_diffs: List[float] = []

            if args.eval_batch_size > 1:
                bs = args.eval_batch_size
                t_py_b0 = time.perf_counter()
                for start in range(0, n, bs):
                    chunk = samples[start : start + bs]
                    py_items = [
                        {
                            "candidate_schemas": [ToolDefinition.from_dict(t) for t in s["tools"]],
                            "utterance": s["utterance"],
                            "recent_context": s.get("recent_context"),
                            "now": s.get("now"),
                        }
                        for s in chunk
                    ]
                    py_chunk_res = py_resolver.resolve_candidates_batch(
                        py_items, batch_size=bs, num_workers=args.eval_workers
                    )
                    py_results.extend(py_chunk_res)
                    for r in py_chunk_res:
                        py_latencies.append(float(getattr(r, "latency_ms", 0.0) or 0.0))
                py_wall_ms = (time.perf_counter() - t_py_b0) * 1000.0

                t_ru_b0 = time.perf_counter()
                for start in range(0, n, bs):
                    chunk = samples[start : start + bs]
                    rust_items = [
                        {
                            "tools": [ToolDefinition.from_dict(t) for t in s["tools"]],
                            "utterance": s["utterance"],
                            "recent_context": s.get("recent_context"),
                            "now": s.get("now"),
                        }
                        for s in chunk
                    ]
                    rust_chunk_res = rust_resolver.resolve_candidates_batch(rust_items)
                    rust_results.extend(rust_chunk_res)
                    for r in rust_chunk_res:
                        rust_latencies.append(float(getattr(r, "latency_ms", 0.0) or 0.0))
                    done = min(start + bs, n)
                    if done == n or done % max(bs, n // 10) < bs:
                        print(f"[compare] batched progress: {done}/{n}", flush=True)
                rust_wall_ms = (time.perf_counter() - t_ru_b0) * 1000.0

                for s, py_res, rust_res in zip(samples, py_results, rust_results):
                    sid = str(s["sample_id"])
                    py_payload = _normalize_value(py_res.payload)
                    rust_payload = _normalize_value(rust_res.payload)
                    diff_fields: List[str] = []
                    if bool(py_res.hit) == bool(rust_res.hit):
                        exact_counts["hit"] += 1
                    else:
                        diff_fields.append("hit")
                    if str(py_res.status) == str(rust_res.status):
                        exact_counts["status"] += 1
                    else:
                        diff_fields.append("status")
                    if py_res.tool_name == rust_res.tool_name:
                        exact_counts["tool_name"] += 1
                    else:
                        diff_fields.append("tool_name")
                    if py_payload == rust_payload:
                        exact_counts["payload"] += 1
                    else:
                        diff_fields.append("payload")
                    margin_diffs.append(
                        abs(float(py_res.joint_margin) - float(rust_res.joint_margin))
                    )
                    conf_diffs.append(abs(float(py_res.confidence) - float(rust_res.confidence)))
                    if diff_fields:
                        mismatches.append(
                            {
                                "sample_id": sid,
                                "diff_fields": diff_fields,
                                "python": {
                                    "hit": bool(py_res.hit),
                                    "status": py_res.status,
                                    "tool_name": py_res.tool_name,
                                    "payload": py_payload,
                                    "joint_margin": float(py_res.joint_margin),
                                    "abstain_reason": py_res.abstain_reason,
                                },
                                "rust": {
                                    "hit": bool(rust_res.hit),
                                    "status": rust_res.status,
                                    "tool_name": rust_res.tool_name,
                                    "payload": rust_payload,
                                    "joint_margin": float(rust_res.joint_margin),
                                    "abstain_reason": rust_res.abstain_reason,
                                },
                            }
                        )
            else:
                progress_every = max(1, min(100, n // 10 or 1))
                t_loop0 = time.perf_counter()
                for idx, s in enumerate(samples, 1):
                    sid = str(s["sample_id"])
                    tools = [ToolDefinition.from_dict(t) for t in s["tools"]]

                    t0 = time.perf_counter()
                    py_res = py_resolver.try_resolve_candidates(
                        tools,
                        s["utterance"],
                        recent_context=s.get("recent_context"),
                        now=s.get("now"),
                    )
                    py_latencies.append((time.perf_counter() - t0) * 1000.0)

                    t1 = time.perf_counter()
                    rust_res = rust_resolver.try_resolve_candidates(
                        tools,
                        s["utterance"],
                        recent_context=s.get("recent_context"),
                        now=s.get("now"),
                    )
                    rust_latencies.append((time.perf_counter() - t1) * 1000.0)

                    py_results.append(py_res)
                    rust_results.append(rust_res)

                    py_payload = _normalize_value(py_res.payload)
                    rust_payload = _normalize_value(rust_res.payload)

                    diff_fields = []
                    if bool(py_res.hit) == bool(rust_res.hit):
                        exact_counts["hit"] += 1
                    else:
                        diff_fields.append("hit")

                    if str(py_res.status) == str(rust_res.status):
                        exact_counts["status"] += 1
                    else:
                        diff_fields.append("status")

                    if py_res.tool_name == rust_res.tool_name:
                        exact_counts["tool_name"] += 1
                    else:
                        diff_fields.append("tool_name")

                    if py_payload == rust_payload:
                        exact_counts["payload"] += 1
                    else:
                        diff_fields.append("payload")

                    margin_diffs.append(
                        abs(float(py_res.joint_margin) - float(rust_res.joint_margin))
                    )
                    conf_diffs.append(abs(float(py_res.confidence) - float(rust_res.confidence)))

                    if diff_fields:
                        mismatches.append(
                            {
                                "sample_id": sid,
                                "diff_fields": diff_fields,
                                "python": {
                                    "hit": bool(py_res.hit),
                                    "status": py_res.status,
                                    "tool_name": py_res.tool_name,
                                    "payload": py_payload,
                                    "joint_margin": float(py_res.joint_margin),
                                    "abstain_reason": py_res.abstain_reason,
                                },
                                "rust": {
                                    "hit": bool(rust_res.hit),
                                    "status": rust_res.status,
                                    "tool_name": rust_res.tool_name,
                                    "payload": rust_payload,
                                    "joint_margin": float(rust_res.joint_margin),
                                    "abstain_reason": rust_res.abstain_reason,
                                },
                            }
                        )
                    if n >= 20 and (idx % progress_every == 0 or idx == n):
                        elapsed_s = time.perf_counter() - t_loop0
                        print(
                            f"[compare] {idx}/{n} ({idx * 100.0 / n:.0f}%) | "
                            f"payload_match={exact_counts['payload']}/{idx} | elapsed={elapsed_s:.1f}s",
                            flush=True,
                        )
                py_wall_ms = float(sum(py_latencies))
                rust_wall_ms = float(sum(rust_latencies))

            # Optional /v1/resolve/batch parity & throughput check
            batch_summary: Optional[Dict[str, Any]] = None
            if args.batch_size > 0:
                batch_items = [
                    {
                        "tools": [ToolDefinition.from_dict(t) for t in s["tools"]],
                        "utterance": s["utterance"],
                        "recent_context": s.get("recent_context"),
                        "now": s.get("now"),
                    }
                    for s in samples
                ]
                batch_results: List[Any] = []
                t_b0 = time.perf_counter()
                for start in range(0, len(batch_items), args.batch_size):
                    chunk = batch_items[start : start + args.batch_size]
                    batch_results.extend(rust_resolver.resolve_candidates_batch(chunk))
                batch_total_ms = (time.perf_counter() - t_b0) * 1000.0
                batch_mismatches = 0
                for single_r, batch_r in zip(rust_results, batch_results):
                    if (
                        bool(single_r.hit) != bool(batch_r.hit)
                        or str(single_r.status) != str(batch_r.status)
                        or single_r.tool_name != batch_r.tool_name
                        or _normalize_value(single_r.payload) != _normalize_value(batch_r.payload)
                    ):
                        batch_mismatches += 1
                batch_summary = {
                    "batch_size": args.batch_size,
                    "total_ms": batch_total_ms,
                    "throughput_req_s": (len(samples) / (batch_total_ms / 1000.0))
                    if batch_total_ms > 0
                    else 0.0,
                    "single_vs_batch_mismatches": batch_mismatches,
                }

            # Optional ToolCallEvaluator comparison when ground truth UnifiedSamples exist
            py_preds = [_to_pred_dict(str(s["sample_id"]), r) for s, r in zip(samples, py_results)]
            rust_preds = [
                _to_pred_dict(str(s["sample_id"]), r) for s, r in zip(samples, rust_results)
            ]
            if out_dir is not None:
                (out_dir / "py_preds.jsonl").write_text(
                    "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in py_preds),
                    encoding="utf-8",
                )
                (out_dir / "rust_preds.jsonl").write_text(
                    "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in rust_preds),
                    encoding="utf-8",
                )

            eval_summary: Optional[Dict[str, Any]] = None
            if unified_samples is not None:
                evaluator = ToolCallEvaluator()
                py_eval = _extract_eval_summary(evaluator.evaluate(unified_samples, py_preds))
                rust_eval = _extract_eval_summary(evaluator.evaluate(unified_samples, rust_preds))
                deltas_pp = {
                    k: (float(rust_eval[k]) - float(py_eval[k])) * 100.0
                    for k, v in py_eval.items()
                    if isinstance(v, (int, float))
                }
                eval_summary = {
                    "python": py_eval,
                    "rust": rust_eval,
                    "delta_pp": deltas_pp,
                }

            py_lat = _latency_summary(py_latencies)
            py_lat["wall_ms"] = py_wall_ms
            rust_lat = _latency_summary(rust_latencies)
            rust_lat["wall_ms"] = rust_wall_ms
            speedup = (py_wall_ms / rust_wall_ms) if rust_wall_ms > 0 else 0.0

            gate_failures: List[str] = []
            if stage1_summary is not None:
                if (
                    stage1_summary["step1_checked"] > 0
                    and stage1_summary["step1_max_violation"] > 0.0
                ):
                    gate_failures.append(
                        f"step1_max_abs_diff={stage1_summary['step1_max_abs_diff']:.6g} exceeds allclose(atol={logit_tol}, rtol={logit_tol})"
                    )
                if (
                    stage1_summary["step2_checked"] > 0
                    and stage1_summary["step2_max_violation"] > 0.0
                ):
                    gate_failures.append(
                        f"step2_max_abs_diff={stage1_summary['step2_max_abs_diff']:.6g} exceeds allclose(atol={logit_tol}, rtol={logit_tol})"
                    )
            if batch_summary is not None and batch_summary["single_vs_batch_mismatches"] > 0:
                gate_failures.append(
                    f"batch_mismatches={batch_summary['single_vs_batch_mismatches']}"
                )
            if eval_summary is not None:
                if abs(eval_summary["delta_pp"]["exact_F"]) > 0.1:
                    gate_failures.append(
                        f"|delta_exact_F|={abs(eval_summary['delta_pp']['exact_F']):.3f} pp > 0.1 pp"
                    )
                if abs(eval_summary["delta_pp"]["param_f1"]) > 0.1:
                    gate_failures.append(
                        f"|delta_param_f1|={abs(eval_summary['delta_pp']['param_f1']):.3f} pp > 0.1 pp"
                    )
            if both_f32 and mismatches:
                gate_failures.append(f"fp32_stage2_mismatches={len(mismatches)}")

            report = {
                "slug": slug,
                "checkpoint": checkpoint if not args.synthetic else "synthetic",
                "n_samples": n,
                "data_source": data_source,
                "eval_batch_size": args.eval_batch_size,
                "server": {
                    "url": server_url,
                    "unix_socket": unix_socket,
                    "bundle_dir": str(bundle_dir) if bundle_dir else None,
                    "health": health,
                    "info": info,
                },
                "python_runtime": {"device": eff_py_device, "dtype": py_eff_dtype},
                "logit_tolerance": logit_tol,
                "stage1": stage1_summary,
                "stage2": {
                    "agreement": {k: exact_counts[k] / n for k in exact_counts},
                    "exact_counts": exact_counts,
                    "joint_margin_max_abs_diff": max(margin_diffs, default=0.0),
                    "confidence_max_abs_diff": max(conf_diffs, default=0.0),
                    "n_mismatches": len(mismatches),
                    "mismatches": mismatches,
                },
                "batch": batch_summary,
                "eval": eval_summary,
                "latency": {
                    "python": py_lat,
                    "rust": rust_lat,
                    "speedup_x": speedup,
                    "python_stages_ms": _stage_averages(py_results),
                    "rust_stages_ms": _stage_averages(rust_results),
                },
                "gate_failures": gate_failures,
            }

            report_path: Optional[Path] = None
            if report_path_override is not None:
                report_path = report_path_override
            elif out_dir is not None:
                report_path = out_dir / "comparison_report.json"
            if report_path is not None:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            _print_summary(report, report_path=report_path, show_diffs=max(0, args.show_diffs))

            rc_code = 1 if (args.strict and gate_failures) else 0
            return report, rc_code
    finally:
        _stop_server(proc)


def _print_multi_model_summary(
    reports: Mapping[str, Dict[str, Any]],
    *,
    report_path: Optional[Path],
) -> None:
    print("\n" + "=" * 96)
    print("SpanCall Multi-Model Comparison (Python PyTorch vs Rust Candle)")
    print("=" * 96)
    header = (
        f"{'Model':<28} {'Backbone':<11} {'S1 max':>9} {'S2 payl%':>9} "
        f"{'Py exF%':>8} {'Ru exF%':>8} {'Py ms':>7} {'Ru ms':>7} {'Spdup':>6} {'Gate':<6}"
    )
    print(header)
    print("-" * len(header))
    for slug, rep in reports.items():
        bb = str((rep.get("server") or {}).get("info", {}).get("backbone_type") or "?")
        s1 = rep.get("stage1")
        s1_max = (
            max(float(s1["step1_max_abs_diff"]), float(s1["step2_max_abs_diff"]))
            if s1 is not None
            else float("nan")
        )
        s1_str = f"{s1_max:.2e}" if s1 is not None else "n/a"
        s2_pay = float(rep["stage2"]["agreement"]["payload"]) * 100.0
        ev = rep.get("eval")
        py_exf = f"{ev['python']['exact_F'] * 100.0:7.2f}%" if ev is not None else "    n/a "
        ru_exf = f"{ev['rust']['exact_F'] * 100.0:7.2f}%" if ev is not None else "    n/a "
        py_ms = float(rep["latency"]["python"]["mean_ms"])
        ru_ms = float(rep["latency"]["rust"]["mean_ms"])
        spdup = float(rep["latency"]["speedup_x"])
        gate = "FAIL" if rep.get("gate_failures") else "PASS"
        print(
            f"{slug:<28} {bb:<11} {s1_str:>9} {s2_pay:>8.2f}% "
            f"{py_exf:>8} {ru_exf:>8} {py_ms:>7.2f} {ru_ms:>7.2f} {spdup:>5.2f}x {gate:<6}"
        )
    if report_path is not None:
        print(f"Combined report written to: {report_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    model_specs: List[Dict[str, Any]] = []
    if args.synthetic:
        model_specs.append({"slug": "synthetic", "source": None, "trust_remote_code": None})
    elif args.both_v4:
        for m in V4_DEFAULT_MODELS:
            model_specs.append(
                {
                    "slug": m["slug"],
                    "source": m["source"],
                    "trust_remote_code": (
                        args.trust_remote_code
                        if args.trust_remote_code is not None
                        else m["trust_remote_code"]
                    ),
                }
            )
    else:
        for ckpt in args.checkpoint or []:
            default_trc = True if "ultrabert" in ckpt.lower() else None
            model_specs.append(
                {
                    "slug": _slugify_checkpoint(ckpt),
                    "source": ckpt,
                    "trust_remote_code": (
                        args.trust_remote_code
                        if args.trust_remote_code is not None
                        else default_trc
                    ),
                }
            )

    multi = len(model_specs) > 1
    if multi and (args.server_url or args.unix_socket or args.bundle_dir):
        print(
            "[compare] --server-url, --unix-socket, and --bundle-dir cannot be used when comparing multiple models.",
            file=sys.stderr,
        )
        return 2

    data_path = args.data
    if data_path is None and not args.synthetic and not args.hf_split:
        data_path = _default_eval_data_path()

    samples, unified_samples, data_source = _load_samples(
        data_path,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        max_calls=args.max_calls,
        synthetic=args.synthetic,
        limit=args.limit,
        seed=args.seed,
    )
    if not samples:
        print("[compare] No samples loaded.", file=sys.stderr)
        return 2

    if not multi:
        spec = model_specs[0]
        _report, rc_code = _run_single_comparison(
            args,
            samples=samples,
            unified_samples=unified_samples,
            data_source=data_source,
            checkpoint=spec["source"],
            trust_remote_code=spec["trust_remote_code"],
            out_dir=Path(args.out) if args.out else None,
            report_path_override=Path(args.report) if args.report else None,
            slug=spec["slug"],
        )
        return rc_code

    import gc

    import torch

    base_out = Path(args.out) if args.out else None
    if base_out is not None:
        base_out.mkdir(parents=True, exist_ok=True)

    reports: Dict[str, Dict[str, Any]] = {}
    any_failed = False
    for spec in model_specs:
        slug = str(spec["slug"])
        print(f"\n>>> Comparing model: {slug} ({spec['source']})", flush=True)
        model_out = (base_out / slug) if base_out is not None else None
        rep, rc_code = _run_single_comparison(
            args,
            samples=samples,
            unified_samples=unified_samples,
            data_source=data_source,
            checkpoint=spec["source"],
            trust_remote_code=spec["trust_remote_code"],
            out_dir=model_out,
            report_path_override=(model_out / "comparison_report.json")
            if model_out is not None
            else None,
            slug=slug,
        )
        reports[slug] = rep
        if rc_code != 0:
            any_failed = True
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    combined = {
        "n_samples": len(samples),
        "data_source": data_source,
        "models": reports,
        "gate_failures": {
            slug: rep["gate_failures"] for slug, rep in reports.items() if rep["gate_failures"]
        },
    }
    combined_path: Optional[Path] = None
    if args.report:
        combined_path = Path(args.report)
    elif base_out is not None:
        combined_path = base_out / "multi_model_comparison_report.json"
    if combined_path is not None:
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        combined_path.write_text(
            json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    _print_multi_model_summary(reports, report_path=combined_path)
    return 1 if any_failed else 0


def _print_summary(
    report: Mapping[str, Any],
    *,
    report_path: Optional[Path],
    show_diffs: int,
) -> None:
    n = int(report["n_samples"])
    health = report["server"]["health"]
    info = report["server"]["info"]
    py_rt = report["python_runtime"]
    print("=" * 72)
    print("SpanCall Python (PyTorch) vs Rust (Candle) Comparison")
    print("=" * 72)
    print(
        f"Samples: {n} | Source: {report.get('data_source', 'n/a')} | eval_bs={report.get('eval_batch_size', 1)}\n"
        f"Backbone: {info.get('backbone_type')} ({info.get('backbone_name')}) | "
        f"Py={py_rt['device']}/{py_rt['dtype']} | Rust={health.get('device')}/{health.get('dtype')}"
    )

    s1 = report.get("stage1")
    if s1 is not None:
        tol = report["logit_tolerance"]
        print(
            f"[Stage 1 Logits | gate < {tol:.0e}] "
            f"step1(n={s1['step1_checked']}): max_abs_diff={s1['step1_max_abs_diff']:.6g} | "
            f"step2(n={s1['step2_checked']}): max_abs_diff={s1['step2_max_abs_diff']:.6g}"
        )

    s2 = report["stage2"]
    cnt = s2["exact_counts"]
    agr = s2["agreement"]
    print(
        f"[Stage 2 Resolve] "
        f"hit={cnt['hit']}/{n} ({agr['hit'] * 100:.2f}%) | "
        f"status={cnt['status']}/{n} ({agr['status'] * 100:.2f}%) | "
        f"tool={cnt['tool_name']}/{n} ({agr['tool_name'] * 100:.2f}%) | "
        f"payload={cnt['payload']}/{n} ({agr['payload'] * 100:.2f}%)"
    )
    print(
        f"  max_abs_diff: joint_margin={s2['joint_margin_max_abs_diff']:.6g} | "
        f"confidence={s2['confidence_max_abs_diff']:.6g}"
    )

    batch = report.get("batch")
    if batch is not None:
        print(
            f"[Stage 2 Batch (bs={batch['batch_size']})] "
            f"total={batch['total_ms']:.2f} ms ({batch['throughput_req_s']:.1f} req/s) | "
            f"single_vs_batch_mismatches={batch['single_vs_batch_mismatches']}"
        )

    ev = report.get("eval")
    if ev is not None:
        py_e = ev["python"]
        ru_e = ev["rust"]
        dp = ev["delta_pp"]
        print("[ToolCallEvaluator]")
        for key in (
            "exact_F",
            "exact_all",
            "tool_accuracy",
            "param_f1",
            "hit_rate",
            "precision_at_hit",
            "false_hit_rate_on_a",
            "ece",
        ):
            print(
                f"  {key:<20} Py={py_e[key] * 100:6.2f}% | Rust={ru_e[key] * 100:6.2f}% | delta={dp[key]:+7.3f} pp"
            )
        py_err = py_e.get("errors") or {}
        ru_err = ru_e.get("errors") or {}
        print(
            "  Errors (Py / Rust): "
            + " | ".join(f"{k}={py_err.get(k, 0)}/{ru_err.get(k, 0)}" for k in py_err)
        )

    lat = report["latency"]
    py_l = lat["python"]
    ru_l = lat["rust"]
    print(
        f"[Latency] "
        f"Py mean={py_l['mean_ms']:.2f}ms p50={py_l['p50_ms']:.2f}ms p95={py_l['p95_ms']:.2f}ms | "
        f"Rust mean={ru_l['mean_ms']:.2f}ms p50={ru_l['p50_ms']:.2f}ms p95={ru_l['p95_ms']:.2f}ms | "
        f"Speedup={lat['speedup_x']:.2f}x"
    )
    py_st = lat["python_stages_ms"]
    ru_st = lat["rust_stages_ms"]
    print(
        "  Stages (mean ms): "
        + " | ".join(f"{k}: Py={py_st[k]:.2f} Rust={ru_st[k]:.2f}" for k in _STAGE_KEYS)
    )

    mismatches = s2["mismatches"]
    if mismatches and show_diffs > 0:
        print(
            f"\nFirst {min(show_diffs, len(mismatches))} of {len(mismatches)} Stage-2 mismatch(es):"
        )
        for m in mismatches[:show_diffs]:
            print(
                f"  - {m['sample_id']} ({', '.join(m['diff_fields'])}): "
                f"Py=({m['python']['status']}, {m['python']['tool_name']}, {m['python']['payload']}) vs "
                f"Rust=({m['rust']['status']}, {m['rust']['tool_name']}, {m['rust']['payload']})"
            )

    if report_path is not None:
        print(f"Report written to: {report_path}")

    failures = report["gate_failures"]
    if failures:
        print("GATE FAILURES: " + "; ".join(failures))
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    sys.exit(main())
