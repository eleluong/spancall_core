#!/usr/bin/env python3
"""Compare v4 vs v4.1 (ModernBERT Prefix-Causal KV Cache) in Rust & Python.

1. Runs ``spancall-bench`` KV microbenchmarks across ``--prefix-lens`` on
   ``--v4-dir`` (and ``--v4-1-dir`` when exported from Colab) to measure:
   - Uncached full forward latency (ms)
   - Prefix prefill latency (ms)
   - KV-cached suffix latency (ms) & speedup
   - Resident KV cache footprint (MB) & F32/FP16 parity ``max_abs_diff``
2. When ``--v4-1-checkpoint`` is supplied, evaluates deterministic ``data/eval_v4/``
   samples (balanced Hermes + xLAM) for dev loss, H1 tool accuracy, and H3
   parameter top-1 accuracy.
3. When ``--compare-v4-server`` is supplied, also queries a local
   ``spancall-server`` instance running v4 ``single_pass`` on the same samples
   to report v4 tool accuracy and end-to-end latency alongside v4.1.
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HEADER_RE = re.compile(
    r"=== v4\.1 KV Cache Bench \(P=(\d+), S=(\d+), kv_mb=([0-9.]+)\s*(?:MB)?, dtype=([^)]+)\) ==="
)
METRICS_RE = re.compile(
    r"uncached_full=([0-9.]+)\s*ms\s*\|\s*prefill=([0-9.]+)\s*ms\s*\|\s*"
    r"cached_suffix=([0-9.]+)\s*ms\s*\|\s*speedup=([0-9.]+)x\s*\|\s*max_abs_diff=([0-9.eE+-]+)"
)


def parse_bench_output(text: str) -> Dict[str, Any]:
    """Parse ``spancall-bench --kv-prefix-len ...`` output into a metric dict."""
    hm = HEADER_RE.search(text)
    mm = METRICS_RE.search(text)
    if not hm or not mm:
        raise RuntimeError(f"Could not parse spancall-bench output:\n{text}")
    return {
        "prefix_len": int(hm.group(1)),
        "suffix_len": int(hm.group(2)),
        "kv_mb": float(hm.group(3)),
        "dtype": hm.group(4).strip(),
        "uncached_full_ms": float(mm.group(1)),
        "prefill_ms": float(mm.group(2)),
        "cached_suffix_ms": float(mm.group(3)),
        "speedup": float(mm.group(4)),
        "max_abs_diff": float(mm.group(5)),
    }


def run_kv_bench_suite(
    bench_bin: Path,
    model_dir: Path,
    *,
    device: str,
    compute_type: str,
    prefix_lens: Sequence[int],
    suffix_len: int,
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    """Run ``spancall-bench`` over ``prefix_lens`` and collect parsed rows."""
    rows: List[Dict[str, Any]] = []
    for plen in prefix_lens:
        cmd = [
            str(bench_bin),
            "--model-dir",
            str(model_dir),
            "--device",
            device,
            "--compute-type",
            compute_type,
            "--kv-prefix-len",
            str(plen),
            "--kv-suffix-len",
            str(suffix_len),
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"spancall-bench failed (code={proc.returncode}) for {model_dir} P={plen}:\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        rows.append(parse_bench_output(proc.stdout + "\n" + proc.stderr))
    return rows


def print_kv_table(title: str, rows: Sequence[Dict[str, Any]]) -> None:
    """Print a Markdown summary table of KV benchmark results."""
    print(f"\n### {title}\n")
    print(
        "| P (prefix) | S (suffix) | Dtype | KV MB | Uncached Full (ms) | "
        "Prefill (ms) | Cached Suffix (ms) | Speedup | Max Abs Diff |"
    )
    print("|---:|---:|:---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['prefix_len']} | {r['suffix_len']} | `{r['dtype']}` | {r['kv_mb']:.1f} | "
            f"{r['uncached_full_ms']:.2f} | {r['prefill_ms']:.2f} | "
            f"{r['cached_suffix_ms']:.2f} | {r['speedup']:.2f}x | {r['max_abs_diff']:.6f} |"
        )


def load_balanced_eval_samples(eval_dir: Path, n_samples: int, seed: int = 42) -> List[Any]:
    """Load deterministic balanced Hermes + xLAM ``UnifiedSample`` objects."""
    from spancall.data.schema import UnifiedSample

    hermes_path = eval_dir / "fair_hermes_eval.jsonl"
    xlam_path = eval_dir / "fair_xlam_eval.jsonl"
    if not hermes_path.exists() or not xlam_path.exists():
        raise FileNotFoundError(f"Expected eval files under {eval_dir}")

    def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    rng = random.Random(seed)
    h_rows = _read_jsonl(hermes_path)
    x_rows = _read_jsonl(xlam_path)
    half_h = min(len(h_rows), n_samples // 2)
    half_x = min(len(x_rows), n_samples - half_h)

    picked = rng.sample(h_rows, half_h) + rng.sample(x_rows, half_x)
    rng.shuffle(picked)
    return [UnifiedSample.from_dict(d) for d in picked]


def evaluate_v4_1_checkpoint(
    checkpoint_path: str,
    samples: Sequence[Any],
    *,
    device: str = "cpu",
    batch_size: int = 4,
) -> Dict[str, float]:
    """Evaluate a trained v4.1 checkpoint on ``samples`` (loss, H1 acc, H3 top1)."""
    import torch

    from spancall.lean.tensorize import PAD_INDEX, ToolPool
    from spancall.v4_1.tensorize import collate_prefix_causal, tensorize_prefix_causal_sample
    from spancall.v4_1.train import (
        evaluate_prefix_causal_dev,
        load_v4_for_prefix_causal_finetune,
    )

    model, kv_encoder, tokenizer, _cfg = load_v4_for_prefix_causal_finetune(
        checkpoint_path, device=device
    )
    model.eval()
    kv_encoder.eval()

    pool = ToolPool([t for s in samples for t in s.tools], seed=42)
    rows: List[Dict[str, Any]] = []
    for s in samples:
        row = tensorize_prefix_causal_sample(
            s,
            tokenizer,
            tool_pool=pool,
            pack_tools=max(1, min(4, len(pool.names))),
            jitter=False,
        )
        if row is not None:
            rows.append(row)

    dev_metrics = evaluate_prefix_causal_dev(
        model,
        kv_encoder,
        rows,
        batch_size=batch_size,
        pad_token_id=int(getattr(tokenizer, "pad_token_id", 0) or 0),
        device=device,
    )

    h1_correct = 0
    h1_total = 0
    h3_correct = 0
    h3_total = 0
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = collate_prefix_causal(rows[start : start + batch_size], pad_token_id=pad_id)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            prefix_lens = batch["prefix_lens"].to(device)
            h = kv_encoder(
                input_ids=input_ids, attention_mask=attention_mask, prefix_lens=prefix_lens
            )

            # H1 Tool accuracy
            tool_pos = batch["tool_positions"].to(device)
            bsz, n_tools = tool_pos.shape
            valid_t = tool_pos >= 0
            safe_tp = tool_pos.clamp(min=0, max=h.size(1) - 1)
            t_emb = torch.gather(h, 1, safe_tp.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            t_logits = model.tool_head(t_emb, cls_embedding=h[:, 0, :]).masked_fill(~valid_t, -1e4)
            t_tgt = batch["tool_targets"].to(device)
            if t_tgt.dim() == 1:
                t_tgt = t_tgt.unsqueeze(-1)
            preds = t_logits.argmax(dim=-1)
            for b in range(bsz):
                row_tgts = [int(x) for x in t_tgt[b].tolist() if 0 <= int(x) < n_tools]
                if row_tgts:
                    h1_total += 1
                    if int(preds[b].item()) in row_tgts:
                        h1_correct += 1

            # H3 Pointer top-1 accuracy
            param_pos = batch["param_positions"].to(device)
            valid_k = param_pos >= 0
            if bool(valid_k.any()):
                safe_kp = param_pos.clamp(min=0, max=h.size(1) - 1)
                k_emb = torch.gather(h, 1, safe_kp.unsqueeze(-1).expand(-1, -1, h.size(-1)))
                cand_starts = batch["cand_starts"].to(device)
                cand_ends = batch["cand_ends"].to(device)
                p_out = model.pointer_head(
                    k_emb, h, candidate_masks={"starts": cand_starts, "ends": cand_ends}
                )
                span_logits = p_out["span_logits"]
                pos_idx = batch["pointer_positives"].to(device)
                n_cands = span_logits.size(-1)
                p_preds = span_logits.argmax(dim=-1)
                for b in range(bsz):
                    for k in range(param_pos.size(1)):
                        if not bool(valid_k[b, k]):
                            continue
                        gt_cands = {int(x) for x in pos_idx[b, k].tolist() if 0 <= int(x) < n_cands}
                        if gt_cands:
                            h3_total += 1
                            if int(p_preds[b, k].item()) in gt_cands:
                                h3_correct += 1

    return {
        "rows_evaluated": float(len(rows)),
        "dev_loss": float(dev_metrics.get("loss", 0.0)),
        "h1_tool_acc": h1_correct / max(1, h1_total),
        "h1_total": float(h1_total),
        "h3_param_top1": h3_correct / max(1, h3_total),
        "h3_total": float(h3_total),
        "pad_index": float(PAD_INDEX),
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(port: int, timeout_s: float = 30.0) -> None:
    """Poll ``/health`` via ``http.client`` directly so env HTTP_PROXY is bypassed."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            conn.close()
            if resp.status == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"spancall-server on port {port} did not become healthy in {timeout_s}s")


def evaluate_rust_server_v4(
    server_bin: Path,
    model_dir: Path,
    samples: Sequence[Any],
    *,
    device: str,
    compute_type: str,
) -> Dict[str, float]:
    """Run v4 ``spancall-server`` (``single_pass``) over ``samples`` for baseline accuracy & latency."""
    from spancall.infer.remote import RemoteResolver

    port = _find_free_port()
    cmd = [
        str(server_bin),
        "--model-dir",
        str(model_dir),
        "--device",
        device,
        "--compute-type",
        compute_type,
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_for_health(port, timeout_s=45.0)
        resolver = RemoteResolver(base_url=f"http://127.0.0.1:{port}", resolve_mode="single_pass")
        latencies_ms: List[float] = []
        tool_correct = 0
        tool_total = 0
        param_exact = 0
        param_total = 0

        for idx, s in enumerate(samples):
            t0 = time.perf_counter()
            res = resolver.try_resolve_candidates(
                s.tools, s.utterance, recent_context=s.recent_context, now=s.current_time_iso
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if idx >= 2:
                latencies_ms.append(dt_ms)

            if s.ground_truth_calls:
                gt = s.ground_truth_calls[0]
                tool_total += 1
                if res.tool_name == gt.tool_name:
                    tool_correct += 1
                pred_args = res.payload or {}
                for k, v in (gt.arguments or {}).items():
                    param_total += 1
                    if str(pred_args.get(k)) == str(v):
                        param_exact += 1

        lat_sorted = sorted(latencies_ms) if latencies_ms else [0.0]
        p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
        return {
            "samples": float(len(samples)),
            "v4_tool_acc": tool_correct / max(1, tool_total),
            "v4_param_exact": param_exact / max(1, param_total),
            "v4_mean_ms": statistics.mean(lat_sorted),
            "v4_p50_ms": statistics.median(lat_sorted),
            "v4_p95_ms": lat_sorted[p95_idx],
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare v4 vs v4.1 KV-cache latency & accuracy")
    parser.add_argument(
        "--v4-dir",
        type=Path,
        default=ROOT / "results/candle_v4_modernbert_8k_fp16",
        help="Path to v4 ModernBERT Candle bundle",
    )
    parser.add_argument(
        "--v4-1-dir",
        type=Path,
        default=None,
        help="Optional path to unpacked v4.1 Candle FP16 bundle exported from Colab",
    )
    parser.add_argument(
        "--v4-1-checkpoint",
        type=str,
        default=None,
        help="Optional path or HF repo for trained v4.1 Python checkpoint",
    )
    parser.add_argument("--device", default="metal", choices=["metal", "cpu", "cuda"])
    parser.add_argument("--compute-type", default="float16", choices=["float16", "float32"])
    parser.add_argument(
        "--prefix-lens",
        default="256,512,1024,2048",
        help="Comma-separated prefix token lengths P to benchmark",
    )
    parser.add_argument("--suffix-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "data/eval_v4")
    parser.add_argument(
        "--py-device", default="cpu", help="PyTorch device for --v4-1-checkpoint eval"
    )
    parser.add_argument(
        "--bench-bin",
        type=Path,
        default=ROOT / "rust/target/release/spancall-bench",
    )
    parser.add_argument(
        "--server-bin",
        type=Path,
        default=ROOT / "rust/target/release/spancall-server",
    )
    parser.add_argument(
        "--compare-v4-server",
        action="store_true",
        help="Also query spancall-server on --v4-dir across --eval-samples",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    prefix_lens = [int(x.strip()) for x in args.prefix_lens.split(",") if x.strip()]

    if not args.bench_bin.exists():
        raise FileNotFoundError(
            f"Missing {args.bench_bin}; build with: "
            "cargo build --manifest-path rust/Cargo.toml --release -p spancall-bench"
        )

    if args.v4_dir.exists():
        v4_rows = run_kv_bench_suite(
            args.bench_bin,
            args.v4_dir,
            device=args.device,
            compute_type=args.compute_type,
            prefix_lens=prefix_lens,
            suffix_len=args.suffix_len,
            warmup=args.warmup,
            iters=args.iters,
        )
        print_kv_table(
            f"Rust KV Cache Microbenchmark ({args.v4_dir.name}, device={args.device}, {args.compute_type})",
            v4_rows,
        )
    else:
        print(f"[skip] --v4-dir not found: {args.v4_dir}")

    if args.v4_1_dir is not None and args.v4_1_dir.exists():
        v4_1_rows = run_kv_bench_suite(
            args.bench_bin,
            args.v4_1_dir,
            device=args.device,
            compute_type=args.compute_type,
            prefix_lens=prefix_lens,
            suffix_len=args.suffix_len,
            warmup=args.warmup,
            iters=args.iters,
        )
        print_kv_table(
            f"Rust KV Cache Microbenchmark ({args.v4_1_dir.name}, device={args.device}, {args.compute_type})",
            v4_1_rows,
        )
    else:
        print(
            "\n[info] --v4-1-dir not provided or not found locally yet (waiting for Colab 20% pilot).\n"
            "Once downloaded from Colab, unpack and re-run:\n"
            "  tar -xzf candle_v4_1_modernbert_kv_fp16.tar.gz -C results && \\\n"
            "  .venv/bin/python scripts/runtime/compare_v4_vs_v4_1_rust.py "
            "--v4-1-dir results/candle_v4_1_modernbert_kv_fp16 --compare-v4-server"
        )

    samples: Optional[List[Any]] = None
    if args.v4_1_checkpoint or args.compare_v4_server:
        samples = load_balanced_eval_samples(args.eval_dir, args.eval_samples, seed=42)
        print(f"\nLoaded {len(samples)} balanced eval_v4 samples (seed=42).")

    if args.compare_v4_server and samples is not None:
        if not args.server_bin.exists():
            raise FileNotFoundError(f"Missing {args.server_bin}")
        v4_srv = evaluate_rust_server_v4(
            args.server_bin,
            args.v4_dir,
            samples,
            device=args.device,
            compute_type=args.compute_type,
        )
        print("\n### v4 Rust Single-Pass Server Baseline (eval_v4 subset)\n")
        print(
            f"- Samples: {int(v4_srv['samples'])}\n"
            f"- Tool accuracy: {v4_srv['v4_tool_acc']:.3%}\n"
            f"- Param exact match: {v4_srv['v4_param_exact']:.3%}\n"
            f"- Latency (mean / p50 / p95): {v4_srv['v4_mean_ms']:.2f} / "
            f"{v4_srv['v4_p50_ms']:.2f} / {v4_srv['v4_p95_ms']:.2f} ms"
        )

    if args.v4_1_checkpoint and samples is not None:
        v4_1_acc = evaluate_v4_1_checkpoint(
            args.v4_1_checkpoint, samples, device=args.py_device, batch_size=4
        )
        print("\n### v4.1 Prefix-Causal Checkpoint Evaluation (eval_v4 subset)\n")
        print(
            f"- Rows tensorized: {int(v4_1_acc['rows_evaluated'])}\n"
            f"- Dev loss: {v4_1_acc['dev_loss']:.4f}\n"
            f"- H1 Tool accuracy (4-tool pack): {v4_1_acc['h1_tool_acc']:.3%} "
            f"({int(v4_1_acc['h1_total'])} queries)\n"
            f"- H3 Param Top-1 accuracy: {v4_1_acc['h3_param_top1']:.3%} "
            f"({int(v4_1_acc['h3_total'])} anchors)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
