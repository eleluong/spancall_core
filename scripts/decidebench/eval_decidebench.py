#!/usr/bin/env python3
"""Evaluate SpanCall (via Rust spancall-server) on choyiny/decidebench.

Compares two out-of-the-box H1 formulations on DecideBench (v2 default, 450 items / 225 pairs):
  1. multi_tool:    1 zero-param tool per option (1 forward pass per item).
  2. binary_yes_no: 2 zero-param tools ('yes', 'no') evaluated one-vs-rest over each option
                    (K forward passes per item, batched per item via /v1/resolve/batch).
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class SimpleHTTPClient:
    def __init__(
        self, base_url: str | None = None, unix_socket: str | None = None, timeout: float = 120.0
    ):
        self.unix_socket = unix_socket
        self.timeout = timeout
        if unix_socket:
            self.host = "localhost"
            self.port = None
        else:
            parsed = urlparse(base_url or "http://127.0.0.1:8080")
            self.host = parsed.hostname or "127.0.0.1"
            self.port = parsed.port or 80

    def _connect(self) -> http.client.HTTPConnection:
        if self.unix_socket:
            conn = http.client.HTTPConnection("localhost", timeout=self.timeout)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect(self.unix_socket)
            conn.sock = sock
            return conn
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def get_json(self, path: str) -> Any:
        conn = self._connect()
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status >= 400:
                raise RuntimeError(
                    f"GET {path} -> {resp.status}: {body.decode('utf-8', 'replace')}"
                )
            return json.loads(body)
        finally:
            conn.close()

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        conn = self._connect()
        try:
            raw = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status >= 400:
                raise RuntimeError(
                    f"POST {path} -> {resp.status}: {body.decode('utf-8', 'replace')}"
                )
            return json.loads(body)
        finally:
            conn.close()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_multi_tool_request(item: dict[str, Any]) -> dict[str, Any]:
    tools = [
        {
            "name": opt["key"],
            "description": opt["description"],
            "parameters": [],
        }
        for opt in item["options"]
    ]
    utterance = f"{item['question']}\n\n{item['state']}"
    return {
        "utterance": utterance,
        "tools": tools,
        "options": {
            "resolve_mode": "single_pass",
            "max_calls": 1,
        },
    }


def build_binary_requests(item: dict[str, Any]) -> list[dict[str, Any]]:
    reqs = []
    for opt in item["options"]:
        tools = [
            {
                "name": "yes",
                "description": f"Choose yes if option '{opt['key']}' applies: {opt['description']}",
                "parameters": [],
            },
            {
                "name": "no",
                "description": f"Choose no if option '{opt['key']}' does not apply.",
                "parameters": [],
            },
        ]
        utterance = (
            f"Question: {item['question']}\n"
            f"Candidate option ({opt['key']}): {opt['description']}\n\n"
            f"{item['state']}"
        )
        reqs.append(
            {
                "utterance": utterance,
                "tools": tools,
                "options": {
                    "resolve_mode": "single_pass",
                    "max_calls": 1,
                },
            }
        )
    return reqs


def evaluate_multi_tool(
    client: SimpleHTTPClient,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    records = []
    for item in items:
        req = build_multi_tool_request(item)
        t0 = time.perf_counter()
        data = client.post_json("/v1/resolve", req)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        tool_scores: dict[str, float] = data.get("features", {}).get("tool_scores", {})
        # Rank strictly among the item's options
        opt_keys = [o["key"] for o in item["options"]]
        scored = sorted(
            ((k, float(tool_scores.get(k, 0.0))) for k in opt_keys),
            key=lambda kv: (-kv[1], kv[0]),
        )
        pred = scored[0][0]
        top1_p = scored[0][1]
        top2_p = scored[1][1] if len(scored) > 1 else 0.0
        margin = top1_p - top2_p

        records.append(
            {
                "id": item["id"],
                "pair_id": item["pair_id"],
                "category": item["category"],
                "difficulty": item.get("difficulty", ""),
                "n_options": len(opt_keys),
                "gold": item["gold"],
                "pred": pred,
                "correct": pred == item["gold"],
                "top1_prob": top1_p,
                "margin": margin,
                "server_ms": float(data.get("latency_ms", wall_ms)),
                "wall_ms": wall_ms,
                "scores": dict(scored),
            }
        )
    return summarize_records("multi_tool", records)


def evaluate_binary_yes_no(
    client: SimpleHTTPClient,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    records = []
    for item in items:
        reqs = build_binary_requests(item)
        t0 = time.perf_counter()
        results = client.post_json("/v1/resolve/batch", {"requests": reqs})["results"]
        wall_ms = (time.perf_counter() - t0) * 1000.0

        opt_keys = [o["key"] for o in item["options"]]
        norm_scores = []
        raw_yes_scores = []
        sum_server_ms = 0.0
        for opt_key, res in zip(opt_keys, results):
            ts = res.get("features", {}).get("tool_scores", {})
            p_yes = float(ts.get("yes", 0.0))
            p_no = float(ts.get("no", 0.0))
            denom = p_yes + p_no
            p_norm = p_yes / denom if denom > 0 else 0.5
            norm_scores.append((opt_key, p_norm))
            raw_yes_scores.append((opt_key, p_yes))
            sum_server_ms += float(res.get("latency_ms", 0.0))

        norm_scores.sort(key=lambda kv: (-kv[1], kv[0]))
        raw_yes_scores.sort(key=lambda kv: (-kv[1], kv[0]))
        pred = norm_scores[0][0]
        pred_raw = raw_yes_scores[0][0]
        top1_p = norm_scores[0][1]
        top2_p = norm_scores[1][1] if len(norm_scores) > 1 else 0.0

        records.append(
            {
                "id": item["id"],
                "pair_id": item["pair_id"],
                "category": item["category"],
                "difficulty": item.get("difficulty", ""),
                "n_options": len(opt_keys),
                "gold": item["gold"],
                "pred": pred,
                "pred_raw_yes": pred_raw,
                "correct": pred == item["gold"],
                "correct_raw_yes": pred_raw == item["gold"],
                "top1_prob": top1_p,
                "margin": top1_p - top2_p,
                "server_ms": sum_server_ms,
                "wall_ms": wall_ms,
                "scores": dict(norm_scores),
            }
        )
    summary = summarize_records("binary_yes_no", records)
    summary["raw_yes_accuracy"] = sum(1 for r in records if r["correct_raw_yes"]) / len(records)
    return summary


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def summarize_records(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    acc = sum(1 for r in records if r["correct"]) / n

    pairs: dict[str, list[bool]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        pairs[r["pair_id"]].append(r["correct"])
        by_cat[r["category"]].append(r)

    pair_acc = sum(1 for vs in pairs.values() if all(vs)) / len(pairs)

    cat_summary = {}
    for cat in sorted(by_cat):
        c_recs = by_cat[cat]
        c_pairs: dict[str, list[bool]] = defaultdict(list)
        for r in c_recs:
            c_pairs[r["pair_id"]].append(r["correct"])
        cat_summary[cat] = {
            "n": len(c_recs),
            "accuracy": sum(1 for r in c_recs if r["correct"]) / len(c_recs),
            "pair_accuracy": sum(1 for vs in c_pairs.values() if all(vs)) / len(c_pairs),
        }

    # Confidence / margin sweep (for routing / Pareto analysis)
    margin_sweep = []
    for thresh in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]:
        kept = [r for r in records if r["margin"] >= thresh]
        if kept:
            margin_sweep.append(
                {
                    "min_margin": thresh,
                    "coverage": len(kept) / n,
                    "accuracy": sum(1 for r in kept if r["correct"]) / len(kept),
                    "n_kept": len(kept),
                }
            )

    wall_lat = [r["wall_ms"] for r in records]
    srv_lat = [r["server_ms"] for r in records]
    return {
        "formulation": name,
        "n_items": n,
        "n_pairs": len(pairs),
        "accuracy": acc,
        "pair_accuracy": pair_acc,
        "latency_wall_ms": {
            "mean": statistics.mean(wall_lat),
            "p50": percentile(wall_lat, 50),
            "p95": percentile(wall_lat, 95),
        },
        "latency_server_ms": {
            "mean": statistics.mean(srv_lat),
            "p50": percentile(srv_lat, 50),
            "p95": percentile(srv_lat, 95),
        },
        "by_category": cat_summary,
        "margin_sweep": margin_sweep,
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/decidebench/data/v2/test.jsonl"))
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8080")
    ap.add_argument("--unix-socket", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results/decidebench_eval"))
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke test")
    args = ap.parse_args()

    items = load_jsonl(args.data)
    if args.limit > 0:
        items = items[: args.limit]

    client = SimpleHTTPClient(base_url=args.base_url, unix_socket=args.unix_socket, timeout=120.0)

    health = client.get_json("/health")
    info = client.get_json("/v1/info")
    print("Server health:", health)
    print(
        "Server info:", {k: info.get(k) for k in ("backbone_type", "backbone_name", "max_seq_len")}
    )

    # Warmup
    _ = client.post_json("/v1/resolve", build_multi_tool_request(items[0]))

    print(f"\nRunning Formulation 1 (multi_tool) on {len(items)} items...")
    t0 = time.perf_counter()
    res_multi = evaluate_multi_tool(client, items)
    t_multi = time.perf_counter() - t0
    print(
        f"  multi_tool:    acc={res_multi['accuracy'] * 100:.2f}%  "
        f"pair_acc={res_multi['pair_accuracy'] * 100:.2f}%  "
        f"p50={res_multi['latency_wall_ms']['p50']:.1f}ms  "
        f"total={t_multi:.1f}s"
    )

    print(f"\nRunning Formulation 2 (binary_yes_no) on {len(items)} items...")
    t0 = time.perf_counter()
    res_bin = evaluate_binary_yes_no(client, items)
    t_bin = time.perf_counter() - t0
    print(
        f"  binary_yes_no: acc={res_bin['accuracy'] * 100:.2f}%  "
        f"pair_acc={res_bin['pair_accuracy'] * 100:.2f}%  "
        f"raw_yes_acc={res_bin['raw_yes_accuracy'] * 100:.2f}%  "
        f"p50={res_bin['latency_wall_ms']['p50']:.1f}ms  "
        f"total={t_bin:.1f}s"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "dataset": str(args.data),
        "health": health,
        "info": info,
        "multi_tool": {k: v for k, v in res_multi.items() if k != "records"},
        "binary_yes_no": {k: v for k, v in res_bin.items() if k != "records"},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))
    (args.out_dir / "multi_tool_records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in res_multi["records"]) + "\n"
    )
    (args.out_dir / "binary_yes_no_records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in res_bin["records"]) + "\n"
    )

    print("\n=== Per-Category Comparison (Accuracy / Pair Acc) ===")
    print(f"{'Category':<22} | {'Multi-Tool (1-pass)':>22} | {'2-Tool Yes/No (OvR)':>22}")
    print("-" * 72)
    for cat in sorted(res_multi["by_category"]):
        m = res_multi["by_category"][cat]
        b = res_bin["by_category"][cat]
        print(
            f"{cat:<22} | {m['accuracy'] * 100:6.1f}% / {m['pair_accuracy'] * 100:5.1f}%     "
            f"| {b['accuracy'] * 100:6.1f}% / {b['pair_accuracy'] * 100:5.1f}%"
        )

    print(f"\nSaved results to {args.out_dir}")


if __name__ == "__main__":
    main()
