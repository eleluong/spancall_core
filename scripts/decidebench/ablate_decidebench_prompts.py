#!/usr/bin/env python3
"""Fast 50-sample (25 contrastive pairs) prompt/formatting ablation on DecideBench v2
using the Rust spancall-server (multi_tool H1 formulation).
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
from typing import Any, Callable

import yaml


class UnixHTTPClient:
    def __init__(self, unix_socket: str, timeout: float = 120.0):
        self.unix_socket = unix_socket
        self.timeout = timeout

    def _connect(self) -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection("localhost", timeout=self.timeout)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.unix_socket)
        conn.sock = sock
        return conn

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


def load_stratified_pairs(path: Path, n_pairs: int = 25) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    by_cat_pair: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_cat_pair[r["category"]][r["pair_id"]].append(r)

    cats = sorted(by_cat_pair.keys())
    selected: list[dict[str, Any]] = []
    pair_idx = 0
    while len(selected) < n_pairs * 2:
        added = False
        for cat in cats:
            if len(selected) >= n_pairs * 2:
                break
            pids = sorted(by_cat_pair[cat].keys())
            if pair_idx < len(pids):
                selected.extend(by_cat_pair[cat][pids[pair_idx]])
                added = True
        if not added:
            break
        pair_idx += 1
    return selected


SIGNAL_KEYS = (
    "message",
    "tool_call",
    "statement",
    "claim",
    "evidence",
    "body",
    "text",
    "content",
    "subject",
    "description",
    "conversation_tail",
    "history",
    "metrics",
    "rollout",
)
META_KEYS = (
    "run_id",
    "request_id",
    "event_id",
    "id",
    "surface",
    "channel",
    "requester",
    "user",
    "agent",
    "ts",
    "received_at",
    "locale",
    "timezone",
)


def reorder_dict_signal_first(obj: Any) -> Any:
    if isinstance(obj, dict):
        ordered: dict[str, Any] = {}
        for k in SIGNAL_KEYS:
            if k in obj:
                ordered[k] = reorder_dict_signal_first(obj[k])
        for k, v in obj.items():
            if k not in ordered and k not in META_KEYS:
                ordered[k] = reorder_dict_signal_first(v)
        for k in META_KEYS:
            if k in obj and k not in ordered:
                ordered[k] = reorder_dict_signal_first(obj[k])
        return ordered
    if isinstance(obj, list):
        return [reorder_dict_signal_first(x) for x in obj]
    return obj


def to_yaml_if_json(state: str, signal_first: bool = False) -> str:
    s = state.strip()
    try:
        parsed = json.loads(s)
    except Exception:
        return state
    if signal_first:
        parsed = reorder_dict_signal_first(parsed)
    return yaml.safe_dump(
        parsed,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
        default_flow_style=False,
    ).strip()


def make_tools(item: dict[str, Any], desc_prefix: str = "") -> list[dict[str, Any]]:
    return [
        {
            "name": opt["key"],
            "description": f"{desc_prefix}{opt['description']}",
            "parameters": [],
        }
        for opt in item["options"]
    ]


def build_baseline(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance": f"{item['question']}\n\n{item['state']}",
        "tools": make_tools(item),
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


def build_yaml_with_q(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance": f"{item['question']}\n\n{to_yaml_if_json(item['state'])}",
        "tools": make_tools(item),
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


def build_yaml_state_only(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance": to_yaml_if_json(item["state"]),
        "tools": make_tools(item),
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


def build_yaml_q_in_recent(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance": to_yaml_if_json(item["state"]),
        "recent_context": [{"key": "policy", "value": item["question"]}],
        "tools": make_tools(item),
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


def build_yaml_state_first_q_after(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance": f"{to_yaml_if_json(item['state'])}\n\n{item['question']}",
        "tools": make_tools(item),
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


def build_yaml_signal_first(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "utterance": to_yaml_if_json(item["state"], signal_first=True),
        "recent_context": [{"key": "policy", "value": item["question"]}],
        "tools": make_tools(item, desc_prefix="Choose if: "),
        "options": {"resolve_mode": "single_pass", "max_calls": 1},
    }


VARIANTS: list[tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = [
    ("1_baseline_raw_q_state", build_baseline),
    ("2_yaml_with_q", build_yaml_with_q),
    ("3_yaml_state_only", build_yaml_state_only),
    ("4_yaml_q_in_recent", build_yaml_q_in_recent),
    ("5_yaml_state_then_q", build_yaml_state_first_q_after),
    ("6_yaml_signal_first", build_yaml_signal_first),
]


def run_variant(
    client: UnixHTTPClient,
    items: list[dict[str, Any]],
    builder: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    correct = 0
    pairs: dict[str, list[bool]] = defaultdict(list)
    pair_preds: dict[str, list[str]] = defaultdict(list)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    lats: list[float] = []

    for item in items:
        req = builder(item)
        t0 = time.perf_counter()
        data = client.post_json("/v1/resolve", req)
        lats.append((time.perf_counter() - t0) * 1000.0)

        tool_scores = data.get("features", {}).get("tool_scores", {})
        opt_keys = [o["key"] for o in item["options"]]
        pred = max(opt_keys, key=lambda k: (float(tool_scores.get(k, 0.0)), k))
        ok = pred == item["gold"]
        correct += int(ok)
        pairs[item["pair_id"]].append(ok)
        pair_preds[item["pair_id"]].append(pred)
        by_cat[item["category"]].append(ok)

    n = len(items)
    pair_acc = sum(1 for vs in pairs.values() if all(vs)) / len(pairs)
    same_pred = sum(1 for ps in pair_preds.values() if len(ps) == 2 and ps[0] == ps[1]) / len(pairs)
    return {
        "accuracy": correct / n,
        "pair_accuracy": pair_acc,
        "same_pred_rate": same_pred,
        "p50_ms": statistics.median(lats),
        "by_cat": {c: sum(vs) / len(vs) for c, vs in sorted(by_cat.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/decidebench/data/v2/test.jsonl"))
    ap.add_argument("--unix-socket", type=str, required=True)
    ap.add_argument("--n-pairs", type=int, default=25)
    ap.add_argument(
        "--out", type=Path, default=Path("results/decidebench_eval/prompt_ablation_50.json")
    )
    args = ap.parse_args()

    items = load_stratified_pairs(args.data, n_pairs=args.n_pairs)
    print(f"Loaded {len(items)} stratified items ({len(items) // 2} contrastive pairs)")

    client = UnixHTTPClient(args.unix_socket)
    print("Health:", client.get_json("/health"))
    # Warmup
    client.post_json("/v1/resolve", build_baseline(items[0]))

    results = {}
    print(f"\n{'Variant':<26} | {'Acc':>7} | {'PairAcc':>7} | {'SamePred':>8} | {'p50 ms':>7}")
    print("-" * 68)
    for name, fn in VARIANTS:
        r = run_variant(client, items, fn)
        results[name] = r
        print(
            f"{name:<26} | {r['accuracy'] * 100:6.1f}% | {r['pair_accuracy'] * 100:6.1f}% "
            f"| {r['same_pred_rate'] * 100:7.1f}% | {r['p50_ms']:6.1f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
