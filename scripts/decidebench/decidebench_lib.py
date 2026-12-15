#!/usr/bin/env python3
"""Shared library for DecideBench v2 evaluation and zero-training squeeze experiments."""

from __future__ import annotations

import http.client
import json
import math
import random
import re
import socket
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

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

_NUM_DATE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    r"|\b\d+(?:\.\d+)?\b"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def schema_key(item: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    return (item["question"], tuple(o["key"] for o in item["options"]))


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


def split_json_signal_and_meta(state: str) -> tuple[str, list[dict[str, str]]] | None:
    s = state.strip()
    try:
        parsed = json.loads(s)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return to_yaml_if_json(state, signal_first=True), []

    signal_obj: dict[str, Any] = {}
    meta_rows: list[dict[str, str]] = []
    for k, v in parsed.items():
        if k in META_KEYS:
            val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            meta_rows.append({"key": k, "value": val_str[:300]})
        else:
            signal_obj[k] = reorder_dict_signal_first(v)

    if not signal_obj:
        return to_yaml_if_json(state, signal_first=True), []

    signal_obj = reorder_dict_signal_first(signal_obj)
    utt = yaml.safe_dump(
        signal_obj,
        sort_keys=False,
        allow_unicode=True,
        width=1000,
        default_flow_style=False,
    ).strip()
    return utt, meta_rows


def split_text_header_and_body(state: str) -> tuple[str, list[dict[str, str]]]:
    parts = state.strip().split("\n\n", 1)
    if len(parts) == 2:
        header_block, body = parts[0].strip(), parts[1].strip()
        header_lines = [ln.strip() for ln in header_block.splitlines() if ln.strip()]
        if header_lines and sum(1 for ln in header_lines if ":" in ln or "|" in ln) >= max(
            1, len(header_lines) // 2
        ):
            meta_rows = []
            for i, ln in enumerate(header_lines):
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    if len(k) <= 32 and v.strip():
                        meta_rows.append({"key": k.strip(), "value": v.strip()[:300]})
                        continue
                meta_rows.append({"key": f"header_{i}", "value": ln[:300]})
            return body, meta_rows
    return state.strip(), []


def make_tools(
    item: dict[str, Any],
    desc_mode: str = "choose_if",
    rename_none: bool = True,
    option_order: list[int] | None = None,
    extra_params: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    opts = item["options"]
    indices = list(range(len(opts))) if option_order is None else list(option_order)
    tools = []
    name_to_key: dict[str, str] = {}
    for idx in indices:
        opt = opts[idx]
        key = opt["key"]
        tname = "other_intent" if (rename_none and key == "none") else key
        name_to_key[tname] = key
        raw_desc = opt["description"]
        if desc_mode == "choose_if":
            desc = f"Choose if: {raw_desc}"
        elif desc_mode == "raw":
            desc = raw_desc
        elif desc_mode == "key_only":
            desc = key.replace("_", " ")
        elif desc_mode == "short":
            desc = raw_desc.split(".", 1)[0].strip()
            if not desc:
                desc = raw_desc[:120]
        else:
            raise ValueError(f"Unknown desc_mode: {desc_mode}")
        tools.append(
            {
                "name": tname,
                "description": desc,
                "parameters": list(extra_params) if extra_params else [],
            }
        )
    return tools, name_to_key


def build_request(
    item: dict[str, Any],
    layout: str = "D_split_body_meta_q_rec",
    desc_mode: str = "choose_if",
    resolve_mode: str = "single_pass",
    option_order: list[int] | None = None,
    state_override: str | None = None,
    extra_params: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    state = item["state"] if state_override is None else state_override
    tools, n2k = make_tools(
        item,
        desc_mode=desc_mode,
        rename_none=True,
        option_order=option_order,
        extra_params=extra_params,
    )
    opts = {"resolve_mode": resolve_mode, "max_calls": 1}

    if layout == "raw_q_state":
        return {
            "utterance": f"{item['question']}\n\n{state}",
            "tools": tools,
            "options": opts,
        }, n2k
    if layout == "A_sig_yaml_no_q":
        return {
            "utterance": to_yaml_if_json(state, signal_first=True),
            "tools": tools,
            "options": opts,
        }, n2k
    if layout == "B_sig_yaml_q_recent":
        return {
            "utterance": to_yaml_if_json(state, signal_first=True),
            "recent_context": [{"key": "policy", "value": item["question"]}],
            "tools": tools,
            "options": opts,
        }, n2k
    if layout in ("C_split_body_meta_no_q", "D_split_body_meta_q_rec"):
        js = split_json_signal_and_meta(state)
        if js is not None:
            utt, meta = js
        else:
            utt, meta = split_text_header_and_body(state)
        meta = list(meta)
        if layout == "D_split_body_meta_q_rec":
            meta.append({"key": "policy", "value": item["question"]})
        return {
            "utterance": utt,
            "recent_context": meta,
            "tools": tools,
            "options": opts,
        }, n2k
    raise ValueError(f"Unknown layout: {layout}")


def generate_option_orders(n_options: int, n_perms: int, seed: int = 42) -> list[list[int]]:
    """Deterministic list of option index permutations; index 0 is always identity."""
    orders = [list(range(n_options))]
    if n_perms <= 1 or n_options <= 1:
        return orders
    rng = random.Random(seed + n_options * 1009)
    seen = {tuple(orders[0])}
    attempts = 0
    while len(orders) < n_perms and attempts < n_perms * 20:
        attempts += 1
        perm = list(range(n_options))
        rng.shuffle(perm)
        t = tuple(perm)
        if t not in seen:
            seen.add(t)
            orders.append(perm)
    return orders


def split_state_windows(text: str, window_chars: int = 900, overlap_chars: int = 300) -> list[str]:
    """Split text into overlapping windows snapped to whitespace, covering all characters."""
    s = text.strip()
    if len(s) <= window_chars or window_chars <= 0:
        return [s]
    step = max(1, window_chars - overlap_chars)
    windows: list[str] = []
    start = 0
    n = len(s)
    while start < n:
        end = min(n, start + window_chars)
        if end < n:
            ws = s.rfind(" ", start + step // 2, end)
            nl = s.rfind("\n", start + step // 2, end)
            cut = max(ws, nl)
            if cut > start:
                end = cut
        chunk = s[start:end].strip()
        if chunk:
            windows.append(chunk)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        if next_start > 0 and next_start < n:
            ws_back = s.rfind(" ", start, next_start + 1)
            if ws_back > start:
                next_start = ws_back + 1
        start = next_start
    return windows or [s]


def mask_state_for_prior(state: str) -> str:
    """Replace numbers, dates, and timestamps with <VAL> to form a structure-only prior."""
    return _NUM_DATE_RE.sub("<VAL>", state)


def aggregate_scores(
    prob_maps: list[dict[str, float]],
    opt_keys: list[str],
    method: str = "mean_logprob",
) -> dict[str, float]:
    """Aggregate per-option probability maps from multiple passes into log-scores."""
    if not prob_maps:
        return {k: 0.0 for k in opt_keys}
    out: dict[str, float] = {}
    for k in opt_keys:
        vals = [max(1e-9, float(pm.get(k, 1e-9))) for pm in prob_maps]
        if method == "mean_logprob":
            out[k] = sum(math.log(v) for v in vals) / len(vals)
        elif method == "max_logprob":
            out[k] = max(math.log(v) for v in vals)
        elif method == "logsumexp":
            lvs = [math.log(v) for v in vals]
            m = max(lvs)
            out[k] = m + math.log(sum(math.exp(x - m) for x in lvs))
        elif method == "mean_prob":
            out[k] = math.log(sum(vals) / len(vals))
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
    return out


def apply_pmi(
    log_scores: dict[str, float],
    prior_probs: dict[str, float] | None,
    alpha: float = 0.0,
) -> dict[str, float]:
    if alpha <= 0.0 or not prior_probs:
        return dict(log_scores)
    return {
        k: v - alpha * math.log(max(1e-9, float(prior_probs.get(k, 1e-9))))
        for k, v in log_scores.items()
    }


def compute_loo_schema_priors(
    items: list[dict[str, Any]],
    item_probs: list[dict[str, float]],
) -> list[dict[str, float]]:
    """Strict leave-one-out geometric-mean prior per schema on dev (examples.jsonl)."""
    by_schema: dict[tuple[str, tuple[str, ...]], list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        by_schema[schema_key(it)].append(idx)

    out: list[dict[str, float]] = [{} for _ in items]
    for sk, idxs in by_schema.items():
        opt_keys = sk[1]
        if len(idxs) <= 1:
            continue
        for i in idxs:
            others = [j for j in idxs if j != i]
            prior: dict[str, float] = {}
            for k in opt_keys:
                mean_lp = sum(math.log(max(1e-9, item_probs[j][k])) for j in others) / len(others)
                prior[k] = math.exp(mean_lp)
            out[i] = prior
    return out


def compute_schema_priors_from_examples(
    examples: list[dict[str, Any]],
    example_probs: list[dict[str, float]],
) -> dict[tuple[str, tuple[str, ...]], dict[str, float]]:
    by_schema: dict[tuple[str, tuple[str, ...]], list[dict[str, float]]] = defaultdict(list)
    for ex, probs in zip(examples, example_probs):
        by_schema[schema_key(ex)].append(probs)

    priors: dict[tuple[str, tuple[str, ...]], dict[str, float]] = {}
    for sk, plist in by_schema.items():
        opt_keys = sk[1]
        prior: dict[str, float] = {}
        for k in opt_keys:
            mean_lp = sum(math.log(max(1e-9, p[k])) for p in plist) / len(plist)
            prior[k] = math.exp(mean_lp)
        priors[sk] = prior
    return priors


def evaluate_predictions(
    items: list[dict[str, Any]],
    score_maps: list[dict[str, float]],
    latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    correct = 0
    by_cat: dict[str, list[bool]] = defaultdict(list)
    has_pairs = all("pair_id" in it for it in items)
    pairs: dict[str, list[bool]] = defaultdict(list)
    pair_preds: dict[str, list[str]] = defaultdict(list)

    preds: list[str] = []
    for item, scores in zip(items, score_maps):
        opt_keys = [o["key"] for o in item["options"]]
        ranked = sorted(((k, float(scores[k])) for k in opt_keys), key=lambda kv: (-kv[1], kv[0]))
        pred = ranked[0][0]
        preds.append(pred)
        ok = pred == item["gold"]
        correct += int(ok)
        by_cat[item["category"]].append(ok)
        if has_pairs:
            pairs[item["pair_id"]].append(ok)
            pair_preds[item["pair_id"]].append(pred)

    n = len(items)
    res: dict[str, Any] = {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "by_cat": {c: sum(vs) / len(vs) for c, vs in sorted(by_cat.items())},
        "preds": preds,
    }
    if has_pairs and pairs:
        res["pair_accuracy"] = sum(1 for vs in pairs.values() if all(vs)) / len(pairs)
        res["same_pred_rate"] = sum(
            1 for ps in pair_preds.values() if len(ps) == 2 and ps[0] == ps[1]
        ) / len(pairs)
    if latencies_ms:
        res["p50_ms"] = statistics.median(latencies_ms)
    return res


class Backend:
    def health(self) -> dict[str, Any]:
        raise NotImplementedError

    def resolve(self, req: dict[str, Any]) -> tuple[dict[str, Any], float]:
        raise NotImplementedError

    def score(self, req: dict[str, Any], n2k: dict[str, str]) -> tuple[dict[str, float], float]:
        data, ms = self.resolve(req)
        ts = data.get("features", {}).get("tool_scores", {})
        probs = {key: max(1e-9, float(ts.get(tname, 1e-9))) for tname, key in n2k.items()}
        return probs, ms


class RustUnixBackend(Backend):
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

    def health(self) -> dict[str, Any]:
        return self.get_json("/health")

    def resolve(self, req: dict[str, Any]) -> tuple[dict[str, Any], float]:
        conn = self._connect()
        try:
            raw = json.dumps(req).encode("utf-8")
            t0 = time.perf_counter()
            conn.request(
                "POST", "/v1/resolve", body=raw, headers={"Content-Type": "application/json"}
            )
            resp = conn.getresponse()
            body = resp.read()
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status >= 400:
                raise RuntimeError(
                    f"POST /v1/resolve -> {resp.status}: {body.decode('utf-8', 'replace')}"
                )
            return json.loads(body), ms
        finally:
            conn.close()


class PyTorchBackend(Backend):
    """Fallback backend using spancall.hub.load_resolver directly in Python."""

    def __init__(
        self,
        source: str,
        device: str = "mps",
        dtype: str = "fp32",
        trust_remote_code: bool | None = None,
    ):
        from spancall.hub import load_resolver

        self.source = source
        self.device = device
        self.dtype = dtype
        self.resolver = load_resolver(
            source,
            device=device,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )

    def health(self) -> dict[str, Any]:
        return {
            "backend": "pytorch",
            "source": self.source,
            "device": self.device,
            "dtype": self.dtype,
        }

    def resolve(self, req: dict[str, Any]) -> tuple[dict[str, Any], float]:
        from spancall.data.schema import ParameterSchema, ToolDefinition

        tools = [
            ToolDefinition(
                name=t["name"],
                description=t.get("description", ""),
                parameters=[ParameterSchema.from_dict(p) for p in (t.get("parameters") or [])],
            )
            for t in req["tools"]
        ]
        recent = req.get("recent_context") or []
        has_params = any(t.parameters for t in tools)
        t0 = time.perf_counter()
        if not has_params:
            res = self.resolver.predict_tool(
                candidate_schemas=tools,
                utterance=req["utterance"],
                recent_context=recent,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            ts_dict = {str(name): float(prob) for name, prob in (res.get("tool_scores") or [])}
            return {"features": {"tool_scores": ts_dict}, "raw": res}, ms

        res = self.resolver.try_resolve_candidates(
            candidate_schemas=tools,
            utterance=req["utterance"],
            recent_context=recent,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        feats = dict(getattr(res, "features", {}) or {})
        raw_ts = feats.get("tool_scores")
        if isinstance(raw_ts, list):
            feats["tool_scores"] = {str(name): float(prob) for name, prob in raw_ts}
        return {"features": feats}, ms
