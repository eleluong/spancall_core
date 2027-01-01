"""Shared chunked tensorization workflow for training & continual-training notebooks.

Replaces the ~180 lines of duplicated multiprocessing tensorization boilerplate
previously embedded inside each Colab training notebook. Supports both standard
pointer-supervised tool calls and 0-parameter H1-only decision rows (e.g.
DecideBench ``D_split``).
"""

from __future__ import annotations

import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from spancall.data.schema import UnifiedSample
from spancall.lean.tensorize import ToolPool, has_positive_targets, tensorize_sample_lean
from spancall.model.masks import CandidateMaskBuilder

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover

    def tqdm(it, **kwargs):  # type: ignore[misc]
        return it


_PRESERVED_PRIVATE_KEYS = frozenset({"_v6_meta", "_sample_id"})


def _serialize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: (v.tolist() if isinstance(v, torch.Tensor) else v)
        for k, v in row.items()
        if (not k.startswith("_")) or (k in _PRESERVED_PRIVATE_KEYS)
    }


def _has_h1_zero_param_target(row: Dict[str, Any]) -> bool:
    """True for 0-parameter decision/tool rows carrying valid H1 supervision."""
    p_pos = row.get("param_positions")
    if isinstance(p_pos, torch.Tensor):
        n_live_params = int((p_pos >= 0).sum().item())
    else:
        n_live_params = sum(1 for x in (p_pos or []) if int(x) >= 0)
    if n_live_params != 0:
        return False
    tt = row.get("tool_targets")
    if isinstance(tt, torch.Tensor):
        return bool((tt >= 0).any().item())
    if isinstance(tt, list):
        return any(int(x) >= 0 for x in tt)
    if isinstance(tt, (int, float)):
        return int(tt) >= 0
    return False


_WORKER_STATE: Dict[str, Any] = {}


def _tensorize_one(task: Tuple[int, int, str, bool]) -> Tuple[Optional[str], int, Optional[str]]:
    idx, copy_idx, raw_line, is_train = task
    st = _WORKER_STATE
    try:
        sample = UnifiedSample.from_dict(json.loads(raw_line))
        no_distractor = bool((sample.metadata or {}).get("no_distractor_pack", False))
        use_pool = st["tool_pool"] if (is_train and not no_distractor) else None
        pack_tools = st["pack_tools"] if (is_train and not no_distractor) else 1
        jitter = bool(is_train and not no_distractor)

        ts_stats: Dict[str, Any] = {}
        row = tensorize_sample_lean(
            sample,
            st["tokenizer"],
            mask_builder=st["mask_builder"],
            max_seq_len=st["max_seq_len"],
            max_cands=st["max_cands"],
            max_pos=st["max_pos"],
            stats=ts_stats,
            tool_pool=use_pool,
            pack_tools=pack_tools,
            k_recent=st["k_recent"],
            context_budget_tokens=st["context_budget_tokens"],
            jitter=jitter,
            jitter_seed=(st["seed"] + int(copy_idx) * 1009 + idx) if jitter else st["seed"],
            jitter_min_tools=1,
            include_abstain=bool(st.get("include_abstain", False)),
            allow_zero_param_tools=True,
        )
        if row is None:
            if ts_stats.get("dropped_over_length"):
                return None, 0, "dropped_over_length"
            return None, 0, "tensorize_none"
        if (
            is_train
            and not has_positive_targets(row)
            and not _has_h1_zero_param_target(row)
            and not bool(row.get("is_abstain", 0))
        ):
            return None, 0, "no_positive_targets"
        inp = row.get("input_ids")
        n_tok = int(inp.numel()) if hasattr(inp, "numel") else len(inp or [])
        return json.dumps(_serialize_row(row), ensure_ascii=False), n_tok, None
    except Exception as exc:
        return None, 0, f"err:{type(exc).__name__}"


def _tensorize_chunk(
    chunk_task: Tuple[int, Sequence[Tuple[str, int]], bool],
) -> Tuple[List[str], List[int], Dict[str, int]]:
    start_idx, chunk_pairs, is_train = chunk_task
    out_lines: List[str] = []
    lens: List[int] = []
    drops: Dict[str, int] = {}
    for offset, (line, copy_idx) in enumerate(chunk_pairs):
        out_line, n_tok, drop_reason = _tensorize_one(
            (start_idx + offset, copy_idx, line, is_train)
        )
        if drop_reason is not None:
            drops[drop_reason] = drops.get(drop_reason, 0) + 1
            continue
        assert out_line is not None
        out_lines.append(out_line)
        lens.append(n_tok)
    return out_lines, lens, drops


def tensorize_jsonl_split(
    split_name: str,
    pairs: Sequence[Tuple[str, int]],
    *,
    out_dir: Path,
    tokenizer: Any,
    is_train: bool,
    tool_pool: Optional[ToolPool] = None,
    pack_tools: int = 6,
    max_seq_len: int = 8192,
    max_span_width: int = 16,
    max_cands: int = 1024,
    max_pos: int = 1,
    k_recent: int = 64,
    context_budget_tokens: int = 5120,
    seed: int = 42,
    num_workers: int = 1,
    chunk_size: int = 128,
    include_abstain: bool = False,
) -> Dict[str, Any]:
    """Tensorize ``(json_line, copy_idx)`` pairs to ``out_dir/{split_name}.jsonl``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split_name}.jsonl"

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "tokenizer": tokenizer,
            "mask_builder": CandidateMaskBuilder(max_span_width=int(max_span_width)),
            "tool_pool": tool_pool,
            "pack_tools": int(pack_tools),
            "max_seq_len": int(max_seq_len),
            "max_span_width": int(max_span_width),
            "max_cands": int(max_cands),
            "max_pos": int(max_pos),
            "k_recent": int(k_recent),
            "context_budget_tokens": int(context_budget_tokens),
            "seed": int(seed),
            "include_abstain": bool(include_abstain),
        }
    )

    t0 = time.perf_counter()
    kept = 0
    drops: Counter = Counter()
    seq_lens: List[int] = []
    chunks = [(i, pairs[i : i + chunk_size], is_train) for i in range(0, len(pairs), chunk_size)]
    use_fork = (
        num_workers > 1
        and len(pairs) >= chunk_size
        and "fork" in multiprocessing.get_all_start_methods()
    )

    with out_path.open("w", encoding="utf-8") as fh:
        if use_fork:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as ex:
                for out_lines, lens, c_drops in tqdm(
                    ex.map(_tensorize_chunk, chunks),
                    total=len(chunks),
                    desc=f"tensorize:{split_name} ({num_workers}w)",
                    unit="chunk",
                ):
                    drops.update(c_drops)
                    seq_lens.extend(lens)
                    if out_lines:
                        fh.write("\n".join(out_lines) + "\n")
                        kept += len(out_lines)
        else:
            for ch in tqdm(chunks, desc=f"tensorize:{split_name}", unit="chunk"):
                out_lines, lens, c_drops = _tensorize_chunk(ch)
                drops.update(c_drops)
                seq_lens.extend(lens)
                if out_lines:
                    fh.write("\n".join(out_lines) + "\n")
                    kept += len(out_lines)

    seq_lens.sort()
    p50 = seq_lens[len(seq_lens) // 2] if seq_lens else 0
    p95 = seq_lens[int(len(seq_lens) * 0.95)] if seq_lens else 0
    mx = seq_lens[-1] if seq_lens else 0
    dt = time.perf_counter() - t0
    print(
        f"[{split_name:<22}] kept={kept:6d}/{len(pairs):6d} ({dt:.1f}s) | "
        f"seq_len p50={p50} p95={p95} max={mx} | drops={dict(drops)}",
        flush=True,
    )
    return {
        "split": split_name,
        "path": str(out_path),
        "kept": kept,
        "total": len(pairs),
        "p50": p50,
        "p95": p95,
        "max": mx,
        "drops": dict(drops),
        "elapsed_s": round(dt, 2),
    }


__all__ = ["tensorize_jsonl_split"]
