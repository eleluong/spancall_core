"""Tool distractor pool, recent-context normalization, and tensorize helpers."""

from __future__ import annotations

import random
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from span_template.template import RecentRow
from spancall.data.schema import (
    ToolDefinition,
    UnifiedSample,
)

# The one and only "absent / padded" sentinel for integer index tensors.
# ``0`` is a *real* index (the first candidate span, the ``<|cls|>`` token,
# candidate 0 of the tool packet), so it must never double as padding —
# otherwise a pad silently becomes a supervision target. Exported so
# ``spancall/lean/loss.py`` can use the same value as ``ignore_index``.
PAD_INDEX: int = -1

# Keys whose padding value is ``PAD_INDEX``. This is an EXPLICIT set, not a
# substring test on the key name: a substring test (``"cand_" in k``) silently
# mis-pads any future key that merely contains one of those words, which is
# exactly how a padding bug becomes invisible instead of loud.
PAD_INDEX_KEYS = frozenset(
    {
        "cand_starts",
        "cand_ends",
        # J2: one tool index per supervised call, and one owning-call index per
        # param anchor. Both are index tensors, so a pad must be PAD_INDEX (-1)
        # -- padding with 0 would claim "call 0 / tool 0 owns the anchor" on a
        # row that has neither.
        "call_param_index",
        "call_tool_targets",
        "pos_indices",
        "pointer_positives",
        "param_positions",
        "tool_positions",
        "tool_targets",
    }
)


def has_positive_targets(row: Dict[str, Any]) -> bool:
    """Return True if a row has at least one valid positive candidate index."""
    pos = row.get("pos_indices")
    if pos is None:
        return False
    if isinstance(pos, torch.Tensor):
        return bool((pos > -1).any().item())
    if isinstance(pos, list):
        return any(
            (val > -1) for k_row in pos for val in (k_row if isinstance(k_row, list) else [k_row])
        )
    return False


def _snap_token_range(
    cs: int,
    ce: int,
    offsets: Sequence[Tuple[int, int]],
    max_seq_len: int,
) -> Optional[Tuple[int, int]]:
    """Find first and last token overlapping [cs, ce)."""
    if ce <= cs:
        return None
    first = last = None
    for i, (tcs, tce) in enumerate(offsets):
        if i >= max_seq_len:
            break
        if tce <= tcs:
            continue
        if tce > cs and tcs < ce:
            if first is None:
                first = i
            last = i
    return (first, last) if first is not None else None


_DEFAULT_SNAP_TOKEN_RANGE = _snap_token_range


def _recent_rows(
    sample: UnifiedSample,
    tools: Optional[Sequence[Any]] = None,
    k_recent: int = 32,
    context_budget_tokens: int = 4096,
    tokenizer: Any = None,
    stats: Optional[Dict[str, Any]] = None,
) -> List[RecentRow]:
    """Convert ``sample.recent_context`` to template rows BEFORE rendering.

    R8: training used to stringify every row verbatim while inference ran it
    through :func:`select_recent_context` (marker rejection, key sanitization,
    value normalization, dedupe, relevance weighting, and token budgeting). The
    model then saw rows at train time that the serving path would have deleted,
    and — worse — saw an *unbounded* recent block that could silently blow the
    sequence budget. Training and inference must select identically, so this now
    calls the same function, with the same arguments, that the resolver calls.
    """
    raw = [
        (
            r
            if isinstance(r, dict)
            else {
                "key": getattr(r, "key", ""),
                "value": getattr(r, "value", ""),
                "source": getattr(r, "source", "recent"),
            }
        )
        for r in (sample.recent_context or [])
    ]
    if not raw:
        return []

    from spancall.agent.context import select_recent_context

    # ``tools`` must be the RENDERED schema set (what the keywords are drawn
    # from) so relevance weighting matches the prompt being built.
    selected, feats = select_recent_context(
        raw,
        list(tools or sample.tools or []),
        k_recent=k_recent,
        context_budget_tokens=context_budget_tokens,
        tokenizer=tokenizer,
    )
    if stats is not None:
        stats["n_recent_rows"] = int(stats.get("n_recent_rows", 0)) + len(selected)
        if feats.get("truncated"):
            stats["recent_truncated_rows"] = int(stats.get("recent_truncated_rows", 0)) + 1

    rows_out: List[RecentRow] = []
    for r in selected:
        try:
            rows_out.append(
                RecentRow(
                    key=str(r.get("key", "")),
                    value=str(r.get("value", "")),
                    source=str(r.get("source", "recent")),
                )
            )
        except ValueError:
            # Still fine to skip: select_recent_context already normalized, so a
            # rejection here means the row cannot be rendered under the grammar
            # at all (e.g. an empty key), not that a value was silently cut.
            continue
    return rows_out


def jitter_pack_tools(
    pack_tools: int,
    sample_id: str,
    seed: int = 42,
    min_tools: int = 1,
) -> int:
    """Draw this row's ``pack_tools`` floor from ``[min_tools, pack_tools]``.

    R1c: with a fixed floor every training row renders exactly ``pack_tools``
    anchors, so the model never sees ``T=1`` — yet the oracle-tool evaluation
    path renders exactly one. ``tool_logits`` then has an untrained shape and H1
    collapses. Randomizing the floor per row puts ``T=1`` (and everything up to
    the ceiling) inside the training distribution without ever exceeding it.

    Deterministic in ``(seed, sample_id)`` so the fork pool stays reproducible
    and a rerun of the same split produces the same anchor counts.
    """
    hi = max(int(pack_tools), 1)
    lo = max(int(min_tools), 1)
    if hi <= lo:
        return hi
    salt = zlib.crc32(f"jitter::{int(seed)}::{sample_id}".encode("utf-8"))
    return lo + (salt % (hi - lo + 1))


class ToolPool:
    """Deterministic corpus-level pool of ``ToolDefinition`` distractors for H1.

    Why this exists: Hermes rows carry exactly ONE tool in their ``tools`` column
    (json-mode rows carry a single synthetic ``json_output``). Packing just
    ``sample.tools`` therefore renders **one** ``<|tool|>`` anchor, so
    ``tool_logits`` has shape ``(B, 1)`` and ``argmax(-1)`` is identically 0 —
    while ``tool_targets`` is also identically 0. H1 accuracy is then 1.0 for
    *any* weights and ``L_tool = CE over one class = 0``, i.e. H1 receives no
    gradient at all. This is the
    "vacuous 1.0, single-tool" baseline.

    This pool supplies the missing distractors: for each row we keep the GT tool
    and every native tool the row shipped, then top the candidate list **up to**
    ``pack_tools`` with real tool schemas drawn from the corpus, shuffle the
    candidate order, and recompute ``tool_targets``. That makes H1 a genuine
    discrimination task over ``T`` candidates.

    ``pack_tools`` is a FLOOR, never a cap. A row that genuinely offers five
    tools must render all five — dropping them would hide from H1 exactly the
    tools the user could have picked, and would make the eval-time prompt
    (which always renders ``sample.tools``) structurally different from the
    training prompt.

    Selection is deterministic per ``(sample_id, seed)`` so tensorization stays
    reproducible under the fork pool (no shared RNG state).

    Args:
        tools: every tool schema observed in the corpus (deduplicated by name).
        seed: deterministic salt; same seed => same distractors per row.
    """

    def __init__(self, tools: Sequence[ToolDefinition], seed: int = 42) -> None:
        by_name: Dict[str, ToolDefinition] = {}
        # Two different schemas can share a name across datasets. The pool keys
        # on the name, so only the FIRST definition survives and the candidate
        # packet renders that one. Counted here (rather than silently dropped)
        # so callers can print it: a big collision rate means the distractor
        # packet shows a *different* schema than some rows were trained on.
        self.n_duplicates: int = 0
        self.name_collisions: List[str] = []
        _collided: set = set()
        for t in tools:
            if not t.name:
                continue
            prev = by_name.get(t.name)
            if prev is not None:
                self.n_duplicates += 1
                if prev != t and t.name not in _collided:
                    _collided.add(t.name)
                    self.name_collisions.append(t.name)
                continue
            by_name[t.name] = t
        self.by_name: Dict[str, ToolDefinition] = by_name
        # Sorted for a stable, process-independent draw order.
        self.names: List[str] = sorted(by_name)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.names)

    @classmethod
    def from_row_dicts(cls, rows: Sequence[Dict[str, Any]], seed: int = 42) -> "ToolPool":
        """Build a pool from raw canonical split records (``tools`` JSON lists)."""
        tools: List[ToolDefinition] = []
        for row in rows:
            for t in row.get("tools") or []:
                # ``tools`` may be dicts (raw JSON) or already-parsed definitions.
                tools.append(t if isinstance(t, ToolDefinition) else ToolDefinition.from_dict(t))
        return cls(tools, seed=seed)

    def _rng(self, sample_id: str) -> random.Random:
        # zlib.crc32 (not hash()) because per-process string hashing is salted.
        salt = zlib.crc32(f"{self.seed}::{sample_id}".encode("utf-8"))
        return random.Random(salt)

    def candidates_for(
        self,
        sample: UnifiedSample,
        gt_tool: ToolDefinition,
        pack_tools: int,
        max_tools: Optional[int] = None,
    ) -> Tuple[List[ToolDefinition], int]:
        """Return ``(candidates, gt_index)`` with the GT tool plus distractors.

        ``T`` is ``max(pack_tools, len(native_tools) + 1)``: every tool the row
        actually shipped is kept, and ``pack_tools`` only ratchets the count
        *up*. The GT tool is always present (at a shuffled index).

        ``max_tools`` is an optional hard ceiling for pathological rows (a
        BFCL-style schema dump with dozens of tools) so a single row cannot
        consume the whole sequence budget. It is applied before the shuffle
        while the GT tool still sits at index 0, so the GT tool always survives
        truncation. Callers that set it must report the truncation — this
        method never silently drops a native tool on its own.
        """
        budget = max(int(pack_tools), 1)
        if max_tools is not None:
            # The ceiling also caps the distractor fill, otherwise truncation
            # would be immediately undone by the top-up below.
            budget = min(budget, max(1, int(max_tools)))
        candidates: List[ToolDefinition] = [gt_tool]
        seen = {gt_tool.name}

        # Keep EVERY tool the row genuinely shipped alongside the GT tool. This
        # is the R0.1 fix: the old code stopped at ``budget`` and therefore
        # trained H1 on a strict subset of the tools eval renders.
        for t in sample.tools or []:
            if t.name and t.name not in seen:
                candidates.append(t)
                seen.add(t.name)

        # Optional hard ceiling: GT tool is at index 0 here, so truncation can
        # never remove the answer. The caller counts what was cut.
        if max_tools is not None and len(candidates) > max(1, int(max_tools)):
            candidates = candidates[: max(1, int(max_tools))]

        # Then fill up to the floor with corpus distractors (deterministic/row).
        if len(candidates) < budget and self.names:
            rng = self._rng(sample.sample_id or gt_tool.name)
            # ``rng.sample`` with a small ``k`` uses CPython's set-based path,
            # i.e. O(k). Building ``[n for n in self.names if n not in seen]``
            # and shuffling it was O(N) *per row* (~5 ms/row at N=20k, i.e.
            # >4 min extra for a 50k-row split).
            want = budget - len(candidates)
            k = min(len(self.names), want + len(seen))
            for name in rng.sample(self.names, k):
                if len(candidates) >= budget:
                    break
                if name in seen:
                    continue
                candidates.append(self.by_name[name])
                seen.add(name)

        # Shuffle so the GT tool is not always at index 0 (positional cheating).
        rng = self._rng(f"shuffle::{sample.sample_id or gt_tool.name}")
        order = list(range(len(candidates)))
        rng.shuffle(order)
        shuffled = [candidates[i] for i in order]
        gt_index = next(i for i, t in enumerate(shuffled) if t.name == gt_tool.name)
        return shuffled, gt_index
