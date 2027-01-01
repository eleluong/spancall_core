"""Paired micro-batch sampler for SpanCall v6 (batch_size = 4).

Guarantees that linked minimal pairs (``metadata["pair_id"]``) and twin views
(``shuffle_f`` / ``swap_f`` sharing ``root_sample_id``) are placed inside the
SAME ``batch_size = 4`` micro-batch so C1 and L5 losses always receive valid
in-batch pairs.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from torch.utils.data import Sampler


def _get_meta(item: Any) -> Mapping[str, Any]:
    if isinstance(item, Mapping):
        return item.get("metadata") or item.get("_v6_meta") or {}
    return getattr(item, "metadata", None) or {}


def _get_group_key(item: Any) -> Optional[str]:
    """Return a pairing key if this item belongs to a minimal pair or twin view."""
    meta = _get_meta(item)
    pair_id = meta.get("pair_id")
    if pair_id:
        return f"pair::{pair_id}"
    aug_type = str(meta.get("aug_type") or "")
    root_id = meta.get("root_sample_id")
    if aug_type in ("shuffle_f", "swap_f") and root_id:
        return f"twin::{root_id}"
    return None


class PairedMicroBatchSampler(Sampler[List[int]]):
    """Yields micro-batches of size ``batch_size`` keeping paired items together.

    - Paired items (size-2 units) are never split across micro-batches when
      ``batch_size >= 2``.
    - Remaining singleton items fill out the micro-batches.
    - Deterministic given ``seed`` + ``epoch``.
    """

    def __init__(
        self,
        dataset: Sequence[Any],
        *,
        batch_size: int = 4,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 2:
            raise ValueError("PairedMicroBatchSampler requires batch_size >= 2")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self._epoch = 0

        # Pre-index root_sample_id -> original (unaugmented) index so twins can pair with originals
        self._units: List[List[int]] = self._build_units(dataset)

    @staticmethod
    def _build_units(dataset: Sequence[Any]) -> List[List[int]]:
        by_pair: Dict[str, List[int]] = {}
        orig_by_root: Dict[str, int] = {}
        twins_by_root: Dict[str, List[int]] = {}
        assigned: set[int] = set()

        for idx, item in enumerate(dataset):
            meta = _get_meta(item)
            pair_id = meta.get("pair_id")
            if pair_id:
                by_pair.setdefault(str(pair_id), []).append(idx)
                continue
            aug_type = str(meta.get("aug_type") or "")
            root_id = str(meta.get("root_sample_id") or "")
            if aug_type in ("shuffle_f", "swap_f") and root_id:
                twins_by_root.setdefault(root_id, []).append(idx)
            elif not aug_type:
                sid = (
                    str(item.get("sample_id") or item.get("_sample_id") or "")
                    if isinstance(item, Mapping)
                    else str(getattr(item, "sample_id", "") or "")
                )
                key = root_id or sid
                if key and key not in orig_by_root:
                    orig_by_root[key] = idx

        units: List[List[int]] = []

        # 1. Explicit pair_id groups (chunked into size-2 pairs)
        for idxs in by_pair.values():
            for i in range(0, len(idxs), 2):
                chunk = idxs[i : i + 2]
                units.append(chunk)
                assigned.update(chunk)

        # 2. Twin views paired with their original sample
        for root_id, twin_idxs in twins_by_root.items():
            orig = orig_by_root.get(root_id)
            if orig is not None and orig not in assigned:
                first_twin = twin_idxs[0]
                units.append([orig, first_twin])
                assigned.add(orig)
                assigned.add(first_twin)
                for extra in twin_idxs[1:]:
                    units.append([extra])
                    assigned.add(extra)
            else:
                for t in twin_idxs:
                    units.append([t])
                    assigned.add(t)

        # 3. Remaining singletons
        for idx in range(len(dataset)):
            if idx not in assigned:
                units.append([idx])

        return units

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self._epoch)
        pairs = [u for u in self._units if len(u) == 2]
        singles = [u for u in self._units if len(u) == 1]
        rng.shuffle(pairs)
        rng.shuffle(singles)

        # Interleave pairs and singles so every micro-batch has balanced pairing
        ordered_units: List[List[int]] = []
        p_idx, s_idx = 0, 0
        while p_idx < len(pairs) or s_idx < len(singles):
            if p_idx < len(pairs):
                ordered_units.append(pairs[p_idx])
                p_idx += 1
            for _ in range(max(1, self.batch_size - 2)):
                if s_idx < len(singles):
                    ordered_units.append(singles[s_idx])
                    s_idx += 1

        batch: List[int] = []
        for unit in ordered_units:
            if len(batch) + len(unit) > self.batch_size:
                if batch and (not self.drop_last or len(batch) == self.batch_size):
                    yield batch
                batch = []
            batch.extend(unit)
            if len(batch) == self.batch_size:
                yield batch
                batch = []

        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
