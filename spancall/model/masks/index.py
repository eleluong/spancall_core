"""Token/entry indices, candidate dataclass, and parity miss helpers."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from spancall.data.schema import ParameterSchema

# ---------------------------------------------------------------------------
# Regex candidates (P4: integer/number/date/format pre-filtering)
# ---------------------------------------------------------------------------

# Numeric: optional sign, digit groups with separators, optional decimal, optional k/m/b suffix.
_NUMERIC_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?[kKmMbB]?")

# Strict date patterns only (P4): ISO (2026-10-24), dotted US (10/24/2026, 10-24-2026),
# and 24 Oct 2026 / October 24, 2026 forms.
_DATE_RE = re.compile(
    r"(?<!\d)"
    r"(?:(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])[-/](?:19|20)\d{2}"
    r"|(?:0?[1-9]|[12]\d|3[01])\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(?:19|20)\d{2}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(?:0?[1-9]|[12]\d|3[01]),?\s+(?:19|20)\d{2})"
    r"(?!\d)"
)

# email / url / phone / id (P4 "format" params)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(r"https?://[^\s|]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_NON_WORD_RUN_RE = re.compile(r"\W+")
_RECENT_BAD_CHARS_RE = re.compile(r'["{}\[\]\\]')


@dataclass(frozen=True)
class Candidate:
    """One valid candidate span for a parameter."""

    tok_start: int  # inclusive
    tok_end: int  # inclusive
    char_start: int  # in rendered text
    char_end: int  # in rendered text
    region: str  # utterance | recent | time | enum | bool | null
    canon_value: Any
    entry_index: int = -1  # index into legend_entries, or -1 for regex-derived spans


class TokenIndex:
    """Per-row lookup structure over ``offset_mapping``.

    Why this exists: ``_entry_tok_range`` was a full linear scan of every token
    *per entry*, and ``build_param_masks`` re-snapped every targetable entry once
    **per parameter**. With K params, E entries and n tokens that is
    ``O(K · E · n)`` per row — at ``MAX_SEQ_LEN=4096`` this dominates row cost.
    The scan only ever needs the first and last token overlapping a char range,
    which two bisects over the sorted token char-starts answer directly.

    The structure is built once per row and is read-only afterwards, so it is
    safe to share across every parameter of that row.
    """

    __slots__ = ("offsets", "starts", "ends", "max_seq_len", "_n")

    def __init__(
        self,
        token_offsets: Sequence[Tuple[int, int]],
        max_seq_len: Optional[int] = None,
    ) -> None:
        self.offsets = token_offsets
        # Token char-starts are non-decreasing for every fast tokenizer, and
        # offset_mapping is ordered by token index, so this sort is a no-op but
        # guards the bisect invariant if a caller ever hands us something odd.
        self.starts = [tcs for tcs, _ in token_offsets]
        self.ends = [tce for _, tce in token_offsets]
        self._n = len(token_offsets)
        self.max_seq_len = self._n if max_seq_len is None else min(int(max_seq_len), self._n)

    def snap_char_range(self, cs: int, ce: int) -> Optional[Tuple[int, int]]:
        """First/last token index overlapping ``[cs, ce)``, or None.

        A token ``i`` overlaps when ``ends[i] > cs and starts[i] < ce`` — the
        exact predicate of the linear scan this replaces. Because ``starts`` and
        ``ends`` are both non-decreasing, the overlapping set is precisely the
        index interval ``[first, last]`` where ``first`` is the smallest index
        with ``ends[i] > cs`` and ``last`` the largest with ``starts[i] < ce``:

        * ``i >= first`` implies ``ends[i] >= ends[first] > cs``
        * ``i <= last`` implies ``starts[i] <= starts[last] < ce``

        so the two bisects reproduce the scan exactly — including for zero-width
        tokens (``starts[i] == ends[i]``, which do overlap an interior range) and
        for empty or inverted ranges (``ce <= cs``, which still overlap a token
        that strictly straddles them). Neither case needs special handling.
        """
        if self._n == 0:
            return None
        # Smallest i with ends[i] > cs. ends is non-decreasing.
        first = bisect_right(self.ends, cs)
        # Largest j with starts[j] < ce  ==  (bisect_left(starts, ce) - 1).
        last = bisect_left(self.starts, ce) - 1
        # Clamp to the snapping window and to real token bounds (the linear scan
        # simply stopped collecting past max_seq_len, which is this clamp).
        hi = self.max_seq_len - 1
        if first > hi:
            return None
        if last > hi:
            last = hi
        if first > last:
            return None
        return (first, last)

    def window(self, cs: int, ce: int, max_tok: Optional[int] = None) -> Tuple[int, int]:
        """``[lo, hi)`` token-index bounds of the tokens overlapping ``[cs, ce)``.

        Same predicate as :meth:`snap_char_range`, but returned as bounds so a
        caller can slice instead of scanning the whole row. ``hi`` is exclusive
        and already clamped to ``max_tok``. An empty range (``lo >= hi``) means
        no token overlaps.

        Why it matters: ``_free_recent_spans`` re-enumerated *every* token of the
        row once per recent entry — ``O(E · n)`` per parameter. Restricting to
        the tokens that actually overlap each entry's char range makes it
        ``O(entry_span)``, and that function was 96% of the row cost.
        """
        if self._n == 0:
            return (0, 0)
        hi_cap = self.max_seq_len if max_tok is None else min(int(max_tok), self.max_seq_len)
        lo = bisect_right(self.ends, cs)
        hi = bisect_left(self.starts, ce)
        if lo < 0:
            lo = 0
        if hi > hi_cap:
            hi = hi_cap
        if lo > hi_cap:
            lo = hi_cap
        return (lo, hi if hi > lo else lo)

    def snap_entry(self, entry: Any) -> Optional[Tuple[int, int]]:
        return self.snap_char_range(entry.char_start, entry.char_end)


def _entry_tok_range(
    entry: Any,
    token_offsets: Sequence[Tuple[int, int]],
    max_seq_len: int,
) -> Optional[Tuple[int, int]]:
    """R8 snapping: first/last token covering [char_start, char_end].

    Handles both exact-boundary tokenizers and byte-level BPE tokenizers (e.g.
    Qwen3) where the first token of an entry may include a leading space
    (``tcs < cs < tce``) or the last token may include trailing whitespace/quote.

    Kept as a thin adapter over :class:`TokenIndex` for callers that hold bare
    offsets; the per-row path reuses one ``TokenIndex`` instead.
    """
    return TokenIndex(token_offsets, max_seq_len).snap_entry(entry)


class EntryIndex:
    """Per-row legend lookup: entry object -> its index, and char -> owning entry.

    Why this exists: candidates carry ``entry_index``, and every candidate used
    to compute it with ``legend_entries.index(entry)`` — a linear scan that
    compares *whole dataclasses* (every field of every entry) and is therefore
    ``O(E · field_cost)`` **per candidate**. With up to ``max_cands`` candidates
    per parameter that was the second-largest per-row cost after snapping.

    ``identity`` lookup is what the call sites actually mean: the entries handed
    to ``build_param_masks`` are the very objects stored in the list, so an
    identity map is both exact and O(1). The dataclass-``==`` fallback is only
    consulted for a copy that is not present by identity, preserving the old
    semantics for callers that pass equals-but-not-identical entries.
    """

    __slots__ = ("entries", "_by_id", "_by_value", "_starts")

    def __init__(self, entries: Sequence[Any]) -> None:
        self.entries = list(entries)
        self._by_id: Dict[int, int] = {}
        self._starts: List[int] = []
        self._by_value: Optional[Dict[Any, int]] = None
        for i, e in enumerate(self.entries):
            self._by_id.setdefault(id(e), i)
            # ``char_start`` is non-decreasing in the rendered legend, which is
            # what makes ``for_char`` bisectable.
            self._starts.append(int(getattr(e, "char_start", 0)))

    def _value_map(self) -> Dict[Any, int]:
        # Built on first miss only: a dict keyed by an unhashable dataclass
        # would raise, and the common path never needs it.
        if self._by_value is None:
            self._by_value = {}
            for i, e in enumerate(self.entries):
                try:
                    self._by_value.setdefault(e, i)
                except TypeError:  # unhashable entry: no fallback possible
                    continue
        return self._by_value

    def of(self, entry: Any) -> int:
        """Index of ``entry`` in the legend, or -1 when it is not present."""
        i = self._by_id.get(id(entry))
        if i is not None:
            return i
        try:
            return self._value_map().get(entry, -1)
        except TypeError:
            return -1

    def for_char(self, char_offset: int) -> int:
        """Index of the entry owning ``char_offset`` (``[start, end)``), or -1."""
        # Largest i with starts[i] <= char_offset.
        i = bisect_right(self._starts, char_offset) - 1
        while i >= 0:
            e = self.entries[i]
            if e.char_start <= char_offset < e.char_end:
                return i
            # Walk back over entries that start at the same offset or earlier
            # but do not contain it; bounded in practice (legend entries nest
            # at most a few levels deep).
            if i > 0 and self._starts[i - 1] == self._starts[i]:
                i -= 1
                continue
            return -1
        return -1


class _RowCtx:
    """Per-row work-sharing bundle threaded through ``build_param_masks``.

    Carries the two O(1) indexes plus the entry->token snap cache, so the
    ``K`` parameter passes of a single row reuse one another's work instead of
    each rebuilding it (the previous behaviour: K full linear re-snaps of every
    legend entry).
    """

    __slots__ = ("tindex", "eidx", "snaps", "max_tok", "offsets", "cache")

    def __init__(
        self,
        token_index: TokenIndex,
        entry_index: EntryIndex,
        max_tok: int,
        offsets: Any = None,
    ) -> None:
        self.tindex = token_index
        self.eidx = entry_index
        self.max_tok = max_tok
        # Kept only as an identity token so a caller-supplied context can be
        # rejected when it belongs to a different row's tokenization.
        self.offsets = offsets
        self.snaps: Dict[int, Optional[Tuple[int, int]]] = {}
        self.cache: Dict[Any, Any] = {}

    @classmethod
    def for_row(
        cls,
        legend_entries: Sequence[Any],
        token_offsets: Sequence[Tuple[int, int]],
        max_tok: int,
    ) -> "_RowCtx":
        """Build the shared indexes for one row once, for reuse by every param."""
        return cls(
            TokenIndex(token_offsets, max_tok),
            EntryIndex(legend_entries),
            max_tok,
            token_offsets,
        )

    def matches(self, token_offsets: Any, max_tok: int) -> bool:
        """True when this context was built for exactly this row's tokenization."""
        return self.offsets is token_offsets and self.max_tok == max_tok

    def snap(self, entry: Any) -> Optional[Tuple[int, int]]:
        """Entry token span, memoised by entry IDENTITY for this row."""
        key = id(entry)
        if key in self.snaps:
            return self.snaps[key]
        r = self.tindex.snap_entry(entry)
        self.snaps[key] = r
        return r

    def snap_char_range(self, cs: int, ce: int) -> Optional[Tuple[int, int]]:
        """Token span overlapping a RAW char range, via the shared token index.

        NOT memoised on purpose: keys here are arbitrary ``(cs, ce)`` ranges
        (candidate-parity spans, usually one or two per param), not stable entry
        identities, so a cache keyed by identity would grow without ever hitting.

        This delegates instead of reimplementing the bisect logic so the parity
        protection path and every candidate mask agree on what "overlaps" means.
        The resolver's ``_protected_token_spans`` has always called this method;
        ``_RowCtx`` simply never exposed it, so every ``protect_parity_spans=True``
        run died inside the resolver's blanket ``except`` and reported
        ``render_or_encode_error: '_RowCtx' object has no attribute
        'snap_char_range'`` -- i.e. the T2 "fix under test" arm was unreachable.
        """
        return self.tindex.snap_char_range(int(cs), int(ce))


def _normalize_param_type(raw_type: Any) -> Tuple[str, bool]:
    """Normalize JSON-schema parameter type (including union lists or strings like ``"['string', 'null']"``).

    Returns ``(primary_type, is_nullable)``.
    """
    if isinstance(raw_type, (list, tuple)):
        parts = [str(x).strip().lower() for x in raw_type if x is not None]
        is_nullable = "null" in parts
        for candidate in (
            "boolean",
            "integer",
            "number",
            "date",
            "datetime",
            "time",
            "array",
            "object",
            "string",
        ):
            if candidate in parts:
                return candidate, is_nullable
        non_null = [p for p in parts if p and p != "null"]
        return (non_null[0] if non_null else "string"), is_nullable
    raw = str(raw_type or "string").strip().lower()
    is_nullable = "null" in raw
    if raw.startswith("["):
        for candidate in (
            "boolean",
            "integer",
            "number",
            "date",
            "datetime",
            "time",
            "array",
            "object",
            "string",
        ):
            if candidate in raw:
                return candidate, is_nullable
    return raw, is_nullable


def _word_boundaries(text: str) -> set:
    """Char offsets at word / non-word transitions in ``text`` (consistent with ReverseAligner)."""
    bounds = {0, len(text)}
    for m in _NON_WORD_RUN_RE.finditer(text):
        bounds.update(range(m.start(), m.end() + 1))
    return bounds


def _char_range_to_tokens(
    cs: int, ce: int, token_offsets: Sequence[Tuple[int, int]], max_seq_len: Optional[int] = None
) -> Optional[Tuple[int, int]]:
    """Map an absolute char range to the (start,end) token pair covering it.

    ``max_seq_len=None`` means no cap (the full ``token_offsets`` window).
    """
    first = last = None
    for i, (tcs, tce) in enumerate(token_offsets):
        if max_seq_len is not None and i >= max_seq_len:
            break
        # token overlaps the char range
        if tce > cs and tcs < ce:
            if first is None:
                first = i
            last = i
    if first is None:
        return None
    return (first, last)


def classify_parity_miss(
    param_schema: ParameterSchema,
    cs: int,
    ce: int,
    ctx: _RowCtx,
    max_span_width: int,
) -> str:
    """Attribute why an extractable GT char span ``(cs, ce)`` is absent from ``cand_masks``.

    Returns one of:
    - ``never_generated_entrysnap``: ``(cs, ce)`` does not snap onto valid token bounds.
    - ``never_generated_width``: snapped span exceeds ``max_span_width`` on a free-string param.
    - ``never_generated_typefilter``: param uses a restricted P4 type/regex/enum/bool filter.
    - ``truncated``: span was eligible for generation but dropped by ``max_cands`` packing.
    """
    snapped = ctx.snap_char_range(int(cs), int(ce))
    if snapped is None:
        return "never_generated_entrysnap"
    ts, te = int(snapped[0]), int(snapped[1])
    ptype, _ = _normalize_param_type(param_schema.param_type)
    enum_vals = set(param_schema.enum) if param_schema.enum else None
    is_restricted = (
        ptype == "boolean"
        or ptype == "object"
        or (enum_vals is not None and ptype in ("string", "integer", "number", "array"))
        or ptype
        in (
            "date",
            "datetime",
            "time",
            "integer",
            "number",
            "email",
            "url",
            "phone",
            "id",
            "identifier",
            "uuid",
        )
    )
    if is_restricted:
        return "never_generated_typefilter"
    if ptype == "array":
        items_type, _ = _normalize_param_type(getattr(param_schema, "items_type", None))
        if items_type in ("integer", "number", "boolean", "date", "datetime", "time"):
            return "never_generated_typefilter"
    if (te - ts + 1) > int(max_span_width):
        return "never_generated_width"
    return "truncated"


# NOTE: the old module-level ``_entry_index`` (``legend_entries.index(entry)``,
# O(E) whole-dataclass equality per candidate) and ``_entry_index_for_char``
# (O(E) linear scan) were removed deliberately. Both are superseded by
# :class:`EntryIndex`, which resolves the same answers in O(1) / O(log E) from a
# per-row index. Do not reintroduce them: candidate ``entry_index`` is written
# for every candidate, so an O(E) lookup there is quadratic in the legend size.
