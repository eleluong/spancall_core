"""v4.1 Prefix-Causal template renderer & parser (ModernBERT).

Splits rendered inputs into two regions without adding any new tokenizer tokens:
- **Prefix (``0..prefix_char_end``):** static tool definitions, parameter schemas,
  ``<|ctx_meta|>``, and ``<|ctx_enum|>`` (100% invariant to ``now``,
  ``utterance``, and ``recent_context`` -> cacheable KV across requests).
- **Suffix (``prefix_char_end..``):** ``<|ctx_time|>``, user ``utterance``,
  ``<|ctx_recent|>``, and suffix-side readout anchors (``<|tool|>``, ``<|param|>``,
  ``<|none|>``) so readout markers attend bidirectionally to both the utterance
  and the cached prefix KV.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, List, Optional, Sequence

from span_template.parser import (
    _ENUM_QUOTED_RE,
    ENUM_BODY_RE,
    META_BODY_RE,
    NONE_RE,
    PARAM_RE,
    RECENT_ENTRY_RE,
    TIME_ENTRY_RE,
    TOOL_RE,
    Entry,
    ParseResult,
    _unescape,
)
from span_template.template import (
    NormalizedText,
    RecentRow,
    TimeEntry,
    Tool,
    _enum_token,
    _normalize,
    build_time_window,
    quote_value,
    validate_enums,
)

__all__ = [
    "PrefixCausalTemplateOutput",
    "build_input_prefix_causal",
    "parse_prefix_causal",
]

_SEP = " | "
_SCHEMA_TOOL_LINE_RE = re.compile(r"^schema_tool:\s+")
_SCHEMA_PARAM_LINE_RE = re.compile(r"^schema_param:\s+")


@dataclass
class PrefixCausalTemplateOutput:
    """Rendered v4.1 Prefix-Causal template + legend matching ``SpanTemplateOutput``."""

    text: str
    prefix_text: str
    suffix_text: str
    prefix_char_end: int
    entries: List[Entry]
    tool: Tool
    utterance: str
    time_window: Sequence[TimeEntry]
    recent_context: Sequence[RecentRow]
    norm: Optional[NormalizedText] = None
    tools: Sequence[Tool] = ()
    template_version: str = "v4.1-prefix-causal"

    def targetable(self) -> Iterable[Entry]:
        return (e for e in self.entries if e.selectable)

    def prefix_entries(self) -> Iterable[Entry]:
        return (e for e in self.entries if e.char_end <= self.prefix_char_end)

    def suffix_entries(self) -> Iterable[Entry]:
        return (e for e in self.entries if e.char_start >= self.prefix_char_end)


def _render_prefix(tools: Sequence[Tool], enums: Sequence[str]) -> str:
    lines: List[str] = ["<|cls|>"]
    for t in tools:
        desc = f" ({t.description})" if t.description else ""
        lines.append(f"schema_tool: {t.name}{desc}")
        for p in t.params:
            pdesc = f" ({p.description})" if p.description else ""
            lines.append(f"schema_param: {p.name}{pdesc}")
    lines.append("<|ctx_meta|> <|null|> | true | false | <|unresolved|>")
    if enums:
        lines.append("<|ctx_enum|> " + _SEP.join(_enum_token(v) for v in enums))
    lines.append("<|sep|>")
    return "\n".join(lines) + "\n"


def _render_suffix(
    tools: Sequence[Tool],
    norm_utt: str,
    time_window: Sequence[TimeEntry],
    recent_context: Sequence[RecentRow],
) -> str:
    lines: List[str] = []
    if time_window:
        lines.append("<|ctx_time|> " + _SEP.join(f"{tw.key}={tw.iso}" for tw in time_window))
        lines.append("<|sep|>")
    lines.append(norm_utt)
    if recent_context:
        lines.append("<|sep|>")
        lines.append(
            "<|ctx_recent|> " + _SEP.join(f"{r.key}={quote_value(r.value)}" for r in recent_context)
        )
    lines.append("<|sep|>")
    # Suffix-side readout anchors (every <|tool|>, <|param|>, <|none|> lies after utterance).
    for t in tools:
        lines.append(f"<|tool|> {t.name}")
        for p in t.params:
            lines.append(f"<|param|> {p.name}")
    lines.append("<|none|>")
    lines.append("<|eos|>")
    return "\n".join(lines)


def parse_prefix_causal(text: str, prefix_char_end: Optional[int] = None) -> ParseResult:
    """Parse a v4.1 Prefix-Causal template into verified legend ``Entry`` objects."""
    result = ParseResult(text=text)
    line_offset = 0
    current_tool: Optional[str] = None
    in_utterance_zone = False
    if prefix_char_end is None:
        sep_idx = text.find("<|sep|>\n")
        prefix_char_end = (sep_idx + len("<|sep|>\n")) if sep_idx >= 0 else 0

    for line in text.splitlines():
        stripped = line.strip()
        line_len = len(line)
        if not stripped:
            line_offset += line_len + 1
            continue

        if line_offset >= prefix_char_end:
            in_utterance_zone = True

        def add(
            rel_start: int,
            raw_text: str,
            value: object,
            segment: str,
            selectable: bool,
            key: Optional[str] = None,
            kind: str = "string",
            tool: Optional[str] = current_tool,
        ) -> None:
            start = line_offset + rel_start
            end = start + len(raw_text)
            result.entries.append(
                Entry(
                    kind=kind,
                    segment=segment,
                    value=value,
                    char_start=start,
                    char_end=end,
                    selectable=selectable,
                    key=key,
                    text=raw_text,
                    tool=tool,
                )
            )

        if stripped.startswith(("<|cls|>", "<|sep|>", "<|eos|>")):
            if stripped.startswith("<|sep|>"):
                current_tool = None
            line_offset += line_len + 1
            continue

        # Static prefix schema description lines (bridges/context, never utterance targets)
        if _SCHEMA_TOOL_LINE_RE.match(stripped) or _SCHEMA_PARAM_LINE_RE.match(stripped):
            line_offset += line_len + 1
            continue

        # Suffix readout anchors
        m_tool = TOOL_RE.search(line)
        if m_tool:
            current_tool = m_tool.group(1)
            add(
                m_tool.start(1),
                m_tool.group(1),
                m_tool.group(1),
                "schema",
                False,
                kind="bridge_text",
                tool=current_tool,
            )
            line_offset += line_len + 1
            continue

        if NONE_RE.search(line):
            current_tool = None
            for m in NONE_RE.finditer(line):
                add(
                    m.start(),
                    m.group(0),
                    "<|none|>",
                    "schema",
                    False,
                    kind="param_anchor",
                    tool=None,
                )
            line_offset += line_len + 1
            continue

        if PARAM_RE.search(line):
            for m in PARAM_RE.finditer(line):
                add(
                    m.start(1),
                    m.group(1),
                    m.group(1),
                    "schema",
                    False,
                    kind="param_anchor",
                    tool=current_tool,
                )
            line_offset += line_len + 1
            continue

        # Prefix CTX_META
        m = META_BODY_RE.search(line)
        if m:
            body = m.group("body")
            base = line.index(body)
            for token in body.split(_SEP):
                token = token.strip()
                if token.startswith("<|") and token.endswith("|>"):
                    kind = "null" if token == "<|null|>" else "unresolved"
                    idx = line.find(token, base)
                    if idx >= 0:
                        add(idx, token, token, "ctx_meta", True, kind=kind, tool=None)
                        base = idx + len(token)
                elif token in ("true", "false"):
                    idx = line.find(token, base)
                    if idx >= 0:
                        add(idx, token, token, "ctx_meta", True, kind="bool", tool=None)
                        base = idx + len(token)
            line_offset += line_len + 1
            continue

        # Prefix CTX_ENUM
        m = ENUM_BODY_RE.search(line)
        if m:
            base = line.index(m.group(0))
            body = m.group("values")
            idx = 0
            n = len(body)
            while idx < n:
                while idx < n and body[idx] == " ":
                    idx += 1
                if idx < n and body[idx] == "|":
                    idx += 1
                    while idx < n and body[idx] == " ":
                        idx += 1
                if idx >= n:
                    break
                q = _ENUM_QUOTED_RE.match(body, idx)
                if q:
                    raw = q.group(0)
                    rel = line.find(raw, base)
                    add(rel, raw, _unescape(raw), "ctx_enum", True, kind="enum", tool=None)
                    base = rel + len(raw)
                    idx = q.end()
                    continue
                end = body.find(_SEP, idx)
                if end < 0:
                    end = n
                raw = body[idx:end].strip()
                rel = line.find(raw, base)
                if rel >= 0:
                    add(rel, raw, raw, "ctx_enum", True, kind="enum", tool=None)
                    base = rel + len(raw)
                idx = end
            line_offset += line_len + 1
            continue

        # Suffix CTX_TIME
        if stripped.startswith("<|ctx_time|>"):
            body = line[len("<|ctx_time|>") :]
            base = line.index("<|ctx_time|>") + len("<|ctx_time|>")
            for tm in TIME_ENTRY_RE.finditer(body):
                k_str, v_str = tm.group("key"), tm.group("value")
                idx = line.find(tm.group(0), base)
                if idx < 0:
                    continue
                add(idx, k_str, k_str, "ctx_time", False, key=k_str, kind="key", tool=None)
                add(
                    idx + len(k_str) + 1,
                    v_str,
                    v_str,
                    "ctx_time",
                    True,
                    key=k_str,
                    kind="date",
                    tool=None,
                )
            line_offset += line_len + 1
            continue

        # Suffix CTX_RECENT
        if stripped.startswith("<|ctx_recent|>"):
            body = line[len("<|ctx_recent|>") :]
            base = line.index("<|ctx_recent|>") + len("<|ctx_recent|>")
            for rm in RECENT_ENTRY_RE.finditer(body):
                k_str, quoted = rm.group("key"), rm.group("value")
                idx = line.find(rm.group(0), base)
                if idx < 0:
                    continue
                add(idx, k_str, k_str, "recent", False, key=k_str, kind="key", tool=None)
                interior_start = idx + len(k_str) + 2
                raw = quoted[1:-1]
                add(
                    interior_start,
                    raw,
                    _unescape(quoted),
                    "recent",
                    True,
                    key=k_str,
                    kind="string",
                    tool=None,
                )
            line_offset += line_len + 1
            continue

        # Suffix utterance lines
        if in_utterance_zone:
            lead = line_len - len(line.lstrip())
            add(lead, stripped, stripped, "utterance", True, kind="string", tool=None)

        line_offset += line_len + 1

    return result


def build_input_prefix_causal(
    tools: Sequence[Tool],
    utterance: str,
    *,
    recent_context: Sequence[RecentRow] = (),
    now: date,
    time_window: Optional[Sequence[TimeEntry]] = None,
    window_days: Sequence[int] = (1, 2, 3, 7),
    weekday_tokens: Sequence[str] = ("next_mon", "this_fri"),
    idioms: Sequence[str] = ("tomorrow", "day_after_tomorrow", "tonight"),
    include_enum: bool = True,
    sanitize: bool = True,
) -> PrefixCausalTemplateOutput:
    """Render + parse the v4.1 Prefix-Causal template for ModernBERT."""
    tools = list(tools)
    if not tools:
        raise ValueError("build_input_prefix_causal requires at least one tool")
    norm_utt, norm = _normalize(utterance, sanitize)
    validate_enums(tools)

    if time_window is None:
        time_window = build_time_window(
            now, window_days=window_days, weekdays=weekday_tokens, idioms=idioms
        )
    enums: List[str] = []
    if include_enum:
        enums = sorted({v for t in tools for p in t.params for v in p.enum})

    prefix_text = _render_prefix(tools, enums)
    suffix_text = _render_suffix(tools, norm_utt, time_window, recent_context)
    full_text = prefix_text + suffix_text
    prefix_char_end = len(prefix_text)
    parsed = parse_prefix_causal(full_text, prefix_char_end=prefix_char_end)

    return PrefixCausalTemplateOutput(
        text=full_text,
        prefix_text=prefix_text,
        suffix_text=suffix_text,
        prefix_char_end=prefix_char_end,
        entries=parsed.entries,
        tool=tools[0],
        utterance=norm_utt,
        time_window=list(time_window),
        recent_context=list(recent_context),
        norm=norm,
        tools=tools,
    )
