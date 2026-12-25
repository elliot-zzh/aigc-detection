"""Lossless paragraph and comma-separated sub-sentence segmentation.

Every emitted paragraph and sub-sentence stores exact ``start`` and ``end``
character offsets into ``processed_text`` such that::

    processed_text[start:end] == text
"""

from __future__ import annotations

import re
from typing import Any

# Non-empty line/paragraph blocks preserving exact offsets into processed_text.
_PARA_LINE_RE = re.compile(r"[^\r\n]+")

# URL spans inside which punctuation delimiters must not trigger a split.
_URL_RE = re.compile(
    r"(?:https?|ftp)://[^\s<>\]\[(){}\"'，。；：！？、（）【】《》]+"
)

# Clause-level delimiters.
_SPLIT_DELIMS = frozenset("，,；;。！？!?：:")

# Trailing closing quotes/brackets kept attached to the clause before them.
_CLOSING_ATTACH = frozenset("”’」』）》】)\"'\\]")

# Characters that count as substantive (word/letter/digit/CJK) content.
_SUBSTANTIVE_RE = re.compile(r"[A-Za-z0-9\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _has_substantive_content(text: str) -> bool:
    return bool(_SUBSTANTIVE_RE.search(text))


def _trim_span(full_text: str, start: int, end: int) -> tuple[int, int]:
    """Trim leading and trailing whitespace while preserving exact offsets."""
    while start < end and full_text[start].isspace():
        start += 1
    while end > start and full_text[end - 1].isspace():
        end -= 1
    return start, end


def _is_inside_span(pos: int, spans: list[tuple[int, int]]) -> bool:
    for s, e in spans:
        if s <= pos < e:
            return True
    return False


def _should_split_at(para_text: str, idx: int, url_spans: list[tuple[int, int]]) -> bool:
    ch = para_text[idx]
    if ch not in _SPLIT_DELIMS:
        return False
    if _is_inside_span(idx, url_spans):
        return False

    prev_ch = para_text[idx - 1] if idx > 0 else ""
    next_ch = para_text[idx + 1] if idx + 1 < len(para_text) else ""

    # Ignore ASCII commas inside numbers such as 1,000 or 12,345,678.
    if ch == "," and prev_ch.isascii() and prev_ch.isdigit() and next_ch.isascii() and next_ch.isdigit():
        return False

    # Ignore ASCII colons inside times (12:30) or URL scheme prefixes (http://).
    if ch == ":":
        if prev_ch.isascii() and prev_ch.isdigit() and next_ch.isascii() and next_ch.isdigit():
            return False
        if para_text[idx : idx + 3] == "://":
            return False

    return True


def _segment_sub_sentences(
    processed_text: str,
    para_start: int,
    para_end: int,
) -> list[dict[str, Any]]:
    """Split a single paragraph slice into lossless comma/clause sub-sentences."""
    para_text = processed_text[para_start:para_end]
    n = len(para_text)
    if n == 0:
        return []

    url_spans = [(m.start(), m.end()) for m in _URL_RE.finditer(para_text)]

    raw_spans: list[tuple[int, int]] = []
    seg_start = 0
    i = 0
    while i < n:
        if _should_split_at(para_text, i, url_spans):
            # Consume consecutive split delimiters (e.g., "？！", "：；").
            j = i + 1
            while j < n and _should_split_at(para_text, j, url_spans):
                j += 1
            # Keep trailing closing quotes/brackets attached to this clause.
            while j < n and para_text[j] in _CLOSING_ATTACH:
                j += 1
            s, e = _trim_span(processed_text, para_start + seg_start, para_start + j)
            if s < e:
                raw_spans.append((s, e))
            seg_start = j
            i = j
        else:
            i += 1

    if seg_start < n:
        s, e = _trim_span(processed_text, para_start + seg_start, para_end)
        if s < e:
            raw_spans.append((s, e))

    if not raw_spans:
        return []

    # Merge tiny punctuation-only fragments into the previous clause (or carry
    # leading punctuation-only fragments forward into the first real clause).
    merged: list[tuple[int, int]] = []
    pending_lead_start: int | None = None
    for s, e in raw_spans:
        chunk = processed_text[s:e]
        if not _has_substantive_content(chunk):
            if merged:
                prev_s, _prev_e = merged[-1]
                merged[-1] = (prev_s, e)
            elif pending_lead_start is None:
                pending_lead_start = s
        else:
            if pending_lead_start is not None:
                s = pending_lead_start
                pending_lead_start = None
            merged.append((s, e))

    if not merged and pending_lead_start is not None:
        merged.append((raw_spans[0][0], raw_spans[-1][1]))
    elif pending_lead_start is not None:
        merged[-1] = (pending_lead_start, merged[-1][1])

    return [
        {
            "index": idx,
            "start": s,
            "end": e,
            "text": processed_text[s:e],
        }
        for idx, (s, e) in enumerate(merged)
    ]


def segment_document(processed_text: str) -> list[dict[str, Any]]:
    """Segment ``processed_text`` into paragraphs and clause-level sub-sentences.

    Returns a list of dicts, each with:
      - ``index``: 0-based paragraph index
      - ``start``, ``end``: character offsets into ``processed_text``
      - ``text``: exact slice ``processed_text[start:end]``
      - ``sub_sentences``: list of ``{index, start, end, text}`` slices into ``processed_text``
    """
    paragraphs: list[dict[str, Any]] = []
    for match in _PARA_LINE_RE.finditer(processed_text):
        s, e = _trim_span(processed_text, match.start(), match.end())
        if s >= e:
            continue
        sub_sentences = _segment_sub_sentences(processed_text, s, e)
        paragraphs.append(
            {
                "index": len(paragraphs),
                "start": s,
                "end": e,
                "text": processed_text[s:e],
                "sub_sentences": sub_sentences,
            }
        )
    return paragraphs
