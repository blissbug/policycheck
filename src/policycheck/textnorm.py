"""Whitespace/case-insensitive text normalization with index maps back to the raw text.

Used for:
  * anchoring an LLM- or human-supplied quote to exact (start, end) offsets;
  * validating that a span still re-slices to its quoted text.
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


class NormText:
    """Normalized view of `text` plus a map from normalized index -> raw index."""

    def __init__(self, text: str):
        norm_chars: list[str] = []
        idx: list[int] = []
        pending_space = False
        started = False
        for i, ch in enumerate(text):
            if ch.isspace():
                pending_space = True
                continue
            if pending_space and started:
                norm_chars.append(" ")
                idx.append(i - 1)
            pending_space = False
            started = True
            norm_chars.append(ch.lower())
            idx.append(i)
        self.raw = text
        self.norm = "".join(norm_chars)
        self.idx = idx

    def raw_span(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        """Map a [norm_start, norm_end) range back to a trimmed raw span."""
        start = self.idx[norm_start]
        end = self.idx[norm_end - 1] + 1
        raw = self.raw
        while start < end and raw[start].isspace():
            start += 1
        while end > start and raw[end - 1].isspace():
            end -= 1
        return start, end

    def find(self, quote: str) -> tuple[int, int] | None:
        q = _collapse(quote)
        if not q:
            return None
        pos = self.norm.find(q)
        if pos < 0:
            return None
        return self.raw_span(pos, pos + len(q))


def _collapse(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def normalize(s: str) -> str:
    return _collapse(s)


def _alnum_map(text: str) -> tuple[str, list[int]]:
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKD", ch.lower()):
            if c.isalnum():
                out.append(c)
                idx.append(i)
    return "".join(out), idx


class AlnumNorm:
    """Punctuation-insensitive normalization for fuzzy quote anchoring."""

    def __init__(self, text: str):
        self.norm, self.idx = _alnum_map(text)
        self.raw = text

    def find(self, quote: str) -> tuple[int, int] | None:
        q, _ = _alnum_map(quote)
        if len(q) < 8:
            return None
        pos = self.norm.find(q)
        if pos < 0:
            return None
        start = self.idx[pos]
        end = self.idx[pos + len(q) - 1] + 1
        while end < len(self.raw) and self.raw[end].isalnum():
            end += 1
        return start, end


def anchor_quote(text: str, quote: str, fuzzy: bool = True) -> tuple[int, int] | None:
    """Find `quote` in `text`. Exact (whitespace/case-normalized) first, then alnum-fuzzy."""
    if not quote or not quote.strip():
        return None
    span = NormText(text).find(quote)
    if span is not None:
        return span
    if fuzzy:
        return AlnumNorm(text).find(quote)
    return None


def slice_ok(text: str, start: int, end: int, quote: str) -> bool:
    """True if text[start:end] (trimmed) equals the quote (whitespace/case-normalized)."""
    if not (0 <= start < end <= len(text)):
        return False
    return normalize(text[start:end]) == normalize(quote)
