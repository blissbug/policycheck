"""Document ingestion for .txt and .md.

The contract: every Block.text is an EXACT slice of DocumentRecord.text
(trimmed), so any citation can be validated by re-slicing the original.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from .schema import Block

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


class DocumentRecord(BaseModel):
    doc_id: str
    version: str = ""
    effective_date: str | None = None
    title: str = ""
    path: str = ""
    sha256: str = ""
    text: str = ""
    ingested_at: datetime = datetime(1970, 1, 1)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def decode_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def md_inline(s: str) -> str:
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _line_content_bounds(line: str, line_start: int) -> tuple[int, int]:
    """Raw [start, end) of a line with trailing newline and surrounding spaces removed."""
    body = line.rstrip("\n")
    end = line_start + len(body)
    while end > line_start and body[end - line_start - 1].isspace():
        end -= 1
    start = line_start
    while start < end and line[start - line_start].isspace():
        start += 1
    return start, end


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _cell_text(raw_line: str) -> str:
    cells = [c.strip() for c in raw_line.strip().strip("|").split("|")]
    return " | ".join(cells)


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    return bool(s) and "-" in s and bool(TABLE_SEP_RE.match(s))


def _is_allcaps_heading(s: str) -> bool:
    """True for a short all-uppercase line such as 'ANNUAL LEAVE'."""
    s = s.strip()
    if not s or len(s) > 70 or s.endswith((".", ",", ";", ":", "!", "?")):
        return False
    if LIST_RE.match(s):
        return False
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters)


def _looks_like_txt_heading(line: str, is_first: bool) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or s.endswith((".", ";", ",", "!", "?")):
        return False
    if LIST_RE.match(s):
        return False
    if not any(c.isalpha() for c in s):
        return False
    if is_first:
        return True
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        return True
    words = [w for w in s.split() if any(c.isalpha() for c in w)]
    stop = {"a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "at", "with", "by"}
    significant = [w for w in words if w.lower() not in stop]
    if significant and all(w[0].isupper() for w in significant):
        return True
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", s):
        return True
    return False


# ---------------------------------------------------------------------------
# Markdown parser
# ---------------------------------------------------------------------------
def parse_markdown(text: str, doc_id: str) -> list[Block]:
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    off = 0
    for ln in lines:
        offsets.append(off)
        off += len(ln)
    # canonical text may not end with newline; block slices are bounded by len(text)
    text_len = len(text)

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    table_counter = 0
    ordinal = 0

    def section_path() -> str:
        return " > ".join(t for _, t in stack)

    def add(kind, start, end, clean, level=None, table_id=None, row=None):
        nonlocal ordinal
        start, end = _trim_span(text, max(0, start), min(text_len, end))
        if start >= end:
            return
        raw = text[start:end]
        blocks.append(
            Block(
                block_id=f"{doc_id}-b{ordinal:03d}",
                doc_id=doc_id,
                ordinal=ordinal,
                kind=kind,
                text=raw,
                clean_text=clean if clean else raw,
                char_start=start,
                char_end=end,
                section_path=section_path(),
                level=level,
                table_id=table_id,
                row=row,
            )
        )
        ordinal += 1

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        raw = line.rstrip("\n")
        stripped = raw.strip()
        ls = offsets[i]
        if not stripped:
            i += 1
            continue

        # fenced code
        if stripped.startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            start = ls
            end = offsets[j] + len(lines[j].rstrip("\n")) if j < n else text_len
            body = "".join(lines[k] for k in range(i + 1, min(j, n))).strip("\n")
            add("code", start, end, body)
            i = j + 1
            continue

        # heading
        m = HEADING_RE.match(stripped)
        if m:
            level = len(m.group(1))
            title = md_inline(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            cs, ce = _line_content_bounds(line, ls)
            add("heading", cs, ce, title, level=level)
            i += 1
            continue

        # table: header row followed by separator
        if "|" in raw and i + 1 < n and _is_table_sep(lines[i + 1].rstrip("\n")):
            table_counter += 1
            table_id = f"{doc_id}-tbl{table_counter:02d}"
            header_cs, header_ce = _line_content_bounds(line, ls)
            add("table_row", header_cs, header_ce, _cell_text(raw), table_id=table_id, row=0)
            j = i + 2
            row_idx = 1
            while j < n:
                r = lines[j].rstrip("\n")
                if not r.strip() or "|" not in r:
                    break
                cs, ce = _line_content_bounds(lines[j], offsets[j])
                add("table_row", cs, ce, _cell_text(r), table_id=table_id, row=row_idx)
                row_idx += 1
                j += 1
            i = j
            continue

        # list item
        m = LIST_RE.match(raw)
        if m:
            cs, ce = _line_content_bounds(line, ls)
            indent = len(m.group(1))
            marker = m.group(2)
            clean = ("  " if indent else "") + f"{marker} {md_inline(m.group(3))}"
            add("list_item", cs, ce, clean)
            i += 1
            continue

        # paragraph: gather until blank or special line
        j = i
        parts: list[str] = []
        while j < n:
            rj = lines[j].rstrip("\n")
            sj = rj.strip()
            if not sj:
                break
            if j > i and (
                HEADING_RE.match(sj)
                or LIST_RE.match(rj)
                or sj.startswith("```")
                or ("|" in rj and j + 1 < n and _is_table_sep(lines[j + 1].rstrip("\n")))
            ):
                break
            parts.append(md_inline(sj))
            j += 1
        cs, _ = _line_content_bounds(lines[i], offsets[i])
        last = lines[j - 1]
        _, ce = _line_content_bounds(last, offsets[j - 1])
        add("paragraph", cs, ce, " ".join(p for p in parts if p))
        i = j

    return blocks


# ---------------------------------------------------------------------------
# Plain text parser
# ---------------------------------------------------------------------------
def parse_text(text: str, doc_id: str) -> list[Block]:
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    off = 0
    for ln in lines:
        offsets.append(off)
        off += len(ln)
    text_len = len(text)

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    ordinal = 0
    i = 0
    n = len(lines)
    seen_content = False

    def add(kind, start, end, clean, level=None):
        nonlocal ordinal
        start, end = _trim_span(text, max(0, start), min(text_len, end))
        if start >= end:
            return
        raw = text[start:end]
        blocks.append(
            Block(
                block_id=f"{doc_id}-b{ordinal:03d}",
                doc_id=doc_id,
                ordinal=ordinal,
                kind=kind,
                text=raw,
                clean_text=clean if clean else raw,
                char_start=start,
                char_end=end,
                section_path=" > ".join(t for _, t in stack),
                level=level,
            )
        )
        ordinal += 1

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        # heading = all-caps title line, or a single line separated from what follows by a blank line
        next_blank = i + 1 >= n or not lines[i + 1].strip()
        upper = _is_allcaps_heading(stripped) and any(c.isalpha() for c in stripped)
        if upper or (next_blank and _looks_like_txt_heading(stripped, is_first=not seen_content)):
            cs, ce = _line_content_bounds(line, offsets[i])
            level = 1 if not seen_content or not stack else 2
            title = stripped.strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            add("heading", cs, ce, title, level=level)
            seen_content = True
            i += 1
            continue
        m = LIST_RE.match(line.rstrip("\n"))
        if m:
            cs, ce = _line_content_bounds(line, offsets[i])
            add("list_item", cs, ce, f"{m.group(2)} {m.group(3).strip()}")
            seen_content = True
            i += 1
            continue
        # paragraph: consecutive non-blank lines until blank or heading-like single line
        j = i
        parts: list[str] = []
        while j < n and lines[j].strip():
            rj = lines[j].strip()
            if j > i and (
                _is_allcaps_heading(rj)
                or (
                    re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", rj)
                    and (j + 1 >= n or not lines[j + 1].strip())
                )
            ):
                break
            parts.append(rj)
            j += 1
        cs, _ = _line_content_bounds(lines[i], offsets[i])
        _, ce = _line_content_bounds(lines[j - 1], offsets[j - 1])
        add("paragraph", cs, ce, " ".join(parts))
        seen_content = True
        i = j

    return blocks


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def load_blocks(path: Path, doc_id: str, text: str) -> list[Block]:
    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown"):
        return parse_markdown(text, doc_id)
    if suffix in (".txt", ".text"):
        return parse_text(text, doc_id)
    raise ValueError(f"unsupported file type: {suffix} (supported: .md, .txt)")


def guess_effective_date(text: str) -> str | None:
    m = re.search(r"effective\s+(\d{4}-\d{2}-\d{2})", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"Effective\s+Date\s*:?\s*(\d{4}-\d{2}-\d{2})", text, re.I)
    return m.group(1) if m else None


def extract_document(
    path: Path,
    doc_id: str | None = None,
    version: str | None = None,
    effective_date: str | None = None,
) -> tuple[DocumentRecord, list[Block]]:
    path = Path(path)
    data = path.read_bytes()
    text = decode_bytes(data)
    doc_id = doc_id or re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_").lower()
    blocks = load_blocks(path, doc_id, text)
    title = next((b.clean_text for b in blocks if b.kind == "heading"), path.stem)
    if not version:
        m = re.search(r"Version\s+([0-9A-Za-z._-]+)", text)
        version = m.group(1) if m else ""
    rec = DocumentRecord(
        doc_id=doc_id,
        version=version or "",
        effective_date=effective_date or guess_effective_date(text),
        title=title,
        path=str(path),
        sha256=hashlib.sha256(data).hexdigest(),
        text=text,
        ingested_at=datetime.now(timezone.utc),
    )
    return rec, blocks


def split_sentences(text: str) -> list[str]:
    parts = SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]
