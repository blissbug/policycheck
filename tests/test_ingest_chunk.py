from __future__ import annotations

from policycheck.ingest import parse_markdown, parse_text, split_sentences
from policycheck.chunk import build_chunks


MD = """# Returns Policy

Version 2025.1 · Effective 2025-03-01

## 1. Scope

This policy applies to all purchases made through the online store.

## 2. Return window

Customers may return most items within 30 days of delivery.

A receipt or order confirmation is required for every return.

## 5. Return windows by category

| Category | Return window |
|---|---|
| Apparel | 30 days |
| Electronics | 15 days |
| Furniture | 14 days |
| Final-sale items | Not returnable |

## 6. Notes

- Figures reflect the 2025 census.
- The South includes two overseas territories.
"""

TXT = """LEAVE POLICY
Version 3, effective 2026-01-01

ANNUAL LEAVE
Employees accrue 1.5 days of paid annual leave per month. Unused leave carries over, up to a maximum of 10 days, with manager approval.

REQUESTS
Requests for leave must be submitted at least 14 days before the first day of absence.
"""


def test_markdown_blocks_are_exact_slices():
    blocks = parse_markdown(MD, "doc")
    assert blocks
    for b in blocks:
        assert MD[b.char_start:b.char_end] == b.text, b
        assert b.text.strip() == b.text


def test_markdown_structure_and_section_paths():
    blocks = parse_markdown(MD, "doc")
    kinds = [b.kind for b in blocks]
    assert kinds.count("heading") == 5
    assert kinds.count("table_row") == 5
    assert kinds.count("list_item") == 2
    sec = {b.text: b.section_path for b in blocks}
    assert sec["Customers may return most items within 30 days of delivery."] == "Returns Policy > 2. Return window"
    tables = [b for b in blocks if b.kind == "table_row"]
    assert len({b.table_id for b in tables}) == 1
    assert [b.row for b in tables] == [0, 1, 2, 3, 4]
    assert tables[2].clean_text == "Electronics | 15 days"


def test_markdown_inline_markers_do_not_change_raw_slice():
    text = "# T\n\nThis is **bold** and [linked](http://x).\n"
    blocks = parse_markdown(text, "d")
    para = [b for b in blocks if b.kind == "paragraph"][0]
    assert "**bold**" in para.text
    assert para.clean_text == "This is bold and linked."


def test_text_headings_and_offsets():
    blocks = parse_text(TXT, "lv")
    for b in blocks:
        assert TXT[b.char_start:b.char_end] == b.text, b
    headings = [b.text for b in blocks if b.kind == "heading"]
    assert headings == ["LEAVE POLICY", "ANNUAL LEAVE", "REQUESTS"]
    solic = [b for b in blocks if b.text.startswith("Requests for leave")][0]
    assert solic.section_path == "LEAVE POLICY > REQUESTS"
    assert all(b.kind != "heading" for b in blocks if "Version 3" in b.text)


def test_split_sentences():
    s = split_sentences("First one. Second one? Third!")
    assert s == ["First one.", "Second one?", "Third!"]


def test_chunker_keeps_table_whole_with_heading_and_repeats_header():
    blocks = parse_markdown(MD, "doc")
    chunks = build_chunks("doc", blocks, max_tokens=13)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 2  # rows are split into two groups
    # every table chunk starts with the section heading and the header row
    for c in tables:
        lines = c.text.splitlines()
        assert lines[0] == "5. Return windows by category"
        assert lines[1] == "Category | Return window"
        assert c.table_id == "doc-tbl01"
    # rows are not lost when split
    body_rows = [ln for c in tables for ln in c.text.splitlines()[2:]]
    assert body_rows == ["Apparel | 30 days", "Electronics | 15 days", "Furniture | 14 days",
                         "Final-sale items | Not returnable"]


def test_chunker_packs_rule_with_condition_and_heading():
    blocks = parse_markdown(MD, "doc")
    chunks = build_chunks("doc", blocks, max_tokens=350)
    ret = [c for c in chunks if "Customers may return most items" in c.text]
    assert len(ret) == 1
    assert "2. Return window" in ret[0].text
    assert "A receipt or order confirmation is required" in ret[0].text


def test_chunker_all_blocks_covered():
    blocks = parse_markdown(MD, "doc")
    chunks = build_chunks("doc", blocks, max_tokens=15)
    block_ids = [b.block_id for b in blocks]
    covered = {bid for c in chunks for bid in c.block_ids}
    assert covered == set(block_ids)
    # data rows are never lost or duplicated across split table chunks;
    # the header and section heading are repeated in every split chunk
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 2
    data_rows = block_ids[9:13]  # Apparel, Electronics, Furniture, Final-sale rows
    row_occurrences = [bid for c in tables for bid in c.block_ids if bid in data_rows]
    assert sorted(row_occurrences) == sorted(data_rows)
    header = block_ids[8]
    assert all(header in c.block_ids for c in tables)
