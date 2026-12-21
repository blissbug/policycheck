from __future__ import annotations

from policycheck.extract import extract_claims, extract_metadata
from policycheck.ingest import parse_markdown
from policycheck.llm import LLMError, StubLLM


def test_extract_claims_anchors_and_drops_unresolvable():
    answer = "Alpha beta gamma. Is this a question?"

    def handler(role, system, user, schema):
        assert role == "claims"
        return {"claims": [
            {"quote": "Alpha beta gamma.", "checkable": True},
            {"quote": "Nonexistent quote here.", "checkable": True},
            {"quote": "Is this a question?", "checkable": False},
        ]}

    claims, stats = extract_claims(StubLLM(handler), "a1", answer)
    assert [c.text for c in claims] == ["Alpha beta gamma.", "Is this a question?"]
    assert [c.checkable for c in claims] == [True, False]
    assert claims[0].char_start == 0 and claims[0].char_end == 17
    assert answer[claims[1].char_start:claims[1].char_end] == "Is this a question?"
    assert stats["returned"] == 3 and stats["dropped"] == 1 and not stats["fallback"]
    assert claims[0].claim_id == "a1-k00" and claims[1].ordinal == 1


def test_extract_claims_dedupes_contained_quotes():
    answer = "Returns take 30 days in total."

    def handler(role, system, user, schema):
        return {"claims": [
            {"quote": "Returns take 30 days", "checkable": True},
            {"quote": "Returns take 30 days in total.", "checkable": True},
        ]}

    claims, _ = extract_claims(StubLLM(handler), "a1", answer)
    assert [c.text for c in claims] == ["Returns take 30 days in total."]


def test_extract_claims_falls_back_to_heuristic_on_error():
    answer = "First claim here. Second claim here?"

    def handler(role, system, user, schema):
        raise LLMError("boom")

    claims, stats = extract_claims(StubLLM(handler), "a1", answer)
    assert stats["fallback"] is True
    assert [c.text for c in claims] == ["First claim here.", "Second claim here?"]
    assert [c.checkable for c in claims] == [True, False]


MD = """# Policy

Effective 2025-03-01.

All amounts are in thousands.

## Table 1

| Item | Fee |
|---|---|
| A | 5 |
"""


def test_extract_metadata_resolves_quotes_scopes_and_normalization():
    doc_id = "doc"
    blocks = parse_markdown(MD, doc_id)

    def handler(role, system, user, schema):
        assert role == "metadata"
        items: list[dict] = []
        if "[block doc-b001]" in user:
            assert "Effective 2025-03-01." in user
            items += [
                {"kind": "effective_date", "value_text": "2025-03-01", "normalized": "",
                 "quote": "Effective 2025-03-01.", "scope": "document", "applies_to": ""},
                {"kind": "unit", "value_text": "amounts", "normalized": "thousand",
                 "quote": "All amounts are in thousands.", "scope": "document", "applies_to": ""},
                {"kind": "condition", "value_text": "x", "normalized": "",
                 "quote": "This sentence is not in the document.", "scope": "document", "applies_to": ""},
            ]
        if "[block doc-b005]" in user:
            items.append(
                {"kind": "scope", "value_text": "Table 1", "normalized": "",
                 "quote": "| A | 5 |", "scope": "table", "applies_to": ""}
            )
        return {"items": items}

    items, stats = extract_metadata(StubLLM(handler), doc_id, MD, blocks)
    assert stats["returned"] == 4 and stats["dropped"] == 1
    by_kind = {m.kind: m for m in items}
    assert set(by_kind) == {"effective_date", "unit", "scope"}
    assert by_kind["effective_date"].normalized == "2025-03-01"
    assert by_kind["unit"].normalized == "thousands"
    for m in items:
        assert MD[m.char_start:m.char_end] == m.quote
        assert m.block_id in {b.block_id for b in blocks}
    # table scope without an explicit applies_to resolves to the quote's table
    assert by_kind["scope"].scope == "table"
    assert by_kind["scope"].applies_to == "doc-tbl01"
    assert by_kind["unit"].scope == "document" and by_kind["unit"].applies_to is None


def test_extract_metadata_section_scope_matches_heading_path():
    doc_id = "doc"
    blocks = parse_markdown(MD, doc_id)

    def handler(role, system, user, schema):
        return {"items": [
            {"kind": "condition", "value_text": "table", "normalized": "",
             "quote": "All amounts are in thousands.", "scope": "section", "applies_to": "Table 1"},
        ]}

    items, _ = extract_metadata(StubLLM(handler), doc_id, MD, blocks)
    assert len(items) == 1
    assert items[0].scope == "section"
    assert items[0].applies_to == "Policy > Table 1"
