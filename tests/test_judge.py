from __future__ import annotations

from policycheck.judge import judge_claim
from policycheck.llm import LLMError, StubLLM
from policycheck.schema import Claim, EvidenceBundle, EvidenceSpan, MetadataItem


def _span(sid: int, doc: str, quote: str, block: str | None = None, table_id: str | None = None) -> EvidenceSpan:
    i = doc.index(quote)
    return EvidenceSpan(span_id=sid, block_id=block or f"b{sid}", doc_id="d", char_start=i,
                        char_end=i + len(quote), quote=quote, table_id=table_id)


def _claim(text: str) -> Claim:
    return Claim(claim_id="c1", answer_id="a1", ordinal=0, text=text, char_start=0,
                 char_end=len(text), checkable=True)


def _judge(label: str, ids: list[int], coverage: str = "complete",
           missing: list[str] | None = None, reason: str = "because") -> StubLLM:
    def handler(role, system, user, schema):
        assert role == "judge"
        return {"label": label, "reason": reason, "evidence_ids": ids, "coverage": coverage,
                "missing_conditions": missing or [], "confidence": 0.8}

    return StubLLM(handler)


def test_supported_with_valid_citation_is_kept():
    doc = "Refunds are issued within 7 business days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1]), _claim(doc), bundle, doc)
    assert v.label == "supported" and not v.overridden
    assert len(v.evidence) == 1 and v.evidence[0].quote == doc
    assert v.evidence[0].char_start == 0 and v.evidence[0].char_end == len(doc)
    assert v.coverage == "complete" and not v.unparsed


def test_supported_without_citation_becomes_needs_review():
    doc = "Refunds are issued within 7 business days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", []), _claim(doc), bundle, doc)
    assert v.label == "needs_review" and v.overridden and v.raw_label == "supported"
    assert not v.evidence


def test_supported_with_invalid_citation_becomes_needs_review():
    doc = "Refunds are issued within 7 business days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1, 7]), _claim(doc), bundle, doc)
    assert v.label == "needs_review" and v.overridden
    assert [e.span_id for e in v.evidence] == [1]


def test_tampered_bundle_span_fails_validation():
    doc = "Refunds are issued within 7 business days."
    good = _span(1, doc, doc)
    bad = good.model_copy(update={"quote": "Something else entirely."})
    bundle = EvidenceBundle(doc_id="d", spans=[bad])
    v = judge_claim(_judge("supported", [1]), _claim(doc), bundle, doc)
    assert v.label == "needs_review" and v.overridden and not v.evidence


def test_numeric_mismatch_downgrades_supported_to_contradicted():
    doc = "All population figures are in millions. | North | 3 |"
    s1 = _span(1, doc, "All population figures are in millions.")
    s2 = _span(2, doc, "| North | 3 |", block="b2")
    unit = MetadataItem(meta_id="m0", doc_id="d", kind="unit", value_text="millions",
                        normalized="millions", quote=s1.quote, block_id=s1.block_id,
                        char_start=s1.char_start, char_end=s1.char_end, scope="document")
    bundle = EvidenceBundle(doc_id="d", spans=[s1, s2], metadata=[unit])
    v = judge_claim(_judge("supported", [1, 2]), _claim("The North region has a population of 300,000."),
                    bundle, doc)
    assert v.label == "contradicted" and v.overridden
    assert "numeric" in v.override_reason
    assert v.signals.numeric_state == "mismatch"


def test_numeric_match_with_unit_keeps_supported():
    doc = "All population figures are in millions. | North | 3 |"
    s1 = _span(1, doc, "All population figures are in millions.")
    s2 = _span(2, doc, "| North | 3 |", block="b2")
    unit = MetadataItem(meta_id="m0", doc_id="d", kind="unit", value_text="millions",
                        normalized="millions", quote=s1.quote, block_id=s1.block_id,
                        char_start=s1.char_start, char_end=s1.char_end, scope="document")
    bundle = EvidenceBundle(doc_id="d", spans=[s1, s2], metadata=[unit])
    v = judge_claim(_judge("supported", [1, 2]), _claim("The North region has a population of 3 million."),
                    bundle, doc)
    assert v.label == "supported" and not v.overridden
    assert v.signals.numeric_state == "match"


def test_date_mismatch_downgrades_supported_to_contradicted():
    doc = "Version 2025.1 Effective 2025-03-01."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1]), _claim("This policy is effective 2025-03-15."), bundle, doc)
    assert v.label == "contradicted" and v.overridden
    assert "date" in v.override_reason


def test_negation_mismatch_downgrades_supported_to_needs_review():
    doc = "Sick leave does not reduce the annual leave balance."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1]),
                    _claim("Sick leave reduces the annual leave balance."), bundle, doc)
    assert v.label == "needs_review" and v.overridden
    assert v.signals.polarity_uncertain


def test_absolute_claim_without_absolute_evidence_becomes_needs_review():
    doc = "Most items may be returned within 30 days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1]), _claim("All items may be returned within 30 days."), bundle, doc)
    assert v.label == "needs_review" and v.overridden
    assert v.signals.absolute_unscoped


def test_absolute_claim_matching_evidence_is_kept():
    doc = "This policy applies to all purchases made through the online store."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1]), _claim(doc), bundle, doc)
    assert v.label == "supported" and not v.overridden


def test_exception_claim_with_valid_citation_stays_supported():
    doc = "Opened software is non-returnable unless it is defective."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("supported", [1]),
                    _claim("Opened software that is defective can be returned."), bundle, doc)
    assert v.label == "supported" and not v.overridden


def test_contradicted_passes_through_with_citation():
    doc = "Electronics must be returned within 15 days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("contradicted", [1]),
                    _claim("Electronics can be returned within 30 days."), bundle, doc)
    assert v.label == "contradicted" and not v.overridden
    assert v.signals.numeric_state == "mismatch"
    assert len(v.evidence) == 1


def test_insufficient_passes_through_without_citation():
    doc = "Refunds are issued within 7 business days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    v = judge_claim(_judge("insufficient", []), _claim("Loyalty members get free returns."), bundle, doc)
    assert v.label == "insufficient" and not v.overridden and not v.evidence


def test_missing_conditions_mark_coverage_partial():
    doc = "Items may be returned within 30 days. A receipt is required for every return."
    s1 = _span(1, doc, "Items may be returned within 30 days.")
    s2 = _span(2, doc, "A receipt is required for every return.")
    condition = MetadataItem(meta_id="m0", doc_id="d", kind="condition", value_text="receipt",
                             normalized="", quote=s2.quote, block_id=s2.block_id,
                             char_start=s2.char_start, char_end=s2.char_end, scope="document")
    bundle = EvidenceBundle(doc_id="d", spans=[s1, s2], metadata=[condition])
    v = judge_claim(_judge("supported", [1], coverage="complete",
                           missing=["A receipt is required for every return."]),
                    _claim("Items may be returned within 30 days."), bundle, doc)
    assert v.label == "supported"
    assert v.coverage == "partial"
    assert v.missing_conditions == ["A receipt is required for every return."]


def test_llm_error_is_reported_as_needs_review_unparsed():
    doc = "Refunds are issued within 7 business days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])

    def handler(role, system, user, schema):
        raise LLMError("network down")

    v = judge_claim(StubLLM(handler), _claim(doc), bundle, doc)
    assert v.label == "needs_review" and v.unparsed and v.raw_label == "unparsed"
    assert "network down" in v.reason
