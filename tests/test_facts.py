from __future__ import annotations

from decimal import Decimal

from policycheck.facts import (
    compute_signals,
    extract_dates,
    extract_quantities,
)
from policycheck.schema import EvidenceBundle, EvidenceSpan, MetadataItem


def _span(sid: int, doc: str, quote: str, block: str = "b0", table_id: str | None = None) -> EvidenceSpan:
    i = doc.index(quote)
    return EvidenceSpan(span_id=sid, block_id=block, doc_id="d", char_start=i, char_end=i + len(quote),
                        quote=quote, table_id=table_id)


def _unit_meta(doc: str, quote: str, norm: str = "millions") -> MetadataItem:
    i = doc.index(quote)
    return MetadataItem(meta_id="m0", doc_id="d", kind="unit", value_text=quote, normalized=norm,
                        quote=quote, block_id="b0", char_start=i, char_end=i + len(quote),
                        scope="document")


def test_extract_quantities_units_and_currency():
    qs = extract_quantities("Pay $1,200 within 30 days; 12.5 million; capped at 5%.")
    vals = [(q.family, q.value, q.raw) for q in qs]
    assert ("currency_usd", Decimal("1200"), "$1,200") in vals
    assert any(f == "duration_days" and v == Decimal("30") for f, v, _ in vals)
    assert any(f == "count" and v == Decimal("12500000") for f, v, _ in vals)
    assert any(f == "percent" and v == Decimal("5") for f, v, _ in vals)


def test_extract_quantities_ignores_dates():
    assert extract_quantities("Effective 2025-03-01 and 2026-01-01") == []


def test_extract_dates_formats():
    ds = extract_dates("Effective 2025-03-01, March 5, 2025, 5 Mar 2025, June 2026, 2024-2025.")
    raws = [d.raw for d in ds]
    assert "2025-03-01" in raws and "March 5, 2025" in raws and "5 Mar 2025" in raws
    assert "June 2026" in raws
    years = sorted({d.year for d in ds})
    assert {2024, 2025, 2026}.issubset(set(years))


def test_numeric_match_with_document_unit_scaling():
    doc = "All population figures are in millions. | North | 3 |"
    bundle = EvidenceBundle(
        doc_id="d",
        spans=[_span(1, doc, "All population figures are in millions."),
               _span(2, doc, "| North | 3 |", block="b1")],
        metadata=[_unit_meta(doc, "All population figures are in millions.")],
    )
    ok = compute_signals("The North region has a population of 3 million.", bundle)
    assert ok.numeric_state == "match"


def test_numeric_mismatch_detected():
    doc = "All population figures are in millions. | North | 3 |"
    bundle = EvidenceBundle(
        doc_id="d",
        spans=[_span(1, doc, "All population figures are in millions."),
               _span(2, doc, "| North | 3 |", block="b1")],
        metadata=[_unit_meta(doc, "All population figures are in millions.")],
    )
    bad = compute_signals("The North region has a population of 300,000.", bundle)
    assert bad.numeric_state == "mismatch"
    assert any("MISMATCH" in d for d in bad.numeric_details)


def test_table_scoped_unit_only_applies_to_its_table():
    doc = "Figures in Table A are in millions. | A1 | 3 | Figures in Table B are in thousands. | B1 | 3 |"
    metas = [
        MetadataItem(meta_id="ma", doc_id="d", kind="unit", value_text="millions", normalized="millions",
                     quote="Figures in Table A are in millions.", block_id="ba",
                     char_start=doc.index("Figures in Table A"), char_end=doc.index("Figures in Table A") + 32,
                     scope="table", applies_to="tblA"),
        MetadataItem(meta_id="mb", doc_id="d", kind="unit", value_text="thousands", normalized="thousands",
                     quote="Figures in Table B are in thousands.", block_id="bb",
                     char_start=doc.index("Figures in Table B"), char_end=doc.index("Figures in Table B") + 34,
                     scope="table", applies_to="tblB"),
    ]
    bundle = EvidenceBundle(
        doc_id="d",
        spans=[_span(1, doc, "| B1 | 3 |", block="bb1", table_id="tblB")],
        metadata=[metas[0], metas[1]],
    )
    sig = compute_signals("B1 is 3 thousand.", bundle)
    # evidence 3 scaled by thousands = 3000; claim "3 thousand" = 3000 -> match
    assert sig.numeric_state == "match"
    # the millions declaration for Table A must not have been applied
    assert any("scaled by mb" in e for e in sig.evidence_quantities)


def test_date_match_and_mismatch():
    doc = "Effective 2025-03-01. Refunds within 7 business days."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, "Effective 2025-03-01.")])
    assert compute_signals("This takes effect on March 1, 2025.", bundle).date_state == "match"
    assert compute_signals("This takes effect on 2025-03-15.", bundle).date_state == "mismatch"


def test_exception_clause_skips_polarity_downgrade():
    doc = "Opened software is non-returnable unless it is defective."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    sig = compute_signals("Opened software that is defective can be returned.", bundle)
    assert not sig.polarity_uncertain


def test_polarity_and_absolute_flags():
    doc = "Sick leave does not reduce the leave balance."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, "Sick leave does not reduce the leave balance.")])
    assert compute_signals("Sick leave reduces the leave balance.", bundle).polarity_uncertain

    doc2 = "Most items can be returned."
    bundle2 = EvidenceBundle(doc_id="d", spans=[_span(1, doc2, "Most items can be returned.")])
    sig = compute_signals("Every item can be returned.", bundle2)
    assert sig.absolute_unscoped
    assert not sig.polarity_uncertain


def test_multi_sentence_chunk_does_not_trigger_false_polarity():
    doc = ("If an item's price drops within 10 days of delivery, customers may request a price adjustment for the difference. "
           "Price adjustments are not available for final-sale items or on international orders.")
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    sig = compute_signals("Price adjustments are available within 10 days of delivery.", bundle)
    assert not sig.polarity_uncertain

    doc2 = ("Personal vehicle mileage is reimbursed at 0.67 dollars per mile. "
            "Mileage reimbursements are capped at 500 dollars per month without director approval.")
    bundle2 = EvidenceBundle(doc_id="d", spans=[_span(1, doc2, doc2)])
    sig2 = compute_signals("Personal vehicle mileage is reimbursed at 0.67 dollars per mile.", bundle2)
    assert not sig2.polarity_uncertain


def test_concrete_value_under_threshold_is_not_numeric_mismatch():
    doc = ("Expenses up to 100 dollars do not require approval. "
           "Expenses over 100 dollars and up to 500 dollars require approval by a direct manager. "
           "Expenses over 500 dollars require approval by a director before the expense is incurred.")
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    assert compute_signals("An expense of 80 dollars does not require approval.", bundle).numeric_state != "mismatch"
    assert compute_signals("An expense of 600 dollars requires approval by a director.", bundle).numeric_state != "mismatch"

    doc2 = ("Economy class is required for flights of 6 hours or less. "
            "Premium economy may be booked for flights longer than 6 hours. "
            "Business class requires approval by a vice president for flights longer than 10 hours.")
    bundle2 = EvidenceBundle(doc_id="d", spans=[_span(1, doc2, doc2)])
    assert compute_signals("Premium economy may be booked for a flight of 8 hours.", bundle2).numeric_state != "mismatch"

    # a claim that itself states a different bound is still a conflict
    doc3 = "Customers may return most items within 30 days of delivery."
    bundle3 = EvidenceBundle(doc_id="d", spans=[_span(1, doc3, doc3)])
    assert compute_signals("Customers may return most items within 45 days of delivery.", bundle3).numeric_state == "mismatch"


def test_effective_date_metadata_does_not_conflict_with_unrelated_claim_date():
    doc = "Version 1.3 Effective 2026-04-01. | Support tickets | 3 years after closure |"
    row = _span(2, doc, "| Support tickets | 3 years after closure |", block="b1")
    eff = _span(1, doc, "Version 1.3 Effective 2026-04-01", block="b0")
    eff.annotation = "metadata:effective_date"
    bundle = EvidenceBundle(doc_id="d", spans=[row, eff])
    sig = compute_signals("Support tickets closed after 2025-01-01 are retained for 3 years.", bundle)
    assert sig.date_state != "mismatch"


def test_date_boundary_satisfied_or_violated():
    doc = "Under a transitional rule for records created before 2024-01-01, payment records are retained for 6 years."
    bundle = EvidenceBundle(doc_id="d", spans=[_span(1, doc, doc)])
    ok = compute_signals("Payment records created in 2023 are retained for 6 years.", bundle)
    assert ok.date_state != "mismatch"
    bad = compute_signals("Payment records created in 2025 are retained for 6 years.", bundle)
    assert bad.date_state == "mismatch"
