from __future__ import annotations

from pathlib import Path

from policycheck.evaluate import (
    classification_metrics,
    claim_similarity,
    false_supported,
    load_gold,
    match_claims,
    summarize_stability,
)
from policycheck.ingest import decode_bytes
from policycheck.schema import Claim, VerdictResult
from policycheck.textnorm import anchor_quote

ROOT = Path(__file__).resolve().parents[1]


def _pred(i: int, text: str, checkable: bool = True) -> Claim:
    return Claim(claim_id=f"p{i}", answer_id="a", ordinal=i, text=text, char_start=0, char_end=1,
                 checkable=checkable)


def test_claim_similarity_and_matching():
    assert claim_similarity("Returns take 30 days.", "returns take 30 days") == 1.0
    gold = load_gold(ROOT / "data" / "eval" / "gold.jsonl")[0].claims
    pred = [
        _pred(0, "Customers may return most items within 30 days of delivery."),
        _pred(1, "A receipt or order confirmation is required for every return."),
        _pred(2, "Some unrelated chatter about the weather."),
        _pred(3, "Customers may return most items within 30 days of delivery?", checkable=False),
    ]
    matches = match_claims(gold, pred)
    assert [(g, p) for g, p, _ in matches] == [(0, 0), (1, 1)]


def test_classification_metrics_and_false_supported():
    gold = ["supported", "supported", "contradicted", "insufficient", "contradicted"]
    pred = ["supported", "needs_review", "supported", "insufficient", "contradicted"]
    m = classification_metrics(gold, pred)
    assert m["n"] == 5
    assert abs(m["accuracy"] - 0.6) < 1e-9
    assert m["confusion"]["contradicted"]["supported"] == 1
    fs = false_supported(gold, pred)
    # the contradicted claim predicted supported is a false-supported
    assert fs["count"] == 1 and fs["gold_non_supported"] == 3
    assert abs(fs["rate_among_non_supported"] - 1 / 3) < 1e-3
    # macro-F1 averages only labels present in gold or pred
    assert 0.0 <= m["macro_f1"] <= 1.0


def test_stability_excludes_failed_calls_from_flip_rate():
    def result(label, unparsed=False):
        return VerdictResult(claim_id="x", claim_text="claim", answer_span=(0, 5),
                             label=label, unparsed=unparsed)

    report = summarize_stability("hybrid", 3, [
        ("a", "claim", [result("supported"), result("needs_review", True), result("supported")]),
        ("b", "claim", [result("supported"), result("contradicted"), result("supported")]),
    ])
    assert report["attempted"] == 2 and report["incomplete_count"] == 1
    assert report["n"] == 1 and report["flip_count"] == 1 and report["flip_rate"] == 1.0
    assert report["incomplete"][0]["labels"] == ["supported", None, "supported"]
    only_failed = summarize_stability("hybrid", 2, [
        ("a", "claim", [result("supported"), result("needs_review", True)])
    ])
    assert only_failed["n"] == 0 and only_failed["flip_rate"] is None


def test_gold_set_is_loadable_and_evidence_quotes_anchor():
    gold = load_gold(ROOT / "data" / "eval" / "gold.jsonl")
    assert len(gold) == 47
    n_claims = sum(len(c.claims) for c in gold)
    assert n_claims == 101
    labels = {cl.label for c in gold for cl in c.claims}
    assert labels == {"supported", "contradicted", "insufficient", "needs_review"}
    doc_ids = {c.doc_id for c in gold}
    assert doc_ids == {"returns_policy", "population_notes", "leave_policy",
                       "expense_policy", "data_retention_policy"}
    for case in gold:
        for cl in case.claims:
            assert cl.text in case.answer, f"{case.case_id}: claim not verbatim in answer: {cl.text}"
        doc_path = ROOT / case.doc_path
        assert doc_path.exists(), doc_path
        text = decode_bytes(doc_path.read_bytes())
        for cl in case.claims:
            for q in cl.required_evidence:
                assert anchor_quote(text, q) is not None, (
                    f"{case.case_id}: required evidence not found verbatim: {q!r}"
                )
