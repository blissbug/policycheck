from __future__ import annotations

from policycheck.textnorm import AlnumNorm, NormText, anchor_quote, normalize, slice_ok
from policycheck.retrieval import rrf_fuse, counter_query


def test_anchor_quote_exact_and_case_whitespace():
    text = "All figures are in millions.\n\n| North | 3 |"
    sp = anchor_quote(text, "all   figures are in MILLIONS.")
    assert sp is not None
    assert text[sp[0]:sp[1]] == "All figures are in millions."
    assert slice_ok(text, sp[0], sp[1], "All figures are in millions.")


def test_anchor_quote_fuzzy_punctuation():
    text = "Version 2025.1 · Effective 2025-03-01"
    sp = anchor_quote(text, "Version 2025.1 - Effective 2025-03-01")
    assert sp is not None
    assert text[sp[0]:sp[1]] == text


def test_anchor_quote_missing_returns_none():
    assert anchor_quote("Nothing here.", "completely absent") is None
    # fuzzy anchoring refuses very short alphanumeric quotes (too collision-prone)
    assert anchor_quote("Nothing here.", "zz") is None


def test_fuzzy_rejects_short_garbage():
    assert AlnumNorm("Some policy text.").find("zz") is None


def test_slice_ok_rejects_bad_span():
    text = "Hello world"
    assert slice_ok(text, 0, 5, "Hello")
    assert not slice_ok(text, 0, 5, "Hallo")
    assert not slice_ok(text, -1, 5, "Hello")
    assert not slice_ok(text, 3, 3, "")


def test_norm_text_maps_back_with_collapsed_spaces():
    nt = NormText("A   b\n c")
    assert nt.norm == "a b c"
    assert normalize("A   b\n c") == "a b c"


def test_rrf_fuse_orders_by_combined_rank():
    fused = dict(rrf_fuse({"a": ["c1", "c2"], "b": ["c2", "c3"]}, k=60))
    assert max(fused, key=lambda c: fused[c]) == "c2"
    assert set(fused) == {"c1", "c2", "c3"}
    assert fused["c2"] > fused["c1"] > fused["c3"]


def test_counter_query_mentions_exceptions():
    q = counter_query("Returns are free.")
    assert "exceptions" in q and "unless" in q
