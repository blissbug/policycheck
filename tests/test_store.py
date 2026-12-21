from __future__ import annotations

from pathlib import Path

from policycheck.chunk import build_chunks
from policycheck.ingest import extract_document
from policycheck.schema import MetadataItem
from policycheck.store import Store, fts_query


def _make(tmp_path: Path):
    p = tmp_path / "demo.md"
    p.write_text(
        "# Demo\n\nCustomers may return items within 30 days.\n\n"
        "## Fees\n\nA restocking fee of 5 dollars applies to opened items.\n",
        encoding="utf-8",
    )
    rec, blocks = extract_document(p)
    chunks = build_chunks(rec.doc_id, blocks)
    return rec, blocks, chunks


def test_store_roundtrip_and_fts(tmp_path):
    rec, blocks, chunks = _make(tmp_path)
    store = Store(tmp_path / "t.db")
    store.add_document(rec, blocks, chunks)

    docs = store.list_documents()
    assert len(docs) == 1 and docs[0]["doc_id"] == "demo" and docs[0]["chunks"] == len(chunks)

    got = store.get_document("demo")
    assert got is not None and got.sha256 == rec.sha256 and got.text == rec.text
    got_blocks = store.get_blocks("demo")
    assert [b.text for b in got_blocks] == [b.text for b in blocks]
    assert all(rec.text[b.char_start:b.char_end] == b.text for b in got_blocks)

    hits = store.fts_search("demo", "restocking fee opened items", k=5)
    assert hits and hits[0][0] == chunks[1].chunk_id
    assert store.fts_search("demo", "zzzznotfound", k=5) == []
    assert fts_query("") == '""'
    store.close()


def test_store_reingest_replaces_old_rows(tmp_path):
    rec, blocks, chunks = _make(tmp_path)
    store = Store(tmp_path / "t.db")
    store.add_document(rec, blocks, chunks)
    store.add_document(rec, blocks, chunks)
    assert len(store.get_chunks("demo")) == len(chunks)
    assert len(store.list_documents()) == 1
    hits = store.fts_search("demo", "restocking fee", k=10)
    assert len(hits) == len(store.fts_search("demo", "restocking fee", k=10))
    store.close()


def test_store_metadata_and_embeddings(tmp_path):
    import numpy as np

    rec, blocks, chunks = _make(tmp_path)
    store = Store(tmp_path / "t.db")
    store.add_document(rec, blocks, chunks)
    item = MetadataItem(meta_id="demo-m000", doc_id="demo", kind="unit", value_text="dollars",
                        normalized="", quote="A restocking fee of 5 dollars applies to opened items.",
                        block_id=blocks[-1].block_id, char_start=blocks[-1].char_start,
                        char_end=blocks[-1].char_end, scope="document")
    store.set_metadata("demo", [item])
    items = store.get_metadata("demo")
    assert len(items) == 1 and items[0].quote == item.quote

    missing = store.chunks_missing_embeddings("demo")
    assert len(missing) == len(chunks)
    vecs = {c.chunk_id: np.ones(3, dtype=np.float32) * (i + 1) for i, c in enumerate(missing)}
    store.set_embeddings("demo", vecs)
    ids, mat = store.get_embeddings("demo")
    assert len(ids) == len(chunks) and mat is not None and mat.shape == (len(chunks), 3)
    assert store.chunks_missing_embeddings("demo") == []
    store.close()


def test_store_cache_and_call_log(tmp_path):
    store = Store(tmp_path / "t.db")
    assert store.cache_get("k") is None
    store.cache_set("k", "judge", "m", '{"label":"supported"}')
    store.cache_set("k", "judge", "m", '{"label":"contradicted"}')
    assert store.cache_get("k") == '{"label":"contradicted"}'
    store.log_call(role="judge", backend="gemini", model="m", tokens_in=100, tokens_out=20,
                   latency_ms=50, ok=True, cost_usd=0.01)
    store.log_call(role="judge", backend="gemini", model="m", ok=False, error="boom")
    stats = store.llm_stats()
    assert stats["n"] == 2 and stats["failed"] == 1 and stats["tin"] == 100
    store.close()
