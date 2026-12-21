"""SQLite storage: documents, blocks, chunks (+FTS5), embeddings, metadata, runs, LLM cache."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .ingest import DocumentRecord
from .schema import Block, Chunk, Claim, MetadataItem

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
    doc_id TEXT PRIMARY KEY, version TEXT, effective_date TEXT, title TEXT,
    path TEXT, sha256 TEXT, text TEXT, ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS blocks(
    block_id TEXT PRIMARY KEY, doc_id TEXT, ordinal INTEGER, kind TEXT,
    text TEXT, clean_text TEXT, char_start INTEGER, char_end INTEGER,
    section_path TEXT, level INTEGER, table_id TEXT, row INTEGER
);
CREATE INDEX IF NOT EXISTS idx_blocks_doc ON blocks(doc_id, ordinal);
CREATE TABLE IF NOT EXISTS chunks(
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, ordinal INTEGER, text TEXT,
    block_ids TEXT, section_path TEXT, token_count INTEGER, kind TEXT,
    table_id TEXT, embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, ordinal);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED, doc_id UNINDEXED, text, tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS metadata(
    meta_id TEXT PRIMARY KEY, doc_id TEXT, kind TEXT, value_text TEXT,
    normalized TEXT, quote TEXT, block_id TEXT, char_start INTEGER,
    char_end INTEGER, scope TEXT, applies_to TEXT
);
CREATE TABLE IF NOT EXISTS answers(
    answer_id TEXT PRIMARY KEY, text TEXT, sha256 TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS claims(
    claim_id TEXT PRIMARY KEY, answer_id TEXT, ordinal INTEGER, text TEXT,
    char_start INTEGER, char_end INTEGER, checkable INTEGER
);
CREATE TABLE IF NOT EXISTS runs(
    run_id TEXT PRIMARY KEY, kind TEXT, doc_id TEXT, answer_id TEXT,
    config TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS verdicts(
    verdict_id TEXT PRIMARY KEY, run_id TEXT, claim_id TEXT, payload TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS llm_cache(
    key TEXT PRIMARY KEY, role TEXT, model TEXT, response TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS llm_calls(
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, role TEXT, backend TEXT,
    model TEXT, tokens_in INTEGER, tokens_out INTEGER, latency_ms INTEGER,
    cache_hit INTEGER, repairs INTEGER, ok INTEGER, error TEXT, cost_usd REAL
);
"""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def fts_query(text: str) -> str:
    """Build a safe FTS5 OR-query from free text."""
    terms: list[str] = []
    seen: set[str] = set()
    for t in _WORD_RE.findall(text.lower()):
        t = t.strip("._-")
        if len(t) < 2 or t in seen:
            continue
        seen.add(t)
        terms.append(f'"{t}"')
    if not terms:
        return '""'
    return " OR ".join(terms)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------ docs
    def add_document(self, rec: DocumentRecord, blocks: list[Block], chunks: list[Chunk]) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (rec.doc_id,))
            self.conn.execute("DELETE FROM blocks WHERE doc_id=?", (rec.doc_id,))
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (rec.doc_id,))
            self.conn.execute("DELETE FROM chunks_fts WHERE doc_id=?", (rec.doc_id,))
            self.conn.execute("DELETE FROM metadata WHERE doc_id=?", (rec.doc_id,))
            self.conn.execute(
                "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)",
                (rec.doc_id, rec.version, rec.effective_date, rec.title, rec.path,
                 rec.sha256, rec.text, rec.ingested_at.isoformat()),
            )
            self.conn.executemany(
                "INSERT INTO blocks VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                [(b.block_id, b.doc_id, b.ordinal, b.kind, b.text, b.clean_text,
                  b.char_start, b.char_end, b.section_path, b.level, b.table_id, b.row)
                 for b in blocks],
            )
            self.conn.executemany(
                "INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?)",
                [(c.chunk_id, c.doc_id, c.ordinal, c.text, json.dumps(c.block_ids),
                  c.section_path, c.token_count, c.kind, c.table_id, None) for c in chunks],
            )
            self.conn.executemany(
                "INSERT INTO chunks_fts(chunk_id, doc_id, text) VALUES(?,?,?)",
                [(c.chunk_id, c.doc_id, c.text) for c in chunks],
            )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if row is None:
            return None
        return DocumentRecord(
            doc_id=row["doc_id"], version=row["version"] or "",
            effective_date=row["effective_date"], title=row["title"] or "",
            path=row["path"] or "", sha256=row["sha256"] or "", text=row["text"] or "",
        )

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT doc_id, title, version, effective_date, path, sha256 FROM documents ORDER BY doc_id"
            ).fetchall()
            out = []
            for r in rows:
                n_chunks = self.conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE doc_id=?", (r["doc_id"],)
                ).fetchone()[0]
                n_meta = self.conn.execute(
                    "SELECT COUNT(*) FROM metadata WHERE doc_id=?", (r["doc_id"],)
                ).fetchone()[0]
                out.append({**dict(r), "chunks": n_chunks, "metadata": n_meta})
        return out

    # ---------------------------------------------------------------- blocks
    def get_blocks(self, doc_id: str) -> list[Block]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM blocks WHERE doc_id=? ORDER BY ordinal", (doc_id,)
            ).fetchall()
        return [
            Block(
                block_id=r["block_id"], doc_id=r["doc_id"], ordinal=r["ordinal"],
                kind=r["kind"], text=r["text"], clean_text=r["clean_text"],
                char_start=r["char_start"], char_end=r["char_end"],
                section_path=r["section_path"] or "", level=r["level"],
                table_id=r["table_id"], row=r["row"],
            )
            for r in rows
        ]

    # ---------------------------------------------------------------- chunks
    def _row_to_chunk(self, r: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=r["chunk_id"], doc_id=r["doc_id"], ordinal=r["ordinal"], text=r["text"],
            block_ids=json.loads(r["block_ids"]), section_path=r["section_path"] or "",
            token_count=r["token_count"], kind=r["kind"] or "prose", table_id=r["table_id"],
        )

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE doc_id=? ORDER BY ordinal", (doc_id,)
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with self._lock:
            r = self.conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._row_to_chunk(r) if r else None

    def chunks_missing_embeddings(self, doc_id: str) -> list[Chunk]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE doc_id=? AND embedding IS NULL ORDER BY ordinal", (doc_id,)
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def set_embeddings(self, doc_id: str, embeddings: dict[str, np.ndarray]) -> None:
        with self._lock, self.conn:
            for cid, vec in embeddings.items():
                arr = np.asarray(vec, dtype=np.float32)
                self.conn.execute(
                    "UPDATE chunks SET embedding=? WHERE chunk_id=? AND doc_id=?",
                    (arr.tobytes(), cid, doc_id),
                )

    def get_embeddings(self, doc_id: str) -> tuple[list[str], np.ndarray | None]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT chunk_id, embedding FROM chunks WHERE doc_id=? AND embedding IS NOT NULL ORDER BY ordinal",
                (doc_id,),
            ).fetchall()
        if not rows:
            return [], None
        ids = [r["chunk_id"] for r in rows]
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return ids, mat

    def fts_search(self, doc_id: str, query: str, k: int = 50) -> list[tuple[str, float]]:
        q = fts_query(query)
        if q == '""':
            return []
        with self._lock:
            try:
                rows = self.conn.execute(
                    "SELECT chunk_id, bm25(chunks_fts) AS rank FROM chunks_fts "
                    "WHERE chunks_fts MATCH ? AND doc_id=? ORDER BY rank LIMIT ?",
                    (q, doc_id, k),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [(r["chunk_id"], float(-r["rank"])) for r in rows]

    # -------------------------------------------------------------- metadata
    def set_metadata(self, doc_id: str, items: list[MetadataItem]) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM metadata WHERE doc_id=?", (doc_id,))
            self.conn.executemany(
                "INSERT INTO metadata VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                [(m.meta_id, m.doc_id, m.kind, m.value_text, m.normalized, m.quote,
                  m.block_id, m.char_start, m.char_end, m.scope, m.applies_to)
                 for m in items],
            )

    def get_metadata(self, doc_id: str) -> list[MetadataItem]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM metadata WHERE doc_id=? ORDER BY char_start", (doc_id,)
            ).fetchall()
        return [
            MetadataItem(
                meta_id=r["meta_id"], doc_id=r["doc_id"], kind=r["kind"], value_text=r["value_text"],
                normalized=r["normalized"] or "", quote=r["quote"], block_id=r["block_id"],
                char_start=r["char_start"], char_end=r["char_end"], scope=r["scope"],
                applies_to=r["applies_to"],
            )
            for r in rows
        ]

    # --------------------------------------------------------------- answers
    def save_answer(self, answer_id: str, text: str, sha256: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO answers VALUES(?,?,?,?)", (answer_id, text, sha256, _utc())
            )

    def get_answer(self, answer_id: str) -> str | None:
        with self._lock:
            r = self.conn.execute("SELECT text FROM answers WHERE answer_id=?", (answer_id,)).fetchone()
        return r["text"] if r else None

    def save_claims(self, answer_id: str, claims: list[Claim]) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM claims WHERE answer_id=?", (answer_id,))
            self.conn.executemany(
                "INSERT INTO claims VALUES(?,?,?,?,?,?,?)",
                [(c.claim_id, c.answer_id, c.ordinal, c.text, c.char_start, c.char_end, int(c.checkable))
                 for c in claims],
            )

    def get_claims(self, answer_id: str) -> list[Claim]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM claims WHERE answer_id=? ORDER BY ordinal", (answer_id,)
            ).fetchall()
        return [
            Claim(claim_id=r["claim_id"], answer_id=r["answer_id"], ordinal=r["ordinal"], text=r["text"],
                  char_start=r["char_start"], char_end=r["char_end"], checkable=bool(r["checkable"]))
            for r in rows
        ]

    # ------------------------------------------------------------------- runs
    def save_run(self, run_id: str, kind: str, doc_id: str | None, answer_id: str | None,
                 config: dict[str, Any]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?)",
                (run_id, kind, doc_id, answer_id, json.dumps(config, default=str), _utc()),
            )

    def save_verdicts(self, run_id: str, verdicts: list[Any]) -> None:
        with self._lock, self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO verdicts VALUES(?,?,?,?,?)",
                [(f"{run_id}-{i}", run_id, v.claim_id, v.model_dump_json(), _utc())
                 for i, v in enumerate(verdicts)],
            )

    # ------------------------------------------------------------- LLM cache
    def cache_get(self, key: str) -> str | None:
        with self._lock:
            r = self.conn.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
        return r["response"] if r else None

    def cache_set(self, key: str, role: str, model: str, response: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES(?,?,?,?,?)", (key, role, model, response, _utc())
            )

    def log_call(self, **kw: Any) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO llm_calls(ts,role,backend,model,tokens_in,tokens_out,latency_ms,"
                "cache_hit,repairs,ok,error,cost_usd) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (_utc(), kw.get("role"), kw.get("backend"), kw.get("model"), kw.get("tokens_in", 0),
                 kw.get("tokens_out", 0), kw.get("latency_ms", 0), int(kw.get("cache_hit", False)),
                 kw.get("repairs", 0), int(kw.get("ok", True)), kw.get("error"), kw.get("cost_usd", 0.0)),
            )

    def llm_stats(self) -> dict[str, Any]:
        with self._lock:
            r = self.conn.execute(
                "SELECT COUNT(*) n, SUM(cache_hit) cached, SUM(tokens_in) tin, SUM(tokens_out) tout, "
                "SUM(cost_usd) cost, SUM(ok=0) failed FROM llm_calls"
            ).fetchone()
        return {k: (r[k] or 0) for k in ("n", "cached", "tin", "tout", "cost", "failed")}
