"""Retrieval: BM25 (FTS5), dense (bge-small), RRF fusion, cross-encoder rerank,
counterevidence search, and evidence-bundle assembly.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config
from .facts import section_applies
from .schema import Block, Chunk, EvidenceBundle, EvidenceSpan, MetadataItem
from .store import Store

EMBED_MODEL_CACHE: dict[tuple[str, str], Any] = {}
RERANK_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()

COUNTER_SUFFIX = " exceptions conditions limits not excluded unless"

DOC_META_PRIORITY = {
    "unit": 0, "effective_date": 1, "scope": 2, "definition": 3, "condition": 4, "exception": 5,
}


class Embedder:
    def __init__(self, model_name: str, pooling: str = "cls", query_prefix: str = "",
                 batch_size: int = 32, max_length: int = 512):
        self.model_name = model_name
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.max_length = max_length
        self._tok = None
        self._model = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with _MODEL_LOCK:
            key = (self.model_name, self.pooling)
            if key not in EMBED_MODEL_CACHE:
                import torch  # noqa: F401
                from transformers import AutoModel, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModel.from_pretrained(self.model_name)
                model.eval()
                EMBED_MODEL_CACHE[key] = (tok, model)
            self._tok, self._model = EMBED_MODEL_CACHE[key]

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self._load()
        import torch

        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        outs: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_length,
                            return_tensors="pt")
            with torch.no_grad():
                out = self._model(**enc)
            hidden = out.last_hidden_state
            if self.pooling == "cls":
                vec = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            outs.append(vec.cpu().numpy().astype(np.float32))
        return np.vstack(outs)


class Reranker:
    def __init__(self, model_name: str, batch_size: int = 32, max_length: int = 512):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        with _MODEL_LOCK:
            if self.model_name not in RERANK_MODEL_CACHE:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                model.eval()
                RERANK_MODEL_CACHE[self.model_name] = (tok, model)
            self._tok, self._model = RERANK_MODEL_CACHE[self.model_name]

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        self._load()
        import torch

        scores: list[float] = []
        for i in range(0, len(passages), self.batch_size):
            batch = passages[i:i + self.batch_size]
            enc = self._tok([query] * len(batch), batch, padding=True, truncation=True,
                            max_length=self.max_length, return_tensors="pt")
            with torch.no_grad():
                logits = self._model(**enc).logits.view(-1)
            scores.extend(float(x) for x in logits.cpu().tolist())
        return scores


def rrf_fuse(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over named ranked lists of chunk ids."""
    scores: dict[str, float] = {}
    for _name, ranking in rankings.items():
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def counter_query(claim: str) -> str:
    return (claim.rstrip(" .?!") + " " + COUNTER_SUFFIX).strip()


@dataclass
class Ranked:
    candidates: list[tuple[str, float]] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)


class Retriever:
    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.store = store
        self._embedder: Embedder | None = None
        self._reranker: Reranker | None = None

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            e = self.cfg.embeddings
            self._embedder = Embedder(e.model, e.pooling, e.query_prefix, e.batch_size, e.max_length)
        return self._embedder

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            r = self.cfg.rerank
            self._reranker = Reranker(r.model, r.batch_size, r.max_length)
        return self._reranker

    # ------------------------------------------------------------------ index
    def ensure_embeddings(self, doc_id: str) -> int:
        missing = self.store.chunks_missing_embeddings(doc_id)
        if not missing:
            return 0
        vecs = self.embedder.embed([c.text for c in missing], is_query=False)
        self.store.set_embeddings(doc_id, {c.chunk_id: vecs[i] for i, c in enumerate(missing)})
        return len(missing)

    # ---------------------------------------------------------------- searches
    def search_dense(self, doc_id: str, query: str, k: int) -> list[tuple[str, float]]:
        self.ensure_embeddings(doc_id)
        ids, mat = self.store.get_embeddings(doc_id)
        if not ids or mat is None:
            return []
        q = self.embedder.embed([query], is_query=True)[0]
        sims = mat @ q
        order = np.argsort(-sims)[:k]
        return [(ids[i], float(sims[i])) for i in order]

    def search_bm25(self, doc_id: str, query: str, k: int) -> list[tuple[str, float]]:
        return self.store.fts_search(doc_id, query, k)

    def rank(self, doc_id: str, claim: str, mode: str) -> Ranked:
        r = self.cfg.retrieval
        debug: dict[str, Any] = {"mode": mode}
        bm25_main = [cid for cid, _ in self.search_bm25(doc_id, claim, r.bm25_k)]
        dense_main = [cid for cid, _ in self.search_dense(doc_id, claim, r.dense_k)]
        debug["bm25_main"] = bm25_main
        debug["dense_main"] = dense_main

        if mode == "bm25":
            rankings = {"bm25": bm25_main}
        elif mode == "dense":
            rankings = {"dense": dense_main}
        elif mode in ("hybrid", "hybrid+rerank"):
            rankings = {"bm25": bm25_main, "dense": dense_main}
        else:
            raise ValueError(f"unknown retrieval mode: {mode}")

        if r.counterevidence:
            cq = counter_query(claim)
            if mode in ("bm25", "hybrid", "hybrid+rerank"):
                rankings["bm25_counter"] = [cid for cid, _ in self.search_bm25(doc_id, cq, max(10, r.bm25_k // 3))]
            if mode in ("dense", "hybrid", "hybrid+rerank"):
                rankings["dense_counter"] = [cid for cid, _ in self.search_dense(doc_id, cq, max(10, r.dense_k // 3))]
        debug["rankings"] = {k: len(v) for k, v in rankings.items()}

        fused = rrf_fuse(rankings, k=r.rrf_k)
        debug["fused_top"] = [cid for cid, _ in fused[: r.top_n]]

        if mode == "hybrid+rerank" and self.cfg.rerank.enabled and fused:
            pool = fused[: max(r.top_n * 4, 24)]
            chunk_map = {c.chunk_id: c for c in self.store.get_chunks(doc_id)}
            passages = [chunk_map[cid].text for cid, _ in pool if cid in chunk_map]
            ids_pool = [cid for cid, _ in pool if cid in chunk_map]
            scores = self.reranker.score(claim, passages)
            reranked = sorted(zip(ids_pool, scores), key=lambda kv: (-kv[1], kv[0]))
            debug["reranked_top"] = [(cid, round(s, 3)) for cid, s in reranked[: r.top_n]]
            candidates = reranked + [(cid, s) for cid, s in fused if cid not in set(ids_pool)]
        else:
            candidates = fused
        return Ranked(candidates=candidates, debug=debug)

    # ---------------------------------------------------------------- assembly
    def retrieve_bundle(self, doc_id: str, claim: str, mode: str = "hybrid+rerank") -> EvidenceBundle:
        ranked = self.rank(doc_id, claim, mode)
        selected = [cid for cid, _ in ranked.candidates[: self.cfg.retrieval.top_n]]
        bundle = assemble_bundle(
            self.store, doc_id, selected, context_blocks=self.cfg.retrieval.context_blocks,
            mode=mode,
        )
        bundle.retrieval_debug = ranked.debug
        return bundle


# ---------------------------------------------------------------------------
# Evidence bundle assembly
# ---------------------------------------------------------------------------
def _meta_applies(m: MetadataItem, chunks: list[Chunk], span_blocks: set[str]) -> bool:
    if m.scope == "document":
        return True
    if m.block_id in span_blocks:
        return True
    if m.scope in ("table", "column", "row"):
        return any(c.table_id and c.table_id == m.applies_to for c in chunks)
    if m.scope == "section":
        return any(section_applies(m.applies_to, c.section_path) for c in chunks)
    return False


def assemble_bundle(
    store: Store,
    doc_id: str,
    selected_chunk_ids: list[str],
    context_blocks: int = 1,
    mode: str = "",
    max_spans: int = 48,
) -> EvidenceBundle:
    """Build a deduplicated, ordered evidence bundle from selected chunks."""
    blocks = store.get_blocks(doc_id)
    block_map = {b.block_id: b for b in blocks}
    chunk_map = {c.chunk_id: c for c in store.get_chunks(doc_id)}
    metadata = store.get_metadata(doc_id)
    meta_by_block: dict[str, list[MetadataItem]] = {}
    for m in metadata:
        meta_by_block.setdefault(m.block_id, []).append(m)

    chunks = [chunk_map[cid] for cid in selected_chunk_ids if cid in chunk_map]

    # 1. chunk blocks, in chunk order
    ordered: list[str] = []
    annotations: dict[str, str] = {}

    def add_block(bid: str, ann: str) -> None:
        if bid not in block_map:
            return
        if bid not in annotations:
            annotations[bid] = ann
            ordered.append(bid)
        elif ann.startswith("chunk") and annotations[bid].startswith("context"):
            annotations[bid] = ann  # upgrade context -> chunk but keep position

    for ch in chunks:
        for bid in ch.block_ids:
            add_block(bid, "chunk")

    # 2. adjacent blocks for context
    if context_blocks > 0:
        seen_ord: list[int] = []
        for ch in chunks:
            for bid in ch.block_ids:
                b = block_map.get(bid)
                if b:
                    seen_ord.append(b.ordinal)
        for o in list(seen_ord):
            for d in range(1, context_blocks + 1):
                for nb in (o - d, o + d):
                    if 0 <= nb < len(blocks):
                        add_block(blocks[nb].block_id, "context")

    # 3. metadata: applicable items + their source spans
    chunk_block_set = set(annotations)
    applicable = [m for m in metadata if _meta_applies(m, chunks, chunk_block_set)]
    # doc-wide metadata first (priority order), then scoped
    applicable.sort(key=lambda m: (0 if m.scope == "document" else 1, DOC_META_PRIORITY.get(m.kind, 9), m.char_start))
    applicable = applicable[:16]
    for m in applicable:
        if m.block_id in block_map and m.block_id not in annotations:
            # pulled in only because metadata points at it; chunk/context annotation wins otherwise
            add_block(m.block_id, f"metadata:{m.kind}")

    # 4. build spans in order (cap)
    spans: list[EvidenceSpan] = []
    sid = 1
    for bid in ordered:
        b = block_map[bid]
        ann = annotations[bid]
        if sid > max_spans:
            break
        spans.append(
            EvidenceSpan(
                span_id=sid, block_id=b.block_id, doc_id=doc_id, char_start=b.char_start,
                char_end=b.char_end, quote=b.text, section_path=b.section_path, kind=b.kind,
                table_id=b.table_id, annotation=ann,
            )
        )
        sid += 1

    span_block_ids = {s.block_id for s in spans}
    metas_in_bundle = [m for m in applicable if m.block_id in span_block_ids]
    return EvidenceBundle(
        doc_id=doc_id, spans=spans, metadata=metas_in_bundle, retrieval_mode=mode,
    )


def full_context_bundle(store: Store, doc_id: str, max_spans: int = 400) -> EvidenceBundle:
    """Every block of the document as one bundle (the full-context judge ablation)."""
    blocks = store.get_blocks(doc_id)
    metadata = store.get_metadata(doc_id)
    spans: list[EvidenceSpan] = []
    for i, b in enumerate(blocks[:max_spans], start=1):
        spans.append(
            EvidenceSpan(
                span_id=i, block_id=b.block_id, doc_id=doc_id, char_start=b.char_start,
                char_end=b.char_end, quote=b.text, section_path=b.section_path, kind=b.kind,
                table_id=b.table_id, annotation="chunk",
            )
        )
    return EvidenceBundle(doc_id=doc_id, spans=spans, metadata=metadata, retrieval_mode="full_context",
                          retrieval_debug={"note": "all document blocks"})
