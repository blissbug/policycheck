"""High-level orchestration shared by the CLI and the evaluator."""
from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any

from .chunk import build_chunks
from .config import Config
from .extract import extract_claims, extract_metadata
from .ingest import extract_document
from .judge import judge_claim
from .llm import LLMError, LLMRouter, LLMProtocol
from .retrieval import Retriever
from .schema import Claim, EvidenceBundle, MetadataItem, VerdictResult
from .store import Store


def new_run_id() -> str:
    return "run-" + uuid.uuid4().hex[:10]


def answer_id_for(text: str) -> str:
    return "a-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


class Pipeline:
    def __init__(self, cfg: Config, store: Store | None = None,
                 router: LLMProtocol | None = None, retriever: Retriever | None = None,
                 use_llm_cache: bool = True):
        self.cfg = cfg
        self.store = store or Store(cfg.db_path)
        self.router: LLMProtocol = router or LLMRouter(cfg, self.store, use_cache=use_llm_cache)
        self.retriever = retriever or Retriever(cfg, self.store)

    # ------------------------------------------------------------------ ingest
    def ingest(self, path: Path, doc_id: str | None = None, version: str | None = None,
               effective_date: str | None = None, metadata: bool = True,
               embed: bool = True) -> dict[str, Any]:
        rec, blocks = extract_document(Path(path), doc_id, version, effective_date)
        chunks = build_chunks(rec.doc_id, blocks, self.cfg.retrieval.chunk_max_tokens)
        self.store.add_document(rec, blocks, chunks)
        out: dict[str, Any] = {
            "doc_id": rec.doc_id, "version": rec.version, "effective_date": rec.effective_date,
            "title": rec.title, "blocks": len(blocks), "chunks": len(chunks),
            "metadata": 0, "embedded": 0, "warnings": [],
        }
        if metadata:
            items, stats = self.extract_metadata(rec.doc_id)
            out["metadata"] = len(items)
            out["metadata_stats"] = stats
        if embed:
            try:
                out["embedded"] = self.retriever.ensure_embeddings(rec.doc_id)
            except Exception as e:  # embedding model download / torch issues should not lose the ingest
                out["warnings"].append(f"embedding skipped: {e}")
        return out

    def ensure_document(self, path: Path, doc_id: str | None = None, version: str | None = None) -> str:
        """Ingest a document if it is not present or its file hash changed."""
        rec, _ = extract_document(Path(path), doc_id, version)
        existing = self.store.get_document(rec.doc_id)
        if existing is None or existing.sha256 != rec.sha256:
            self.ingest(path, rec.doc_id, version)
        else:
            # make sure derived artefacts exist
            if not self.store.get_chunks(rec.doc_id):
                self.ingest(path, rec.doc_id, version)
            elif not self.store.get_metadata(rec.doc_id):
                self.extract_metadata(rec.doc_id)
            self.retriever.ensure_embeddings(rec.doc_id)
        return rec.doc_id

    # ---------------------------------------------------------------- metadata
    def extract_metadata(self, doc_id: str, force: bool = False) -> tuple[list[MetadataItem], dict[str, Any]]:
        if not force:
            existing = self.store.get_metadata(doc_id)
            if existing:
                return existing, {"cached": True}
        doc = self.store.get_document(doc_id)
        if doc is None:
            raise KeyError(f"unknown document: {doc_id}")
        blocks = self.store.get_blocks(doc_id)
        try:
            items, stats = extract_metadata(self.router, doc_id, doc.text, blocks)
        except LLMError as e:
            return [], {"error": str(e)}
        self.store.set_metadata(doc_id, items)
        return items, stats

    # ------------------------------------------------------------------- check
    def run_check(
        self,
        doc_id: str,
        answer_text: str,
        mode: str = "hybrid+rerank",
        answer_id: str | None = None,
        extra_bundles: dict[int, EvidenceBundle] | None = None,
        precomputed_claims: list[Claim] | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        doc = self.store.get_document(doc_id)
        if doc is None:
            raise KeyError(f"unknown document: {doc_id} (run `policycheck ingest` first)")
        answer_id = answer_id or answer_id_for(answer_text)
        if save:
            self.store.save_answer(answer_id, answer_text,
                                   hashlib.sha256(answer_text.encode("utf-8")).hexdigest())
        claim_stats: dict[str, Any] = {}
        claims = precomputed_claims
        if claims is None:
            claims, claim_stats = extract_claims(self.router, answer_id, answer_text)
            if save:
                self.store.save_claims(answer_id, claims)

        verdicts: list[VerdictResult] = []
        skipped: list[Claim] = []
        bundles: dict[str, EvidenceBundle] = {}
        for c in claims:
            if not c.checkable:
                skipped.append(c)
                continue
            if extra_bundles and c.ordinal in extra_bundles:
                bundle = extra_bundles[c.ordinal]
            else:
                bundle = self.retriever.retrieve_bundle(doc_id, c.text, mode)
            bundles[c.claim_id] = bundle
            try:
                v = judge_claim(self.router, c, bundle, doc.text)  # type: ignore[arg-type]
            except Exception as e:  # judge_claim only raises on unexpected programming errors
                v = VerdictResult(
                    claim_id=c.claim_id, claim_text=c.text, answer_span=(c.char_start, c.char_end),
                    label="needs_review", reason=f"unexpected error: {e}", raw_label="unparsed",
                    unparsed=True,
                )
            verdicts.append(v)

        run_id = new_run_id()
        if save:
            self.store.save_run(run_id, "check", doc_id, answer_id, {
                "retrieval_mode": mode,
                "model": self.cfg.role("judge").model,
                "claim_stats": claim_stats,
            })
            self.store.save_verdicts(run_id, verdicts)
        return {
            "run_id": run_id, "doc_id": doc_id, "doc_version": doc.version,
            "doc_effective_date": doc.effective_date, "answer_id": answer_id,
            "retrieval_mode": mode, "claims": claims, "verdicts": verdicts,
            "skipped": skipped, "claim_stats": claim_stats, "bundles": bundles,
        }
