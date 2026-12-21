"""Quote-anchored extraction: metadata items and atomic claims.

The LLM returns quotes, never offsets. Code resolves quotes to spans in the
original text and drops anything that cannot be located.
"""
from __future__ import annotations

import re
from typing import Any

from .llm import LLMProtocol, LLMError
from .prompts import CLAIMS_SYSTEM, CLAIMS_USER, METADATA_SYSTEM, metadata_user
from .schema import (
    Block,
    Claim,
    ClaimLLMItem,
    ClaimsLLMOutput,
    MetadataItem,
    MetadataLLMOutput,
)
from .textnorm import anchor_quote

UNIT_WORDS = {
    "thousand": "thousands", "thousands": "thousands", "k": "thousands",
    "million": "millions", "millions": "millions", "mn": "millions", "m": "millions",
    "billion": "billions", "billions": "billions", "bn": "billions",
    "trillion": "trillions", "trillions": "trillions",
    "percent": "percent", "percentage": "percent", "%": "percent",
}
_UNIT_RE = re.compile(r"\b(thousand|thousands|million|millions|billion|billions|trillion|trillions)\b", re.I)
_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def _containing_block(blocks: list[Block], start: int) -> Block | None:
    for b in blocks:
        if b.char_start <= start < b.char_end:
            return b
    return None


def _normalize_unit(item_value: str, quote: str, llm_norm: str) -> str:
    for candidate in (llm_norm, item_value, quote):
        if not candidate:
            continue
        m = _UNIT_RE.search(candidate)
        if m:
            return UNIT_WORDS[m.group(1).lower()]
        if "%" in candidate or "percent" in candidate.lower():
            return "percent"
    return llm_norm.strip().lower()


def _resolve_scope(kind: str, llm_scope: str, applies_hint: str, quote_block: Block,
                   blocks: list[Block], doc_id: str) -> tuple[str, str | None]:
    table_ids = {b.table_id for b in blocks if b.table_id}
    sections = {b.section_path for b in blocks if b.section_path}
    scope = llm_scope or "document"
    hint = (applies_hint or "").strip()
    if scope in ("table", "column", "row"):
        tid = hint if hint in table_ids else quote_block.table_id
        if tid:
            return scope, tid
        return "document", None
    if scope == "section":
        if hint in sections:
            return "section", hint
        hl = hint.lower()
        for sp in sorted(sections, key=len, reverse=True):
            if hl and (hl in sp.lower() or sp.split(" > ")[-1].lower() in hl):
                return "section", sp
        return "section", quote_block.section_path or None
    return "document", None


def extract_metadata(
    router: LLMProtocol,
    doc_id: str,
    doc_text: str,
    blocks: list[Block],
    batch_chars: int = 6000,
) -> tuple[list[MetadataItem], dict[str, Any]]:
    """Ask the LLM for scoped metadata items; resolve every quote to a span."""
    stats: dict[str, Any] = {"batches": 0, "returned": 0, "dropped": 0, "tokens_in": 0, "tokens_out": 0}

    # group consecutive blocks by section to give the model locality
    batches: list[list[Block]] = []
    cur: list[Block] = []
    cur_chars = 0
    for b in blocks:
        if b.kind == "heading" and cur and len(cur) > 1:
            batches.append(cur)
            cur, cur_chars = [], 0
        if b.kind == "heading":
            # headings travel with the content that follows them
            cur.append(b)
            cur_chars += len(b.text)
            continue
        if cur and cur_chars + len(b.text) > batch_chars:
            batches.append(cur)
            cur, cur_chars = [], 0
        cur.append(b)
        cur_chars += len(b.text)
    if cur:
        batches.append(cur)

    items: list[MetadataItem] = []
    seen: set[tuple[str, str]] = set()
    idx = 0
    for batch in batches:
        excerpt = "\n".join(f"[block {b.block_id}]\n{b.text}\n[/block]" for b in batch)
        section = next((b.section_path for b in reversed(batch) if b.section_path), "")
        stats["batches"] += 1
        out, usage = router.json(
            "metadata", METADATA_SYSTEM,
            metadata_user(doc_id, section, excerpt), MetadataLLMOutput,
        )
        assert isinstance(out, MetadataLLMOutput)
        stats["tokens_in"] += usage.tokens_in
        stats["tokens_out"] += usage.tokens_out
        for it in out.items:
            stats["returned"] += 1
            span = anchor_quote(doc_text, it.quote)
            if span is None:
                stats["dropped"] += 1
                continue
            start, end = span
            qb = _containing_block(blocks, start)
            if qb is None:
                stats["dropped"] += 1
                continue
            quote = doc_text[start:end]
            key = (it.kind, re.sub(r"\s+", " ", quote.lower()))
            if key in seen:
                continue
            seen.add(key)
            scope, applies_to = _resolve_scope(it.kind, it.scope, it.applies_to, qb, blocks, doc_id)
            normalized = it.normalized.strip()
            if it.kind == "unit":
                normalized = _normalize_unit(it.value_text, quote, it.normalized)
            elif it.kind == "effective_date":
                m = _DATE_RE.search(it.normalized) or _DATE_RE.search(it.value_text) or _DATE_RE.search(quote)
                normalized = m.group(0) if m else normalized
            items.append(
                MetadataItem(
                    meta_id=f"{doc_id}-m{idx:03d}", doc_id=doc_id, kind=it.kind,
                    value_text=it.value_text.strip(), normalized=normalized, quote=quote,
                    block_id=qb.block_id, char_start=start, char_end=end,
                    scope=scope, applies_to=applies_to,  # type: ignore[arg-type]
                )
            )
            idx += 1
    items.sort(key=lambda m: m.char_start)
    return items, stats


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------
def heuristic_claims(answer_id: str, answer_text: str) -> list[Claim]:
    """Deterministic fallback splitter (also used when the LLM output is empty)."""
    from .ingest import split_sentences

    claims: list[Claim] = []
    search_from = 0
    ordinal = 0
    for sent in split_sentences(answer_text):
        pos = answer_text.find(sent, search_from)
        if pos < 0:
            continue
        start, end = pos, pos + len(sent)
        search_from = end
        if len(sent.split()) < 3:
            continue
        claims.append(
            Claim(
                claim_id=f"{answer_id}-k{ordinal:02d}", answer_id=answer_id, ordinal=ordinal,
                text=answer_text[start:end], char_start=start, char_end=end,
                checkable=not sent.rstrip().endswith("?"),
            )
        )
        ordinal += 1
    return claims


def _paragraph_batches(answer: str, max_chars: int = 4000) -> list[str]:
    if len(answer) <= max_chars:
        return [answer]
    batches: list[str] = []
    cur = ""
    for para in re.split(r"(\n\s*\n)", answer):
        if cur and len(cur) + len(para) > max_chars:
            batches.append(cur)
            cur = ""
        cur += para
    if cur.strip():
        batches.append(cur)
    return batches


def extract_claims(
    router: LLMProtocol,
    answer_id: str,
    answer_text: str,
    batch_chars: int = 4000,
) -> tuple[list[Claim], dict[str, Any]]:
    """Split an answer into atomic claims anchored to exact answer offsets."""
    stats: dict[str, Any] = {
        "batches": 0, "returned": 0, "dropped": 0, "fallback": False,
        "tokens_in": 0, "tokens_out": 0,
    }
    raw_claims: list[tuple[int, int, bool]] = []
    for batch in _paragraph_batches(answer_text, batch_chars):
        if not batch.strip():
            continue
        stats["batches"] += 1
        try:
            out, usage = router.json("claims", CLAIMS_SYSTEM, CLAIMS_USER.format(answer=batch), ClaimsLLMOutput)
        except LLMError:
            stats["fallback"] = True
            raw_claims = []
            break
        assert isinstance(out, ClaimsLLMOutput)
        stats["tokens_in"] += usage.tokens_in
        stats["tokens_out"] += usage.tokens_out
        for it in out.claims:
            stats["returned"] += 1
            span = anchor_quote(answer_text, it.quote, fuzzy=True)
            if span is None:
                stats["dropped"] += 1
                continue
            raw_claims.append((span[0], span[1], bool(it.checkable)))

    if not raw_claims:
        if not stats["fallback"]:
            stats["fallback"] = True
        return heuristic_claims(answer_id, answer_text), stats

    raw_claims.sort(key=lambda t: (t[0], -t[1]))
    merged: list[tuple[int, int, bool]] = []
    for s, e, ch in raw_claims:
        if merged and s >= merged[-1][0] and e <= merged[-1][1]:
            continue  # contained in the previous claim
        if merged and s < merged[-1][1]:
            # overlapping quotes: keep the wider one
            ps, pe, pch = merged[-1]
            if (e - s) > (pe - ps):
                merged[-1] = (s, e, pch or ch)
            continue
        merged.append((s, e, ch))

    claims: list[Claim] = []
    for i, (s, e, ch) in enumerate(merged):
        text = answer_text[s:e]
        claims.append(
            Claim(
                claim_id=f"{answer_id}-k{i:02d}", answer_id=answer_id, ordinal=i,
                text=text, char_start=s, char_end=e, checkable=ch,
            )
        )
    return claims, stats
