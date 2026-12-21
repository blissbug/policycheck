"""Data models shared across the pipeline."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

BlockKind = Literal["heading", "paragraph", "list_item", "table_row", "code"]
MetadataKind = Literal["unit", "definition", "effective_date", "condition", "exception", "scope"]
MetadataScope = Literal["document", "section", "table", "column", "row"]
Label = Literal["supported", "contradicted", "insufficient", "needs_review"]


class Block(BaseModel):
    block_id: str
    doc_id: str
    ordinal: int
    kind: BlockKind
    text: str  # exact slice of the document text (trimmed)
    clean_text: str  # display / indexing text (markdown markers stripped)
    char_start: int
    char_end: int
    section_path: str = ""
    level: int | None = None  # heading level
    table_id: str | None = None
    row: int | None = None


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    block_ids: list[str]
    section_path: str = ""
    token_count: int = 0
    kind: Literal["prose", "table"] = "prose"
    table_id: str | None = None


class MetadataItem(BaseModel):
    meta_id: str
    doc_id: str
    kind: MetadataKind
    value_text: str
    normalized: str = ""
    quote: str
    block_id: str
    char_start: int
    char_end: int
    scope: MetadataScope = "document"
    applies_to: str | None = None  # section_path or table_id when not document-wide


class Claim(BaseModel):
    claim_id: str
    answer_id: str
    ordinal: int
    text: str
    char_start: int
    char_end: int
    checkable: bool = True


class EvidenceSpan(BaseModel):
    """One citable span inside an evidence bundle (numbered from 1)."""

    span_id: int
    block_id: str
    doc_id: str
    char_start: int
    char_end: int
    quote: str
    section_path: str = ""
    kind: str = "paragraph"
    table_id: str | None = None
    annotation: str = "chunk"  # chunk | context | metadata:<kind>


class EvidenceBundle(BaseModel):
    doc_id: str
    spans: list[EvidenceSpan] = Field(default_factory=list)
    # metadata items whose source span is present in `spans`
    metadata: list[MetadataItem] = Field(default_factory=list)
    retrieval_mode: str = ""
    retrieval_debug: dict[str, Any] = Field(default_factory=dict)


class Signals(BaseModel):
    """Deterministic checks run in code, independent of the LLM judge."""

    numeric_state: Literal["match", "mismatch", "unknown"] = "unknown"
    numeric_details: list[str] = Field(default_factory=list)
    date_state: Literal["match", "mismatch", "unknown"] = "unknown"
    date_details: list[str] = Field(default_factory=list)
    polarity_uncertain: bool = False
    polarity_detail: str = ""
    absolute_unscoped: bool = False
    absolute_detail: str = ""
    claim_quantities: list[str] = Field(default_factory=list)
    evidence_quantities: list[str] = Field(default_factory=list)


class CitedSpan(BaseModel):
    span_id: int
    block_id: str
    char_start: int
    char_end: int
    quote: str
    section_path: str = ""
    kind: str = ""
    annotation: str = "chunk"


class VerdictResult(BaseModel):
    claim_id: str
    claim_text: str
    answer_span: tuple[int, int]
    label: Label
    coverage: Literal["complete", "partial"] = "complete"
    reason: str = ""
    evidence: list[CitedSpan] = Field(default_factory=list)
    missing_conditions: list[str] = Field(default_factory=list)
    signals: Signals = Field(default_factory=Signals)
    raw_label: str = ""
    overridden: bool = False
    override_reason: str = ""
    unparsed: bool = False
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


def verdict_to_dict(v: VerdictResult) -> dict[str, Any]:
    """JSON-serializable view of one verdict (shared by `check` and `demo`)."""
    return {
        "claim_id": v.claim_id,
        "claim": v.claim_text,
        "answer_span": list(v.answer_span),
        "verdict": v.label,
        "coverage": v.coverage,
        "reason": v.reason,
        "evidence": [
            {"block_id": e.block_id, "char_start": e.char_start, "char_end": e.char_end,
             "quote": e.quote, "section": e.section_path, "kind": e.kind, "annotation": e.annotation}
            for e in v.evidence
        ],
        "missing_conditions": v.missing_conditions,
        "overridden": v.overridden,
        "override_reason": v.override_reason,
        "raw_label": v.raw_label,
        "unparsed": v.unparsed,
        "signals": v.signals.model_dump(),
        "model": v.model,
        "tokens_in": v.tokens_in,
        "tokens_out": v.tokens_out,
        "cost_usd": v.cost_usd,
    }


# --------------------------------------------------------------------------
# LLM structured-output schemas (flat; strict JSON schema friendly)
# --------------------------------------------------------------------------
class LLMBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetadataLLMItem(LLMBase):
    kind: Literal["unit", "definition", "effective_date", "condition", "exception", "scope"]
    value_text: str
    normalized: str = ""
    quote: str
    scope: Literal["document", "section", "table", "column", "row"] = "document"
    applies_to: str = ""


class MetadataLLMOutput(LLMBase):
    items: list[MetadataLLMItem]


class ClaimLLMItem(LLMBase):
    quote: str
    checkable: bool = True


class ClaimsLLMOutput(LLMBase):
    claims: list[ClaimLLMItem]


class JudgeLLMOutput(LLMBase):
    label: Literal["supported", "contradicted", "insufficient", "needs_review"]
    reason: str
    evidence_ids: list[int] = []
    coverage: Literal["complete", "partial"] = "complete"
    missing_conditions: list[str] = []
    confidence: float = 0.0
