"""Final verification: LLM judge + deterministic code checks + span validation.

The LLM proposes; code can only downgrade / override a "supported" verdict,
never upgrade one. Every cited span is re-validated against the document text.
"""
from __future__ import annotations

import re

from .facts import compute_signals, section_applies
from .llm import LLMError, LLMProtocol
from .prompts import JUDGE_SYSTEM, judge_user
from .schema import (
    CitedSpan,
    Claim,
    EvidenceBundle,
    EvidenceSpan,
    JudgeLLMOutput,
    MetadataItem,
    Signals,
    VerdictResult,
)
from .textnorm import slice_ok

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "must", "shall", "have", "has", "are", "was",
    "were", "will", "can", "may", "not", "any", "all", "every", "required", "require", "requires",
    "return", "returns", "returned", "within", "after", "before", "into", "upon", "only", "other",
    "policy", "document", "days", "day", "one", "their", "there", "than", "then", "when", "where",
}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) >= 4 and w not in _STOP}


def _validate_citations(
    doc_text: str, bundle: EvidenceBundle, ids: list[int]
) -> tuple[list[CitedSpan], list[int]]:
    by_id = {s.span_id: s for s in bundle.spans}
    cited: list[CitedSpan] = []
    invalid: list[int] = []
    seen: set[int] = set()
    for i in ids:
        if i in seen:
            continue
        seen.add(i)
        s: EvidenceSpan | None = by_id.get(int(i))
        if s is None or not slice_ok(doc_text, s.char_start, s.char_end, s.quote):
            invalid.append(int(i))
            continue
        cited.append(
            CitedSpan(span_id=s.span_id, block_id=s.block_id, char_start=s.char_start,
                      char_end=s.char_end, quote=s.quote, section_path=s.section_path,
                      kind=s.kind, annotation=s.annotation)
        )
    return cited, invalid


def _meta_matches_claim_text(m: MetadataItem, claim_text: str) -> bool:
    """True if the claim text already expresses the distinctive terms of this metadata item."""
    words = _content_words(claim_text)
    return bool(_content_words(m.quote) & words)


def _deterministic_missing(
    bundle: EvidenceBundle, cited: list[CitedSpan], claim_text: str
) -> list[str]:
    """Applicable conditions/exceptions in the bundle whose distinctive terms the claim omits."""
    cited_sections = {c.section_path for c in cited}
    cited_blocks = {c.block_id for c in cited}
    cited_tables = set()
    span_by_block = {s.block_id: s for s in bundle.spans}
    for bid in cited_blocks:
        s = span_by_block.get(bid)
        if s and s.table_id:
            cited_tables.add(s.table_id)
    out: list[str] = []
    for m in bundle.metadata:
        if m.kind not in ("condition", "exception"):
            continue
        applies = m.scope == "document"
        if m.scope == "section":
            applies = any(section_applies(m.applies_to, sec) for sec in cited_sections)
        elif m.scope in ("table", "column", "row"):
            applies = m.applies_to in cited_tables
        if not applies:
            continue
        key = _content_words(m.quote)
        if not key:
            continue
        if not _meta_matches_claim_text(m, claim_text):
            out.append(m.quote)
    return out


def judge_claim(
    router: LLMProtocol,
    claim: Claim,
    bundle: EvidenceBundle,
    doc_text: str,
) -> VerdictResult:
    """Judge one claim against one evidence bundle and finalize its verdict."""
    base_signals = compute_signals(claim.text, bundle)
    user = judge_user(claim.text, bundle, base_signals)

    try:
        out, usage = router.json("judge", JUDGE_SYSTEM, user, JudgeLLMOutput)
    except LLMError as e:
        return VerdictResult(
            claim_id=claim.claim_id, claim_text=claim.text,
            answer_span=(claim.char_start, claim.char_end), label="needs_review",
            coverage="complete", reason=f"Judge call failed: {e}", signals=base_signals,
            raw_label="unparsed", unparsed=True, override_reason="llm_error",
            tokens_in=0, tokens_out=0, cost_usd=0.0,
        )
    assert isinstance(out, JudgeLLMOutput)
    usage_v = usage

    cited, invalid_ids = _validate_citations(doc_text, bundle, out.evidence_ids)
    # polarity / absolute words are judged against the *cited* evidence only
    cited_ev_spans: list[EvidenceSpan] = [
        s for s in bundle.spans if s.span_id in {c.span_id for c in cited}
    ]
    signals: Signals = compute_signals(claim.text, bundle, cited=cited_ev_spans) if cited_ev_spans else base_signals

    raw_label = out.label
    label = raw_label
    overridden = False
    why = ""

    if raw_label == "supported":
        if not cited:
            label, overridden, why = "needs_review", True, "supported verdict cited no valid evidence span"
        elif invalid_ids:
            label, overridden, why = "needs_review", True, f"cited invalid span ids {invalid_ids}"
        elif signals.numeric_state == "mismatch":
            label, overridden, why = "contradicted", True, "numeric mismatch in deterministic check"
        elif signals.date_state == "mismatch":
            label, overridden, why = "contradicted", True, "date mismatch in deterministic check"
        elif signals.absolute_unscoped:
            label, overridden, why = "needs_review", True, "absolute claim without matching absolute/universal evidence"
        elif signals.polarity_uncertain:
            label, overridden, why = "needs_review", True, "negation cue differs between claim and cited evidence"
    elif raw_label == "contradicted":
        if not cited:
            label, overridden, why = "needs_review", True, "contradicted verdict cited no valid evidence span"
        elif invalid_ids and len(cited) == 0:
            label, overridden, why = "needs_review", True, f"contradicted verdict cited only invalid ids {invalid_ids}"

    # ---- missing conditions / exceptions (coverage only means something for supported claims)
    missing: list[str] = []
    if label == "supported":
        for mc in out.missing_conditions:
            mc = (mc or "").strip()
            if not mc or len(mc) > 300:
                continue
            if any(mc.lower() in s.quote.lower() or _content_words(mc) & _content_words(s.quote)
                   for s in bundle.spans):
                if mc not in missing:
                    missing.append(mc)
        for dm in _deterministic_missing(bundle, cited, claim.text):
            if dm not in missing:
                missing.append(dm)
        missing = missing[:4]
        coverage = "partial" if missing else out.coverage
    else:
        coverage = "complete"

    reason = out.reason.strip()
    if overridden and why:
        reason = f"{reason} [code override: {why}]" if reason else f"[code override: {why}]"

    return VerdictResult(
        claim_id=claim.claim_id,
        claim_text=claim.text,
        answer_span=(claim.char_start, claim.char_end),
        label=label,  # type: ignore[arg-type]
        coverage=coverage,
        reason=reason,
        evidence=cited,
        missing_conditions=missing,
        signals=signals,
        raw_label=raw_label,
        overridden=overridden,
        override_reason=why,
        model=usage_v.model,
        tokens_in=usage_v.tokens_in,
        tokens_out=usage_v.tokens_out,
        cost_usd=usage_v.cost_usd,
    )
