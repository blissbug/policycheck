"""Prompt text, kept in one place so prompt versions are easy to diff."""
from __future__ import annotations

from .schema import EvidenceBundle, Signals

METADATA_SYSTEM = """You extract structured policy metadata from an excerpt of a policy document.
Return only JSON matching the schema. Every item MUST include "quote": an exact, contiguous, verbatim substring copied from the excerpt text between [block] tags. Never paraphrase, shorten or correct the quote. If a fact does not appear verbatim, do not emit it.

Item kinds:
- unit: a declaration that figures of some kind are expressed in a unit or scale (e.g. "All amounts are in thousands"). normalized: the multiplier word (thousands, millions, billions) lowercased when applicable, else "".
- definition: defines a term used by the policy.
- effective_date: states when this policy or version takes effect. normalized: ISO date YYYY-MM-DD when parseable.
- condition: a requirement that must be met for a rule to apply (e.g. "A receipt is required for every return").
- exception: a statement that a general rule does not apply to something.
- scope: states what the policy or a rule applies to.

Scope of an item:
- "document" if it applies to the whole document, including statements in the opening blocks under the document title and global wording such as "All population figures are in millions", "All amounts are in thousands", "This policy applies to all purchases";
- "section" if limited to one section (a section-scoped item covers that section and its subsections);
- "table" / "column" / "row" if limited to part of a table.
applies_to: for non-document scope, the section heading text or the table id this item is limited to; otherwise "".

Extract only items that are explicitly present. Prefer fewer, high-value items over exhaustive noise."""

METADATA_USER = """DOCUMENT: {doc_id}
SECTION: {section_path}

EXCERPT:
{excerpt}

Extract the metadata items as JSON."""

CLAIMS_SYSTEM = """You split an AI-generated ANSWER into atomic factual claims for verification against a policy document.

Rules:
- A claim is ONE checkable proposition. Split compound sentences into separate claims.
- For each claim, "quote" MUST be an exact contiguous substring of the ANSWER that states the claim. Copy it verbatim; do not correct spelling, do not add or remove words, do not paraphrase.
- Preserve the order in which the claims appear in the answer.
- Do not create claims that are not in the answer. Do not add conditions or facts the answer does not state.
- Set checkable=false for questions, opinions, hedged or vague statements, and anything that is not a factual assertion that a policy document could support or contradict.
- If the answer restates one idea, emit it once using the span that carries the claim.

Return only JSON: {"claims": [{"quote": "...", "checkable": true}]}"""

CLAIMS_USER = """ANSWER:
<<<
{answer}
>>>

Split it into atomic claims as JSON."""

JUDGE_SYSTEM = """You decide whether a CLAIM about a policy is supported by an EVIDENCE BUNDLE extracted from the policy document.

Verdicts:
- "supported": the cited evidence, taken together (including applicable document metadata), establishes the COMPLETE claim.
- "contradicted": applicable evidence establishes a fact, number, date, condition or rule that is incompatible with the claim.
- "insufficient": the evidence is on a different topic or contains no rule that addresses the claim.
- "needs_review": the evidence addresses the claim but is genuinely unsettled: passages conflict, an erratum or note says a figure may take more than one value pending review, or the scope is unclear; a human should decide.

Rules:
1. Use ONLY the evidence bundle. Do not use outside knowledge. Do not assume policy terms that are not in the evidence.
2. Numbers, dates and quantities must match exactly, after applying unit declarations in the evidence: if metadata says figures are in millions, a table value "3" means 3 million. 1 week = 7 days; 1 year = 12 months.
3. Thresholds and limits apply to concrete values. If the evidence states a bound or rule ("up to 100 dollars do not require approval", "over 500 dollars require director approval", "longer than 6 hours"), a concrete claim that satisfies it is supported even when the claim's exact value is not written in the evidence: "an expense of 80 dollars does not require approval" and "an expense of 600 dollars requires director approval" are both supported. Likewise a claim about a record created in 2023 is supported by a rule for records created before 2024-01-01, while the same rule does not apply to records created in 2025.
4. Specific rules beat general rules: a category-specific row or a stated exception overrides the general statement for that category. When an exception is limited to a subset (for example, a special rule for records created before a date, or a discrepancy limited to tickets closed before 2025-01-01), a claim about the rest is still governed by the general rule.
5. Absolute words in the claim ("all", "every", "always", "never", "only", "any") are contradicted when applicable evidence states an exception or limit; a single example does not support "all".
6. Missing conditions are a coverage issue, not a contradiction. If the claim states a rule or consequence but omits an applicable requirement, approval, receipt or exception, return verdict="supported" with coverage="partial" and list each omitted applicable condition or exception (quoted or closely paraphrased) in missing_conditions. Use verdict="contradicted" only when what the claim actually asserts is incompatible with the evidence.
7. evidence_ids: cite the ids of every span needed to establish your verdict. For "supported", cite all spans needed (for example both a unit declaration and the table row, or both sentences of a two-step rule). For "insufficient", cite the closest spans or []. Never cite an id that is not in the bundle.
8. Use "needs_review" (not "insufficient") when relevant evidence exists but is explicitly unresolved or conflicting, and "insufficient" when the evidence simply does not address the claim.
9. reason: at most two sentences, referencing evidence ids.

Return only JSON matching the schema."""


def metadata_user(doc_id: str, section_path: str, blocks_text: str) -> str:
    return METADATA_USER.format(doc_id=doc_id, section_path=section_path or "(document)", excerpt=blocks_text)


def claims_user(answer: str) -> str:
    return CLAIMS_USER.format(answer=answer)


def judge_user(claim_text: str, bundle: EvidenceBundle, signals: Signals) -> str:
    lines: list[str] = ["CLAIM:", claim_text, "", "EVIDENCE SPANS:"]
    for s in bundle.spans:
        tag = f"[{s.span_id}] kind={s.kind} section={s.section_path!r}"
        if s.annotation != "chunk":
            tag += f" ({s.annotation})"
        lines.append(tag)
        lines.append(s.quote)
        lines.append("")
    if bundle.metadata:
        lines.append("DOCUMENT METADATA (scope may extend beyond the span it was quoted from):")
        for m in bundle.metadata:
            where = f"applies_to={m.applies_to!r}" if m.applies_to else "document-wide"
            lines.append(f"- {m.kind} (scope={m.scope}, {where}): {m.quote!r} -> value={m.value_text!r} normalized={m.normalized!r}")
        lines.append("")
    lines.append("MACHINE-EXTRACTED CHECK (for your reference; verify against the text):")
    lines.append(f"- quantities in claim: {signals.claim_quantities or 'none'}")
    lines.append(f"- quantities in evidence: {signals.evidence_quantities or 'none'}")
    lines.append(f"- numeric comparison: {signals.numeric_state}; date comparison: {signals.date_state}")
    if signals.numeric_details:
        lines.append(f"- numeric notes: {'; '.join(signals.numeric_details[:6])}")
    if signals.absolute_unscoped:
        lines.append("- note: claim contains an absolute word; no absolute wording appears in the cited evidence")
    if signals.polarity_uncertain:
        lines.append("- note: negation cue differs between claim and cited evidence")
    lines.append("")
    lines.append("Return the verdict as JSON.")
    return "\n".join(lines)
