"""Deterministic fact checks: numbers, units, dates, negation, absolute words.

These signals are computed in code, never by the LLM, and are used to
*downgrade* a "supported" verdict when the text does not actually agree.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

from .schema import EvidenceBundle, EvidenceSpan, MetadataItem, Signals

# ---------------------------------------------------------------------------
# Multipliers / units
# ---------------------------------------------------------------------------
MULTIPLIER_WORDS: dict[str, Decimal] = {
    "thousands": Decimal(10) ** 3, "thousand": Decimal(10) ** 3,
    "millions": Decimal(10) ** 6, "million": Decimal(10) ** 6,
    "billions": Decimal(10) ** 9, "billion": Decimal(10) ** 9,
    "trillions": Decimal(10) ** 12, "trillion": Decimal(10) ** 12,
}
_MULT_ALIASES = {"k": "thousands", "thousand": "thousands", "thousands": "thousands",
                 "mn": "millions", "m": "millions", "million": "millions", "millions": "millions",
                 "bn": "billions", "billion": "billions", "billions": "billions",
                 "trillion": "trillions", "trillions": "trillions"}
_DURATION_DAYS = {
    "day": Decimal(1), "days": Decimal(1),
    "week": Decimal(7), "weeks": Decimal(7),
    "month": Decimal(30), "months": Decimal(30),
    "year": Decimal(365), "years": Decimal(365),
    "hour": Decimal(1) / Decimal(24), "hours": Decimal(1) / Decimal(24),
    "minute": Decimal(1) / Decimal(1440), "minutes": Decimal(1) / Decimal(1440),
}

_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_UNIT_WORD = (
    r"%|percent\b|per\s?cent\b|thousand\b|thousands\b|million\b|millions\b|billion\b|billions\b|"
    r"trillion\b|trillions\b|bn\b|mn\b|k\b|days?\b|weeks?\b|months?\b|years?\b|hours?\b|minutes?\b|"
    r"dollars?\b|usd\b|eur\b|gbp\b"
)
_QTY_RE = re.compile(
    r"(?<![\w.])"
    r"(?:(?P<cur>\$|usd\s?|eur\s?|gbp\s?)\s*)?"
    r"(?P<num>" + _NUM + r")"
    r"(?:\s*(?P<unit>" + _UNIT_WORD + r"))?",
    re.I,
)

# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MDY_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}}),?\s+((?:19|20)\d{{2}})\b", re.I)
_DMY_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_ALT})\.?,?\s+((?:19|20)\d{{2}})\b", re.I)
_MY_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+((?:19|20)\d{{2}})\b", re.I)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_NEG_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|"
    r"wasn't|weren't|without|except|excluding|unless|non-[a-z]+|fails?\s+to|failed\s+to|prohibit\w*)\b",
    re.I,
)
_ABS_RE = re.compile(
    r"\b(?:all|every|everyone|everything|always|never|only|any|anyone|anything|none|entire|"
    r"nothing|no\s+one|throughout)\b",
    re.I,
)
# Exception clauses legitimately flip surface polarity ("non-returnable unless defective"),
# so lexical negation comparison is not trustworthy when one is present.
_EXC_RE = re.compile(
    r"\b(?:unless|except|excluding|other\s+than|apart\s+from|provided\s+that)\b", re.I
)
# Numbers next to comparison / limit wording are thresholds that a concrete
# claim may legitimately instantiate ("an expense of 80 dollars" under
# "up to 100 dollars"); they are not direct numeric conflicts.
_THRESHOLD_RE = re.compile(
    r"\b(?:up\s+to|over|more\s+than|less\s+than|or\s+less|or\s+fewer|or\s+more|at\s+least|at\s+most|exceeds?|exceeding|"
    r"within|longer\s+than|shorter\s+than|older\s+than|younger\s+than|after|before|"
    r"prior\s+to|capped\s+at|maximum\s+of|minimum\s+of|beyond|above|below|greater\s+than|"
    r"fewer\s+than|no\s+more\s+than|no\s+less\s+than)\b", re.I
)
_BEFORE_BOUND_RE = re.compile(
    r"\b(?:before|prior\s+to|earlier\s+than|until|up\s+to|no\s+later\s+than|on\s+or\s+before)\s*$", re.I
)
_AFTER_BOUND_RE = re.compile(
    r"\b(?:after|since|from|later\s+than|starting|no\s+earlier\s+than|on\s+or\s+after)\s*$", re.I
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_OVL_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "must", "shall", "have", "has",
    "are", "was", "were", "will", "can", "may", "not", "any", "all", "every", "been",
    "being", "into", "upon", "than", "then", "when", "where", "which", "who", "whose",
    "does", "did", "their", "there", "they", "them", "its", "about", "under", "over",
    "only", "also", "such", "more", "most", "other", "same", "each", "one", "two",
    "but", "out", "own", "too", "very", "just", "should", "would", "could", "while",
}


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _overlap_words(text: str) -> set[str]:
    out: set[str] = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _OVL_STOP:
            continue
        if len(w) >= 3 or (len(w) >= 2 and any(ch.isdigit() for ch in w)):
            out.add(_stem(w))
    return out


def _in_threshold_context(text: str, start: int, end: int) -> bool:
    window = text[max(0, start - 22): min(len(text), end + 8)]
    return bool(_THRESHOLD_RE.search(window))


@dataclass
class Quantity:
    raw: str
    value: Decimal
    family: str  # count | percent | duration_days | currency_usd | currency_eur | currency_gbp
    unit_label: str = ""
    start: int = 0
    end: int = 0
    scaled_by: str | None = None  # meta_id that supplied a multiplier
    span_text: str = ""

    def describe(self) -> str:
        s = f"{self.raw}={self.value.normalize():f} [{self.family}]"
        if self.scaled_by:
            s += f" (scaled by {self.scaled_by})"
        return s


@dataclass
class DateMention:
    raw: str
    year: int
    full: date | None = None
    start: int = 0
    end: int = 0
    span_text: str = ""

    def describe(self) -> str:
        return f"{self.raw}={self.full.isoformat() if self.full else self.year}"


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def _to_decimal(num: str) -> Decimal | None:
    try:
        return Decimal(num.replace(",", ""))
    except InvalidOperation:
        return None


def extract_dates(text: str) -> list[DateMention]:
    found: list[DateMention] = []

    def overlaps(s: int, e: int) -> bool:
        return any(not (e <= x.start or s >= x.end) for x in found)

    for m in _ISO_DATE_RE.finditer(text):
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
        found.append(DateMention(m.group(0), d.year, d, m.start(), m.end()))
    for rx in (_MDY_RE, _DMY_RE):
        for m in rx.finditer(text):
            if overlaps(m.start(), m.end()):
                continue
            if rx is _MDY_RE:
                mon, day, yr = _MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3))
            else:
                day, mon, yr = int(m.group(1)), _MONTHS[m.group(2).lower()], int(m.group(3))
            try:
                d = date(yr, mon, day)
            except ValueError:
                continue
            found.append(DateMention(m.group(0), yr, d, m.start(), m.end()))
    for m in _MY_RE.finditer(text):
        if overlaps(m.start(), m.end()):
            continue
        found.append(DateMention(m.group(0), int(m.group(2)), None, m.start(), m.end()))
    for m in _YEAR_RE.finditer(text):
        if overlaps(m.start(), m.end()):
            continue
        found.append(DateMention(m.group(0), int(m.group(1)), None, m.start(), m.end()))
    found.sort(key=lambda d: d.start)
    return found


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for s, e in spans:
        for i in range(max(0, s), min(len(chars), e)):
            chars[i] = " "
    return "".join(chars)


def extract_quantities(text: str) -> list[Quantity]:
    dates = extract_dates(text)
    masked = _mask(text, [(d.start, d.end) for d in dates])
    out: list[Quantity] = []
    for m in _QTY_RE.finditer(masked):
        num = _to_decimal(m.group("num"))
        if num is None:
            continue
        unit = (m.group("unit") or "").strip().lower()
        cur = (m.group("cur") or "").strip().lower()
        raw = text[m.start():m.end()].strip()
        value, family, label = num, "count", ""
        if cur:
            fam = {"$": "currency_usd", "usd": "currency_usd", "eur": "currency_eur", "gbp": "currency_gbp"}[cur]
            value, family, label = num, fam, cur
        elif unit in ("%", "percent", "per cent"):
            family, label = "percent", "%"
        elif unit in _MULT_ALIASES:
            lab = _MULT_ALIASES[unit]
            value, family, label = num * MULTIPLIER_WORDS[lab], "count", lab
        elif unit in _DURATION_DAYS:
            value, family, label = num * _DURATION_DAYS[unit], "duration_days", unit
        elif unit in ("dollar", "dollars", "usd"):
            family, label = "currency_usd", unit
        elif unit == "eur":
            family, label = "currency_eur", unit
        elif unit == "gbp":
            family, label = "currency_gbp", unit
        out.append(Quantity(raw=raw, value=value, family=family, unit_label=label,
                            start=m.start(), end=m.end()))
    return out


# ---------------------------------------------------------------------------
# Bundling helpers
# ---------------------------------------------------------------------------
def section_applies(applies_to: str | None, path: str) -> bool:
    """True if a section-scoped item on `applies_to` covers section `path` (incl. subsections)."""
    if not applies_to or not path:
        return False
    return path == applies_to or path.startswith(applies_to + " > ")


def applicable_unit_meta(meta: list[MetadataItem], span: EvidenceSpan) -> list[MetadataItem]:
    out: list[MetadataItem] = []
    for m in meta:
        if m.kind != "unit":
            continue
        if m.scope == "document":
            out.append(m)
        elif m.scope in ("table", "column", "row") and span.table_id and m.applies_to == span.table_id:
            out.append(m)
        elif m.scope == "section" and section_applies(m.applies_to, span.section_path):
            out.append(m)
    return out


def evidence_quantities(
    bundle: EvidenceBundle, spans: list[EvidenceSpan] | None = None
) -> list[tuple[int, Quantity]]:
    """Quantities in evidence, with scoped unit declarations applied."""
    out: list[tuple[int, Quantity]] = []
    for span in (spans if spans is not None else bundle.spans):
        qs = extract_quantities(span.quote)
        if not qs:
            continue
        units = applicable_unit_meta(bundle.metadata, span)
        for q in qs:
            q.span_text = span.quote
            if q.family == "count" and q.unit_label == "":
                for m in units:
                    mult = MULTIPLIER_WORDS.get(m.normalized)
                    if mult is not None:
                        q.value = q.value * mult
                        q.unit_label = m.normalized
                        q.scaled_by = m.meta_id
                        break
            out.append((span.span_id, q))
    return out


def evidence_dates(
    bundle: EvidenceBundle, spans: list[EvidenceSpan] | None = None
) -> list[tuple[int, DateMention]]:
    out: list[tuple[int, DateMention]] = []
    for span in (spans if spans is not None else bundle.spans):
        for d in extract_dates(span.quote):
            d.span_text = span.quote
            out.append((span.span_id, d))
    return out


def _equal(a: Decimal, b: Decimal) -> bool:
    scale = max(Decimal(1), abs(a), abs(b))
    return abs(a - b) <= Decimal("0.000001") * scale


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def _date_bound_relation(m: DateMention) -> str | None:
    """Return 'before'/'after' if the date is used as a boundary in its sentence."""
    if not m.span_text:
        return None
    prefix = m.span_text[max(0, m.start - 30): m.start]
    if _BEFORE_BOUND_RE.search(prefix):
        return "before"
    if _AFTER_BOUND_RE.search(prefix):
        return "after"
    return None


def _date_satisfies_bound(claim: DateMention, bound: DateMention, relation: str) -> bool:
    if bound.full is None:
        return False
    if claim.full is not None:
        return claim.full < bound.full if relation == "before" else claim.full > bound.full
    if relation == "before":
        return date(claim.year, 1, 1) < bound.full
    return date(claim.year, 12, 31) > bound.full


def _sentence_span(text: str, pos: int) -> tuple[int, int]:
    for m in re.finditer(r"[^.!?\n]+[.!?]*", text):
        if m.start() <= pos < m.end():
            return (m.start(), m.end())
    return (0, len(text))


def compute_signals(claim_text: str, bundle: EvidenceBundle, cited: list[EvidenceSpan] | None = None) -> Signals:
    sig = Signals()
    cmp_spans = cited if cited is not None else bundle.spans
    claim_q = extract_quantities(claim_text)
    ev_q = evidence_quantities(bundle, cmp_spans)
    claim_words = _overlap_words(claim_text)

    sig.claim_quantities = [q.describe() for q in claim_q]
    sig.evidence_quantities = [f"[{sid}] {q.describe()}" for sid, q in ev_q]

    def _relevant(q: Quantity) -> bool:
        return bool(_overlap_words(q.span_text) & claim_words)

    matched_ev: list[Quantity] = []
    # ---- numeric comparison ------------------------------------------------
    if claim_q:
        details: list[str] = []
        any_comparable = False
        any_match = False
        mismatch = False
        for cq in claim_q:
            comp = [(sid, q) for sid, q in ev_q if q.family == cq.family and _relevant(q)]
            if not comp:
                continue
            any_comparable = True
            hit = [(sid, q) for sid, q in comp if _equal(q.value, cq.value)]
            if hit:
                any_match = True
                matched_ev.extend(q for _, q in hit)
                details.append(f"match: {cq.raw} == [{hit[0][0]}] {hit[0][1].raw}")
                continue
            # A concrete value can legitimately instantiate a stated threshold
            # ("80 dollars" under "up to 100 dollars"), so that is not a conflict.
            claim_threshold = _in_threshold_context(claim_text, cq.start, cq.end)
            all_ev_threshold = all(
                _in_threshold_context(q.span_text, q.start, q.end) for _, q in comp
            )
            if not claim_threshold and all_ev_threshold:
                details.append(
                    f"threshold: claim {cq.raw} sits under an evidence bound "
                    f"({', '.join(q.raw for _, q in comp[:3])}); not a conflict"
                )
                continue
            mismatch = True
            shown = ", ".join(f"[{sid}] {q.raw}={q.value.normalize():f}" for sid, q in comp[:5])
            details.append(f"MISMATCH: claim {cq.raw}={cq.value.normalize():f} ({cq.family}) not found in evidence [{shown}]")
        if mismatch:
            sig.numeric_state = "mismatch"
        elif any_match:
            sig.numeric_state = "match"
        else:
            sig.numeric_state = "unknown"
        sig.numeric_details = details

    # ---- date comparison ---------------------------------------------------
    claim_d = extract_dates(claim_text)
    ev_d = evidence_dates(bundle, cmp_spans)
    # The policy's own effective date is not a fact about the claim topic; only
    # compare it when the claim is actually about the policy version/effective date.
    if not re.search(r"\b(?:effective|version|takes?\s+effect|in\s+force)\b", claim_text, re.I):
        span_ann = {s.span_id: s.annotation for s in cmp_spans}
        ev_d = [(sid, d) for sid, d in ev_d if span_ann.get(sid) != "metadata:effective_date"]
    if claim_d and ev_d:
        dd: list[str] = []
        mismatch = False
        matched = False

        def _eligible_boundary(d: DateMention) -> bool:
            # A boundary date ("before 2024-01-01") only bears on a claim that
            # also asserts a quantity stated in the same sentence.
            if not claim_q or not matched_ev or not d.span_text:
                return True
            srange = _sentence_span(d.span_text, d.start)
            return any(q.span_text and _sentence_span(q.span_text, q.start) == srange for q in matched_ev)

        for cd in claim_d:
            if cd.full is not None:
                exact = [d for _, d in ev_d if d.full is not None and d.full == cd.full]
                if exact:
                    matched = True
                    dd.append(f"match: {cd.raw}")
                    continue
                fulls = [d for _, d in ev_d if d.full is not None]
                if fulls:
                    compatible = False
                    conflict = False
                    for d in fulls:
                        rel = _date_bound_relation(d)
                        if rel is None:
                            conflict = True
                            continue
                        if not _eligible_boundary(d):
                            continue
                        conflict = True
                        if _date_satisfies_bound(cd, d, rel):
                            compatible = True
                    if compatible:
                        matched = True
                        dd.append(f"match: {cd.raw} within an evidence boundary")
                    elif conflict:
                        mismatch = True
                        dd.append(f"MISMATCH: {cd.raw} not in evidence {[d.raw for _, d in ev_d][:5]}")
                else:
                    if any(d.year == cd.year for _, d in ev_d):
                        matched = True
                        dd.append(f"match: year {cd.year}")
                    else:
                        mismatch = True
                        dd.append(f"MISMATCH: year {cd.year} not in evidence years {sorted({d.year for _, d in ev_d})}")
            else:
                if any(d.year == cd.year for _, d in ev_d):
                    matched = True
                    dd.append(f"match: year {cd.year}")
                    continue
                compatible = False
                conflict = False
                for _, d in ev_d:
                    if d.full is None:
                        continue
                    rel = _date_bound_relation(d)
                    if rel is None:
                        conflict = True
                        continue
                    if not _eligible_boundary(d):
                        continue
                    conflict = True
                    if _date_satisfies_bound(cd, d, rel):
                        compatible = True
                if compatible:
                    matched = True
                    dd.append(f"match: year {cd.year} within an evidence boundary")
                elif conflict:
                    mismatch = True
                    dd.append(f"MISMATCH: year {cd.year} not compatible with evidence dates")
        if mismatch:
            sig.date_state = "mismatch"
        elif matched:
            sig.date_state = "match"
        sig.date_details = dd

    # ---- negation / polarity ----------------------------------------------
    cited = cited if cited is not None else bundle.spans
    if cited:
        claim_neg = bool(_NEG_RE.search(claim_text))
        cw = _overlap_words(claim_text)
        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(" ".join(s.quote for s in cited)) if s.strip()]
        best_sim, best_sent = -1.0, ""
        for sent in sentences:
            sw = _overlap_words(sent)
            if not cw or not sw:
                continue
            sim = len(cw & sw) / len(cw | sw)
            if sim > best_sim:
                best_sim, best_sent = sim, sent
        ev_neg = (bool(_NEG_RE.search(best_sent)) if best_sent
                  else bool(_NEG_RE.search(" ".join(s.quote for s in cited))))
        has_exception_clause = bool(_EXC_RE.search(best_sent) or _EXC_RE.search(claim_text))
        if best_sim >= 0.7 and claim_neg != ev_neg and not has_exception_clause:
            sig.polarity_uncertain = True
            sig.polarity_detail = (
                f"claim negation={claim_neg}, near-matching evidence sentence negation={ev_neg}"
            )

    # ---- absolute words ----------------------------------------------------
    abs_claim = _ABS_RE.findall(claim_text)
    if abs_claim:
        ev_text = " ".join(s.quote for s in cited) if cited else ""
        if not _ABS_RE.search(ev_text):
            sig.absolute_unscoped = True
            sig.absolute_detail = (
                f"claim uses absolute wording {sorted(set(w.lower() for w in abs_claim))} "
                "but the cited evidence contains no absolute/universal wording"
            )
    return sig
