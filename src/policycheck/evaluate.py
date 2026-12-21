"""Evaluation harness over a hand-written gold set.

Measures:
  * claim-extraction recall / precision
  * retrieval evidence Recall@{3,5,8} per retrieval config
  * verdict accuracy, macro-F1, confusion matrix, FALSE-SUPPORTED rate
  * overrides applied by the deterministic verifier, unparsed verdicts, cost
  * optional repeat runs to measure judge flip rate (stability)
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .extract import extract_claims
from .judge import judge_claim
from .llm import LLMRouter
from .pipeline import Pipeline
from .retrieval import assemble_bundle, full_context_bundle
from .schema import Claim, EvidenceBundle, VerdictResult
from .store import Store
from .textnorm import anchor_quote, normalize

LABELS = ["supported", "contradicted", "insufficient", "needs_review"]
RETRIEVAL_MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")
ALL_CONFIGS = ("bm25", "dense", "hybrid", "hybrid+rerank", "oracle", "full_context")


# ---------------------------------------------------------------------------
# Gold data
# ---------------------------------------------------------------------------
@dataclass
class GoldClaim:
    idx: int
    text: str
    label: str
    coverage: str = "complete"
    required_evidence: list[str] = field(default_factory=list)


@dataclass
class GoldCase:
    case_id: str
    doc_id: str
    doc_path: str
    answer: str
    claims: list[GoldClaim]


def load_gold(path: Path) -> list[GoldCase]:
    cases: list[GoldCase] = []
    for ln_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"gold line {ln_no}: invalid JSON: {e}") from e
        claims = [
            GoldClaim(
                idx=i, text=c["text"], label=c["label"],
                coverage=c.get("coverage", "complete"),
                required_evidence=list(c.get("required_evidence", [])),
            )
            for i, c in enumerate(obj["claims"])
        ]
        cases.append(
            GoldCase(case_id=obj["case_id"], doc_id=obj["doc_id"], doc_path=obj["doc_path"],
                     answer=obj["answer"], claims=claims)
        )
    return cases


# ---------------------------------------------------------------------------
# Claim matching
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[a-z0-9]+")
_SUB_STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "that", "within",
             "can", "may", "must", "at", "by", "with", "as", "it", "its"}


def _tokens(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall(s.lower()) if w not in _SUB_STOP}


def claim_similarity(a: str, b: str) -> float:
    na, nb = normalize(a).strip(" ."), normalize(b).strip(" .")
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 1.0
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def match_claims(gold: list[GoldClaim], pred: list[Claim], threshold: float = 0.5) -> list[tuple[int, int | None, float]]:
    """Greedy one-to-one matching: returns [(gold_idx, pred_idx|None, score)]."""
    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if not p.checkable:
                continue
            pairs.append((claim_similarity(g.text, p.text), gi, pi))
    pairs.sort(key=lambda t: -t[0])
    g_used: set[int] = set()
    p_used: set[int] = set()
    out: dict[int, tuple[int | None, float]] = {g.idx: (None, 0.0) for g in gold}
    for score, gi, pi in pairs:
        if score < threshold or gi in g_used or pi in p_used:
            continue
        g_used.add(gi)
        p_used.add(pi)
        out[gi] = (pi, round(score, 3))
    return [(g.idx, out[g.idx][0], out[g.idx][1]) for g in gold]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(gold: list[str], pred: list[str]) -> dict[str, Any]:
    n = len(gold)
    accuracy = sum(1 for g, p in zip(gold, pred) if g == p) / n if n else 0.0
    per: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for lab in LABELS:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lab] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                    "support": sum(1 for g in gold if g == lab)}
        if any(g == lab for g in gold) or any(p == lab for p in pred):
            f1s.append(f1)
    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, pred):
        confusion[g][p] += 1
    return {
        "n": n, "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_label": per, "confusion": confusion,
    }


def false_supported(gold: list[str], pred: list[str]) -> dict[str, Any]:
    fs = [(g, p) for g, p in zip(gold, pred) if p == "supported" and g != "supported"]
    non_sup = sum(1 for g in gold if g != "supported")
    return {
        "count": len(fs),
        "gold_non_supported": non_sup,
        "rate_among_non_supported": round(len(fs) / non_sup, 4) if non_sup else 0.0,
        "rate_among_all": round(len(fs) / len(gold), 4) if gold else 0.0,
    }


def summarize_stability(config: str, repeats: int,
                        outcomes: list[tuple[str, str, list[VerdictResult]]]) -> dict[str, Any]:
    """Count flips only for claims with a valid result on every run."""
    flips: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for case_id, claim, results in outcomes:
        labels = [None if result.unparsed else result.label for result in results]
        item = {"case_id": case_id, "claim": claim[:120], "labels": labels}
        if len(results) != repeats or None in labels:
            incomplete.append(item)
        elif len(set(labels)) > 1:
            flips.append(item)
    complete = len(outcomes) - len(incomplete)
    return {
        "config": config, "repeats": repeats, "n": complete,
        "attempted": len(outcomes), "incomplete_count": len(incomplete),
        "flip_count": len(flips), "flip_rate": round(len(flips) / complete, 4) if complete else None,
        "flips": flips, "incomplete": incomplete,
    }


def evidence_recall(candidates: list[str], chunk_blocks: dict[str, set[str]],
                    required_blocks: list[str], k: int) -> float | None:
    if not required_blocks:
        return None
    covered: set[str] = set()
    for cid in candidates[:k]:
        covered |= chunk_blocks.get(cid, set())
    return sum(1 for b in required_blocks if b in covered) / len(required_blocks)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass
class CaseInfo:
    case: GoldCase
    doc_text: str
    blocks: list
    chunk_blocks: dict[str, set[str]]
    pred_claims: list[Claim]
    matches: list[tuple[int, int | None, float]]
    req_blocks: dict[int, list[str]]


@dataclass
class JudgeTask:
    config: str
    case_index: int
    gold_index: int
    claim_text: str
    bundle: EvidenceBundle
    candidates: list[str] | None  # ranked chunk ids for retrieval configs, None otherwise


def _resolve_required_blocks(doc_text: str, blocks: list, quotes: list[str]) -> tuple[list[str], list[str]]:
    out: list[str] = []
    missing: list[str] = []
    for q in quotes:
        sp = anchor_quote(doc_text, q)
        hit = None
        if sp is not None:
            for b in blocks:
                if b.char_start < sp[1] and b.char_end > sp[0]:
                    hit = b.block_id
                    break
        if hit:
            out.append(hit)
        else:
            missing.append(q)
    return out, missing


def run_evaluation(
    cfg: Config,
    gold_path: Path,
    configs: list[str],
    limit: int | None = None,
    concurrency: int | None = None,
    stability: int = 0,
    stability_subset: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    store = Store(cfg.db_path)
    pipe = Pipeline(cfg, store=store)
    cases = load_gold(gold_path)
    if limit:
        cases = cases[:limit]
    concurrency = concurrency or cfg.eval.concurrency
    warnings: list[str] = []
    infos: list[CaseInfo] = []

    # ---- per-case preparation (sequential: ingestion, metadata, claim extraction)
    for case in cases:
        doc_path = Path(case.doc_path)
        if not doc_path.is_absolute():
            doc_path = cfg.root / doc_path
        if not doc_path.exists():
            raise FileNotFoundError(f"gold doc not found: {doc_path}")
        pipe.ensure_document(doc_path, case.doc_id)
        doc = store.get_document(case.doc_id)
        assert doc is not None
        blocks = store.get_blocks(case.doc_id)
        chunks = store.get_chunks(case.doc_id)
        chunk_blocks = {c.chunk_id: set(c.block_ids) for c in chunks}

        answer_id = f"gold-{case.case_id}"
        pred_claims, cstats = extract_claims(pipe.router, answer_id, case.answer)
        store.save_claims(answer_id, pred_claims)
        matches = match_claims(case.claims, pred_claims)
        req_blocks: dict[int, list[str]] = {}
        for gc in case.claims:
            rb, missing = _resolve_required_blocks(doc.text, blocks, gc.required_evidence)
            req_blocks[gc.idx] = rb
            for q in missing:
                warnings.append(f"gold required_evidence not found verbatim in {case.doc_id} ({case.case_id}#{gc.idx}): {q[:60]!r}")
        infos.append(CaseInfo(case=case, doc_text=doc.text, blocks=blocks, chunk_blocks=chunk_blocks,
                              pred_claims=pred_claims, matches=matches, req_blocks=req_blocks))

    # ---- claim extraction summary
    gold_total = sum(len(i.case.claims) for i in infos)
    matched_total = sum(1 for i in infos for (_, pi, _) in i.matches if pi is not None)
    pred_total = sum(len(i.pred_claims) for i in infos)
    missed = []
    for info in infos:
        for gi, pi, score in info.matches:
            if pi is None:
                gc = info.case.claims[gi]
                best = max((claim_similarity(gc.text, p.text) for p in info.pred_claims), default=0.0)
                missed.append({"case_id": info.case.case_id, "gold_claim": gc.text, "best_score": round(best, 3)})
    claim_extraction = {
        "gold_claims": gold_total, "predicted_claims": pred_total, "matched": matched_total,
        "recall": round(matched_total / gold_total, 4) if gold_total else 0.0,
        "precision": round(matched_total / pred_total, 4) if pred_total else 0.0,
        "missed": missed,
    }

    # ---- build bundles + tasks per config
    tasks: list[JudgeTask] = []
    for conf in configs:
        for ci, info in enumerate(infos):
            doc_id = info.case.doc_id
            if conf in RETRIEVAL_MODES:
                for gc in info.case.claims:
                    ranked = pipe.retriever.rank(doc_id, gc.text, conf)
                    selected = [cid for cid, _ in ranked.candidates[: cfg.retrieval.top_n]]
                    bundle = assemble_bundle(store, doc_id, selected,
                                             context_blocks=cfg.retrieval.context_blocks, mode=conf)
                    bundle.retrieval_debug = ranked.debug
                    tasks.append(JudgeTask(conf, ci, gc.idx, gc.text, bundle,
                                           [cid for cid, _ in ranked.candidates]))
            elif conf == "oracle":
                chunks = store.get_chunks(doc_id)
                for gc in info.case.claims:
                    rb = set(info.req_blocks.get(gc.idx, []))
                    selected = [c.chunk_id for c in chunks if set(c.block_ids) & rb]
                    bundle = assemble_bundle(store, doc_id, selected,
                                             context_blocks=cfg.retrieval.context_blocks, mode="oracle")
                    tasks.append(JudgeTask(conf, ci, gc.idx, gc.text, bundle, None))
            elif conf == "full_context":
                bundle = full_context_bundle(store, doc_id)
                for gc in info.case.claims:
                    tasks.append(JudgeTask(conf, ci, gc.idx, gc.text, bundle, None))
            else:
                raise ValueError(f"unknown eval config: {conf}")

    # ---- judge (parallel; bundles are already built)
    def run_one(t: JudgeTask) -> VerdictResult:
        info = infos[t.case_index]
        gc = info.case.claims[t.gold_index]
        pi = next((p for (g, p, _) in info.matches if g == gc.idx), None)
        span = (info.pred_claims[pi].char_start, info.pred_claims[pi].char_end) if pi is not None else (0, 0)
        claim = Claim(claim_id=f"gold-{info.case.case_id}-{gc.idx}", answer_id=f"gold-{info.case.case_id}",
                      ordinal=gc.idx, text=gc.text, char_start=span[0], char_end=span[1], checkable=True)
        return judge_claim(pipe.router, claim, t.bundle, info.doc_text)

    results: dict[tuple[str, int, int], VerdictResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut, t in futs.items():
            results[(t.config, t.case_index, t.gold_index)] = fut.result()

    # ---- aggregate per config
    per_config: dict[str, Any] = {}
    for conf in configs:
        conf_tasks = [t for t in tasks if t.config == conf]
        gold_labels: list[str] = []
        pred_labels: list[str] = []
        covered: list[bool] = []
        overridden = unparsed = no_evidence = 0
        tokens_in = tokens_out = 0
        cost = 0.0
        cited_req: list[float] = []
        recalls: dict[str, list[float]] = {"@3": [], "@5": [], "@8": []}
        errors: list[dict[str, Any]] = []
        mismatches: list[dict[str, Any]] = []
        for t in conf_tasks:
            v = results[(conf, t.case_index, t.gold_index)]
            gc = infos[t.case_index].case.claims[t.gold_index]
            gold_labels.append(gc.label)
            pred_labels.append(v.label)
            covered.append(v.coverage == gc.coverage)
            overridden += int(v.overridden)
            unparsed += int(v.unparsed)
            tokens_in += v.tokens_in
            tokens_out += v.tokens_out
            cost += v.cost_usd
            if v.label in ("supported", "contradicted") and not v.evidence:
                no_evidence += 1
            req = infos[t.case_index].req_blocks.get(t.gold_index, [])
            if req:
                cited_blocks = {e.block_id for e in v.evidence}
                cited_req.append(sum(1 for b in req if b in cited_blocks) / len(req))
            if t.candidates is not None:
                for k in (3, 5, 8):
                    r = evidence_recall(t.candidates, infos[t.case_index].chunk_blocks,
                                        infos[t.case_index].req_blocks.get(t.gold_index, []), k)
                    if r is not None:
                        recalls[f"@{k}"].append(r)
            if v.label != gc.label:
                mismatches.append({
                    "case_id": infos[t.case_index].case.case_id, "claim": gc.text[:160],
                    "gold": gc.label, "pred": v.label, "raw": v.raw_label,
                    "overridden": v.overridden, "override_reason": v.override_reason,
                    "reason": v.reason[:240],
                    "cited": [e.block_id for e in v.evidence],
                })
            if (v.label == "supported" and gc.label != "supported") or v.unparsed:
                errors.append({
                    "case_id": infos[t.case_index].case.case_id, "claim": gc.text[:160],
                    "gold": gc.label, "pred": v.label, "raw": v.raw_label,
                    "overridden": v.overridden, "override_reason": v.override_reason,
                    "reason": v.reason[:240],
                })
        cm = classification_metrics(gold_labels, pred_labels)
        rec = {k: (round(sum(v) / len(v), 4) if v else None) for k, v in recalls.items()}
        per_config[conf] = {
            **cm,
            "false_supported": false_supported(gold_labels, pred_labels),
            "evidence_recall": rec if conf in RETRIEVAL_MODES else None,
            "evidence_recall_note": None if conf in RETRIEVAL_MODES else "n/a: oracle uses gold spans; full_context sees everything",
            "citation_recall": round(sum(cited_req) / len(cited_req), 4) if cited_req else None,
            "citation_full_rate": round(sum(1 for x in cited_req if x == 1.0) / len(cited_req), 4) if cited_req else None,
            "coverage_match_rate": round(sum(covered) / len(covered), 4) if covered else 0.0,
            "overridden_by_code": overridden,
            "unparsed": unparsed,
            "verdicts_without_citation": no_evidence,
            "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": round(cost, 6),
            "errors": errors, "mismatches": mismatches,
        }

    # ---- stability check (repeat judge calls without cache)
    stability_report: dict[str, Any] | None = None
    if stability and stability >= 2:
        focus = "hybrid+rerank" if "hybrid+rerank" in configs else (configs[0] if configs else None)
        focus_tasks = [t for t in tasks if t.config == focus][:stability_subset]
        if focus_tasks:
            result_sets = {id(t): [results[(t.config, t.case_index, t.gold_index)]] for t in focus_tasks}
            for rep in range(stability - 1):
                fresh_router = LLMRouter(cfg, store, use_cache=False)
                with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
                    futs = {ex.submit(_judge_uncached, fresh_router, t, infos): t for t in focus_tasks}
                    for fut, t in futs.items():
                        result_sets[id(t)].append(fut.result())
            stability_report = summarize_stability(focus, stability, [
                (infos[t.case_index].case.case_id, t.claim_text, result_sets[id(t)]) for t in focus_tasks
            ])

    elapsed = round(time.perf_counter() - t0, 1)
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gold_path": str(gold_path), "cases": len(cases), "gold_claims": gold_total,
        "configs_requested": configs,
        "claim_extraction": claim_extraction,
        "per_config": per_config,
        "stability": stability_report,
        "warnings": warnings,
        "elapsed_s": elapsed,
    }
    report["markdown"] = render_markdown(report)
    report["summary_text"] = render_plain(report)
    return report


def _judge_uncached(router: LLMRouter, t: JudgeTask, infos: list[CaseInfo]) -> VerdictResult:
    info = infos[t.case_index]
    gc = info.case.claims[t.gold_index]
    claim = Claim(claim_id=f"stability-{info.case.case_id}-{gc.idx}", answer_id=f"gold-{info.case.case_id}",
                  ordinal=gc.idx, text=gc.text, char_start=0, char_end=0, checkable=True)
    return judge_claim(router, claim, t.bundle, info.doc_text)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_markdown(r: dict[str, Any]) -> str:
    L: list[str] = []
    L.append("# policycheck evaluation report")
    L.append("")
    L.append(f"- generated: {r['generated_at']}")
    L.append(f"- gold: `{r['gold_path']}` | cases: {r['cases']} | gold claims: {r['gold_claims']}")
    ce = r["claim_extraction"]
    L.append(f"- claim extraction: matched {ce['matched']}/{ce['gold_claims']} gold claims "
             f"(recall {ce['recall']:.2f}, precision {ce['precision']:.2f}; predicted {ce['predicted_claims']})")
    L.append("")
    L.append("## Retrieval + verdict summary")
    L.append("")
    L.append("| config | EvRecall@3 | EvRecall@5 | EvRecall@8 | cite-R | verdict acc | macro-F1 | false-supported | overridden | unparsed | cost (USD) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for conf, m in r["per_config"].items():
        rec = m["evidence_recall"] or {}
        def fmt(v):
            return "n/a" if v is None else f"{v:.2f}"
        fs = m["false_supported"]
        L.append(
            f"| {conf} | {fmt(rec.get('@3'))} | {fmt(rec.get('@5'))} | {fmt(rec.get('@8'))} | "
            f"{fmt(m.get('citation_recall'))} | "
            f"{m['accuracy']:.2f} | {m['macro_f1']:.2f} | "
            f"{fs['count']}/{fs['gold_non_supported']} (rate {fs['rate_among_non_supported']:.2f}) | "
            f"{m['overridden_by_code']} | {m['unparsed']} | {m['cost_usd']:.4f} |"
        )
    L.append("")
    L.append("Notes: false-supported = predicted `supported` while gold label is not supported; "
             "rate is over gold non-supported claims. Evidence recall is computed over the ordered "
             "chunk candidates before assembly; oracle/full_context see gold spans / the whole document. "
             "cite-R = fraction of hand-labeled required evidence blocks that the judge actually cited.")
    L.append("")
    if r.get("stability"):
        s = r["stability"]
        L.append(f"## Stability ({s['config']}, {s['n']} claims, {s['repeats']} runs)")
        L.append("")
        rate = "n/a" if s["flip_rate"] is None else f"{s['flip_rate']:.2f}"
        L.append(f"- label flips: {s['flip_count']} / {s['n']} complete claims (rate {rate}); "
                 f"incomplete: {s['incomplete_count']} / {s['attempted']}")
        for f in s["flips"]:
            L.append(f"  - `{f['case_id']}`: {f['labels']} — {f['claim']}")
        L.append("")
    L.append("## Confusion matrices")
    for conf, m in r["per_config"].items():
        L.append("")
        L.append(f"### {conf}")
        L.append("")
        L.append("| gold \\ pred | " + " | ".join(LABELS) + " |")
        L.append("|---|" + "---|" * len(LABELS))
        for g in LABELS:
            L.append(f"| {g} | " + " | ".join(str(m["confusion"][g][p]) for p in LABELS) + " |")
    L.append("")
    L.append("## False-supported / unparsed cases")
    for conf, m in r["per_config"].items():
        if not m["errors"]:
            continue
        L.append("")
        L.append(f"### {conf}")
        for e in m["errors"]:
            tag = "OVERRIDE" if e["overridden"] else ("UNPARSED" if e["raw"] == "unparsed" else "FALSE-SUPPORT")
            L.append(f"- [{tag}] `{e['case_id']}` gold={e['gold']} pred={e['pred']} raw={e['raw']} :: {e['claim']}")
            if e["override_reason"]:
                L.append(f"  - override: {e['override_reason']}")
            if e["reason"]:
                L.append(f"  - reason: {e['reason']}")
    L.append("## Mismatches (all wrong labels)")
    for conf, m in r["per_config"].items():
        if not m.get("mismatches"):
            continue
        L.append("")
        L.append(f"### {conf}")
        for e in m["mismatches"]:
            tag = e["pred"].upper() + (" (override)" if e.get("overridden") else "")
            L.append(f"- `{e['case_id']}` gold={e['gold']} pred={tag} raw={e['raw']} :: {e['claim']}")
            if e.get("override_reason"):
                L.append(f"  - override: {e['override_reason']}")
            if e.get("reason"):
                L.append(f"  - reason: {e['reason']}")
    if r["warnings"]:
        L.append("")
        L.append("## Warnings")
        for w in r["warnings"]:
            L.append(f"- {w}")
    if r["claim_extraction"]["missed"]:
        L.append("")
        L.append("## Gold claims not matched by claim extraction")
        for m in r["claim_extraction"]["missed"]:
            L.append(f"- `{m['case_id']}` (best sim {m['best_score']}): {m['gold_claim']}")
    L.append("")
    return "\n".join(L)


def render_plain(r: dict[str, Any]) -> str:
    lines = [
        f"gold: {r['cases']} cases, {r['gold_claims']} claims | "
        f"claim-extraction recall {r['claim_extraction']['recall']:.2f} "
        f"precision {r['claim_extraction']['precision']:.2f}",
        "",
        f"{'config':16s} {'R@3':>5s} {'R@5':>5s} {'R@8':>5s} {'citeR':>5s} {'acc':>6s} {'F1':>6s} {'falseSup':>9s} {'ovr':>4s} {'unp':>4s} {'cost$':>8s}",
    ]
    for conf, m in r["per_config"].items():
        rec = m["evidence_recall"] or {}
        fmt = lambda v: "  n/a" if v is None else f"{v:5.2f}"
        fs = m["false_supported"]
        lines.append(
            f"{conf:16s} {fmt(rec.get('@3'))} {fmt(rec.get('@5'))} {fmt(rec.get('@8'))} "
            f"{fmt(m.get('citation_recall'))} "
            f"{m['accuracy']:6.2f} {m['macro_f1']:6.2f} {fs['count']:>4d}/{fs['gold_non_supported']:<4d} "
            f"{m['overridden_by_code']:>4d} {m['unparsed']:>4d} {m['cost_usd']:8.4f}"
        )
    if r.get("stability"):
        s = r["stability"]
        lines.append("")
        lines.append(f"stability ({s['config']}): {s['flip_count']}/{s['n']} flips among complete claims "
                     f"over {s['repeats']} runs; {s['incomplete_count']}/{s['attempted']} incomplete")
    lines.append("")
    lines.append(f"elapsed: {r['elapsed_s']}s")
    return "\n".join(lines)
