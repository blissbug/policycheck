"""Curated end-to-end demo: check one answer per policy document and print a
clear claim-by-claim verdict report (also saved as JSON + Markdown).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import typer

from .config import Config
from .pipeline import Pipeline
from .schema import verdict_to_dict

LABEL_COLORS = {
    "supported": typer.colors.GREEN,
    "contradicted": typer.colors.RED,
    "insufficient": typer.colors.YELLOW,
    "needs_review": typer.colors.MAGENTA,
}
LABELS = ("supported", "contradicted", "insufficient", "needs_review")


@dataclass(frozen=True)
class DemoScenario:
    slug: str
    title: str
    doc_id: str
    doc_path: str
    answer_file: str
    focus: str


SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        slug="population",
        title="Population notes — unit scale, contradiction and erratum",
        doc_id="population_notes",
        doc_path="data/docs/population_notes.md",
        answer_file="data/answers/population_demo.txt",
        focus="multi-hop citation (table row + document-wide unit note), numeric contradiction, "
              "needs_review from an unresolved erratum",
    ),
    DemoScenario(
        slug="returns",
        title="Returns policy — specific rules, partial coverage, exceptions",
        doc_id="returns_policy",
        doc_path="data/docs/returns_policy.md",
        answer_file="data/answers/returns_demo.txt",
        focus="general rule with omitted receipt condition (partial), category table overrides the general window, "
              "international window, loyalty waiver, unsupported loyalty benefit (insufficient)",
    ),
    DemoScenario(
        slug="leave",
        title="Leave policy — limits, carryover and exceptions",
        doc_id="leave_policy",
        doc_path="data/docs/leave_policy.txt",
        answer_file="data/answers/leave_demo.txt",
        focus="accrual supported, carryover cap contradiction, partial carryover (missing cap/approval), "
              "blackout exception omitted (partial)",
    ),
    DemoScenario(
        slug="expense",
        title="Expense policy — thresholds, exceptions and missing topics",
        doc_id="expense_policy",
        doc_path="data/docs/expense_policy.md",
        answer_file="data/answers/expense_demo.txt",
        focus="concrete values under approval thresholds, conversion-fee exception, partial per diem, "
              "out-of-document benefit (insufficient)",
    ),
    DemoScenario(
        slug="retention",
        title="Data retention — conflicting schedule, transitional rule, conditions",
        doc_id="data_retention_policy",
        doc_path="data/docs/data_retention_policy.md",
        answer_file="data/answers/retention_demo.txt",
        focus="unresolved discrepancy => needs_review; date-scoped scope resolution; transitional payment rule; "
              "backup period; deletion request missing exception (partial)",
    ),
)


def run_demo(cfg: Config, mode: str = "hybrid+rerank") -> dict[str, Any]:
    pipe = Pipeline(cfg)
    counts = {label: 0 for label in LABELS}
    partial = overridden = unparsed = total_claims = 0
    total_cost = 0.0
    scenarios: list[dict[str, Any]] = []

    for i, sc in enumerate(SCENARIOS, start=1):
        doc_path = cfg.root / sc.doc_path
        ans_path = cfg.root / sc.answer_file
        if not doc_path.exists():
            raise FileNotFoundError(f"demo document not found: {doc_path}")
        if not ans_path.exists():
            raise FileNotFoundError(f"demo answer not found: {ans_path}")
        answer = ans_path.read_text(encoding="utf-8").strip()
        pipe.ensure_document(doc_path, sc.doc_id)
        doc = pipe.store.get_document(sc.doc_id)
        res = pipe.run_check(sc.doc_id, answer, mode=mode)
        claims = [verdict_to_dict(v) for v in res["verdicts"]]
        for cl in claims:
            counts[cl["verdict"]] = counts.get(cl["verdict"], 0) + 1
            total_claims += 1
            partial += int(cl["coverage"] == "partial")
            overridden += int(cl["overridden"])
            unparsed += int(cl["unparsed"])
            total_cost += float(cl.get("cost_usd") or 0.0)
        scenarios.append({
            "index": i,
            "slug": sc.slug,
            "title": sc.title,
            "focus": sc.focus,
            "doc_id": sc.doc_id,
            "doc_title": doc.title if doc else sc.doc_id,
            "doc_path": sc.doc_path,
            "answer_file": sc.answer_file,
            "answer": answer,
            "claims": claims,
            "skipped": [{"claim": c.text} for c in res["skipped"]],
            "claim_extraction": res.get("claim_stats", {}),
        })

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "model": cfg.role("judge").model,
        "scenarios": scenarios,
        "summary": {
            "scenarios": len(scenarios),
            "claims": total_claims,
            "labels": counts,
            "partial": partial,
            "overridden": overridden,
            "unparsed": unparsed,
            "cost_usd": round(total_cost, 6),
        },
    }
    report["markdown"] = render_markdown(report)
    return report


def _fmt_quote(q: str, limit: int = 170) -> str:
    q = q.replace("\n", " ")
    return q if len(q) <= limit else q[: limit - 3] + "..."


def render_terminal(report: dict[str, Any]) -> None:
    s = report["summary"]
    typer.secho("policycheck demo — is an AI answer supported by the policy document?",
                bold=True, fg=typer.colors.CYAN)
    typer.echo(f"model={report['model']}  mode={report['mode']}  scenarios={s['scenarios']}  "
               f"claims={s['claims']}")
    for sc in report["scenarios"]:
        typer.echo("")
        typer.echo("=" * 88)
        typer.secho(f"Scenario {sc['index']}/{s['scenarios']}  {sc['title']}",
                    bold=True, fg=typer.colors.CYAN)
        typer.echo(f"document: {sc['doc_id']} — {sc['doc_title']}  ({sc['doc_path']})")
        typer.echo(f"look for: {sc['focus']}")
        typer.echo(f"answer:   {sc['answer']}")
        typer.echo("")
        for cl in sc["claims"]:
            color = LABEL_COLORS.get(cl["verdict"], typer.colors.WHITE)
            head = cl["verdict"].upper()
            if cl["coverage"] == "partial":
                head += " (coverage: partial)"
            if cl["overridden"]:
                head += " [code override]"
            typer.secho(f"  {head}", fg=color, bold=True)
            typer.echo(f"    claim:   [{cl['answer_span'][0]}-{cl['answer_span'][1]}] {cl['claim']}")
            typer.echo(f"    reason:  {cl['reason']}")
            for e in cl["evidence"]:
                typer.echo(
                    f"    cite:    {e['block_id']} {e['char_start']}-{e['char_end']} "
                    f"[{e['annotation']}] {_fmt_quote(e['quote'])!r}"
                )
            for mc in cl.get("missing_conditions", []):
                typer.echo(f"    missing: {mc}")
        for sk in sc.get("skipped", []):
            typer.echo(f"  SKIPPED (not checkable): {sk['claim']}")
    typer.echo("")
    typer.echo("=" * 88)
    labels = "  ".join(f"{k}={s['labels'].get(k, 0)}" for k in LABELS)
    typer.secho(f"SUMMARY  {labels}  partial={s['partial']}  overrides={s['overridden']}  "
                f"unparsed={s['unparsed']}  cost=${s['cost_usd']:.4f}", bold=True)


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    L: list[str] = [
        "# policycheck demo",
        "",
        f"- generated: {report['generated_at']}",
        f"- judge: `{report['model']}` | retrieval mode: `{report['mode']}`",
        f"- scenarios: {s['scenarios']} | claims: {s['claims']} | "
        + " ".join(f"{k}={s['labels'].get(k, 0)}" for k in LABELS),
        f"- partial coverage: {s['partial']} | code overrides: {s['overridden']} | "
        f"unparsed: {s['unparsed']} | cost: ${s['cost_usd']:.4f}",
        "",
    ]
    for sc in report["scenarios"]:
        L += [
            "---",
            "",
            f"## {sc['index']}. {sc['title']}",
            "",
            f"- document: `{sc['doc_id']}` (`{sc['doc_path']}`)",
            f"- look for: {sc['focus']}",
            f"- answer ({sc['answer_file']}): {sc['answer']}",
            "",
        ]
        for cl in sc["claims"]:
            head = cl["verdict"].upper()
            if cl["coverage"] == "partial":
                head += " (coverage: partial)"
            if cl["overridden"]:
                head += " [code override]"
            L.append(f"### {head} — {cl['claim']}")
            L.append("")
            L.append(f"- answer span: `{cl['answer_span'][0]}-{cl['answer_span'][1]}`")
            L.append(f"- reason: {cl['reason']}")
            for e in cl["evidence"]:
                L.append(
                    f"- cite `{e['block_id']}` `{e['char_start']}-{e['char_end']}` "
                    f"[{e['annotation']}] `{_fmt_quote(e['quote'], 240)}`"
                )
            for mc in cl.get("missing_conditions", []):
                L.append(f"- missing condition: {mc}")
            L.append("")
    return "\n".join(L).rstrip() + "\n"


def write_report(report: dict[str, Any], out_json: Path) -> tuple[Path, Path]:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in report.items() if k != "markdown"}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md = out_json.with_suffix(".md")
    out_md.write_text(report["markdown"], encoding="utf-8")
    return out_json, out_md
