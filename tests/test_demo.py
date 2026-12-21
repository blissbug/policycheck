from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from policycheck.cli import app
from policycheck.demo import SCENARIOS, render_markdown, write_report

ROOT = Path(__file__).resolve().parents[1]


def test_demo_scenarios_exist_and_cover_documents():
    doc_ids = set()
    for sc in SCENARIOS:
        assert (ROOT / sc.doc_path).exists(), sc.doc_path
        assert (ROOT / sc.answer_file).exists(), sc.answer_file
        assert (ROOT / sc.answer_file).read_text(encoding="utf-8").strip()
        assert sc.focus
        doc_ids.add(sc.doc_id)
    assert doc_ids == {"population_notes", "returns_policy", "leave_policy",
                       "expense_policy", "data_retention_policy"}


def test_demo_report_writes_json_and_markdown(tmp_path):
    report = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "mode": "hybrid+rerank",
        "model": "gemini-3.8-flash",
        "scenarios": [{
            "index": 1, "slug": "x", "title": "Scenario X", "focus": "checks",
            "doc_id": "doc", "doc_title": "Doc", "doc_path": "doc.md",
            "answer_file": "a.txt", "answer": "A claim.",
            "claims": [{
                "claim": "A claim.", "verdict": "supported", "coverage": "complete",
                "reason": "because [1]", "answer_span": [0, 7], "overridden": False,
                "evidence": [{"block_id": "doc-b000", "char_start": 0, "char_end": 7,
                              "quote": "A claim.", "annotation": "chunk"}],
                "missing_conditions": [],
            }],
            "skipped": [], "claim_extraction": {},
        }],
        "summary": {"scenarios": 1, "claims": 1, "labels": {"supported": 1},
                    "partial": 0, "overridden": 0, "unparsed": 0, "cost_usd": 0.0},
    }
    report["markdown"] = render_markdown(report)
    assert "SUPPORTED" in report["markdown"] and "A claim." in report["markdown"]
    jp, mp = write_report(report, tmp_path / "demo.json")
    payload = json.loads(jp.read_text(encoding="utf-8"))
    assert payload["summary"]["claims"] == 1 and "markdown" not in payload
    assert "policycheck demo" in mp.read_text(encoding="utf-8")


def test_demo_replay_does_not_run_live_pipeline(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("replay must not run the live pipeline")

    monkeypatch.setattr("policycheck.demo.run_demo", fail_if_called)
    result = CliRunner().invoke(app, ["demo", "--replay"])
    assert result.exit_code == 0, result.output
    assert "SAVED SNAPSHOT" in result.output
    assert "sentence-splitting fallback" in result.output
    assert "SUPPORTED" in result.output
