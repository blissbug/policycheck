"""policycheck CLI: doctor | ingest | docs | metadata | retrieve | check | demo | eval."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
from typing import Optional

import httpx
import typer

from .config import Config, load_config
from .llm import LLMError
from .pipeline import Pipeline
from .retrieval import Retriever
from .schema import verdict_to_dict
from .store import Store

app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_show_locals=False,
                  help="Claim-level checker: is an AI answer supported by a policy document?")

LABEL_COLORS = {
    "supported": typer.colors.GREEN,
    "contradicted": typer.colors.RED,
    "insufficient": typer.colors.YELLOW,
    "needs_review": typer.colors.MAGENTA,
}


def _cfg(config: Optional[Path]) -> Config:
    return load_config(config_path=config)


def _say(msg: str = "", **kw) -> None:
    typer.echo(msg, **kw)


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------
@app.command()
def doctor(config: Optional[Path] = typer.Option(None, "--config", help="Path to config yaml")):
    """Check environment, API keys, endpoints, and local model availability."""
    cfg = _cfg(config)
    _say(f"python          {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
    _say(f"project root    {cfg.root}")
    _say(f"config          {config or (cfg.root / 'config' / 'default.yaml')}")

    try:
        import torch

        _say(f"torch           {torch.__version__}  cuda={torch.cuda.is_available()}")
    except Exception as e:  # pragma: no cover
        _say(f"torch           MISSING ({e})")

    # LLM backends / roles
    used_backends = {r.backend for r in cfg.llm.roles.values()}
    _say("")
    _say("LLM backends:")
    for name, b in cfg.llm.backends.items():
        mark = "*" if name in used_backends else " "
        line = f" {mark} {name:8s} url={b.base_url}"
        status = ""
        try:
            key = cfg.api_key(name)
            if not key:
                status = f"  KEY MISSING (set {b.api_key_env} in .env)"
            else:
                r = httpx.get(b.base_url.rstrip("/") + "/models",
                              headers={"Authorization": f"Bearer {key}"}, timeout=20.0)
                status = f"  key=present({len(key)} chars)  auth_probe={r.status_code}"
        except Exception as e:
            status = f"  UNREACHABLE ({str(e)[:60]})"
        _say(line + status)

    _say("")
    _say("LLM roles:")
    for role, rc in cfg.llm.roles.items():
        _say(f"   {role:14s} -> {rc.backend}/{rc.model}  effort={rc.reasoning_effort}  max_tokens={rc.max_tokens}")
        if rc.backend not in cfg.llm.backends:
            _say(f"      !! backend '{rc.backend}' is not defined in config")

    # Hugging Face models
    _say("")
    _say("Local models (Hugging Face cache):")
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    hub = hf_home / "hub"
    for label, name in (("embedder", cfg.embeddings.model), ("reranker", cfg.rerank.model)):
        d = hub / ("models--" + name.replace("/", "--"))
        state = "cached" if d.exists() else "not downloaded yet (downloads on first use)"
        _say(f"   {label:10s} {name}  [{state}]")

    # database
    _say("")
    try:
        store = Store(cfg.db_path)
        docs = store.list_documents()
        stats = store.llm_stats()
        _say(f"database        {cfg.db_path}  documents={len(docs)}  llm_calls={stats['n']}  "
             f"cached={stats['cached']}  est_cost=${stats['cost']:.4f}")
        store.close()
    except Exception as e:
        _say(f"database        ERROR {e}")


# ---------------------------------------------------------------------------
# ingest / docs / metadata
# ---------------------------------------------------------------------------
@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Path to .md or .txt policy document"),
    doc_id: Optional[str] = typer.Option(None, "--doc-id"),
    version: Optional[str] = typer.Option(None, "--version"),
    effective: Optional[str] = typer.Option(None, "--effective", help="YYYY-MM-DD"),
    metadata: bool = typer.Option(True, "--metadata/--no-metadata", help="Run LLM metadata extraction"),
    embed: bool = typer.Option(True, "--embed/--no-embed", help="Compute local embeddings"),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """Parse, chunk, index and (optionally) extract metadata from a document."""
    cfg = _cfg(config)
    pipe = Pipeline(cfg)
    try:
        out = pipe.ingest(path, doc_id, version, effective, metadata=metadata, embed=embed)
    except (ValueError, FileNotFoundError) as e:
        _say(f"error: {e}")
        raise typer.Exit(1)
    _say(f"ingested {out['doc_id']}  version={out['version'] or '-'}  effective={out['effective_date'] or '-'}")
    _say(f"  title    {out['title']}")
    _say(f"  blocks   {out['blocks']}   chunks {out['chunks']}   embedded {out['embedded']}   metadata {out['metadata']}")
    if out.get("metadata_stats") and "error" in out["metadata_stats"]:
        _say(f"  metadata extraction failed: {out['metadata_stats']['error']}")
    elif out.get("metadata_stats") and not out["metadata_stats"].get("cached"):
        st = out["metadata_stats"]
        _say(f"  metadata: batches={st.get('batches')} returned={st.get('returned')} dropped(unresolved)={st.get('dropped')}")
    for w in out.get("warnings", []):
        _say(f"  warning: {w}")


@app.command()
def docs(config: Optional[Path] = typer.Option(None, "--config")):
    """List ingested documents."""
    cfg = _cfg(config)
    store = Store(cfg.db_path)
    rows = store.list_documents()
    if not rows:
        _say("no documents ingested yet")
        return
    _say(f"{'doc_id':20s} {'version':10s} {'effective':12s} {'chunks':>6s} {'meta':>5s}  title")
    for r in rows:
        _say(f"{r['doc_id']:20s} {r['version'] or '-':10s} {r['effective_date'] or '-':12s} "
             f"{r['chunks']:6d} {r['metadata']:5d}  {r['title']}")


@app.command()
def metadata(
    doc_id: str = typer.Argument(...),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """Show extracted metadata items with their source spans and scope."""
    cfg = _cfg(config)
    store = Store(cfg.db_path)
    if store.get_document(doc_id) is None:
        _say(f"unknown document: {doc_id}")
        raise typer.Exit(1)
    for m in store.get_metadata(doc_id):
        where = f"applies_to={m.applies_to}" if m.applies_to else "document-wide"
        _say(f"{m.meta_id} [{m.kind}] scope={m.scope} {where} normalized={m.normalized!r}")
        _say(f"    {m.quote!r}  @ {m.block_id}:{m.char_start}-{m.char_end}")


# ---------------------------------------------------------------------------
# retrieve
# ---------------------------------------------------------------------------
@app.command()
def retrieve(
    query: str = typer.Argument(...),
    doc: str = typer.Option(..., "--doc"),
    mode: str = typer.Option("hybrid+rerank", "--mode"),
    show_debug: bool = typer.Option(False, "--debug"),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """Inspect retrieval candidates and the assembled evidence bundle for a query."""
    cfg = _cfg(config)
    store = Store(cfg.db_path)
    ret = Retriever(cfg, store)
    ranked = ret.rank(doc, query, mode)
    chunks = {c.chunk_id: c for c in store.get_chunks(doc)}
    _say(f"mode={mode}  candidates={len(ranked.candidates)}")
    for i, (cid, score) in enumerate(ranked.candidates[: cfg.retrieval.top_n], start=1):
        c = chunks.get(cid)
        _say(f"{i:2d}. {cid}  score={score:.4f}  tokens={c.token_count if c else '?'}  section={c.section_path if c else ''}")
        if c:
            preview = c.text.replace("\n", " ")[:160]
            _say(f"    {preview}")
    if show_debug:
        _say("")
        _say(json.dumps(ranked.debug, indent=2, default=str)[:3000])
    bundle = ret.retrieve_bundle(doc, query, mode)
    _say("")
    _say(f"bundle spans={len(bundle.spans)} metadata={len(bundle.metadata)}")
    for s in bundle.spans:
        tag = f"[{s.span_id}] {s.kind}/{s.annotation} @{s.block_id}"
        _say(f"  {tag}: {s.quote.replace(chr(10), ' ')[:120]}")


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------
@app.command()
def check(
    doc_id: str = typer.Option(..., "--doc"),
    answer_file: Optional[Path] = typer.Option(None, "--answer-file"),
    answer: Optional[str] = typer.Option(None, "--answer", help="Inline answer text"),
    mode: str = typer.Option("hybrid+rerank", "--mode"),
    output: Optional[Path] = typer.Option(None, "--out", help="Write JSON result to this file"),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """Split an answer into claims and judge each against the document."""
    cfg = _cfg(config)
    if answer_file is None and answer is None:
        _say("provide --answer-file or --answer")
        raise typer.Exit(2)
    text = answer if answer is not None else answer_file.read_text(encoding="utf-8")  # type: ignore[union-attr]
    store = Store(cfg.db_path)
    if store.get_document(doc_id) is None:
        _say(f"unknown document: {doc_id} (run `policycheck ingest {doc_id}` first)")
        raise typer.Exit(1)
    pipe = Pipeline(cfg, store=store)
    res = pipe.run_check(doc_id, text, mode=mode)

    payload = {
        "run_id": res["run_id"], "doc_id": doc_id, "doc_version": res["doc_version"],
        "doc_effective_date": res["doc_effective_date"], "retrieval_mode": mode,
        "answer_id": res["answer_id"],
        "claims": [verdict_to_dict(v) for v in res["verdicts"]],
        "skipped": [{"claim": c.text, "reason": "not checkable"} for c in res["skipped"]],
        "claim_extraction": res["claim_stats"],
    }
    for v in res["verdicts"]:
        color = LABEL_COLORS.get(v.label, typer.colors.WHITE)
        head = f"{v.label.upper()}"
        if v.coverage == "partial":
            head += " (partial)"
        if v.overridden:
            head += " [code override]"
        typer.secho(f"\n{head}", fg=color, bold=True)
        _say(f"  claim   {v.claim_text}")
        _say(f"  reason  {v.reason}")
        for e in v.evidence:
            q = e.quote.replace("\n", " ")
            if len(q) > 180:
                q = q[:177] + "..."
            _say(f"  cite    {e.block_id} {e.char_start}-{e.char_end} [{e.annotation}] {q!r}")
        for mc in v.missing_conditions:
            _say(f"  missing {mc}")
    for s in res["skipped"]:
        _say(f"\nSKIPPED (not checkable): {s.text}")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        _say(f"\nwrote {output}")


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------
@app.command()
def demo(
    mode: str = typer.Option("hybrid+rerank", "--mode", help="Retrieval mode"),
    out: Optional[Path] = typer.Option(None, "--out", help="Report JSON path (default reports/demo.json)"),
    replay: bool = typer.Option(False, "--replay", help="Display the saved demo snapshot; make no API calls"),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """Run the curated end-to-end demo: five documents, clear verdicts, citations."""
    from .demo import render_terminal, run_demo, write_report

    cfg = _cfg(config)
    if replay:
        snapshot = cfg.root / cfg.paths.reports_dir / "demo_snapshot.json"
        if not snapshot.exists():
            _say(f"demo snapshot not found: {snapshot}")
            raise typer.Exit(1)
        report = json.loads(snapshot.read_text(encoding="utf-8"))
        _say("SAVED SNAPSHOT — replaying previous results; no live checks or API calls.")
        _say("Claim extraction used the sentence-splitting fallback; verdicts were retrieved from the Gemini cache.")
        render_terminal(report)
        return
    report = run_demo(cfg, mode=mode)
    render_terminal(report)
    out_path = out or (cfg.root / cfg.paths.reports_dir / "demo.json")
    out_path = out_path if out_path.is_absolute() else cfg.root / out_path
    json_path, md_path = write_report(report, out_path)
    _say("")
    _say(f"wrote {json_path}")
    _say(f"wrote {md_path}")


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------
@app.command("eval")
def eval_cmd(
    gold: Path = typer.Option(Path("data/eval/gold.jsonl"), "--gold"),
    configs: str = typer.Option("bm25,dense,hybrid,hybrid+rerank,oracle,full_context", "--configs"),
    out: Optional[Path] = typer.Option(None, "--out", help="Report JSON path"),
    limit: Optional[int] = typer.Option(None, "--limit", help="Only first N cases"),
    concurrency: Optional[int] = typer.Option(None, "--concurrency"),
    stability: int = typer.Option(0, "--stability", help="Repeat N times on a subset to measure flip rate"),
    stability_subset: int = typer.Option(6, "--stability-subset", help="Number of claims for the stability check"),
    config: Optional[Path] = typer.Option(None, "--config"),
):
    """Run retrieval + verdict evaluation against a gold set."""
    from .evaluate import run_evaluation

    cfg = _cfg(config)
    gold_path = gold if gold.is_absolute() else cfg.root / gold
    conf_list = [c.strip() for c in configs.split(",") if c.strip()]
    report = run_evaluation(
        cfg, gold_path, conf_list, limit=limit, concurrency=concurrency,
        stability=stability, stability_subset=stability_subset,
    )
    out_path = out or (cfg.root / cfg.paths.reports_dir / "eval_report.json")
    out_path = out_path if out_path.is_absolute() else cfg.root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(report["markdown"], encoding="utf-8")
    _say(report["summary_text"])
    _say("")
    _say(f"wrote {out_path}")
    _say(f"wrote {md_path}")


if __name__ == "__main__":
    app()
