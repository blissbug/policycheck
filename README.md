# policycheck

Check an AI-generated answer against a reference document, one claim at a time.
Each result includes a verdict, a short reason, the original answer span, and
exact source quotations with character offsets.

## Quick start

Requires Python 3.10+, a [Gemini API key](https://aistudio.google.com/apikey)
and available API quota/credits. Windows PowerShell:

```powershell
git clone https://github.com/blissbug/policycheck.git
cd policycheck
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
policycheck demo
```

On macOS/Linux:

```bash
git clone https://github.com/blissbug/policycheck.git
cd policycheck
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
policycheck demo
```

Keep `.env` private. If PowerShell blocks activation, use
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry.
The first run downloads local Hugging Face embedding and reranking models,
ingests the sample documents, and makes paid Gemini calls. Run commands from
the repository root. `policycheck doctor` checks authentication and local
models, but a successful authentication probe does not guarantee generation
quota or credits.

## Record the demo

```powershell
policycheck docs
policycheck demo
```

On a fresh checkout, run `policycheck demo` once first to ingest the documents.
The demo displays five scenarios, four verdict types, partial coverage, and
the population example where both a table row and its unit note are cited.
It writes `reports/demo.json` and `reports/demo.md`. Responses may be cached:
use a new answer to demonstrate a fresh API call.

In the recorded live run, extraction returned 22 of the 23 sentences in the
five answers: it omitted the standalone leave carryover sentence. The other
carryover claim still demonstrates the contradiction. This is a reminder to
review the original answer for claims that were not extracted.

For an offline recording, `policycheck demo --replay` displays the included
saved snapshot without live checks or API calls. In that snapshot, claim
extraction used the sentence-splitting fallback and verdicts came from cached
Gemini responses.

## Check an answer

```powershell
policycheck ingest data/docs/returns_policy.md --doc-id returns_policy
policycheck docs
policycheck check --doc returns_policy --answer "Electronics can be returned within 30 days." --out reports/check.json
```

Use `--answer-file path/to/answer.txt` instead of `--answer` for longer
answers. Input documents currently support Markdown and plain text; PDF,
DOCX and OCR are not implemented.

### Verdicts

* **supported**: the cited evidence supports the claim.
* **contradicted**: the cited evidence conflicts with the claim.
* **insufficient**: the available evidence does not establish it.
* **needs_review**: evidence is ambiguous or conflicting, or the judge failed.

For supported claims, `coverage: partial` and `missing_conditions` highlight
qualifications omitted from the answer. A failed judge call is flagged as
`unparsed`; it must not be treated as a substantive policy judgment.
Character offsets identify slices of the stored document text and original
answer, not PDF page coordinates.

## Corpus and evaluation

The sample corpus contains five documents: returns, population, leave,
expenses and data retention. The hand-labeled gold set in
`data/eval/gold.jsonl` has 47 cases and 101 claims, including thresholds,
exceptions, unit conversions, transitional dates, conflicting statements
and missing conditions.

```powershell
policycheck eval --out reports/eval_report.json --concurrency 4
policycheck eval --configs hybrid+rerank --stability 3 --stability-subset 6 --out reports/stability_report.json
```

The evaluation compares BM25, dense, hybrid and hybrid with reranking using
evidence recall, verdict accuracy and false-supported rate, plus oracle and
full-document-context ablations. Judge evaluation uses the gold claim text;
claim-extraction precision and recall are reported separately.

**Evaluation status:** `reports/eval_report.json` and `.md` are an incomplete
historical run, not a valid full comparison of the current code. The Gemini
account hit its spending cap and then depleted credits; hybrid and
full-context have many failed calls. BM25 and hybrid+rerank completed judging
before the later deterministic-check changes, so their numbers are also
stale. Re-run the full evaluation after funding the account; the stability
run has not yet been completed. Avoid interpreting failed calls as model
accuracy. Evaluation incurs API costs.

## How it works

1. Parse and index the document, retaining exact text spans and extracting
   document-level metadata such as units and conditions.
2. Split the answer into anchored claims. A sentence-based fallback is used
   if claim extraction fails.
3. Retrieve evidence using BM25 and local dense embeddings, optionally
   reranking candidates; include relevant context and metadata.
4. Gemini judges each claim against the evidence. Code validates citations and
   can downgrade unsupported citations or suspicious numeric, date and
   polarity results; it never upgrades a verdict to supported.

Gemini (`gemini-3.8-flash`) handles metadata, claims and judging. Dense
retrieval uses `BAAI/bge-small-en-v1.5`; reranking uses
`cross-encoder/ms-marco-MiniLM-L-6-v2`. SQLite stores documents, the search
index, embeddings, cached model responses and call accounting. Configuration
is in `config/default.yaml`.

This is a demonstration, not a substitute for policy review. Retrieval can
miss relevant text, LLM verdicts and deterministic checks can be wrong, and
the small hand-written evaluation set does not establish production
reliability. Review cited evidence and unresolved cases.

## Tests

```powershell
python -m pytest
```

Tests run without live model calls. `data/docs/` contains the policies,
`data/answers/` the demo answers, `src/policycheck/` the implementation,
and `reports/` generated or saved outputs.
