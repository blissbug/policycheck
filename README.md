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

### Results

Run on 2026-12-21 with Gemini `gemini-3.8-flash`, on 47 cases and 101 gold
claims. Claim extraction matched **101/101** gold claims (recall **1.000**,
precision **0.981**, 103 predicted claims). Verdict evaluation judges the gold
claim text, not the extracted claims, so it is not end-to-end accuracy.

| Configuration | Evidence R@3 | R@5 | R@8 | Citation recall | Verdict accuracy | Macro F1 | False supported | Failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.969 | 0.969 | 0.980 | 0.995 | 1.000 | 1.000 | 0/39 | 0 |
| Dense | 0.944 | 0.954 | 0.975 | 0.990 | 1.000 | 1.000 | 0/39 | 0 |
| Hybrid | 0.969 | 0.969 | 0.969 | 0.995 | 1.000 | 1.000 | 0/39 | 0 |
| Hybrid + rerank | 0.944 | 0.964 | 1.000 | 0.995 | 0.990 | 0.994 | 0/39 | 0 |
| Oracle evidence | — | — | — | 0.995 | 1.000 | 1.000 | 0/39 | 0 |
| Full-document context | — | — | — | 0.949 | 0.950* | 0.849* | 0/39* | **5** |

\* Full-context calls hit HTTP 429 spending-cap limits. Failed calls are
reported as `needs_review` and counted in these metrics; this row is **not a
valid model-quality comparison**. Its false-supported count is also incomplete
because failed calls could not produce a supported verdict.

Evidence recall measures the fraction of gold evidence blocks present in
ranked chunks; citation recall measures gold evidence blocks actually cited.
False-supported is the number of non-supported gold claims labeled
supported. Coverage match rates across all claims were 0.822–0.871 across the
complete configurations. The reranked run incorrectly marked one supported
personal-card claim as contradicted. This small, hand-written dataset is not
proof of general performance. The run reused cached successful responses;
reported per-run cost excludes previous cached calls. Evaluation incurs API
costs and failed calls should not be interpreted as policy judgments.

The stability run was inconclusive: all six selected claims had at least one
failed repeat after the API project exceeded its monthly spending cap. The old
report counted these failures as verdict flips; they are not evidence of model
instability. The evaluator now excludes incomplete claims from flip rates.
Increase the project spending cap and rerun to measure stability.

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
