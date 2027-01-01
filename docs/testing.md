# Testing and evaluation

Margin has two distinct test classes. Know which one you are running.

## Fast boundary tests

```bash
uv run pytest tests/test_security_boundaries.py tests/test_core_behaviors.py
```

These tests do not intentionally call OpenAI. They verify input boundaries, local CORS defaults, PDF validation, bounded chunking, evidence snippets, package layout, storage paths, and proxy headroom.

Frontend regression tests verify that PDF-controlled text cannot inject markup into the preview:

```bash
cd frontend
npm test
```

Add fast tests for deterministic validation, parsing, fusion helpers, and protocol behavior whenever possible.

The deterministic search regression suite is also local and makes no model calls:

```bash
.venv/bin/python -m pytest tests/test_reranker_failure.py tests/test_retrieval_steps.py tests/test_providers.py tests/test_security_boundaries.py tests/test_core_behaviors.py -q
```

Reranker failure tests cover unchanged fallback order, one warning per failure,
all three status values and SSE event order. Frontend API tests exercise the
public stream parser with fragmented input and verify that the new retrieval
event leaves citation and text callbacks unchanged.

`tests/test_chunking.py` uses a small offline WordPiece tokenizer to check token
caps, exact Unicode slices, paragraph overlap, repeated table headers and the
reranker's question budget. It requires no cached model or downloads. Run it with
`.venv/bin/python -m pytest tests/test_chunking.py -q`. The original pipeline (`RetrievalConfig.baseline()`) uses `chars-4000`; token options are available but did not improve answers in our tests (see `docs/evaluation/stage-1.md`). The app's default (`RetrievalConfig.app_default()`) has since changed to search in steps with the text around each match (`steps=True`, `expand=True`), and its public held-out test has not run yet.

## Pinned public dataset and document metrics

```bash
uv sync --frozen --group evals
.venv/bin/python -m evals prepare
.venv/bin/python -m evals prepare --data-dir /path/to/dataset
.venv/bin/python -m pytest tests/evals -q
```

EnterpriseRAG-Bench revision: `69916e31c68aa5963c00248fd7f0bc12d04fd235`.
Default folder: `data/evals/enterprise-rag-bench/<revision>/`; inputs are size/hash verified.
Outputs: `sample.jsonl` in that folder, `evals/sample_ids.txt` and `evals/manifest.json`.
Changed recorded artifacts require `--update`.

The seed is `20261227`; the 20,000-document sample retains all expected IDs and
fills source quotas by largest remainder. The split is 200 tuning / 300 held out,
balanced 40%/60% within each question type; 470 questions have expected documents.
Repeated filler IDs are excluded from sampling and source shares. Expected repeats
count once: rows sort by (title, content), then nonempty row texts join with a blank
line. Mixed-source expected repeats raise an error; the manifest lists all repeated IDs.

Recall@k is the fraction of expected documents found in the first k results.
MRR@k is the reciprocal rank of the first expected document, or zero if absent.
Binary nDCG@k discounts expected-document hits by rank and normalizes against ideal order.
Metrics require unique ranked IDs and nonempty expected sets. Paired bootstrap returns
mean(after − before) and a 95% percentile interval from 10,000 question resamples.
This sample is easier than the full corpus; do not compare its scores with the public leaderboard.

## Retrieval runner

Runs search the engine users get: documents go through the import job into Postgres and
Qdrant, in a library named `benchmark-<fingerprint>` after the commit, model, passage
settings and sample. Use a separate, empty database, never the one with your documents:

```bash
export MARGIN_EVAL_DATABASE_URL=postgresql://margin:margin@localhost:5432/margin_eval
export MARGIN_EVAL_QDRANT_URL=http://localhost:6333
```

The Stage 1 results were made with an earlier engine (Chroma and an in-memory BM25 index).
To repeat them, check out the `stage-1` tag; the committed summaries still
regenerate the reports here.

Prerequisites: `uv sync --frozen --group evals` for PyArrow, `ollama pull nomic-embed-text` for local embeddings, `ollama create margin-gemma4 -f evals/Modelfile` (after pulling `gemma4`) for held-out answers, and `MARGIN_JUDGE_BASE_URL` / `MARGIN_JUDGE_API_KEY` / `MARGIN_JUDGE_MODEL` for `evals judge`.

```bash
.venv/bin/python -m evals run --smoke
export MARGIN_EMBEDDING_BASE_URL=http://localhost:11434/v1
export MARGIN_EMBEDDING_MODEL=nomic-embed-text
.venv/bin/python -m evals run --split tuning --variant baseline
.venv/bin/python -m evals run --split tuning --variant tokens384 --chunking tokens-384
.venv/bin/python -m evals run --split heldout --variant baseline --setups all
.venv/bin/python -m evals run --split tuning --variant stage2 --setups hybrid-rerank
.venv/bin/python -m evals gate stage2
.venv/bin/python -m evals run --split tuning --variant timing --setups hybrid-rerank --limit-documents 500 --limit-questions 30
export MARGIN_CHAT_BASE_URL=http://localhost:11434/v1
export MARGIN_CHAT_MODEL=margin-gemma4
.venv/bin/python -m evals answers --variant baseline
.venv/bin/python -m evals answers --variant final --chunking tokens-384 --passages 12 --split heldout
.venv/bin/python -m evals judge --before baseline --after final
.venv/bin/python -m evals label --before baseline --after final
.venv/bin/python -m evals agreement --before baseline --after final
.venv/bin/python -m evals compare --before baseline --after final --split heldout
.venv/bin/python -m evals report
```

The earlier five-passage `final` run is already saved as `evals/results/first-build/final-answers.json`. Don't rerun it in this checkout: complete runs always write to `evals/results/`, whatever `--data-dir` says, so it would replace the published twelve-passage summary.

For the final Stage 1b held-out comparison on 100 unused held-out questions (`--questions unused`, `--split heldout` only), run both the original pipeline and the Stage 1b default on the same unused subset:

```bash
.venv/bin/python -m evals answers --variant stage1b-before --questions unused
.venv/bin/python -m evals answers --variant stage1b-after --questions unused --expand --steps --passages 8
```

Some question types run out after the first 100-question selection, so the question-type mix differs from Stage 1 and the Stage 1 `54.5%` score is not comparable. No result is claimed here until those runs and public grades complete.

- `evals answers`: selects 100 type-balanced questions (default `--split heldout`, or `--split tuning` for tuning checks; tuning outputs write `<variant>-tuning-answers.json`), runs `hybrid-rerank` (`--passages N`, default `5`, allowed `1`–`25`, after collecting 25 candidates and reranking) for all questions before loading `MARGIN_CHAT_*`, checks the 16,384-token context limit and `finish_reason`, logs raw answers/citations under `data/`, and writes `evals/results/<variant>-answers.json` (with `mean_passage_chars`) without document text. `normalized`-only (`chars-4000`, `normalized`) was answered on tuning questions only and never answered on held-out questions.
- `evals judge`: accepts held-out answers only, grades both variants in blinded seeded order under free-tier limits (`10 RPM`, `100 RPD`, `8,000 TPM`, `200,000 TPD`), pauses cleanly at daily caps, and writes `evals/results/<before>-vs-<after>-grades.json`.
- `evals label`: accepts held-out answers only and exports 50 stratified rows to `labels.csv` (formula-escaped, without variant or judge grade).
- `evals agreement`: scores human-judge agreement and Cohen's kappa.
- `evals compare`: computes paired 95% bootstrap intervals from two finished search logs into `evals/results/<before>-vs-<after>-<split>.json`.
- `evals gate stage2`: decides whether the current engine may replace the Stage 1 one. On the 188 scored tuning questions, average Recall@5 and Recall@25 with `hybrid-rerank` may each drop by at most 0.01 from `baseline-tuning.json`. It refuses partial runs and runs that differ in sample, model, passages or setup, writes `evals/results/stage2-gate.json`, and exits with 1 on a fail. The committed run passed.
- `evals report`: reads `evals/results/` (the second index build, `baseline-answers.json`, and the tuning answer summaries `baseline-tuning-answers.json`, `normalized-tuning-answers.json`, and `tokens384-normalized-p12-tuning-answers.json`) alongside `evals/results/first-build/` (the first index build, including the 5-passage `final-answers.json` and `baseline-cached-tuning.json`), and generates `docs/evaluation/stage-1.md` and `docs/evaluation/stage-1.json` from committed summaries. When `stage1b-before-answers.json`, `stage1b-after-answers.json`, and `stage1b-before-vs-stage1b-after-grades.json` are all present in `evals/results/`, it also generates `docs/evaluation/stage-1b.md` and `docs/evaluation/stage-1b.json` (otherwise it skips Stage 1b with a one-line notice).

Real runs require clean tracked files, prepared data and machine chip/memory
information. The default `--max-cost 0` refuses paid hosts. Local addresses and Groq's free tier
are allowed; list your own machines, such as a Tailscale address, in `MARGIN_FREE_MODEL_HOSTS`
(separated by commas). `--data-dir` selects
the prepared folder. Setups are `keyword`, `dense`, `hybrid`, `hybrid-rerank`;
each requests 25 chunks, then collapses repeated chunks from the same document to
its earliest occurrence to score unique documents at their best rank.
`passage_recall@5` also records the share of expected documents in the first 5
raw passages (repeats included), and `passage_document_ids` records raw passage order.
Questions without expected documents are counted and skipped for quality scores.

SQLite caches document/query embeddings by model, kind and text under
`<data-dir>/providers/<provider-fingerprint-prefix>/embeddings.sqlite3`.
An interrupted import continues where it stopped, and a run starts only when the number of
passages cut, stored and searchable is the same.
Raw JSONL under the data folder resumes only with the same fingerprint; a changed
commit, model, sample or settings requires another variant. Reranker failures
invalidate the run. Token counts include the Nomic prefix without truncation or
padding and include two special tokens; the summary counts chunks over 2,048
embedding tokens. `--chunking` defaults to `chars-4000` and also accepts
`tokens-256` and `tokens-384`. It applies to every setup, selects a
separate library, and is recorded in settings and fingerprints. Tokenizer
initialization failures invalidate real runs rather than using the app fallback.
Python
callers use `run(RunOptions(...))` from `evals.search.runner` and `evals.options`;
immutable options are shared with index building and execution.

On Stage 1's tuning questions,
`tokens-384 + normalized` achieved the highest full-search `nDCG@10` while keeping
`Recall@5` above baseline (though its 95% confidence interval includes zero), but
the options did not improve answers in our tests, so at the end of Stage 1 the
original pipeline (`RetrievalConfig.baseline()`) remained the default; results
are reported in the [Stage 1 evaluation report](evaluation/stage-1.md). The
app's default has since changed to search in steps with the text around each
match, and its public held-out test has not run yet.

Quality comparisons reuse candidate searches only within each question. Speed
uses fresh query embeddings and an unwrapped hybrid-rerank index: one warm-up,
then the first 30 split questions, with P50/P95 per stage. Complete full runs
write `evals/results/<variant>-<split>.json`; any limit marks a run partial and
keeps its summary under the data folder. Smoke uses invented data and fake models
in a temporary folder and publishes no benchmark summary. CI runs the offline
tests, smoke and frontend checks without secrets.

## Live RAG benchmark

```bash
docker compose exec api margin library create benchmark
docker compose exec api margin key create benchmark --write
export MARGIN_BENCHMARK_KEY=<the printed key>
export MARGIN_BENCHMARK_URL=http://localhost:8000   # the default
uv run --group evals pytest tests/test_rag_benchmark.py
```

This suite:

- Talks to a running Margin through its public API.
- Uses the tracked, fictional Arbor Dynamics PDF fixture.
- Uploads and embeds the document.
- Calls OpenAI for embeddings and answer generation.
- Initializes FlashRank.
- Adds one document to the key's library on every run.
- Spends API credits and requires network access.

The seven cases cover:

| Level | Capability |
| --- | --- |
| 1 | Direct semantic fact retrieval |
| 2 | Table and numeric extraction |
| 3 | Multi-fact synthesis across context |
| 4 | Dense technical summarization |

Assertions check facts and cited pages. They do not prove universal RAG quality, citation entailment, security, or production readiness.

## Human-readable scorecard

```bash
uv run python eval_benchmark.py
```

This runs the same conceptual cases and prints matched facts, cited pages, and an aggregate score.

Regenerate the Apache-2.0-licensed fixture after editing its source:

```bash
uv run python scripts/generate_synthetic_fixture.py
```

For optional experimentation with Tesla's Q1 2026 shareholder update, download it directly from Tesla rather than redistributing it in this repository:

```bash
./scripts/download-tesla-benchmark.sh
```

The downloaded document is written under ignored `data/` storage, remains Tesla's material, and is not covered by Margin's license. The automated benchmark intentionally does not depend on it.

## Reproducibility rules

- Record `OPENAI_EMBEDDING_MODEL` and `OPENAI_CHAT_MODEL` with results.
- Model behavior may change even under the same model alias.
- Use a new library when comparing ingestion strategies.
- Do not compare reranker scores to dense cosine scores as if they share a scale.
- Run a baseline and candidate with the same document, questions, models, and `k`.
- Treat one PDF as a regression fixture, not a representative evaluation corpus.

## Recommended next tests

- Unit tests for RRF ordering and deduplication.
- SSE parsing across arbitrarily fragmented byte chunks.
- Citation number-to-metadata consistency.
- Upload size boundary at exactly 25 MB and 25 MB plus one byte.
- Corrupted and encrypted PDFs.
- Docker volume persistence after recreation.
- End to end in a real browser against a running stack. `frontend/src/components/LibrarySession.test.tsx` covers the same steps with a fake server and without PDF.js; highlights in a real PDF are checked by hand.
- Adversarial documents containing prompt-injection instructions.
- Retrieval latency and burst-concurrency measurements.
