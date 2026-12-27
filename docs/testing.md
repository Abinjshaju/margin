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

`tests/fixtures/retrieval_golden.json` records the pre-refactor baseline for 12
fixed chunks and six questions, with document filters and reranking both on and
off. Tests pass `RetrievalConfig.baseline()` explicitly and compare full items,
including order and scores. `tests/fixtures/make_retrieval_golden.py` regenerates
that fixture through the public `retrieve_context` using fake vectors and a fake
ranker. Its public-wrapper path works with the original `47239e4` implementation
and the current layout; explicit-config golden tests exercise `search` directly.
It can be copied to an old checkout to verify provenance. Changes to the golden file need
review; regenerating it is not evidence that a retrieval behavior change is safe.

Reranker failure tests cover unchanged fallback order, one warning per failure,
all three status values and SSE event order. Frontend API tests exercise the
public stream parser with fragmented input and verify that the new retrieval
event leaves citation and text callbacks unchanged.

## Pinned public dataset and document metrics

From the repository root, with the `evals` dependency group available:

```bash
python -m evals prepare
python -m evals prepare --data-dir /path/to/dataset
```

Preparation uses EnterpriseRAG-Bench revision
`69916e31c68aa5963c00248fd7f0bc12d04fd235`. The default folder is
`data/evals/enterprise-rag-bench/<revision>/`. Put the pinned files there as
`questions.parquet` and `documents.parquet` to avoid downloads. Existing files
must match their recorded sizes and SHA-256 hashes; missing files download over
HTTPS to `.part` files and are renamed only after verification. Corrupt files
are refused.

With seed `20261227`, preparation retains all expected documents and fills to
20,000 using the corpus's source shares and largest-remainder quotas. Expected
documents can exceed a quota; the excess is removed proportionally from other
sources without dropping their expected documents. Ties use sorted source names.
Sorted IDs receive seeded random priorities. Two batched document passes read
IDs/sources, then text, retaining only the selected text in memory. Empty text
is excluded from filler, while expected documents remain mandatory. A source
without enough nonempty filler fails clearly rather than producing a short sample.

Outputs are ignored `sample.jsonl` in the data folder, and reviewable
`evals/sample_ids.txt` plus `evals/manifest.json` in the repository. The manifest
records source file hashes, seed, counts, selected-ID hash and split IDs, without
machine paths or timestamps. Repeating preparation produces identical bytes.
If recorded artifacts differ, preparation fails before replacing outputs; use
`python -m evals prepare --update` only when intentionally updating them.

The 500 questions split 40%/60% within each type: 200 tuning and 300 held out,
with no overlap. Load them through `evals.dataset.load_questions(data_dir, split)`
(`tuning` or `heldout`) and documents through `iter_documents(data_dir)`.
Question and document records are frozen. Document text combines the title and
content with a blank line, omitting empty parts and preserving nonempty text.

`evals.metrics` provides document Recall@k, MRR@k and binary nDCG@k. Ranked IDs
must be unique; callers collapse chunks from one document to its best rank.
Questions with no expected documents are excluded from search scores (470 of
the 500 questions are scorable); metrics reject empty expected sets. The paired
bootstrap reports mean(after − before) and a 95% percentile interval using
10,000 question resamples by default. An interval including zero provides no
clear evidence of improvement. These functions make no model calls.

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy margin evals
.venv/bin/python -m pytest tests/evals tests/test_core_behaviors.py tests/test_security_boundaries.py -q
```

Tests create tiny local Parquet files and mock file acquisition. Do not compare
this 20,000-document sample with the full-corpus leaderboard. Preparation creates
the real manifest and ID list; they are not invented or populated from test data.

## Live RAG benchmark

```bash
uv run pytest tests/test_rag_benchmark.py
```

This suite:

- Uses the tracked, fictional Arbor Dynamics PDF fixture.
- Uploads and embeds the document.
- Calls OpenAI for embeddings and answer generation.
- Initializes FlashRank.
- Writes to local Chroma data.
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
- Clear or isolate Chroma state when comparing ingestion strategies.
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
- Browser end-to-end upload, stream, citation click, and highlight.
- Adversarial documents containing prompt-injection instructions.
- Retrieval latency and burst-concurrency measurements.
