# AI agent guide for Margin

## Mission

Margin is a self-hosted, citation-first question-answering engine for PDF, text and Markdown files. Preserve its core promise: generated claims must be traceable to visible document evidence.

## Read before changing code

1. `README.md`
2. `docs/architecture.md`
3. `docs/retrieval-pipeline.md` for RAG work
4. `docs/security.md` for uploads, API, Docker, or data handling
5. `docs/testing.md` before running paid or model-dependent tests

## Repository boundaries

- `margin/`: FastAPI and RAG implementation.
- `margin/api/`: HTTP routes, key checks, error bodies, upload parsing and concurrency limits.
- `margin/startup.py`: the one place that opens the Engine (Postgres, migrations, Qdrant).
- `margin/imports/`, `margin/worker/`, `margin/storage/`: upload acceptance, background import and deletion, and Postgres and file storage.
- `tests/test_api_contract.py`, `tests/integration/test_api_*.py`, `test_isolation.py`: API rules without and with the test databases; every new route must be added to `test_isolation.py`.
- `margin/services/providers.py`: model settings, clients and embeddings.
- `evals/search/library.py`: the benchmark as a library of the real engine; `store.py` holds the offline stand-in; `evals/live.py` asks a running Margin over its API.
- `margin/reading/pdf.py`: page-preserving pypdfium2 PDF extraction with line-end word joins, ligature normalisation, and Markdown tables.
- `margin/services/chunking.py`: `chunk_text` character baseline and token options; app defaults to `chars-4000` via `RetrievalConfig.app_default()`.
- `margin/services/tokens.py`, `ranker.py`: cloned untruncated tokenizer and shared FlashRank lifecycle.
- `tests/test_chunking.py`: offline token limits, Unicode, tables and reranking budgets.
- `margin/services/search/`: configuration, Qdrant index, keyword weights, fusion, reranking and pipeline; `rebuild.py` and `index_check.py` rebuild and check the Qdrant collection.
- `docker-compose.yml`, `tests/test_compose.py`: the five services, their memory limits and published ports; `scripts/measure_stack.py` loads a running stack.
- `margin/cli/`: the `margin` command; `margin/imports/bulk.py` holds the folder import.
- `margin/services/retrieval.py`: `retrieve` returns search results for the answers route.
- `margin/services/records.py`: typed page, candidate and citation contracts.
- `frontend/`: independent React application; communicate through `frontend/src/api.ts`. `library.ts` and `scope.ts` hold the document list and search filter rules; `hooks/` hold state, `components/` only render.
- `evals/`: pinned dataset preparation, document metrics, resumable search runner, answer generation and offline smoke.
- `evals/answers/generation.py`, `evals/grading/judge.py`, `evals/grading/labels.py`, `evals/Modelfile`: two-phase held-out answer generation, blinded rate-limited judging, human-agreement labels, and 16K-context Ollama model definition.
- `evals/search/compare.py`, `evals/report/{pricing,expected_files,inputs,schemas,build}.py`: paired run comparison, named price table, Pydantic summary validation, and deterministic `docs/evaluation/stage-1.{md,json}` report generation; `evals/report/stage2.py` holds the fixed Stage 2 pass or fail rule.
- `evals/options.py`: frozen `RunOptions` shared by CLI, runner, index building and execution.
- `evals/results/`: second-build summaries, `baseline-answers.json`, and tuning answers; `evals/results/first-build/`: first-build summaries including the 5-passage `final-answers.json` and `baseline-cached-tuning.json`. Raw logs, embeddings and indexes stay in ignored data folders.
- `.github/workflows/checks.yml`: offline backend, smoke and frontend checks.
- `tests/evals/`: offline Parquet fixture, sampling, verification and metric regressions.
- `tests/test_security_boundaries.py`: fast local boundary tests.
- `tests/test_core_behaviors.py`: deterministic ingestion, citation, packaging, and configuration regressions.
- `tests/test_providers.py`, `tests/test_retrieval_steps.py`: offline provider and search regressions.
- `tests/test_reranker_failure.py`: reranker fallback, warnings and API/SSE status regressions.
- `tests/test_rag_benchmark.py`: live benchmark against a running Margin; it spends API credits.
- `data/`, `.env`, and `private-docs/`: local and intentionally ignored.

- `clients/python/`: `margin_client`, a separate package with its own lock file and tests: the HTTP client, streamed answers and the MCP server. It uses only the public API and must never import `margin/`.

Evaluation code may import `margin/`; application code must never import `evals/`.

Do not move frontend rendering or state into FastAPI. Do not serve the React source from Python. Nginx is the production-like same-origin boundary in Docker.

## Non-negotiable behavior

- Preserve 1-indexed page metadata through ingestion and retrieval.
- A frontend question searches the whole library unless documents are chosen. Send the chosen ones as `document_ids`, always show what is searched, and never send an empty list.
- Keep citations numbered consistently between generated text and returned metadata.
- Do not silently remove the fallback when FlashRank is unavailable.
- Keep SSE proxy buffering disabled.
- Never commit `.env`, API keys, vector data, model caches, private chronicles, or uploaded user documents.
- Do not claim benchmark success without running it against the configured models.

## Change checklist

- Update schemas, API docs, frontend types, the Python client's `models.py`, and examples together when contracts change.
- Add a focused fast test for validation or security boundaries.
- Run `uv run pytest tests/test_security_boundaries.py tests/test_core_behaviors.py` for backend boundary changes.
- Run `.venv/bin/ruff check .` and `.venv/bin/mypy margin` for Python changes.
- Run the provider and retrieval step tests after changing those services.
- Run `.venv/bin/mypy margin evals eval_benchmark.py scripts/generate_synthetic_fixture.py scripts/measure_stack.py` and `.venv/bin/python -m pytest tests/evals tests/test_core_behaviors.py tests/test_security_boundaries.py -q` for evaluation changes.
- Run `npm test` and `npm run build` from `frontend/` for frontend changes.
- Run `docker compose config --quiet` for Compose changes.
- Run the paid RAG benchmark only when credentials and model calls are intended.
- Update the relevant `docs/` file and README index when behavior or architecture changes.

## Known architectural constraints

- Postgres and Qdrant each run as a single instance.
- FlashRank initializes per process and may download on first use.
- Keys separate libraries; there are no users within a library.
- Highlighting is text matching, not persisted geometry.

Use `docs/roadmap.md` rather than inventing an incompatible scaling path.
