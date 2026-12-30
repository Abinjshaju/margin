# AI agent guide for Margin

## Mission

Margin is a local, citation-first PDF RAG showcase. Preserve its core promise: generated claims must be traceable to visible document evidence.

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
- `evals/chroma/`: the earlier single-library Chroma ingestion and retrieval, used only by evaluation.
- `margin/reading/pdf.py`: page-preserving pypdfium2 PDF extraction with line-end word joins, ligature normalisation, and Markdown tables.
- `margin/services/chunking.py`: `chunk_text` character baseline and token options; app defaults to `chars-4000` via `RetrievalConfig.app_default()`.
- `margin/services/tokens.py`, `ranker.py`: cloned untruncated tokenizer and shared FlashRank lifecycle.
- `tests/test_chunking.py`: offline token limits, Unicode, tables and reranking budgets.
- `margin/services/search/`: configuration, index adapter, BM25 cache, keyword tokens, fusion, reranking and pipeline; `rebuild.py` and `index_check.py` rebuild and check the Qdrant collection.
- `margin/cli/`: the `margin` command; `margin/imports/bulk.py` holds the folder import.
- `margin/services/search/bm25_cache.py`: process-wide LRU cache (8 scopes) for BM25 indexes.
- `tests/test_bm25_cache.py`: offline BM25 cache reuse, invalidation, eviction and concurrency tests.
- `margin/services/search/keywords.py`: whitespace baseline and optional normalized keyword matching (app defaults to `whitespace` via `RetrievalConfig.app_default()`).
- `tests/test_keyword_tokens.py`: offline keyword rules, empty inputs and index matching.
- `margin/services/retrieval.py`: `retrieve` returns search results for the answers route.
- `margin/services/records.py`: typed page, indexed chunk and candidate contracts.
- `frontend/`: independent React application; communicate through `frontend/src/api.ts`.
- `evals/`: pinned dataset preparation, document metrics, resumable search runner, answer generation and offline smoke.
- `evals/answers/generation.py`, `evals/grading/judge.py`, `evals/grading/labels.py`, `evals/Modelfile`: two-phase held-out answer generation, blinded rate-limited judging, human-agreement labels, and 16K-context Ollama model definition.
- `evals/search/compare.py`, `evals/report/{pricing,expected_files,inputs,schemas,build}.py`: paired run comparison, named price table, Pydantic summary validation, and deterministic `docs/evaluation/stage-1.{md,json}` report generation.
- `evals/options.py`: frozen `RunOptions` shared by CLI, runner, index building and execution; keyword mode changes run identity without rebuilding stored text or embeddings.
- `evals/results/`: second-build summaries, `baseline-answers.json`, and tuning answers; `evals/results/first-build/`: first-build summaries including the 5-passage `final-answers.json` and `baseline-cached-tuning.json`. Raw logs, embeddings and indexes stay in ignored data folders.
- `.github/workflows/checks.yml`: offline backend, smoke and frontend checks.
- `tests/evals/`: offline Parquet fixture, sampling, verification and metric regressions.
- `tests/test_security_boundaries.py`: fast local boundary tests.
- `tests/test_core_behaviors.py`: deterministic ingestion, citation, packaging, and configuration regressions.
- `tests/test_providers.py`, `tests/test_retrieval_steps.py`: offline provider and search regressions.
- `tests/test_reranker_failure.py`: reranker fallback, warnings and API/SSE status regressions.
- `tests/test_rag_benchmark.py`: live OpenAI benchmark; it spends API credits.
- `data/`, `.env`, and `private-docs/`: local and intentionally ignored.

Evaluation code may import `margin/`; application code must never import `evals/`.

Do not move frontend rendering or state into FastAPI. Do not serve the React source from Python. Nginx is the production-like same-origin boundary in Docker.

## Non-negotiable behavior

- Preserve 1-indexed page metadata through ingestion and retrieval.
- Scope frontend questions with the uploaded `document_id`.
- Keep citations numbered consistently between generated text and returned metadata.
- Do not silently remove the fallback when FlashRank is unavailable.
- Keep SSE proxy buffering disabled.
- Never commit `.env`, API keys, vector data, model caches, private chronicles, or uploaded user documents.
- Do not claim benchmark success without running it against the configured models.

## Change checklist

- Update schemas, API docs, frontend types, and examples together when contracts change.
- Add a focused fast test for validation or security boundaries.
- Run `uv run pytest tests/test_security_boundaries.py tests/test_core_behaviors.py` for backend boundary changes.
- Run `.venv/bin/ruff check .` and `.venv/bin/mypy margin` for Python changes.
- Run the provider and retrieval step tests after changing those services.
- Run `.venv/bin/mypy margin evals eval_benchmark.py scripts/generate_synthetic_fixture.py` and `.venv/bin/python -m pytest tests/evals tests/test_core_behaviors.py tests/test_security_boundaries.py -q` for evaluation changes.
- Run `npm test` and `npm run build` from `frontend/` for frontend changes.
- Run `docker compose config --quiet` for Compose changes.
- Run the paid RAG benchmark only when credentials and model calls are intended.
- Update the relevant `docs/` file and README index when behavior or architecture changes.

## Known architectural constraints

- Chroma is embedded and single-instance.
- BM25 is cached in memory (up to 8 scopes) for one process; another process replacing text without changing `collection.count()` is not detected.
- FlashRank initializes per process and may download on first use.
- There is no user identity or document ownership layer.
- Highlighting is text matching, not persisted geometry.

Use `docs/roadmap.md` rather than inventing an incompatible scaling path.
