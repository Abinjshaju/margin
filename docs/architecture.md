# Architecture

## System boundary

Margin has two runtime services and configurable OpenAI-compatible model providers:

```text
Browser
  │ HTTP / SSE
  ▼
Nginx + React frontend (:3000)
  │ /api/* on the Compose network
  ▼
FastAPI backend (:8000)
  ├─ pypdfium2
  ├─ Postgres, Qdrant and the original files
  ├─ (the worker process imports and deletes documents)
  ├─ FlashRank ONNX model in application process
  └─ OpenAI-compatible APIs → independent embedding and chat providers
```

Nginx serves built frontend assets and proxies `/api/` to the backend. FastAPI does not serve or compile the React application.

## Backend layers

### HTTP layer

- `margin/main.py`: `create_app(settings)`, middleware and lifespan. `margin/startup.py` opens the Engine (Postgres pool, migrations, Qdrant collection); if either database is down the process ends with one line.
- `margin/api/`: `documents`, `jobs`, `search`, `answers` and `health` routes; `auth.py` takes the library from the key; `errors.py` gives every failure one shape; `upload.py` streams multipart bodies under a size limit; `limits.py` bounds concurrent answers and searches; `middleware.py` adds request IDs.

Routes translate HTTP but delegate domain work to `imports/`, `services/` and `storage/`. See the [API reference](api-reference.md).

### Service layer

- `providers.py`: per-job model settings, cached clients, embedding batching/prefixes and model outage errors.
- `margin/reading/pdf.py`: page-preserving pypdfium2 text extraction with line-end word joins, ligature normalisation, Markdown tables, limits, and safe `UnreadableDocument` reasons.
- `chunking.py`: page-local character baseline and optional token-bounded chunks.
- `tokens.py`: cloned untruncated tokenizer, counts and exact prefixes.
- `ranker.py`: shared FlashRank model lifecycle.
- `records.py`: typed page, indexed chunk and candidate contracts shared by services.
- `search/config.py`: frozen retrieval switches, `RetrievalConfig.baseline()`, and `RetrievalConfig.app_default()` (`chars-4000`, `whitespace`).
- `search/index.py`: `SearchIndex` and the `ChromaBm25Index` adapter for storage and candidate searches.
- `search/bm25_cache.py`: process-wide LRU cache (8 scopes) for BM25 indexes, invalidated on add/delete or all-documents count changes.
- `search/keywords.py`: whitespace baseline and optional normalized keyword tokenization.
- `search/fusion.py`: pure reciprocal rank fusion.
- `search/reranking.py`: FlashRank scoring and existing fused-order fallback.
- `search/pipeline.py`: search coordination, reranking status and stage timings.
- `retrieval.py`: `retrieve` returns search items/status/timings for the answers route.
- `generation.py`: prompt construction, citation metadata, LLM generation, and SSE formatting.

The public search contracts (`RetrievalConfig`, `SearchIndex`, `ChromaBm25Index`,
`SearchResult`, `search`) are exported from `margin.services.search`. Callers that
need explicit configuration use `search`, as the search route does. Chunking uses `chunk_text` in `chunking.py`; the app defaults to `chars-4000` via `RetrievalConfig.app_default()`.

Ingestion builds chunk records with text, document ID, filename, 1-indexed page
and chunk ID, then writes them through the index adapter. The adapter depends on
its supplied Chroma collection, keeping storage queries separate from search
orchestration without importing ingestion or retrieval. Retrieval depends on the
vector store rather than ingestion; fusion has no provider or storage imports.

Search can run keyword-only or dense-only, or accept a precomputed query vector.
Keyword-only search does not embed questions, and dense-only search does not
construct BM25. The application uses `RetrievalConfig.app_default()` (`chars-4000` chunking, `whitespace` keyword tokenization, `steps=True`, `expand=True`, and `DEFAULT_PASSAGES=8` matching places by default; `RetrievalConfig.baseline()` keeps the original Stage 1 pipeline with `steps=False` and `expand=False`). Token chunking and normalized keyword options remain available but did not improve answers in our tests (see `docs/evaluation/stage-1.md`). Internal
`reranked` is `True` on reranking success, `False` on reranking failure with the
existing fused-order fallback, and `None` when reranking is off or unnecessary.
Timings are internal milliseconds for embedding, dense search, keyword search,
fusion, reranking and total time. Answer JSON always includes `reranked`; streams
start with a `retrieval` event carrying the same status before citations.

### Model providers

Embedding and chat jobs default to OpenAI with `OPENAI_API_KEY`,
`OPENAI_EMBEDDING_MODEL=text-embedding-3-small`, and
`OPENAI_CHAT_MODEL=gpt-4o-mini`. Each job can independently override its base URL,
key, and model using `MARGIN_EMBEDDING_BASE_URL`, `MARGIN_EMBEDDING_API_KEY`, and
`MARGIN_EMBEDDING_MODEL`, or the corresponding `MARGIN_CHAT_*` variables.
Unspecified embedding/chat models retain the OpenAI model settings. Without a
custom base URL, job keys take precedence over the corresponding default key.

The judge resolver defaults to `https://api.groq.com/openai/v1` and
`openai/gpt-oss-120b`. At this endpoint it uses `MARGIN_JUDGE_API_KEY` before `GROQ_API_KEY`, and
never uses OpenAI or chat credentials. `MARGIN_JUDGE_BASE_URL` and
`MARGIN_JUDGE_MODEL` override its defaults. This task provides judge configuration;
the application request flow does not call the judge.

A custom base URL uses only `MARGIN_<JOB>_API_KEY`. Without that key, a loopback
host (`localhost`, `127.0.0.1`, or `::1`) uses the placeholder `ollama`, even when
default provider keys are present. Other hosts return HTTP 500 with detail
`MARGIN_<JOB>_API_KEY is not set`. The exception is HTTPS with hostname exactly
`api.openai.com` for embedding/chat or `api.groq.com` for judge: those URLs may
still use their matching default provider key. Default keys are never forwarded
to other custom hosts or to HTTP provider URLs. Settings are resolved at call
time and clients are cached per resolved endpoint. See
[`.env.example`](../.env.example) for examples.

### State

The API keeps libraries, keys, documents, versions, jobs and passages in Postgres, vectors in Qdrant, and original files under `MARGIN_DATA_DIR`. There is no user table or conversation store.

Evaluation still uses a Chroma index under `data/chroma` (`evals/chroma/`). The default embedding model (`text-embedding-3-small`) retains the
`margin_documents` collection, and `nomic-embed-text:latest` aliases
`nomic-embed-text`. Plain lowercase alphanumeric/single-hyphen model IDs (up to
46 characters) use `margin_documents_<model>`. Any other model ID uses
`margin_documents_<slug>_<hash8>`, combining a bounded lowercase slug, an
underscore separator that plain names cannot contain, and an 8-character SHA-256
prefix of the full ID (or `margin_documents__<hash12>` when the slug is empty), so
punctuation- or case-distinct IDs cannot collide. Switching embedding models
selects a separate collection; upload documents again to index them with the new
model. Switching back restores access to the previous model's index. Opening a
collection resolves only the model name and requires no API credentials.

The browser holds:

- The uploaded PDF object URL for preview.
- Current document ID.
- Chat messages and citation state.
- Current PDF page, zoom, and selected citation.

Refreshing the browser clears that UI session.

## Upload sequence

1. Browser sends multipart `POST /api/v1/documents`.
2. Nginx enforces a 26 MiB multipart-envelope limit and rate limit.
3. The API refuses a body over 25 MB plus 64 KB and unknown form fields.
4. `accept_upload` stages the file in chunks, checks its type by name and leading bytes, and records the document, version and job. The reply is `202`.
5. The worker claims the job and reads the file in a sandboxed subprocess; PDFs go through pypdfium2.
6. The reader extracts page-scoped text, joins words split at line ends, normalises ligatures and other control characters, and renders aligned table rows as Markdown.
7. Pages are chunked without crossing page boundaries.
8. The configured embedding provider (OpenAI by default) embeds every chunk.
9. Passages go to Postgres and vectors to Qdrant.
10. The version is published, and the client's job poll reports `ready`.

## Question sequence

1. Browser sends the question, `document_ids`, and `limit` (default `8` matching places) to `POST /v1/answers`.
2. Pydantic bounds question length and result count (`1`–`20`), and every listed document must belong to the key's library and be published.
3. On a non-empty index, `plan_searches` sends the question to the configured chat provider once more (with `temperature=0`, `seed=1`, up to 400 output tokens, 10 s timeout; set `MARGIN_PLAN_REASONING_EFFORT=none` for local thinking models) to plan 2–4 short search queries, falling back to the original question alone on any failure.
4. The configured embedding provider (OpenAI by default) embeds the question and planned queries.
5. For each query, Qdrant returns dense and keyword candidates (filtered to the library and to `document_ids` when supplied), RRF merges them, and FlashRank reranks up to 25 candidates; `search_in_steps` merges the lists by weighted rank (`weight / (10 + rank)`, weight 2 for the original question).
6. `expand_matches` grows up to `k` distinct regions with neighbouring same-document passages (up to 3,500 tokens per region, merging same-page passages into one numbered source per page, up to `MARGIN_PROMPT_TOKENS` = `12,500` prompt tokens by default). Local models need about `16,384` tokens of context or a lower `MARGIN_PROMPT_TOKENS`.
7. Generation formats numbered sources and sends them to the chat model. Each question makes one extra short chat call for planning and may cost a little more on paid providers and take longer.
8. With `stream`, the route emits retrieval status, citations, deltas, and completion as SSE events.
9. React renders Markdown and replaces citation references with interactive controls.
10. PDF.js opens the cited page and highlights text-layer fragments matching the source snippet.

## Failure and fallback behavior

- Encrypted, damaged, or limit-exceeding PDFs fail their import job with a safe reason; there is no second PDF library fallback.
- FlashRank failure logs one warning with exception information, falls back to the RRF order, and reports `reranked=false` to API clients.
- Empty retrieval returns an explicit no-context answer, including when no API keys are configured.
- API and stream failures appear as an assistant error message in the UI.
- A model outage is a `503` (or an `error` event mid-stream); a planning outage falls back to the plain question.

## Deliberate separation

- React owns presentation and client state.
- Nginx owns static delivery, same-origin proxying, SSE proxy behavior, and basic HTTP controls.
- FastAPI owns contracts and RAG orchestration.
- The configured embedding and chat providers (OpenAI by default) own embedding and generation inference.
- Postgres and Qdrant own persistence.

This separation allows the frontend to become a submodule or independent repository later without changing the API design.
