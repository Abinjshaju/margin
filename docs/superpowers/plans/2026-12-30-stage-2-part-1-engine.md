# Stage 2 Part 1: Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Margin into one running engine that keeps documents in separate libraries and serves them over an authenticated HTTP API, inside 2 GB of memory.

**Architecture:** Postgres is the source of truth and the job queue. A worker reads, splits, embeds and indexes; Qdrant holds a rebuildable search index; original files live in a folder. The API derives the library from the key and passes a required scope object to everything below it.

**Tech Stack:** Python 3.11, FastAPI, asyncpg (Apache-2.0), Postgres 17, Qdrant 1.21 with qdrant-client 1.21, pypdfium2 or pdfplumber, FlashRank, React, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-30-stage-2-growing-library-design.md`

## Global Constraints

- Budget is $0: local Ollama and free tiers only. No paid benchmark (`tests/test_rag_benchmark.py`, `eval_benchmark.py`).
- Nothing is pushed. Nobody but the controller commits. Never read `.env`.
- "The library comes from the key, never from the request." Search takes a required scope object.
- "Another library's document returns 404, the same as one that doesn't exist."
- Pages stay 1-indexed. Citation numbers match between text and sources. SSE stays unbuffered.
- If planning or reranking fails, Margin still answers. If embeddings or the answering model are unreachable, search and answers return 503.
- Memory limits: API 500 MB, worker 250 MB, Postgres 350 MB, Qdrant 850 MB, web 50 MB. Disk 40 GB.
- Postgres and Qdrant are never published outside Docker.
- Retrieval settings stay `RetrievalConfig.app_default()`: 25 candidates, `chars-4000`, `whitespace`, 8 matches, expand and steps on.
- Code standards: `standards.md` in the workspace. ruff, ruff format, mypy strict, and the full test suite pass after every task.
- Files from Stage 1 results (`evals/results/`, `docs/evaluation/stage-1.*`) are not changed.
- No private grading scores in the repository.

## Review Focus

1. A client's upload response is lost and it retries at the same moment: one document, one job (Task 5).
2. A worker pauses past its lease and wakes after another worker finished: it changes nothing (Task 6).
3. A document is deleted while it is being imported, or while the index is being rebuilt: it never comes back (Tasks 6 and 9).
4. A PDF that hangs or exhausts memory: that import fails with a reason, and the next one runs (Task 7).
5. The Mac mini is off for a night: imports wait and finish later, and nothing is marked failed (Task 7).

## Decisions

These settle M1 to M15 of the builder check.

- **Driver.** asyncpg, plain SQL and numbered `.sql` migrations. psycopg is LGPL; an ORM adds nothing here.
- **Access.** Each document has `access text[] not null default '{library}'`, copied into every index entry. Scopes carry `access=("library",)` and every query filters on it.
- **Replacement.** A version publishes only if its number is higher than the published one. So if version 3 fails, version 2 still appears. A finished older version never replaces a newer one.
- **Same file again.** With a `source_id`: same bytes as the newest version, unless that failed, returns the existing document and updates `metadata` and `source_url` without embedding. Without one: the same rule among documents that have no `source_id`. A failed document is retried with a new version.
- **Idempotency.** Keyed by library and key; the digest covers bytes, filename, `source_id`, `source_url` and `metadata`. Valid for 24 hours from acceptance.
- **Deleting.** `DELETE` returns 202 with a job. A second `DELETE` returns 404. The document row goes too; the job row stays.
- **Promise after a crash.** Accepted input is never lost, and there is exactly one final result. A model call whose reply was not saved may run again.
- **Keyword index.** BM25 weights in the document vector, k1 1.5, b 0.75, with a fixed average length of the sample; Qdrant adds IDF, counted **per library** with its `idf.corpus` filter. Term IDs are 32-bit BLAKE2b hashes. At a million terms about a hundred pairs collide, which cannot matter to ranking and avoids a shared word table.
- **Meaning index.** Cosine, 768 numbers, 4-bit TurboQuant kept in memory (about 370 MB for a million passages), full vectors and graph on disk, `m=0`, `payload_m=16`, rescoring on.
- **Not-yet-published passages** carry `live=false` in Qdrant and are filtered out there, so they can't crowd out real results.
- **Rebuild.** No event stream. Writers hold a shared Postgres advisory lock and write to every collection in state `active` or `building`; the rebuild takes the lock alone only to register the new collection and to switch.
- **Readiness.** `/health` says the process runs. `/ready` checks Postgres, its migrations and Qdrant, not the models.
- **Old engine reference.** Chroma leaves the repository completely. Its Stage 1 run logs and the `stage-1` tag are the comparison.

## Files

```text
margin/
  main.py                 app factory: middleware, routes, startup
  settings.py             every non-model setting, read once
  errors.py               MarginError and its kinds
  cli.py                  margin library|key|import|index|serve|worker
  scope.py                LibraryScope, Principal
  api/                    auth.py, errors.py, schemas.py, documents.py, jobs.py, search.py, answers.py, health.py
  storage/                database.py, migrations/*.sql, libraries.py, keys.py, documents.py, passages.py, jobs.py, files.py, usage.py
  reading/                formats.py, pdf.py, text.py, sandbox.py
  imports/                accept.py, run.py, delete.py, sweep.py, bulk.py
  worker/                 loop.py
  services/search/        qdrant_index.py, sparse.py, collections.py, rebuild.py (index.py keeps only the protocol)
```

`margin/routes/`, `margin/models/`, `services/ingestion.py`, `services/extraction.py`, `services/vector_store.py` and `services/search/bm25_cache.py` are removed by the task that replaces them.

Tests that need databases live in `tests/integration/` and read `MARGIN_TEST_DATABASE_URL` and `MARGIN_TEST_QDRANT_URL`. Without them they are skipped with one clear line, except in CI, where `MARGIN_REQUIRE_INTEGRATION=1` turns the skip into a failure.

---

### Task 1: Replace the PDF reader, if a replacement is good enough

Independent of the other tasks.

**Files:**
- Create: `margin/reading/__init__.py`, `margin/reading/pdf.py`, `tests/reading/test_pdf.py`, `tests/reading/fixtures/manifest.json` with the PDFs, `scripts/compare_pdf_readers.py`, `docs/evaluation/pdf-readers.md`
- Modify: `margin/services/ingestion.py`, `pyproject.toml`, `README.md`
- Delete (only if a candidate passes): `margin/services/extraction.py`

**Interfaces:**
- Produces: `read_pdf(contents: bytes, limits: PdfLimits) -> list[Page]` (1-indexed, pages without text omitted); `PdfLimits(max_pages: int = 2000, max_characters: int = 20_000_000)`; `UnreadableDocument(ValueError)` with a safe `reason: str`. No FastAPI imports in `reading/`.

- [ ] **Step 1: Freeze the test documents.** Generate them with reportlab in `scripts/`, so their licence is ours, and commit the PDFs with SHA-256 hashes in the manifest: a ruled table, an unruled table, two columns, headings with lists, a blank page between two text pages, ligatures and hyphenated line ends, and a rotated page. Each lists facts as `{"page": 3, "text": "...", "kind": "table|column|heading|text"}`, at least 40 in total. A table fact is a row label with its value, and both must be found within 200 characters of each other, in order.
- [ ] **Step 2: Record what today's reader finds** with `scripts/compare_pdf_readers.py`, before any candidate runs. A fact counts if it appears on the right page after joining whitespace.
- [ ] **Step 3: Run the candidates in order:** `pypdfium2` text, then `pdfplumber` with `extract_tables` written as Markdown tables. Don't install Docling; report if both fail. Record facts found, seconds and peak memory in a fresh process per document.
- [ ] **Step 4: Apply the spec's rule.** The candidate must find every fact today's reader finds, on the right page. The lightest that passes wins. If none passes, keep PyMuPDF behind `read_pdf` and say so in the README.
- [ ] **Step 5: Write failing tests:** `test_every_expected_fact_is_on_its_page` (parametrized over the manifest), `test_blank_page_keeps_later_page_numbers`, `test_encrypted_pdf_is_rejected_with_a_reason`, `test_damaged_pdf_is_rejected_with_a_reason`, `test_too_many_pages_is_rejected`, `test_tables_become_markdown_rows`.
- [ ] **Step 6: Implement `read_pdf`, switch `ingestion.py` to it, remove the old reader and its warnings filters if a replacement passed.** Run the full suite.
- [ ] **Step 7: Check highlighting.** For every fact, the snippet the app would cite must pass through the frontend's matching rule in `frontend/src/pdfText.ts` against PDF.js text of that page. Add this as a vitest test over the fixtures. Browser confirmation follows in Task 10.

### Task 2: Rerank in small groups and make search asynchronous and scoped

**Files:**
- Create: `margin/scope.py`, `tests/search/fakes.py` (an in-memory `SearchIndex`)
- Modify: `margin/services/search/{index,pipeline,steps,expansion,reranking}.py`, `margin/services/{retrieval,records,ranker,tokens}.py`, their tests, `evals/search/*.py`, `evals/answers/retrieval.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class LibraryScope:
    library_id: UUID
    access: tuple[str, ...] = ("library",)


@dataclass(frozen=True)
class SearchScope:
    library: LibraryScope
    document_ids: tuple[UUID, ...] | None = None  # None = whole library; () raises ValueError


class SearchIndex(Protocol):
    async def has_passages(self, scope: SearchScope) -> bool: ...
    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]: ...
    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]: ...
    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]: ...
```

- `Candidate` gains `version_id: str` and `source_url: str | None`. Expansion and merging key on `version_id`, not `document_id`.
- `search(question, k, scope, config, index, query_vector=None)`, `search_in_steps(question, queries, k, scope, config, index, query_vectors=None)`, `retrieve(question, scope, index, k=DEFAULT_PASSAGES)`, and `async expand_matches(matches, scope, index, fits, region_tokens=..., max_matches=...)`.
- `async rerank_candidates(...)`, same arguments and result as today.

- [ ] **Step 1: Failing reranker tests:** `test_reranks_in_groups_of_four` (25 candidates reach the ranker as 4,4,4,4,4,4,1), `test_groups_are_merged_by_score`, `test_one_rerank_runs_at_a_time` (two concurrent calls never overlap in the ranker), `test_reranking_does_not_block_the_event_loop`, and the existing fallback tests, with a failure in the third group returning the fused order and `False`.
- [ ] **Step 2: Implement** with `RERANK_GROUP_SIZE = 4`, `asyncio.to_thread` and one process-wide lock.
- [ ] **Step 3: Failing scope tests:** `test_empty_document_filter_is_an_error`, `test_every_index_call_receives_the_scope`.
- [ ] **Step 4: Change the protocol and callers.** `ChromaBm25Index` implements the new protocol for now, so the app and evaluation keep working until Tasks 8 and 11. Search order, scores and merging stay the same: the golden retrieval test still passes.
- [ ] **Step 5: Keep the worker light.** Import FlashRank only inside `get_flashrank_ranker()`. Add `test_chunking_does_not_import_the_reranker`, which runs a fresh interpreter, imports `margin.services.chunking`, and asserts `onnxruntime` and `flashrank` are not in `sys.modules`.

### Task 3: Settings, errors, database, libraries and keys

**Files:**
- Create: `margin/settings.py`, `margin/errors.py`, `margin/storage/{__init__,database,libraries,keys}.py`, `margin/storage/migrations/0001_libraries.sql`, `margin/cli.py`, `docker-compose.test.yml`, `tests/integration/{conftest,test_database,test_keys}.py`, `tests/test_cli.py`
- Modify: `pyproject.toml`, `margin/scope.py`, `.github/workflows/checks.yml`, `.env.example`

**Interfaces:**
- Consumes: `LibraryScope` from Task 2.
- Produces: `Settings.from_env() -> Settings` (frozen); `async open_database(url: str) -> asyncpg.Pool` (max 5 connections); `async migrate(pool) -> list[str]`; `Principal(scope: LibraryScope, key_id: UUID, can_write: bool)`.
- `libraries.create(pool, name) -> UUID`, `libraries.find(pool, name) -> UUID | None`, `libraries.delete(pool, name)` (refuses unless empty).
- `keys.create(pool, library_id, *, can_write) -> NewKey(key_id, secret)`, `keys.authenticate(pool, secret) -> Principal | None`, `keys.revoke(pool, key_id) -> bool`.
- `MarginError(code, message, status)` with `NotFound`(404), `Conflict`(409), `InvalidRequest`(400), `Unauthorized`(401), `Forbidden`(403), `TooLarge`(413), `UnsupportedType`(415), `Overloaded`(429), `StorageFull`(507), `ServiceUnavailable`(503).

- [ ] **Step 1: Test databases.** `docker-compose.test.yml` runs `postgres:17-alpine` on 127.0.0.1:55432 and `qdrant/qdrant:v1.21.0` on 127.0.0.1:56333, both on tmpfs. The fixtures create one database and one collection prefix per test session and clean up after themselves. CI runs the same images as services.
- [ ] **Step 2: Failing tests:** `test_migrations_run_once_when_two_processes_start_together`, `test_changed_migration_file_is_refused` (checksums are stored), `test_secret_is_never_stored` (search every column of every table for the secret), `test_revoked_key_stops_working`, `test_read_key_cannot_write`, `test_unknown_key_returns_none`, `test_library_names_are_unique`.
- [ ] **Step 3: Implement.** Secrets are `margin_` plus `secrets.token_urlsafe(32)`; store the SHA-256 digest with a unique index. Migrations run under one advisory lock.
- [ ] **Step 4: Command line** with argparse: `margin library create|list|delete NAME`, `margin key create LIBRARY [--write]`, `margin key list LIBRARY`, `margin key revoke ID`. The secret is printed once, alone on stdout; everything else goes to stderr. `margin serve` starts the API and replaces today's `margin` script entry.

### Task 4: Documents, versions, passages, jobs and files

**Files:**
- Create: `margin/storage/migrations/0002_documents.sql`, `margin/storage/{documents,passages,jobs,files,usage}.py`, `tests/integration/{test_documents,test_jobs,test_files}.py`

**Schema** (all ids `uuid`, all times `timestamptz`):

| Table | Columns that matter |
|---|---|
| `documents` | `library_id`, `source_id`, `source_url`, `metadata jsonb`, `access`, `newest_number int`, `published_version_id`, `deleted_at`, `created_at`; unique `(library_id, source_id)` where not deleted |
| `versions` | `document_id`, `number`, `filename`, `media_type`, `sha256`, `size_bytes`, `page_count`, `passage_count`, `state` (`importing`, `ready`, `failed`, `superseded`), `superseded_at`, `index_purged bool`; unique `(document_id, number)` |
| `passages` | primary key `(version_id, position)`, `page`, `text` |
| `passage_vectors` | primary key `(version_id, position)`, `vector bytea` (little-endian float32, storage `EXTERNAL`) |
| `jobs` | `library_id`, `kind` (`import`, `delete`), `document_id`, `version_id`, `state` (`queued`, `processing`, `ready`, `failed`), `phase`, `done`, `total`, `attempts`, `claim int`, `lease_until`, `run_after`, `reason_code`, `reason`, `created_at`, `finished_at` |
| `idempotency_keys` | primary key `(library_id, key)`, `request_sha256`, `document_id`, `job_id`, `created_at` |
| `index_collections` | `name`, `state` (`building`, `active`, `retired`), `profile jsonb` |

**Interfaces:**
- Produces: `documents.get/list_page/hydrate`, each taking a `LibraryScope`; `list_page(scope, *, status, cursor, limit) -> Page[DocumentRecord]`, ordered by `(created_at, id)` descending, limit 1 to 100, default 50.
- `documents.require_all(scope, ids) -> None` raises `NotFound` if any id is unknown, foreign, deleted or has no published version.
- `passages.hydrate(scope, refs) -> dict[tuple[UUID, int], Candidate]` returns only passages of published versions of undeleted documents in the scope; `passages.for_version(scope, version_id) -> list[Candidate]`.
- `jobs.claim(pool, lease: timedelta) -> ClaimedJob | None`, `jobs.renew(job) -> bool`, `jobs.require_claim(connection, job)` (locks the job row, raises `LostClaim`), `jobs.retry_later(job, code, reason)`, `jobs.fail(...)`, `jobs.finish(...)`.
- `FileStore(root)`: `async stage(chunks, max_bytes) -> StagedFile(path, sha256, size)`, `keep(staged, library_id, version_id)`, `open(library_id, version_id) -> Path`, `delete(...)`, `discard(staged)`. Files and their directory are fsynced before `keep` returns.

- [ ] **Step 1: Failing tests**, among them `test_two_workers_never_claim_the_same_job`, `test_expired_lease_is_claimed_again_with_a_higher_claim`, `test_old_claim_cannot_save_or_finish`, `test_every_read_is_limited_to_its_library` (parametrized over every scoped function), `test_cursor_is_stable_while_documents_are_added`, `test_file_names_from_users_never_reach_the_path`, `test_oversized_upload_leaves_no_file`.
- [ ] **Step 2: Implement.** Claims use one short transaction with `FOR UPDATE SKIP LOCKED`. Delete jobs are claimed before imports. Retry waits are 5 s doubling to 5 minutes, plus or minus 20 %.

### Task 5: Accept uploads

**Files:**
- Create: `margin/imports/{__init__,accept}.py`, `margin/reading/formats.py`, `tests/integration/test_accept.py`, `tests/reading/test_formats.py`

**Interfaces:**
- Produces: `async accept_upload(engine: Engine, scope: LibraryScope, upload: Upload) -> Accepted(document_id, version_id, job_id, created: bool)`; `Upload(chunks, filename, source_id, source_url, metadata, idempotency_key)`; `Engine(pool, files, settings)`; `detect_format(filename, head: bytes) -> MediaType` raising `UnsupportedType`.
- Limits: 25 MiB; `metadata` at most 20 keys, keys 64 and values 500 characters; `source_id` 500; `source_url` 2000, only `http` or `https`; `Idempotency-Key` 200.

- [ ] **Step 1: Failing tests**, one per rule under "Same file again", "Idempotency" and "Replacement" in Decisions, plus `test_simultaneous_identical_uploads_create_one_job` (20 at once), `test_same_key_with_other_content_conflicts`, `test_key_can_be_reused_after_24_hours`, `test_same_bytes_in_two_libraries_stay_separate`, `test_upload_is_refused_when_the_queue_is_full` (429), `test_upload_is_refused_when_the_disk_budget_is_spent` (507), `test_failed_transaction_leaves_no_file`.
- [ ] **Step 2: Implement.** Order: stage the file, take transaction advisory locks for the idempotency key and then for the source or content hash, decide, `keep` the file, insert, commit. Settings: `MARGIN_MAX_QUEUED_IMPORTS=1000`, `MARGIN_MAX_DISK_GB=40`, `MARGIN_MIN_FREE_DISK_GB=2`. Used disk is the database size, plus file sizes, plus 8 KB per passage for the index.

### Task 6: Search index in Qdrant

**Files:**
- Create: `margin/services/search/{qdrant_index,sparse,collections}.py`, `tests/search/test_sparse.py`, `tests/integration/test_qdrant_index.py`

**Interfaces:**
- Produces: `sparse_document(text) -> SparseVector`, `sparse_query(text) -> SparseVector`; `point_id(version_id, position) -> UUID` (uuid5); `IndexWriter.write(version, passages, vectors)`, `.publish(version)`, `.remove(version_ids)`, `.missing(version) -> list[int]`, each applied to every `active` or `building` collection under the shared advisory lock; `QdrantIndex(SearchIndex)`; `async ensure_collection(...)`.
- Point payload: `library_id` (tenant), `document_id`, `version_id`, `position`, `access`, `live`. No text.

- [ ] **Step 1: Failing tests:** `test_sparse_scores_match_bm25_order_on_a_small_corpus`, `test_term_ids_are_stable` (three literal values), `test_no_query_can_see_another_library` (dense, keyword and expansion, with identical text in both), `test_other_libraries_do_not_change_keyword_scores`, `test_unpublished_passages_are_hidden`, `test_deleted_document_disappears_before_cleanup_runs`, `test_results_are_refilled_when_hits_are_stale`, `test_document_filter_limits_results`, `test_writing_twice_leaves_one_copy`.
- [ ] **Step 2: Implement.** If hydration drops hits and Qdrant returned a full page, ask again with twice the limit, at most four times the original. Use dense-only behaviour from today: no dense hits means no results.
- [ ] **Step 3: Store the profile** (embedding model, 768, cosine, sparse formula and average length, chunking, tokenizer) in `index_collections.profile`. Startup refuses to run with a different embedding model and says how to proceed.

### Task 7: Worker: import, delete and sweep

**Files:**
- Create: `margin/reading/{sandbox,text}.py`, `margin/imports/{run,delete,sweep}.py`, `margin/worker/{__init__,loop}.py`, `tests/integration/{test_import_job,test_delete_job,test_worker_crash}.py`, `tests/reading/test_sandbox.py`
- Modify: `margin/services/providers.py`, `margin/cli.py`

**Interfaces:**
- Consumes: `read_pdf` (Task 1), `IndexWriter` (Task 6), storage (Task 4).
- Produces: `async read_document(path, media_type, limits) -> list[Page]` in a child process; `async run_import(engine, job)`, `async run_delete(engine, job)`, `async sweep(engine)`, `async run_worker(engine, stop: asyncio.Event)`; `ModelUnavailable(ServiceUnavailable)` raised by `providers` for connection errors, timeouts, 429 and 5xx.

- [ ] **Step 1: Failing crash tests.** Start a real worker process with a hook that kills it (`SIGKILL`) after each boundary: file read, passages saved, first vector batch, first index write, all index writes, publish. Restart it and assert the same final passages, vectors and points as an uninterrupted import, and that saved vector batches are not embedded again.
- [ ] **Step 2: More failing tests:** `test_paused_worker_changes_nothing_after_losing_its_lease`, `test_delete_during_import_leaves_nothing`, `test_model_outage_waits_and_then_finishes` (never `failed`), `test_bad_file_fails_once_with_its_reason`, `test_hanging_pdf_is_stopped` (limit 300 s, 2 s in the test), `test_crashing_reader_fails_only_that_import`, `test_failed_new_version_keeps_the_old_one`, `test_newer_version_wins_in_either_finishing_order`, `test_replaced_file_opens_for_24_hours_then_goes`, `test_unclaimed_upload_files_are_removed_after_an_hour`, `test_text_file_must_be_utf8`.
- [ ] **Step 3: Implement the import** in phases `reading`, `embedding`, `indexing`. Save passages in one transaction, vectors in batches of 32, then index batches of 128. Each save calls `require_claim`; each index batch holds `FOR SHARE` on the document row and stops if it is deleted. Publish: check `missing` for every collection, write what is missing, set `live`, then switch `published_version_id` in one transaction. Renew the 60-second lease every 15 seconds in a separate task.
- [ ] **Step 4: Implement deletion and the sweep.** Delete index entries first, then files, then rows, each safe to repeat. The sweep runs every 30 seconds: remove index entries, passages and vectors of superseded versions at once, their file and row after 24 hours, staged files after one hour, idempotency keys after 24 hours.
- [ ] **Step 5: The child process** sets a memory limit where the system supports it (`RLIMIT_AS`, 1 GB of address space), sends pages back through a temporary file, and is killed on timeout. Test that the worker process never imports `flashrank`.

### Task 8: API

**Files:**
- Create: `margin/api/*.py`, `tests/integration/{test_api_documents,test_api_search,test_api_answers,test_isolation}.py`
- Modify: `margin/main.py`, `margin/services/{generation,retrieval}.py`, `docs/api-reference.md`
- Delete: `margin/routes/`, `margin/models/`, `margin/services/{ingestion,vector_store}.py`, and their tests

**Interfaces:** the endpoint table in the spec. Bodies:

```text
Document  {id, version_id, source_id, source_url, filename, media_type, metadata, status, pages, passages,
           latest_job: Job, created_at}          status: importing | ready | failed
Job       {id, kind, document_id, version_id, status, phase, done, total, reason: {code, message} | null,
           next_attempt_at, created_at, finished_at}
Upload    202 {document: Document, job: Job}     DELETE 202 {job: Job}
List      {items: [Document], next_cursor: string | null}
Search    {question, document_ids?, limit=8 (1..20)} -> {passages: [{document_id, version_id, document, page,
           passage, score, text, source_url}], reranked}
Answer    {question, document_ids?, limit=8, stream=false} -> {answer, citations, reranked}
Citation  today's fields + version_id, source_url
Error     {code, message, request_id}
```

- [ ] **Step 1: Failing isolation test.** `test_isolation.py` builds two libraries with the same `source_id`, bytes, filename and idempotency key, then calls every route with the other library's ids and with random ids and asserts identical 404 bodies apart from `request_id`. It lists the app's routes and fails if one is not covered.
- [ ] **Step 2: Failing contract tests:** missing, wrong and revoked key (401), read key on upload and delete (403), `document_ids: []` (422), mixed known and unknown ids (404), oversized body (413), unsupported type (415), embeddings down on search and on answers (503, before any stream starts), answering model down mid-stream (an `error` event with the shared shape), planning down (still answers), `file?version_id=` for a replaced version, `X-Request-ID` on every response, CORS for `Authorization`, `Idempotency-Key` and `DELETE`, OpenAPI documents the error shape.
- [ ] **Step 3: Implement.** `search` runs one search with reranking, without planning or expansion. `answers` uses the full Stage 1b path. Files are sent with `Content-Disposition: inline`, `nosniff`, and a sandboxing `Content-Security-Policy`. Logs never contain keys, questions or text.
- [ ] **Step 4: Remove the old routes and upload path.** `ChromaBm25Index` and its cache now serve only `evals/`; Task 11 removes them.

### Task 9: Rebuild and bulk import commands

**Files:**
- Create: `margin/services/search/rebuild.py`, `margin/imports/bulk.py`, `tests/integration/{test_rebuild,test_bulk_import}.py`
- Modify: `margin/cli.py`

**Interfaces:**
- Produces: `async rebuild_index(engine, report) -> RebuildResult`; `async import_folder(engine, library, folder, report) -> BulkResult(imported, unchanged, failed, skipped)`; commands `margin index rebuild`, `margin index check`, `margin import LIBRARY FOLDER`.

- [ ] **Step 1: Failing rebuild tests:** `test_searches_work_throughout_a_rebuild` (constant searches while documents are added, replaced and deleted), `test_rebuild_never_calls_the_embedding_model`, `test_deleted_document_is_not_resurrected`, `test_import_started_before_the_rebuild_is_complete_in_the_new_index`, `test_interrupted_rebuild_can_be_run_again` (killed before and after the alias switch), `test_switch_is_refused_when_entries_differ`.
- [ ] **Step 2: Implement:** register the new collection under the exclusive lock; copy each published version while holding `FOR SHARE` on its document; compare all point ids with Postgres and repair; take the exclusive lock, compare again, switch the alias, update both states; run one search through the alias; drop the old collection. On start, the alias decides which collection is active.
- [ ] **Step 3: Failing bulk tests, then implement:** `source_id` is the path inside the folder; a second run uploads nothing; changed files are replaced; a full queue makes the command wait; unsupported files are listed; hidden files and links leading outside the folder are skipped.

### Task 10: Web app on the new API

**Files:**
- Create: `frontend/src/components/{KeyScreen,TextWorkspace}.tsx`, `frontend/src/session.ts`, tests beside them
- Modify: `frontend/src/{App.tsx,api.ts,types.ts}`, `UploadScreen.tsx`, `PdfWorkspace.tsx`, `ChatWorkspace.tsx`, `frontend/nginx.conf`

- [ ] **Step 1: Failing vitest tests:** the key goes only in the `Authorization` header and `sessionStorage`; 401 returns to the key screen; upload polls the job every second, slowing to five, until `ready` or `failed` with its reason; the original is fetched with the key and its object URL released; citations keep `version_id`; the new error shape is shown.
- [ ] **Step 2: Implement.** Accept PDF, `.txt` and `.md`. Text shows as escaped plain text on page 1 with the same highlight rule. Keep today's look. Allow `blob:` in the policy only where already allowed.
- [ ] **Step 3: Browser check** by the controller: upload, ask, open two citations on different pages, see the highlight, reload, wrong key.

### Task 11: Evaluation on the new engine

**Files:**
- Delete: `margin/services/search/bm25_cache.py`, `ChromaBm25Index`, their tests, and the `chromadb` and `rank-bm25` dependencies
- Modify: `evals/search/{indexing,execution,preparation,runner,remembering}.py`, `evals/answers/*.py`, `evals/{provenance,budget,options,cli}.py`, `docs/testing.md`, their tests
- Create: `evals/search/library.py`, `evals/report/stage2.py`

**Interfaces:**
- Produces: `python -m evals run --variant stage2 --split tuning --setups hybrid-rerank` against `MARGIN_EVAL_DATABASE_URL` and `MARGIN_EVAL_QDRANT_URL`, in a library named `benchmark-<fingerprint>`; `python -m evals gate stage2` prints pass or fail for the recall rule and writes `evals/results/stage2-gate.json`.

- [ ] **Step 1: Failing tests:** dataset ids map to `source_id` and back; saved embeddings are used and never recomputed; `gate` fails at a mean drop of 0.0101 and passes at 0.01, uses exactly the 188 tuning questions, and refuses partial runs or a different sample, model or question set; a Tailscale address counts as free only when listed in `MARGIN_FREE_MODEL_HOSTS`.
- [ ] **Step 2: Implement** with the production storage and `IndexWriter`, not a second path. Then remove Chroma and rank-bm25 completely; `git grep -i chroma` finds only Stage 1 history. Existing Stage 1 and 1b reports still regenerate without a difference.
- [ ] **Step 3: Run the recall gate** (controller) on the mini's data. If it fails, find the cause before anything else is built on it. Then the 100 tuning answers once, graded privately; publish only pass or fail.

### Task 12: Compose, limits and documentation

**Files:**
- Modify: `Dockerfile`, `docker-compose.yml`, `.env.example`, `README.md`, `AGENTS.md`, `SECURITY.md`, `CONTRIBUTING.md`, `docs/*.md`, `.github/workflows/checks.yml`
- Create: `scripts/measure_stack.py`, `docs/deployment.md`

- [ ] **Step 1: Compose** with `postgres`, `qdrant`, `api`, `worker`, `web`; the memory limits above with `memswap_limit` equal to them; API and web on `${MARGIN_BIND_ADDRESS:-127.0.0.1}`; no ports for the databases; health checks; non-root; read-only root file system where possible. The reranker model is baked into the image so the first question downloads nothing.
- [ ] **Step 2: Test** that `docker compose config` publishes only the API and web ports, and that every service has a limit whose sum is at most 2 GB.
- [ ] **Step 3: Measure** inside the limits: import of 200 documents, then 30 answers one at a time and 10 with two at once. Record peak memory per container, search and answer times, rerank time, and import rate. Any restart or out-of-memory kill is a failure.
- [ ] **Step 4: Follow the README from an empty clone** to a cited answer, exactly as written, and fix what is missing.
- [ ] **Step 5: Documents.** Update architecture, retrieval, API, security, testing and roadmap; remove Chroma, in-memory BM25 and single-instance wording.

### Task 13: Put it on the server

Needs the owner's yes for each: the mini's Ollama setting, and the deployment.

- [ ] **Step 1: Early speed check.** Run only the reranker in a temporary container on the server and time 25 long passages. Do this as soon as the owner allows it, not last. Above 5 seconds per search, propose moving it to the mini or fewer passages, with the measuring rules applied again.
- [ ] **Step 2: Deploy empty,** bound to the Tailscale address, with a separate test library. Check from another device that only the API and web answer and only over Tailscale, and that the existing apps still respond.
- [ ] **Step 3: Run Task 12's measurement there,** delete the test library, and confirm its rows, files and index entries are gone.

## Acceptance

Part 1's checklist in the spec, each line with its evidence in the final report. Then one review of the whole branch before asking to push.
