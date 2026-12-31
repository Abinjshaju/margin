# API reference

FastAPI serves interactive documentation at `http://localhost:8000/docs`. Behind the web container the same paths are under `http://localhost:3000/api`.

Imports and deletions are carried out by the worker (`margin worker`). Without it they stay queued.

## Keys

Every `/v1` route needs `Authorization: Bearer <key>`. A key belongs to one library, and the library comes only from the key. Create one with:

```bash
margin library create docs
margin key create docs --write   # without --write the key can only read
export MARGIN_KEY=margin_...
```

A missing, malformed, unknown or revoked key gets the same `401` with `WWW-Authenticate: Bearer`. Uploading and deleting need a write key, otherwise `403`. An ID that belongs to another library answers exactly like an ID that does not exist.

## Errors

Every error has the same body:

```json
{"code": "not_found", "message": "Document not found", "request_id": "b0c4..."}
```

| Status | `code` | When |
| --- | --- | --- |
| 400 | `invalid_request` | A field value the upload or cursor rules refuse |
| 401 | `unauthorized` | No valid key |
| 403 | `forbidden` | A read key on a write route |
| 404 | `not_found` | Unknown, foreign or deleted ID; unknown route |
| 405 | `method_not_allowed` | Wrong method |
| 409 | `conflict` | `Idempotency-Key` reused with different content, or a `source_id` the key may not replace |
| 413 | `too_large` | Upload over the limit |
| 415 | `unsupported_type` | Not a PDF, text or Markdown file |
| 422 | `invalid_request` | A missing, unknown or out-of-range field; the message names it and never repeats the value |
| 429 | `overloaded` | Import queue or concurrency limit full; see `Retry-After` |
| 500 | `internal_error` | "Something went wrong." The details are only in the server log |
| 503 | `service_unavailable`, `not_ready` | A model, Postgres or Qdrant cannot be reached |
| 507 | `storage_full` | Storage limit reached |

Every response carries `X-Request-ID`. A client's own value is kept if it matches `[A-Za-z0-9._-]{1,64}`.

## Limits

| Limit | Value |
| --- | --- |
| File size | 25 MB; the whole upload body may be 64 KB larger for the form |
| `source_id` / `source_url` | 500 / 2,000 characters; the URL must be `http` or `https` |
| `metadata` | 20 text entries, keys up to 64 and values up to 500 characters |
| `Idempotency-Key` | 200 characters |
| `question` | 1–4,000 characters |
| `limit` (search, answers) | 1–20, default 8 |
| `document_ids` | 1–100 |
| `limit` (document list) | 1–100, default 50 |
| Running at once, per process | 4 answers (`MARGIN_MAX_CONCURRENT_ANSWERS`), 8 searches (`MARGIN_MAX_CONCURRENT_SEARCHES`); the next ones wait up to 10 seconds, then `429` |

## Shapes

**Document**

```json
{
  "id": "uuid",
  "version_id": "uuid",
  "source_id": "ticket-1",
  "source_url": "https://example.com/ticket-1",
  "filename": "plan.pdf",
  "media_type": "application/pdf",
  "metadata": {"team": "launch"},
  "status": "ready",
  "pages": 3,
  "passages": 12,
  "latest_job": {"...": "a Job"},
  "created_at": "2026-12-30T10:00:00Z"
}
```

`status` is that of the newest version (`importing`, `ready` or `failed`), and `latest_job`, `filename`, `media_type`, `pages` and `passages` describe that version too. `version_id` is the published version, which is what search uses; before the first publication it is the newest one.

**Job**

```json
{
  "id": "uuid",
  "kind": "import",
  "document_id": "uuid",
  "version_id": "uuid",
  "status": "processing",
  "phase": "embedding",
  "done": 100,
  "total": 340,
  "reason": null,
  "next_attempt_at": null,
  "created_at": "2026-12-30T10:00:00Z",
  "finished_at": null
}
```

`kind` is `import` or `delete`; `status` is `queued`, `processing`, `ready` or `failed`. `reason` is `{"code", "message"}` when something went wrong, and `next_attempt_at` is set while a job waits to be tried again.

## `GET /v1/library`

The library this key opens, and whether the key may upload and delete.

```json
{"id": "uuid", "name": "docs", "can_write": true}
```

## `POST /v1/documents`

Upload a PDF, `.txt` or `.md` file as `multipart/form-data`. Fields: `file` (required), `source_id`, `source_url`, `metadata` (a JSON object as text). Any other field is a `422`.

```bash
curl -H "Authorization: Bearer $MARGIN_KEY" -H "Idempotency-Key: plan-1" \
  -F "file=@plan.pdf" -F "source_id=ticket-1" -F 'metadata={"team":"launch"}' \
  http://localhost:8000/v1/documents
```

Returns `202` with `{"document": Document, "job": Job}`. Uploading the same `source_id` again replaces the content with a new version; without a `source_id`, identical bytes are recognised. Repeating a request with the same `Idempotency-Key` returns the same job.

## `GET /v1/documents`

Newest first. Query: `status`, `limit`, `cursor`.

```bash
curl -H "Authorization: Bearer $MARGIN_KEY" \
  "http://localhost:8000/v1/documents?status=ready&limit=20"
```

Returns `{"items": [Document], "next_cursor": "..." | null}`.

## `GET /v1/documents/{id}`

```bash
curl -H "Authorization: Bearer $MARGIN_KEY" http://localhost:8000/v1/documents/$ID
```

## `GET /v1/documents/{id}/file`

The original bytes of the published version, or of `?version_id=` (a replaced version stays for 24 hours). Range requests work. Text files are sent as `text/plain; charset=utf-8`, never as HTML, with `nosniff` and a sandboxing Content Security Policy.

```bash
curl -OJ -H "Authorization: Bearer $MARGIN_KEY" \
  "http://localhost:8000/v1/documents/$ID/file?version_id=$VERSION"
```

## `DELETE /v1/documents/{id}`

The document disappears from every route and from search at once; the worker then removes the stored copies.

```bash
curl -X DELETE -H "Authorization: Bearer $MARGIN_KEY" http://localhost:8000/v1/documents/$ID
```

Returns `202` with `{"job": Job}`.

## `GET /v1/jobs/{id}`

Jobs stay readable after their document is deleted.

```bash
curl -H "Authorization: Bearer $MARGIN_KEY" http://localhost:8000/v1/jobs/$JOB
```

## `POST /v1/search`

One search with reranking, without planning or passage expansion.

```bash
curl -H "Authorization: Bearer $MARGIN_KEY" -H "Content-Type: application/json" \
  -d '{"question": "When is the launch?", "limit": 5}' \
  http://localhost:8000/v1/search
```

```json
{
  "passages": [
    {
      "document_id": "uuid",
      "version_id": "uuid",
      "document": "plan.pdf",
      "page": 2,
      "passage": 4,
      "score": 0.97,
      "text": "The launch is planned for May.",
      "source_url": "https://example.com/ticket-1"
    }
  ],
  "reranked": true
}
```

Without `document_ids` the whole library is searched. With them, one unknown, foreign, deleted or not yet published ID refuses the whole request with `404`. No match gives an empty list.

`reranked` is `true` when reranking succeeded, `false` when it failed and the fused order was used, and `null` when there was nothing to rerank.

## `POST /v1/answers`

Same request as search, plus `stream`.

```bash
curl -N -H "Authorization: Bearer $MARGIN_KEY" -H "Content-Type: application/json" \
  -d '{"question": "When is the launch?", "stream": true}' \
  http://localhost:8000/v1/answers
```

Without `stream`:

```json
{
  "answer": "The launch is planned for May [1].",
  "citations": [
    {
      "source_id": 1,
      "document": "plan.pdf",
      "page": 2,
      "chunk_id": 4,
      "score": 0.97,
      "snippet": "The launch is planned for May.",
      "document_id": "uuid",
      "version_id": "uuid",
      "source_url": "https://example.com/ticket-1"
    }
  ],
  "reranked": true
}
```

With `stream`, the response is `text/event-stream`:

```text
event: retrieval
data: {"reranked": true}

event: citations
data: [{"source_id": 1, "...": "..."}]

event: delta
data: {"text": "The launch"}

event: done
data: {}
```

Retrieval runs before the response starts, so its failures are ordinary status codes. A failure while the answer is being written ends the stream with `event: error` and the usual error body, without `done`. Closing the connection ends the model request.

With no matching passages the answer is "I couldn't find any relevant context in the uploaded documents." with no citations.

## `GET /health` and `GET /ready`

Neither needs a key. `/health` answers `{"status": "ok"}` while the process runs. `/ready` checks that Postgres answers with current migrations and that Qdrant answers and holds the search alias; otherwise `503` with `Not ready: postgres` or `Not ready: qdrant`.

```bash
curl http://localhost:8000/ready
```
