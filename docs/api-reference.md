# API reference

FastAPI generates interactive local documentation at `http://localhost:8000/docs`. Docker users normally call the API through `http://localhost:3000/api`.

## `GET /health`

Response:

```json
{"status":"ok"}
```

This verifies process availability, not OpenAI connectivity, Chroma writeability, or model readiness.

## `POST /documents`

Multipart field: `file`.

Constraints:

- Filename must end in `.pdf`.
- File must begin with the PDF signature `%PDF-`.
- Maximum application size is 25 MB.
- PDF must contain extractable text; OCR is not enabled.

Example:

```bash
curl -F "file=@tests/fixtures/margin-synthetic-benchmark.pdf" \
  http://localhost:3000/api/documents
```

Response:

```json
{
  "document_id": "uuid",
  "filename": "margin-synthetic-benchmark.pdf",
  "chunks": 31,
  "pages_processed": 30,
  "status": "indexed"
}
```

## `POST /chat`

Request:

```json
{
  "question": "What were total automotive revenues?",
  "k": 8,
  "document_id": "uuid"
}
```

Fields:

| Field | Constraint | Meaning |
| --- | --- | --- |
| `question` | 1–4,000 characters | User question |
| `k` | 1–20, default 8 | Matching places in the documents to retrieve (one place crossing pages can produce multiple sources) |
| `document_id` | Optional UUID string | Chroma metadata filter |

The frontend always supplies `document_id`. Omitting it searches every stored document and is unsuitable for multi-user isolation.

Response:

```json
{
  "answer": "The answer contains inline references [1].",
  "citations": [
    {
      "source_id": 1,
      "document": "document.pdf",
      "page": 4,
      "chunk_id": 3,
      "score": 0.97,
      "snippet": "Relevant source text...",
      "document_id": "uuid"
    }
  ],
  "sources": [
    {
      "source_id": 1,
      "document": "document.pdf",
      "page": 4,
      "chunk_id": 3,
      "score": 0.97,
      "snippet": "Relevant source text...",
      "document_id": "uuid"
    }
  ],
  "reranked": true
}
```

`sources` is a backwards-compatibility alias and currently duplicates `citations` in server responses.

Every `/chat` response includes `reranked`, including responses with no context:

| Value | Meaning |
| --- | --- |
| `true` | FlashRank successfully reranked the retrieved candidates |
| `false` | Reranking failed; the answer uses the existing fused candidate order |
| `null` | Reranking was disabled or unnecessary (zero or one candidate) |

A reranker download, initialization or scoring failure does not fail the answer.
The reranking service logs one warning with exception information, without
including the question or document text in its log message. Citation scores
retain their existing semantics: reranker scores after success, original
candidate scores when using the fused-order fallback.

Example with no context:

```json
{
  "answer": "I couldn't find any relevant context in the uploaded documents.",
  "citations": [],
  "sources": [],
  "reranked": null
}
```

## `POST /chat/stream`

The request body matches `/chat`. Response content type is `text/event-stream`.

Event sequence:

```text
event: retrieval
data: {"reranked":true}

event: citations
data: [{...citation metadata...}]

event: delta
data: {"text":"The"}

event: delta
data: {"text":" answer"}

event: done
data: {}
```

The first event is always `retrieval`, before `citations` or any model-generated
delta. Its `reranked` field uses the same `true`, `false`, or `null` meanings as
the JSON response. A stream with no context begins with
`event: retrieval` and `data: {"reranked":null}`, followed by empty citations,
the no-context answer delta, and `done`. The frontend ignores unknown
events, including `retrieval`, continues rendering citations and answer text, and
treats `event: error` or a stream ending without `event: done` as a failure.

Nginx buffering is disabled for `/api/` so deltas reach the browser immediately.

## Error model

FastAPI returns JSON with a `detail` field for validation, ingestion, retrieval, or generation failures. Intentional `HTTPException` validation errors preserve their status and detail, while unexpected 500 errors and mid-stream SSE errors (`event: error`) return generic messages and log full tracebacks server-side.
