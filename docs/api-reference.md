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
  "k": 5,
  "document_id": "uuid"
}
```

Fields:

| Field | Constraint | Meaning |
| --- | --- | --- |
| `question` | 1–4,000 characters | User question |
| `k` | 1–20, default 4 | Final passages supplied as sources |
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
  ]
}
```

`sources` is a backwards-compatibility alias and currently duplicates `citations` in server responses.

## `POST /chat/stream`

The request body matches `/chat`. Response content type is `text/event-stream`.

Event sequence:

```text
event: citations
data: [{...citation metadata...}]

event: delta
data: {"text":"The"}

event: delta
data: {"text":" answer"}

event: done
data: {}
```

Nginx buffering is disabled for `/api/` so deltas reach the browser immediately.

## Error model

FastAPI returns JSON with a `detail` field for validation, ingestion, retrieval, or generation failures. Avoid exposing raw exception strings in a public deployment; the current broad upload fallback is acceptable only for local debugging and is tracked as a hardening item.
