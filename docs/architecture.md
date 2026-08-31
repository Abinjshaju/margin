# Architecture

## System boundary

Margin has two runtime services and one external model provider:

```text
Browser
  │ HTTP / SSE
  ▼
Nginx + React frontend (:3000)
  │ /api/* on the Compose network
  ▼
FastAPI backend (:8000)
  ├─ PyMuPDF4LLM / PyMuPDF
  ├─ embedded ChromaDB → named Docker volume
  ├─ BM25 in application memory
  ├─ FlashRank ONNX model in application process
  └─ OpenAI HTTPS API → embeddings and chat generation
```

Nginx serves built frontend assets and proxies `/api/` to the backend. FastAPI does not serve or compile the React application.

## Backend layers

### HTTP layer

- `margin/main.py`: FastAPI construction, constrained CORS, metadata, and `/health`.
- `margin/routes/documents.py`: multipart PDF upload boundary.
- `margin/routes/chat.py`: synchronous JSON answers and SSE streaming answers.
- `margin/models/schemas.py`: request/response validation and citation contracts.

Routes translate HTTP failures but delegate domain work to services.

### Service layer

- `ingestion.py`: file validation, extraction, chunking, embedding, and persistence.
- `retrieval.py`: dense retrieval, BM25, RRF, and FlashRank.
- `generation.py`: prompt construction, citation metadata, OpenAI generation, and SSE formatting.

### State

Chroma persists under `data/chroma` in source development and `/app/data/chroma` in Docker. The Compose named volume survives container recreation. There is no relational application database, user table, conversation store, or document ownership model.

The browser holds:

- The uploaded PDF object URL for preview.
- Current document ID.
- Chat messages and citation state.
- Current PDF page, zoom, and selected citation.

Refreshing the browser clears that UI session.

## Upload sequence

1. Browser sends multipart `POST /api/documents`.
2. Nginx enforces a 26 MiB multipart-envelope limit and rate limit.
3. FastAPI validates the `.pdf` suffix.
4. Ingestion reads at most 25 MB plus one byte and validates the `%PDF-` signature.
5. PyMuPDF opens the document.
6. PyMuPDF4LLM extracts page-scoped Markdown; plain PyMuPDF text is the fallback.
7. Pages are chunked without crossing page boundaries.
8. OpenAI embeds every chunk.
9. Chroma stores text, embedding, document ID, filename, page, and chunk ID.
10. The API returns a document ID and indexing statistics.

## Question sequence

1. Browser sends the question, `document_id`, and `k`.
2. Pydantic bounds question length and result count.
3. OpenAI embeds the question.
4. Chroma returns dense candidates filtered to the current document.
5. BM25 ranks stored chunks for the same document.
6. RRF merges dense and sparse rankings.
7. FlashRank reranks up to 25 candidates and returns the best `k`.
8. Generation formats numbered sources and sends them to the chat model.
9. `/chat/stream` emits citations, deltas, and completion as SSE events.
10. React renders Markdown and replaces citation references with interactive controls.
11. PDF.js opens the cited page and highlights text-layer fragments matching the source snippet.

## Failure and fallback behavior

- Layout-aware extraction failure falls back to plain text extraction.
- FlashRank failure falls back to the RRF order.
- Empty retrieval returns an explicit no-context answer.
- API and stream failures appear as an assistant error message in the UI.
- Chroma is local; volume loss means indexed content must be uploaded again.

## Deliberate separation

- React owns presentation and client state.
- Nginx owns static delivery, same-origin proxying, SSE proxy behavior, and basic HTTP controls.
- FastAPI owns contracts and RAG orchestration.
- OpenAI owns embedding and generation inference.
- Chroma owns local vector persistence.

This separation allows the frontend to become a submodule or independent repository later without changing the API design.
