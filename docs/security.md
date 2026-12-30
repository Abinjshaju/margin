# Security model

## Intended threat model

Margin is intended for one developer cloning the repository and running it on a trusted local machine. Compose binds ports 3000 and 8000 to `127.0.0.1` by default.

The current design is **not safe to expose directly to the public internet or an untrusted LAN**.

## Data flow and privacy

When a PDF is uploaded:

1. The local backend reads and extracts it.
2. Extracted chunks are sent to the configured embedding provider (OpenAI by default).
3. Extracted text, metadata, and embeddings are persisted in local Chroma storage.
4. By default (`steps=True`), each question on a non-empty index is sent to the configured chat provider once more for short query planning, and then expanded excerpts (up to `12,500` prompt tokens by default via `MARGIN_PROMPT_TOKENS`) are sent to the configured chat provider for generation.
5. The original PDF remains in browser memory for preview and is not persisted by Margin.

Per-job provider settings and credential precedence are described in
[Architecture](architecture.md#model-providers). Judge configuration is independent
and defaults to Groq; normal document QA does not call the judge. Localhost
providers receive the same document data as remote providers would.

Custom provider URLs use only their explicit `MARGIN_<JOB>_API_KEY`, with the
`ollama` placeholder for keyless loopback hosts. OpenAI/Groq default keys are
eligible only at the default endpoint or a custom HTTPS URL whose hostname is
exactly the corresponding provider (`api.openai.com` for embedding/chat,
`api.groq.com` for judge). They are never forwarded to other custom hosts,
including localhost. Other custom remote hosts without an explicit job key fail
with `MARGIN_<JOB>_API_KEY is not set`.

Do not use documents whose handling conflicts with the selected provider's account terms, organizational policy, or privacy requirements.

## Existing controls

- `.env`, local vector data, model-independent private docs, and generated files are ignored by Git.
- `.env` and Chroma data are excluded from Docker build contexts.
- Backend runtime uses a dedicated non-root UID/GID.
- Multi-stage images omit builder toolchains from runtime images.
- Compose sets `no-new-privileges` and binds published ports to loopback.
- Nginx limits the multipart request envelope to 26 MiB while FastAPI enforces the authoritative 25 MiB PDF limit; Nginx also applies a basic per-IP API request rate.
- Nginx adds CSP, clickjacking, MIME-sniffing, referrer, and browser-permission headers.
- FastAPI CORS defaults to local frontend origins and limited methods/headers.
- Questions are limited to 4,000 characters and `k` is bounded from 1 to 20.
- Upload reads are bounded, filenames are reduced to a basename, and content must start with `%PDF-`.
- pypdfium2 text extraction does not execute JavaScript embedded in a PDF.
- ONNX Runtime, which runs the reranker, sends usage telemetry to Microsoft by default; Margin turns that off (`ORT_DISABLE_TELEMETRY=1`).
- The model has no tools, shell, external actions, or write-capable agent loop.

## Known limitations

### No authentication or authorization

Anyone who can reach the API can upload, query, and spend the selected provider's credits or compute resources. `document_id` is a filter, not an authorization boundary.

### No tenant isolation

Chunks share a Chroma collection per embedding model. Omitting `document_id` searches across stored documents in that collection. Model-specific collections prevent mixing embedding models; they provide no user isolation. Never claim multi-user privacy from the current metadata filter.

### Prompt injection

Documents and questions can contain instructions that conflict with the system prompt. Grounding instructions help answer quality but are not a robust isolation mechanism. Margin does not currently detect or classify injection attempts.

### PDF validation is shallow

Extension and magic-byte checks reject obvious non-PDF uploads, but they do not perform antivirus scanning, content disarm and reconstruction, sandboxed parsing, decompression-bomb analysis, or strict PDF conformance validation.

### Denial of service and cost abuse

Basic limits exist, but expensive extraction, embedding, reranking, and generation can still consume CPU, memory, bandwidth, and paid API quota. The Nginx IP rate is not identity-aware and is unsuitable behind arbitrary shared proxies without trusted proxy configuration.

### Local persistence

Indexed content remains in the Docker volume after `docker compose down`. It is not encrypted by the application and follows host filesystem protections.

### Error disclosure

Unexpected route and SSE stream errors are logged server-side with tracebacks under stable operation labels (`document_upload`, `chat_retrieval`, `chat_generation`, `chat_stream_retrieval`, `chat_stream_generation`) and return generic client messages, while intentional `HTTPException` validation errors preserve their status and detail.

### Supply chain and image lifecycle

Lockfiles improve reproducibility, but base image tags are not pinned to immutable digests in source. Dependency and container scanning are not yet automated in CI.

## Before any hosted deployment

At minimum:

1. Add identity, authentication, authorization, and document ownership.
2. Enforce tenant filters server-side from authenticated identity, never from client input alone.
3. Put TLS and a trusted reverse proxy or gateway in front of the application.
4. Remove direct backend publication and restrict internal networks.
5. Add identity-aware quotas, concurrency controls, request timeouts, and cost budgets.
6. Add malware scanning and sandboxed document processing.
7. Replace embedded Chroma with a secured network service that supports the intended tenancy model.
8. Add secret management, key rotation, audit logs, redaction, retention, and deletion workflows.
9. Pin and scan images and dependencies in CI.
10. Run an application and LLM-specific threat model and penetration test.

## Repository release checklist

- Confirm `.env` is untracked and ignored.
- Search the entire Git history for secrets, not only the current tree.
- Confirm `LICENSE` and `NOTICE` remain present and consistent with Apache-2.0.
- Configure a private GitHub security-reporting channel.
- Enable secret scanning, dependency alerts, and branch protection where available.
- Keep third-party PDFs out of Git. Use publisher-hosted download scripts only when their terms permit local use, and do not imply that Margin's license covers downloaded material.
