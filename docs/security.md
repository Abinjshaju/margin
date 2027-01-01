# Security model

## Intended threat model

Margin runs on a trusted computer or a private network. Its API serves several projects of the same owner: a key opens one library and nothing else. Compose publishes only the web app and the API, on `127.0.0.1` by default; Postgres and Qdrant are reachable only inside Docker.

It is **not ready for the public internet**: it has no TLS of its own, no user accounts and no malware scanning.

## Data flow and privacy

When a document is uploaded:

1. The API stores the original file, and the worker reads it in a separate, limited process.
2. Its passages are sent to the configured embedding provider (OpenAI by default).
3. The original file stays in the `margin_files` volume, text and metadata in Postgres, vectors in Postgres and Qdrant.
4. A question is sent to the chat provider once to plan the search, and once more with the passages found (up to 12,500 prompt tokens, `MARGIN_PROMPT_TOKENS`).
5. Finished answers and searches are stored in Postgres for up to 24 hours ([response cache](operations.md#response-cache)).
6. Deleting a document removes it from search and forgets every stored response of its library at once; the worker then removes its file, passages and vectors.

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
- `.env` and local data are excluded from Docker build contexts.
- Every container runs as an unprivileged user on a read-only file system, without Linux capabilities, and with a memory limit.
- API keys carry 256 bits of randomness; only their SHA-256 hash is stored. A request for another library's document gets the same 404 as one that does not exist.
- Access groups limit a key to part of its library. They are checked in Qdrant during the search and again in Postgres when the text is loaded, and stored responses are never shared between keys with different groups.
- Document text can't close the block that marks it as quoted material in the prompt.
- Model calls have a time limit, and a model that keeps failing is left alone for a while.
- Documents are read in a child process with memory and time limits.
- Multi-stage images omit builder toolchains from runtime images.
- Compose sets `no-new-privileges` and binds published ports to loopback unless `MARGIN_BIND_ADDRESS` is set.
- Nginx limits the multipart request envelope to 26 MiB while FastAPI enforces the authoritative 25 MiB PDF limit; Nginx also applies a basic per-IP API request rate.
- Nginx adds CSP, clickjacking, MIME-sniffing, referrer, and browser-permission headers.
- FastAPI CORS defaults to local frontend origins and limited methods/headers.
- Questions are limited to 4,000 characters and `k` is bounded from 1 to 20.
- Upload reads are bounded, filenames are reduced to a basename, and the content must match the file type.
- pypdfium2 text extraction does not execute JavaScript embedded in a PDF.
- ONNX Runtime, which runs the reranker, sends usage telemetry to Microsoft by default; Margin turns that off (`ORT_DISABLE_TELEMETRY=1`).
- The model has no tools, shell, external actions, or write-capable agent loop.

## Known limitations

### Keys, not users

Whoever holds a key can read every document of its access groups and use the configured models. Access groups belong to keys; there are no user accounts, so a project that serves several people has to choose the right key for each. Keyword ranking uses word counts of the whole library, so in principle scores can hint at how common a word is in documents a key can't see. A key does not expire; revoke it with `margin key revoke`.

### Prompt injection

Documents and questions can contain instructions that conflict with the system prompt. Grounding instructions help answer quality but are not a robust isolation mechanism. Margin does not detect injection attempts. In a small trial with a local model (8 planted instructions, one try each), 2 were followed: one false statement was repeated and one image link was copied. The web app loads no outside images; other clients should not either.

### PDF validation is shallow

Extension and magic-byte checks reject obvious non-PDF uploads, but they do not perform antivirus scanning, content disarm and reconstruction, decompression-bomb analysis, or strict PDF conformance validation.

### Denial of service and cost abuse

Basic limits exist, but expensive extraction, embedding, reranking, and generation can still consume CPU, memory, bandwidth, and paid API quota. The Nginx IP rate is not identity-aware and is unsuitable behind arbitrary shared proxies without trusted proxy configuration.

### Local persistence

Documents remain in the Docker volumes after `docker compose down`. It is not encrypted by the application and follows host filesystem protections.

### Error disclosure

Unexpected errors are logged on the server with a request ID, and the client gets that ID with a general message. Logs contain no question or document text.

### Supply chain and image lifecycle

Lockfiles improve reproducibility, but base image tags are not pinned to immutable digests in source. Dependency and container scanning are not yet automated in CI.

## Before any hosted deployment

At minimum:

1. Put TLS and a trusted reverse proxy or gateway in front of the application.
2. Add user accounts and permissions within a library if several people share one.
3. Add quotas per key, request timeouts and cost budgets.
4. Add malware scanning.
5. Add backups, secret management, key rotation, audit logs and retention rules.
6. Pin and scan images and dependencies in CI.
7. Run an application and LLM-specific threat model and penetration test.

## Repository release checklist

- Confirm `.env` is untracked and ignored.
- Search the entire Git history for secrets, not only the current tree.
- Confirm `LICENSE` and `NOTICE` remain present and consistent with Apache-2.0.
- Configure a private GitHub security-reporting channel.
- Enable secret scanning, dependency alerts, and branch protection where available.
- Keep third-party PDFs out of Git. Use publisher-hosted download scripts only when their terms permit local use, and do not imply that Margin's license covers downloaded material.
