# Roadmap

This roadmap separates improvements that preserve the local showcase from changes required for a hosted product.

## Near-term showcase quality

- Add deterministic unit tests for chunking, RRF, citation construction, and SSE parsing.
- Add Playwright end-to-end coverage for upload, streamed answer, citation navigation, and highlighting.
- Lazy-load PDF/Markdown dependencies to reduce the initial frontend bundle.
- Replace character chunk sizes with tokenizer-aware limits.
- Add structured logging for extraction and reranker fallbacks.
- Cache or bake the FlashRank model so container recreation does not require a first-query download.
- Add a second legally redistributable evaluation document to reduce fixture overfitting.
- Add measured retrieval latency, generation latency, and cost reporting.
- Choose and add a repository license.

## Retrieval quality experiments

- On-disk or external lexical index instead of in-memory BM25 caching.
- Better tokenization and normalization for tables, identifiers, and numbers.
- Adjacent-chunk expansion or parent-child retrieval for split evidence.
- Query rewriting only when benchmark evidence justifies its cost.
- Citation entailment verification after generation.
- Persisted geometric extraction coordinates for exact PDF highlights.
- OCR path for scanned PDFs with explicit cost and security controls.

## Reliability and operations

- Generic client errors plus structured internal exception logs.
- Readiness check covering Chroma and configured model access.
- Timeouts, cancellation propagation, bounded concurrency, and graceful SSE shutdown.
- Automated dependency, secret, image, and static security scans in CI.
- Backup/restore and tested volume migration procedures.
- Load test burst behavior rather than extrapolating from daily averages.

## Required for multi-user hosting

- Authentication and server-derived tenant identity.
- Document ownership, authorization, retention, and deletion.
- Networked vector database with tenant-aware filtering.
- Durable document/object storage and a job queue for ingestion.
- Background workers separated from request-serving API processes.
- TLS, managed secrets, quotas, audit logs, observability, and cost controls.
- Malware scanning and sandboxed PDF processing.
- Privacy policy, terms, data processing decisions, and incident response.

## Scaling direction

For the current target of roughly 500 queries per day, one healthy backend can be sufficient if burst concurrency and OpenAI limits are measured. Do not horizontally replicate the current backend against one embedded Chroma volume.

A plausible hosted evolution is:

```text
CDN / TLS gateway
  → authenticated API replicas
  → ingestion queue → isolated workers
  → object storage + relational metadata database
  → networked vector database
  → managed model APIs or dedicated inference services
```

Each stage should be introduced in response to measured constraints, not added merely to make the architecture look larger.
