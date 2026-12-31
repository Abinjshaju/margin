# Roadmap

This roadmap separates improvements that preserve the local showcase from changes required for a hosted product.

## Near-term showcase quality

- Deterministic tests for chunking, RRF, citation construction, and SSE parsing are in place (`tests/test_chunking.py`, `tests/test_retrieval_steps.py`, `tests/test_core_behaviors.py`, `frontend/src/api.test.ts`).
- Add Playwright end-to-end coverage for upload, streamed answer, citation navigation, and highlighting.
- Lazy-load PDF/Markdown dependencies to reduce the initial frontend bundle.
- Tokenizer-aware chunking (`tokens-256`, `tokens-384`) is implemented and tested as an option (Stage 1); `chars-4000` remains the app default because the token options did not improve answers (see `docs/evaluation/stage-1.md`).
- Add structured logging for extraction and reranker fallbacks.
- Add a second legally redistributable evaluation document to reduce fixture overfitting.
- Measured retrieval latency, generation timing/token counts, and equivalent paid-API cost reporting are implemented in `docs/evaluation/stage-1.md` (Stage 1), with public answer grades.
- Repository license (`Apache-2.0` in `LICENSE` / `NOTICE`) is added.

## Retrieval quality experiments

- Better keyword splitting: Stage 1 measured one tokenizer that found more documents without clearly better answers (see `docs/evaluation/stage-1.md`), so words are still split at whitespace.
- Citation entailment verification after generation.
- Persisted geometric extraction coordinates for exact PDF highlights.
- OCR path for scanned PDFs with explicit cost and security controls.

## Reliability and operations

- Structured logs and a view of model outages.
- Automated dependency, secret, image, and static security scans in CI.
- Backup/restore and tested volume migration procedures.
- Load test burst behavior rather than extrapolating from daily averages.

## Required for the public internet

- User accounts and permissions within a library; today a key opens a whole library.
- TLS, managed secrets, quotas per key, audit logs, observability and cost controls.
- Backups, retention rules and malware scanning.
- Privacy policy, terms, data processing decisions, and incident response.

## Scaling direction

One Postgres, one Qdrant, one API and one worker share 2 GB of memory. The first things to grow, once measurements ask for it, are the worker (several can share the queue) and Qdrant's memory (its compressed vectors stay in memory). After that come API replicas, object storage for the original files and dedicated model servers.

Each stage should be introduced in response to measured constraints, not added merely to make the architecture look larger.
