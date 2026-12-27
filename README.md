# Margin

Margin is a citation-first PDF question-answering showcase. It combines layout-aware document ingestion, hybrid retrieval, local cross-encoder reranking, grounded OpenAI generation, and a React PDF workspace that takes every citation back to highlighted source text.

This repository is designed to be **cloned and run locally with Docker Compose**. It is not hosted as a public service and is not presented as a production-ready multi-user platform.

## Demo

![Margin demo: upload a PDF, ask a grounded question, and open highlighted citation evidence](docs/assets/margin-demo.gif)

The walkthrough uses the repository-owned synthetic benchmark PDF: upload, indexing, grounded question answering, numbered citations, source navigation, and visible PDF text highlights are all running through the Docker Compose stack.

| Upload workspace | Citation-linked evidence |
| --- | --- |
| ![Margin PDF upload screen](docs/assets/margin-upload.png) | ![Margin answer with the cited PDF evidence highlighted](docs/assets/margin-citation-highlight.png) |

All organizations, products, and figures shown in the demo are fictional test data included with the repository.

## What it demonstrates

- Layout-aware PDF extraction with PyMuPDF4LLM, including Markdown tables.
- Page-preserving chunks and metadata for auditable citations.
- Dense OpenAI embeddings plus BM25 lexical retrieval.
- Reciprocal Rank Fusion (RRF) across incompatible retrieval score spaces.
- Local FlashRank cross-encoder reranking.
- Strictly grounded answers with page and snippet references.
- Server-Sent Events (SSE) for token-by-token responses.
- React, TypeScript, PDF.js, Markdown rendering, citation navigation, and evidence highlights.
- Multi-stage Docker builds, an Nginx reverse proxy, health checks, and persistent Chroma storage.
- A repository-owned synthetic benchmark covering direct facts, financial tables, multi-hop synthesis, and technical summarization.

## Quick start with Docker

Requirements: Docker Engine with Docker Compose and an OpenAI API key.

```bash
git clone <your-fork-or-clone-url>
cd <repository-directory>
cp .env.example .env
```

Put your key in `.env`:

```ini
OPENAI_API_KEY=your_openai_api_key_here
```

Build and start Margin:

```bash
docker compose up --build -d
```

Open [http://localhost:3000](http://localhost:3000). The API documentation is available locally at [http://localhost:8000/docs](http://localhost:8000/docs).

```bash
# Inspect service health and logs
docker compose ps
docker compose logs -f

# Stop services while preserving indexed documents
docker compose down

# Stop services and delete the Chroma volume
docker compose down -v
```

The first retrieval can take longer because FlashRank downloads its reranking model. Uploading and asking questions call OpenAI and may incur API charges.

## How a question moves through Margin

```text
PDF upload
  → layout-aware page extraction
  → structure-preserving chunks
  → OpenAI embeddings
  → Chroma persistence

Question
  → dense vector candidates + BM25 candidates
  → Reciprocal Rank Fusion
  → FlashRank cross-encoder reranking
  → grounded OpenAI generation
  → SSE tokens + source metadata
  → clickable citation + PDF text highlight
```

## Documentation index

Start with [the documentation map](docs/README.md), or go directly to:

| Document | Use it for |
| --- | --- |
| [Getting started](docs/getting-started.md) | Docker setup, configuration, first run, and teardown |
| [Architecture](docs/architecture.md) | Components, search steps and index adapter, model providers and credential scope, request flows, persistence, and boundaries |
| [Retrieval pipeline](docs/retrieval-pipeline.md) | Why each RAG stage exists and its trade-offs |
| [API reference](docs/api-reference.md) | HTTP contracts, reranking status, SSE events, and example requests |
| [Development guide](docs/development.md) | Local backend/frontend workflows and change locations |
| [Testing and evaluation](docs/testing.md) | Fast tests, pinned dataset preparation, document metrics, and paid benchmarks |
| [Security model](docs/security.md) | Current controls, threat model, limitations, and hardening path |
| [Troubleshooting](docs/troubleshooting.md) | Common Docker, model, PDF, streaming, and persistence failures |
| [Roadmap](docs/roadmap.md) | Known limitations and staged upgrade plan |
| [Agent guide](AGENTS.md) | Concise repository context and safe operating rules for AI agents |
| [Contributing](CONTRIBUTING.md) | Change workflow and review expectations |
| [Security policy](SECURITY.md) | Private vulnerability reporting guidance |

## Repository map

```text
margin/                  FastAPI application and RAG services
  main.py                App configuration, middleware, health endpoint
  routes/                HTTP upload and chat endpoints
  services/              PDF ingestion, providers, storage, and generation
    extraction.py        Page-preserving PDF extraction
    chunking.py          Character baseline and token-bounded page chunks
    tokens.py / ranker.py Shared tokenizer counts and FlashRank lifecycle
    providers.py         Per-job model settings, clients, and embeddings
    vector_store.py      Local Chroma paths and collections
    records.py           Typed page, indexed chunk, and candidate records
    search/              Config, index adapter, BM25 cache, keyword tokens, fusion, reranking, pipeline
    retrieval.py         Application wrapper returning search items
  models/                Pydantic API contracts
frontend/                Vite + React + TypeScript application
  src/api.ts             Sole frontend/API boundary
  src/components/        Upload, PDF, and chat workspaces
  nginx.conf             Static serving, /api proxy, SSE, security headers
tests/                   Security boundary tests and paid RAG benchmark
  evals/                 Offline dataset and metric tests using tiny Parquet fixtures
evals/                   Dataset preparation, search comparisons, metrics, and results
  dataset.py             Prepare and load question splits and sampled documents
  download.py            Pinned revision, HTTPS acquisition, size and hash verification
  parquet.py             Bounded ID/source and text passes over Parquet
  sampling.py            Source quotas, deterministic priorities, and question split
  metrics.py             Document recall, MRR, nDCG, and paired bootstrap
  options.py             Frozen RunOptions shared by CLI, runner and stages
  runner.py              Resumable quality comparisons and independent speed pass
  indexing.py            Isolated indexes with completion markers
  embed_cache.py         Durable SQLite embedding cache
  results.py             Fingerprinted raw logs and complete-run summaries
  preparation.py         Shared sample validation, tokenizer checks, and index identity
  answers.py             Two-phase held-out answer generation
  question_selection.py  Type-balanced held-out question sampling
  citations.py           Inline citation parsing and source validation
  answer_summary.py      Answer token, timing, and citation aggregation
  judge.py               Blinded, rate-limited answer judging with resumable logs
  grading_prompt.py      Judge prompt, untrusted-answer delimiters, and strict parser
  rate_limits.py         Free-tier RPM/RPD/TPM/TPD limits and 429 retry-after handling
  grade_summary.py       Per-variant grade stats and paired bootstrap differences
  labels.py              Formula-safe human label CSV export and Cohen's kappa
  compare.py             Paired bootstrap comparison across two finished search logs
  pricing.py             Named price table for equivalent paid-API cost estimates
  report_inputs.py       Validation and loading of committed evaluation summaries
  report.py              Deterministic Stage 1 Markdown and JSON report generator
  cli.py                 Subcommand dispatch for prepare, run, answers, judge, label, agreement, compare, and report
  Modelfile              16K-context Ollama definition for margin-gemma4
  smoke.py               Offline invented fixture with fake vectors and ranker
  results/               Complete benchmark summaries generated by full runs
.github/workflows/       Backend, smoke, and frontend CI checks
scripts/                 Synthetic fixture generator and optional document downloader
docker/                  Container-specific run documentation
docs/                    Architecture, operations, and maintenance guides
Dockerfile               Multi-stage FastAPI image
docker-compose.yml       Local two-service orchestration and Chroma volume
eval_benchmark.py        Human-readable benchmark scorecard
LICENSE / NOTICE         Apache-2.0 terms and project attribution
```

## Important scope and limitations

- Margin is single-user and has no authentication or tenant isolation.
- Uploaded text and vector data persist in a local Docker volume until it is deleted.
- Document content is sent to OpenAI for embeddings and selected context is sent for answer generation.
- Prompt injection resistance is instruction-based, not a security boundary.
- BM25 is cached in memory across up to 8 recent scopes for a single process and is intended for showcase-scale corpora.
- Embedded Chroma storage is appropriate for one backend instance, not horizontally scaled writers.
- Existing documents indexed under earlier defaults keep their stored passages and must be uploaded again to use the new `tokens-384` chunking.
- Citation highlighting matches returned snippets against the PDF.js text layer; complex scans and unusual layouts may produce approximate highlights.
- Evaluation preparation samples 20,000 documents from the pinned EnterpriseRAG-Bench corpus. This is easier than its full corpus; sample scores must not be compared with its public leaderboard.

Read [Security](docs/security.md) and [Roadmap](docs/roadmap.md) before adapting Margin beyond local evaluation.

## Project status

Margin is a portfolio/showcase project under active development. The architecture is intentionally inspectable: implementation choices, trade-offs, test cases, and next steps are documented so a human contributor or AI coding agent can continue the work without relying on chat history.

## License

Margin is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution information. Optional third-party documents downloaded by repository scripts are not part of Margin and are not covered by this license.
