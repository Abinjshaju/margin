# Margin

Margin is a citation-first question-answering engine for your own documents (PDF, text and Markdown). It combines layout-aware reading, hybrid retrieval, local cross-encoder reranking, grounded LLM generation (OpenAI by default, with local/OpenAI-compatible providers supported via `MARGIN_*` settings), and a React PDF workspace that takes every citation back to highlighted source text.

Clone it and run it with Docker Compose: five services in 2 GB of memory. Other projects can use the same engine through a small [Python client, an MCP server](docs/connect.md) or the plain [HTTP API](docs/api-reference.md), each with its own library and key. There is no hosted version, and it is not built for the public internet.

## Demo

![Margin demo: upload a PDF, ask a grounded question, and open highlighted citation evidence](docs/assets/margin-demo.gif)

The walkthrough uses the repository-owned synthetic benchmark PDF: upload, indexing, grounded question answering, numbered citations, source navigation, and visible PDF text highlights are all running through the Docker Compose stack. It was recorded before the library screen below replaced the single upload page.

| Library | Citation-linked evidence |
| --- | --- |
| ![Margin library with its documents and their import state](docs/assets/margin-library.png) | ![Margin answer with the cited PDF evidence highlighted](docs/assets/margin-citation-highlight.png) |

All organizations, products, and figures shown in the demo are fictional test data included with the repository.

## What it demonstrates

- Page-preserving PDF extraction with pypdfium2, including Markdown tables, line-end word joins, and ligature normalisation, behind a `read_pdf` boundary with page and size limits; see the [PDF reader evaluation](docs/evaluation/pdf-readers.md).
- Page-preserving chunks and metadata for auditable citations.
- Dense embeddings (OpenAI by default, or local/OpenAI-compatible models) plus BM25 lexical retrieval.
- Reciprocal Rank Fusion (RRF) across incompatible retrieval score spaces.
- Local FlashRank cross-encoder reranking.
- Strictly grounded answers with page and snippet references.
- Server-Sent Events (SSE) for token-by-token responses.
- A library screen: upload several files, follow their import, ask everything or chosen documents, delete.
- A Python client and a read-only MCP server, so other programs and AI agents get the same cited answers.
- React, TypeScript, PDF.js, Markdown rendering, citation navigation, and evidence highlights.
- Multi-stage Docker builds, an Nginx reverse proxy, health checks, and persistent Postgres and Qdrant storage.
- A repository-owned synthetic benchmark covering direct facts, financial tables, multi-hop synthesis, and technical summarization.

## Evaluation results

**The current default answers more questions correctly than the original pipeline: 59 instead of 49 out of 100, but it takes longer.** It searches in several steps and sends the text around each match. The test used 100 held-out questions that no earlier run had seen, and a public AI judge graded both sides without knowing which was which.

| | Original | Current default |
| --- | ---: | ---: |
| Correct answers | 49% | 59% |
| Expected facts covered | 57% | 67% |
| Wrongly declined to answer | 17% | 9% |
| Median time to write an answer, without search | 27.5 s | 43.1 s |

The gain in correct answers is probably real but its size is uncertain: the 95% interval runs from 1 to 18 points. Questions phrased in other words than the documents (`semantic`) did not improve. The [Stage 1b report](docs/evaluation/stage-1b.md) has every number. Its question mix differs from Stage 1, so don't compare its scores with the ones below.

### Stage 1: search settings

**Shorter passages and better keyword matching found more of the right documents, but the answers did not improve, so the original settings stayed.**

The test uses public EnterpriseRAG-Bench questions over a 20,000-document sample. Search and answers ran on a Mac mini (M2 Pro, 16 GB) with local models. A hosted AI judge on Groq's free tier graded the answers. The total cost was $0. "Original" is 4,000-character passages with whitespace keyword matching; "Tried change" is 384-token passages with normalized keyword matching. These are search scores on 282 held-out questions:

| Setup | Settings | Recall@5 | Recall@25 | MRR@10 | nDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Keyword | Original | 0.644 | 0.731 | 0.603 | 0.597 |
| Keyword | Tried change | 0.725 | 0.838 | 0.705 | 0.708 |
| Dense | Original | 0.656 | 0.746 | 0.633 | 0.627 |
| Dense | Tried change | 0.634 | 0.721 | 0.601 | 0.599 |
| Hybrid | Original | 0.734 | 0.832 | 0.657 | 0.670 |
| Hybrid | Tried change | 0.765 | 0.882 | 0.700 | 0.714 |
| **Hybrid + reranking (original pipeline)** | Original | 0.751 | 0.832 | 0.728 | 0.724 |
| **Hybrid + reranking (original pipeline)** | Tried change | 0.788 | 0.882 | 0.752 | 0.752 |

> **Sample caveat:** the 20,000-document sample is easier than the full 500,000-document corpus, so these scores are not comparable with the public leaderboard.

- **Search improved, with limits.** We built the index twice. With reranking, Recall@25 rose clearly both times. Recall@5 did too, but only narrowly the second time. The MRR and nDCG gains were clear only in the first build.
- **The first five passages did not clearly improve.** Recall over just those went from 0.743 to 0.766, which could be chance. The 12-passage answers below had more to read.
- **Search got about four times faster.** Reusing the keyword index cut the median search from 5.4 s to 1.3 s with the same settings.
- **Decision:** answers did not improve, so at the end of Stage 1 the app kept the original settings (the original pipeline without search in steps or expansion). A separate AI judge (`openai/gpt-oss-120b`) marked 54.5% of the original answers correct and 50.0% of the answers from the best alternative, which sends 12 short passages. That gap could be chance (99 and 100 answers graded; one grade failed). Stage 1b below replaced those settings.
- **A person checked the AI judge.** The project owner marked 50 of those answers without seeing the grades or which setup wrote them, and agreed with the judge on 48 (96%).

**Stage 2 moved the data to Postgres and Qdrant. Search quality held, but the answers check missed its limit.** The rule was fixed beforehand: with the same passages, vectors and reranking, neither score below may drop by more than 0.01. On the 188 tuning questions:

| | Stage 1 storage | Postgres + Qdrant |
| --- | ---: | ---: |
| Recall@5 | 0.766 | 0.772 |
| Recall@25 | 0.855 | 0.876 |

The small gains may be chance. All 20,000 documents ran inside the Compose memory limits.

A second check allowed at most 3 fewer correct answers on 100 tuning questions, and the new engine missed it. The documents that questions need still reached the model as often as before, so we accepted the engine, but a small loss in answers can't be ruled out. The 59% above was measured before the move. The [Stage 2 report](docs/evaluation/stage-2.md) has the details.

The [Stage 1 report](docs/evaluation/stage-1.md) has every setup we tried, the confidence intervals and the method.

## Quick start with Docker

Requirements: Docker Engine with Docker Compose, 2 GB of free memory, and an OpenAI API key (or a local/OpenAI-compatible endpoint configured via `MARGIN_*` settings).

```bash
git clone <your-fork-or-clone-url>
cd <repository-directory>
cp .env.example .env
```

Put your key in `.env`:

```ini
OPENAI_API_KEY=your_openai_api_key_here
```

Build and start Margin, then create a library and its key:

```bash
docker compose up --build -d
docker compose exec api margin library create my-library
docker compose exec api margin key create my-library --write
```

Open [http://localhost:3000](http://localhost:3000) and enter the key. The API documentation is available locally at [http://localhost:8000/docs](http://localhost:8000/docs).

```bash
# Inspect service health and logs
docker compose ps
docker compose logs -f

# Stop services while preserving indexed documents
docker compose down

# Stop services and delete all documents
docker compose down -v
```

With the default OpenAI configuration, uploading and asking questions call OpenAI and may incur API charges; configuring local `MARGIN_*` endpoints keeps model calls local.

## How a question moves through Margin

```text
Upload → job queue → worker
  → page-preserving reading with tables and line joins, in a separate process
  → structure-preserving chunks
  → embeddings (OpenAI by default)
  → Postgres (text) + Qdrant (vectors)

Question
  → plan 2–4 short search queries (one extra short chat call; falls back to original question)
  → dense vector candidates + BM25 candidates + RRF + FlashRank reranking per query
  → weighted merge across steps + expand up to 8 matching places within token budget
  → grounded generation (OpenAI by default)
  → SSE tokens + source metadata
  → clickable citation + PDF text highlight
```

## Documentation index

Start with [the documentation map](docs/README.md), or go directly to:

| Document | Use it for |
| --- | --- |
| [Getting started](docs/getting-started.md) | Docker setup, configuration, first run, and teardown |
| [Deployment](docs/deployment.md) | Private server setup, connecting projects, limits and updates |
| [Operations](docs/operations.md) | Index rebuild and check, and bulk folder import |
| [Architecture](docs/architecture.md) | Components, search steps and index adapter, model providers and credential scope, request flows, persistence, and boundaries |
| [Retrieval pipeline](docs/retrieval-pipeline.md) | Why each RAG stage exists and its trade-offs |
| [API reference](docs/api-reference.md) | HTTP contracts, reranking status, SSE events, and example requests |
| [Development guide](docs/development.md) | Local backend/frontend workflows and change locations |
| [Testing and evaluation](docs/testing.md) | Fast tests, pinned dataset preparation, document metrics, and paid benchmarks |
| [PDF reader evaluation](docs/evaluation/pdf-readers.md) | Fixture facts, reader comparison, and replacement decision |
| [Security model](docs/security.md) | Current controls, threat model, limitations, and hardening path |
| [Troubleshooting](docs/troubleshooting.md) | Common Docker, model, PDF, streaming, and persistence failures |
| [Roadmap](docs/roadmap.md) | Known limitations and staged upgrade plan |
| [Agent guide](AGENTS.md) | Concise repository context and safe operating rules for AI agents |
| [Contributing](CONTRIBUTING.md) | Change workflow and review expectations |
| [Security policy](SECURITY.md) | Private vulnerability reporting guidance |

## Repository map

```text
margin/                  FastAPI application and RAG services
  main.py                App factory, middleware, startup
  api/                   HTTP routes, key checks, errors, upload parsing, limits
  imports/ worker/       Upload acceptance and background import and deletion
  storage/               Postgres, migrations and original files
  reading/               PDF reading boundary (`pdf.py`: pypdfium2 reader, limits, safe errors, pages)
  services/              Providers, retrieval, and generation
    chunking.py          Character baseline and token-bounded page chunks
    tokens.py / ranker.py Shared tokenizer counts and FlashRank lifecycle
    providers.py         Per-job model settings, clients, and embeddings
    records.py           Typed page, candidate, and citation records
    search/              Config, Qdrant index, keyword weights, fusion, reranking, pipeline
    retrieval.py         Application wrapper returning search results
frontend/                Vite + React + TypeScript application
  src/api.ts             Sole frontend/API boundary
  src/components/        Upload, PDF, and chat workspaces
  nginx.conf             Static serving, /api proxy, SSE, security headers
tests/                   Security boundary tests and paid RAG benchmark
  evals/                 Offline dataset and metric tests using tiny Parquet fixtures
evals/                   Benchmark dataset, search, answer, grading, and report packages
  dataset/               Pinned dataset loading, manifest, Parquet passes, and sampling
  search/                Benchmark library, embedding cache, execution, comparison, and smoke run
  answers/               Held-out answer generation, citation parsing, and summaries
  grading/               Blinded judge grading, rate limits, grade summaries, and human agreement
  report/                Pydantic schemas, expected-file table, pricing, and Stage 1 report builder
  cli.py                 Subcommand dispatch for prepare, run, answers, judge, label, agreement, compare, gate, and report
  results/               Complete benchmark summaries generated by full runs
.github/workflows/       Backend, smoke, and frontend CI checks
scripts/                 Synthetic fixture generator and optional document downloader
docker/                  Container-specific run documentation
docs/                    Architecture, operations, and maintenance guides
Dockerfile               Multi-stage FastAPI image
docker-compose.yml       The five services, their limits and volumes
eval_benchmark.py        Human-readable benchmark scorecard
LICENSE / NOTICE         Apache-2.0 terms and project attribution
```

## Important scope and limitations

- A key opens one whole library; there are no users or permissions within it.
- Documents, text and vectors stay in local Docker volumes until you delete them. There are no backups yet.
- With the default OpenAI provider, document content is sent to OpenAI for embeddings and selected context is sent for answer generation; configuring local `MARGIN_*` endpoints keeps model calls on your machine.
- Prompt injection resistance is instruction-based, not a security boundary.
- Postgres and Qdrant each run as one instance; there is no replication.
- Citation highlighting matches returned snippets against the PDF.js text layer; complex scans and unusual layouts may produce approximate highlights.
- Evaluation preparation samples 20,000 documents from the pinned EnterpriseRAG-Bench corpus. This is easier than its full corpus; sample scores must not be compared with its public leaderboard.

Read [Security](docs/security.md) and [Roadmap](docs/roadmap.md) before adapting Margin beyond local evaluation.

## Project status

Margin is a portfolio/showcase project under active development. The architecture is intentionally inspectable: implementation choices, trade-offs, test cases, and next steps are documented so a human contributor or AI coding agent can continue the work without relying on chat history.

## License

Margin is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution information. Optional third-party documents downloaded by repository scripts are not part of Margin and are not covered by this license.
