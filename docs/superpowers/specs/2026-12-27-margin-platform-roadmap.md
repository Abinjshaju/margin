# Margin platform: roadmap

Status: approved · 2026-12-27 · updated 2026-12-30 (Margin as a shared engine for the owner's projects; Stage 2b and the PDF reader change move into Stage 2)

## Intent

Margin today answers questions about one PDF at a time. It will become a document search and answer platform that a company runs on its own servers and connects to its other tools through an API.

Why: it is the lead portfolio project for landing a well-paid AI engineering job, and may later be sold as a self-hosted product. So every stage must end in something finished, measured and showable.

## Goals

- One organisation per install, running entirely on that organisation's infrastructure.
- API first: the web app uses only the public API.
- A growing library of common business file types, with citations users can check.
- Published, reproducible numbers for quality, speed and cost.
- Tested at about 10 million passages, with a written plan for a billion documents.

## Non-goals

- Hosting many customers in one install, or billing. Several projects of one owner can share an install, each with its own library.
- A public demo site. The repository and a research article are the public side.
- Live connectors to Slack, Gmail and similar. The API makes these possible later.
- Building agents. Agents use Margin through the API or MCP.
- Proving a billion documents. We publish a plan, not a claim.

## What would make this a failure

- Claims in the README that the repository can't reproduce.
- A half-migrated system that is worse to run than today's Margin.
- A search result that exposes a document the user isn't allowed to see.
- Losing click-to-highlight citations, Margin's best feature.

## Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| Postgres + Qdrant | Scales across servers and stays light on one machine; two stores to keep in sync | **Chosen by the owner** |
| Postgres + pgvector only | Simplest to run; weaker keyword search, harder at 10M+ passages | Rejected |
| Postgres + OpenSearch | Excellent keyword search; heavy for small installs | Rejected |

Milvus was the closest alternative to Qdrant. It is compared again in Stage 5.

## Target architecture

```text
Web app ─┐
Other apps ├─► Margin API ─► Postgres      documents, users, permissions, jobs
MCP agents ┘       │    └──► File storage  originals (local disk or S3-compatible)
                   │
                   ├──► Qdrant             meaning + keyword search
                   └──► Model providers    embeddings, reranking, answers

Worker ─► job queue ─► parse → chunk → embed → index
```

Rules that hold in every stage:

1. **Postgres is the source of truth.** The Qdrant index can always be rebuilt from it.
2. **Search, jobs, models, parsers and file storage each sit behind a small interface.** The first job queue uses Postgres. Relay can replace it later.
3. **Models are swappable.** OpenAI and any OpenAI-compatible server must work, so an install can run without sending documents out.
4. **Permissions are applied inside the search query,** never by filtering results afterwards.

## Core API

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | Upload; returns a document and a job |
| `GET /v1/documents`, `GET /v1/documents/{id}` | List and inspect |
| `DELETE /v1/documents/{id}` | Remove the file, text and vectors |
| `GET /v1/jobs/{id}` | `queued`, `processing`, `ready` or `failed` with a reason |
| `POST /v1/search` | Matching passages only |
| `POST /v1/answers` | Answer with citations; optional streaming |

Uploads accept an idempotency key. Lists are paginated. Errors share one format.

## Stages

Each stage gets its own detailed spec just before it is built.

### Stage 1: Quality
Build a repeatable evaluation, get a baseline, fix known search faults and publish before/after results.
**Done when:** the Stage 1 spec's acceptance list passes.
**Shows:** you can measure and improve a retrieval system.
**Result (2026-12-28):** done. Search got faster and found more of the right documents, but answers did not improve: 54.5% were correct with the original settings, which stay the default. See `docs/evaluation/stage-1.md`.

### Stage 1b: Better answers
Most wrong answers came from missing part of the evidence, or from failing to use evidence that was found. Test three changes: searching in steps for complex questions, sending the text around each matching passage, and a stronger answering model.
**Done when:**
- Each change has its own measured effect on the tuning questions, including any that didn't help.
- The chosen setup is compared once with the original on held-out questions never used for answers before.
- The result is published, whether or not it improved.

**Shows:** you can find out why a RAG system fails and fix the cause.

### Stage 2: Growing library
Postgres, Qdrant, a background worker, the core API with a library and keys per project, multi-document search and a library screen. The PDF reader is replaced here too (see Licences). Design: `2026-12-30-stage-2-growing-library-design.md`.
**Done when:**
- The full 500,000+ document EnterpriseRAG-Bench corpus is imported with every document accounted for and no duplicates.
- Killing the worker mid-import loses nothing.
- Deleting a document removes it from every store.
- The index can be rebuilt from Postgres and swapped in without downtime.
- Search quality is at least as good as Stage 1 on the same evaluation set.
- Permission fields are already stored in the index, so Stage 4 needs no re-import.

**Shows:** data engineering and a leaderboard-comparable score.

### Stage 2b: Easy to connect
A Python client and an MCP server, both using only the public API and its keys. Built as Part 3 of Stage 2, before the full-corpus import, so that other apps and AI agents can use Margin early.
**Done when:**
- A new user can start Margin, add a document and get a cited answer from the Python client by following one short page.
- An MCP client can search and ask, and gets the same citations as the API.

**Shows:** other people can build on it.

### Stage 3: File types
Word, PowerPoint, Excel, HTML, email, images and scanned PDFs through OCR. Unsupported files fail with a clear reason.
**Done when:** each type has a labelled test set, a published accuracy figure and a citation that opens at the right place.

### Stage 4: Production
Users, groups, document permissions, audit log, webhooks, monitoring, usage limits, backup and restore, upgrades, and a load test.
**Done when:**
- Automated tests show no route returns a forbidden document, including answers, citations and counts.
- A backup restores onto a clean machine.
- A new install works from one Docker Compose command.
- It runs fully offline with local models.
- P95 speed is published for a stated load and machine.

### Stage 5: Scale
Measure quality, speed, memory and cost at 100K, 1M and 10M passages. Compare compression settings, and Qdrant with Milvus. Publish the billion-document plan.
**Done when:** results can be reproduced from scripts and the write-up is published.
**Needs:** a rented server. The development laptop has 16 GB of memory.

**After Stage 5:** Relay integration, as a replacement for the built-in job queue.

**Job applications don't wait for Stage 5.** Start after Stage 1b; Stage 2 makes the case much stronger.

## Known constraints

**Qdrant shards.** On self-hosted Qdrant the shard count can't be changed without recreating the collection; resharding is a Qdrant Cloud feature. We set the count per install and rely on the tested rebuild-and-swap from Stage 2. New nodes also need shards moved to them manually.
Source: https://qdrant.tech/documentation/operations/distributed_deployment/

**Licences.** This is a technical reading, not legal advice.

| Item | Licence | Decision |
|---|---|---|
| PyMuPDF (used today) | AGPL-3.0 or paid commercial | Replace in Stage 2. Candidates: pypdfium2 (BSD/Apache), pdfplumber (MIT), Docling (MIT) |
| Qdrant, FlashRank | Apache-2.0 | Use |
| EnterpriseRAG-Bench | MIT | Main benchmark |
| CUAD | CC BY 4.0 | For contract extraction, later |
| MS MARCO, FinanceBench, Open RAG Bench | Non-commercial | Not used, because Margin may be sold |

**Scale data.** Without MS MARCO, Stage 5 grows the EnterpriseRAG-Bench corpus with openly licensed filler text. The same labelled questions then show how quality changes with size. Filler on unrelated topics is easier to reject than real company documents, and the write-up must say so.

## Decisions left to later specs

- Stage 2: embedding model and size, shard default, migration of existing Chroma data
- Stage 3: parser choice, and how citations work for spreadsheets and slides
- Stage 4: single sign-on, permission model details
- Later: contract extraction on CUAD, planned as a separate feature
