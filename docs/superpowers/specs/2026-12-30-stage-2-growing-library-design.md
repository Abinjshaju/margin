# Stage 2: growing library

Status: draft for approval · 2026-12-30

## Why

Margin answers questions about one PDF and forgets the file on refresh. The owner wants two things from it: a public repository and research article that show the engineering, and one RAG engine that all of their other projects can use. Both need a library that keeps its documents, a real API, and results that hold at a larger size.

The owner's install starts empty. They will fill it themselves, first with Wikipedia pages and later perhaps with all of Wikipedia.

## Goals

- One running Margin serves several projects. Each project has its own library and keys, and can never read another's.
- A project can add, list, check and delete documents, search them, and get cited answers, using only HTTP.
- An import survives a crash without losing or repeating work.
- Anyone can clone the repository and run the same thing with Docker Compose.
- Search and answers are at least as good as Stage 1b on the same questions.

## Non-goals

- A public demo site. The repository and article are the public side.
- User accounts, per-person permissions, backups and monitoring (Stage 4).
- Word, Excel, email, images and scanned files (Stage 3).
- Saving conversations. Each project keeps its own.
- Moving old Chroma data. The original PDFs were never kept, so documents are uploaded again.

## What would make this a failure

- One library's text appearing in another library's search, answer, citation or count.
- Losing click-to-highlight citations.
- A setup so heavy that cloning and running it stops being practical.
- Quality dropping without anyone noticing, because the search engine changed.

## Approaches

| Question | Options | Choice |
|---|---|---|
| How projects use it | One shared install with separate libraries; or a copy inside every project | **Shared install.** One thing to look after. The same build can still run on its own |
| Keyword search | Qdrant sparse vectors; or Postgres text search; or today's in-memory BM25 | **Qdrant.** One filtered query path for meaning and keywords. In-memory BM25 can't hold a million passages |
| Old storage | Replace Chroma; or support both | **Replace.** Two stores double the testing for no user |
| Import work | A worker with a Postgres queue; or a separate queue product | **Postgres queue.** Fewer parts, and the job commits together with the document |
| Delivery | All at once; or in parts that each work | **Parts,** listed under Delivery |

The owner chose the first and third, and handed the rest to the builder.

## Design

### Parts

```text
Your projects ─┐
Library screen ├─► API ──► Postgres   libraries, keys, documents, passages, vectors, jobs
Command line  ─┘    │ └──► File folder  original files
                    ├────► Qdrant      search index, can be rebuilt from Postgres
                    └────► Models      embeddings, planning, answers (any OpenAI-compatible server)

Worker ─► takes jobs from Postgres ─► read → split → embed → index
```

Postgres is the source of truth. It also keeps each passage's vector, so rebuilding the index doesn't mean embedding everything again. At a million passages the vectors take about 3 GB.

### Libraries and keys

- Every document belongs to exactly one library. Every key belongs to one library and can either `read`, or `read` and `write`.
- The command line creates libraries and keys: `margin library create NAME`, `margin key create LIBRARY --write`, `margin key revoke ID`. A key is shown once. Only its SHA-256 hash is stored.
- The library comes from the key, never from the request. In code, search takes a required scope object, so a search without a library can't be written by accident.
- Another library's document returns 404, the same as one that doesn't exist.
- Every indexed passage also carries an `access` list, filled with a default value. Stage 4 will use it without a re-import.

### API

All paths need `Authorization: Bearer <key>`, except `/health` and `/ready`.

| Endpoint | Behaviour |
|---|---|
| `POST /v1/documents` | Upload a file, with optional `source_id`, `source_url` and `metadata`. Returns 202 with the document and job |
| `GET /v1/documents` | List, newest first, with a cursor; filter by status |
| `GET /v1/documents/{id}` | Details, including status and failure reason |
| `GET /v1/documents/{id}/file` | The original file, so a citation can open the page |
| `DELETE /v1/documents/{id}` | Every request that starts afterwards can't see it. A job then removes the stored copies |
| `GET /v1/jobs/{id}` | `queued`, `processing`, `ready` or `failed`, with a plain reason |
| `POST /v1/search` | Matching passages with document, page and score |
| `POST /v1/answers` | Cited answer; `stream: true` sends the same events as today |

- Search and answers cover the whole library, or only the `document_ids` given. An unknown or foreign ID in that list returns 404, and an empty list is an error. It never means "everything".
- `source_id` is the project's own ID for a document. Sending the same `source_id` with new content replaces the old version once the new one is ready. If the new version fails, the old one stays. If two arrive close together, the last one accepted wins, whichever finishes first.
- A citation names the exact version it came from, so an old citation never opens a newer file on the wrong page. A replaced version stays openable for 24 hours.
- An answer already being written when its document is deleted may finish. Text already sent can't be recalled.
- `source_url` is returned with each citation, so a web article without pages can link back to its source.
- Without a `source_id`, a file with identical bytes returns the existing document. With different `source_id`s, identical files stay separate documents.
- An `Idempotency-Key` header makes a repeated upload safe for 24 hours. The same key with different content returns 409.
- `metadata` is a small set of text values, stored and returned. Filtering by it waits until a project needs it.
- Errors share one JSON shape: `code`, `message`, `request_id`.
- The old `/documents`, `/chat` and `/chat/stream` are removed. The web app moves to the new API in the same change.

### Imports

- The upload saves the file, then the document and job in one transaction. A file with no document row is cleaned up later.
- Workers take jobs with `FOR UPDATE SKIP LOCKED` and hold them with a lease they keep renewing. If a worker dies, the lease runs out and another continues.
- Finished work is saved in steps, so a restart repeats at most the unsaved part. Every step can safely run twice, and a worker that lost its lease can't publish.
- `margin import LIBRARY FOLDER` loads a folder of files. Running it again continues where it stopped.
- New uploads are refused with a clear error before the disk or queue is full.
- Deletes and replacements also apply to an index being rebuilt. Passage IDs come from the document, its version and the position, so a repeat overwrites rather than duplicates.
- A document appears in results only when every passage is indexed.
- A bad file fails once, with its reason. An unreachable model or database is retried with growing waits and never marks a document as failed because of an outage.

### Search

The Stage 1b behaviour stays: plan extra searches, search by meaning and keywords, merge by rank, rerank, add the text around eight matches, then answer. Only the storage underneath changes.

- One install uses one embedding model. Changing it means embedding everything again.
- One Qdrant collection holds all libraries, with `library_id` as its tenant field. Every query filters on it.
- Meaning uses the current 768-number vectors, compressed in memory with the full versions on disk. Keywords use sparse vectors with Qdrant's IDF weighting and today's word splitting.
- Passage text comes from Postgres after the search. That read checks library and status again, as a second lock.
- A rebuild fills a new collection from Postgres, catches up with changes made meanwhile, checks that both hold the same passages, then switches an alias. The old one is kept until the switch is confirmed.

### Reading files

- PDF, plain text and Markdown. Text files count as one page.
- PyMuPDF is replaced. It is AGPL or paid, which is a poor fit for an engine placed inside other projects. (A technical reading, not legal advice.)
- Candidates, in order: `pypdfium2` (BSD/Apache), then `pdfplumber` (MIT) for tables, then Docling (MIT), which is much heavier.
- Rule, fixed now: on a small set of openly licensed PDFs with tables, columns and headings, the replacement must find every expected fact that today's reader finds, on the right page, and highlight it in the browser. The lightest one that passes wins. If none does, PyMuPDF stays for now and the README says so.

### Memory budget

All of Margin on the server fits in 2 GB, models excluded, because they run on the mini.

| Part | Limit |
|---|---|
| API, with the reranker | 500 MB |
| Worker | 250 MB |
| Postgres | 350 MB |
| Qdrant | 850 MB |
| Web app | 50 MB |

- **Reranking in small groups.** Measured on the development laptop: scoring 25 long passages at once grows the process to about 1.6 GB, and scoring them four at a time peaks at about 450 MB, at the same speed. One rerank runs at a time.
- **Vectors on disk.** Memory holds compressed vectors, or as much of them as fits. Full vectors, the search graph and the keyword index are read from disk.
- **Removed:** Chroma and the in-memory keyword index, which holds every passage today.
- **Small and bounded work.** One import at a time, small embedding batches, few database connections, and file reading in a separate process that frees its memory when it ends.
- The limits are enforced by Docker. The tests before Part 1 goes live and before Part 4 run inside them. If a part doesn't fit, it is made leaner first. Raising a limit is the owner's decision.

### Library screen

```text
┌ Margin ─ Library: my-project ───────────────── [Upload] ┐
│ Ask your library…                                 [Ask] │
│ Searching: all documents ▾                              │
├─────────────────────────────────────────────────────────┤
│ handbook.pdf      42 pages   ready                 ⋯    │
│ q3-report.pdf     18 pages   reading… 60%          ⋯    │
│ scan.pdf          —          failed: no text found ⋯    │
└─────────────────────────────────────────────────────────┘
```

- You paste a key once. It stays in that browser tab and is forgotten when the tab closes.
- An answer opens beside the document, as today. Each citation names its document, and clicking it opens that document at the right page.
- It is for the owner's own use and testing. Projects bring their own screens.

### Where it runs

- The owner's server (2 cores, 8 GB, 84 GB free) runs the API, worker, Postgres, Qdrant and web app. Other apps run there and it has no swap, so Margin gets at most 2 GB of memory and 40 GB of disk in total. See Memory budget.
- Models stay on the Mac mini, reached over the private Tailscale network. The mini's Ollama only accepts local connections today, so this needs one settings change, made with the owner's approval.
- Only the API and web app listen outside Docker, and only on the Tailscale address. Postgres and Qdrant are never published.
- If the mini is off, imports wait, plain search needs embeddings and so fails, and both search and answers return a clear 503. A library can later be pointed at another model server.
- The owner's libraries start empty. Test documents go in a separate test library that is deleted afterwards.
- For someone who clones the repository, `docker compose up` starts the same parts on their machine.

## Delivery

Each part ends working, tested and reviewed.

1. **Engine.** Storage, worker, API, keys, the new PDF reader, and today's web app moved to the new API. Measured on the 20,000-document sample.
2. **Library screen.** The page above.
3. **Client and MCP server** (the roadmap's Stage 2b), then the first real project connects.
4. **500,000 documents.** The full corpus on the owner's hardware, with a published result.

## Rules for measuring

Fixed before any new code runs:

- The new storage replaces the old only if, on the 188 tuning questions, average Recall@5 and Recall@25 each drop by no more than 0.01. Both engines use the same passages and saved vectors, and the Stage 1 measure: one search per question, 25 candidates, reranked, each document counted once.
- On the same 100 tuning questions, it may get at most 3 fewer answers correct than the Stage 1b run did, with the same private judge and prompt. Repeat runs moved by a few answers in both directions, so 3 allows for noise. It runs once. A failed answer counts as wrong, and an outage pauses the run. As before, the private scores are not published, only whether it passed.
- If it fails, the cause is found and fixed. The thresholds don't move.
- Speed, memory and disk are reported for a stated machine, including the full waiting time a user sees.
- The full-corpus result uses the public judge, and says which held-out questions earlier stages had already used.
- Everything costs $0.

## What must not change

- Citation numbers match between the text and the returned sources, and a citation opens the right page.
- Pages stay 1-indexed.
- If planning or reranking fails, Margin still answers.
- Streamed answers are not buffered by the proxy.

## Acceptance

**Part 1**
- [x] Tests with two libraries show no endpoint returns, counts or names the other's documents, including through guessed IDs.
- [x] Killing the worker in the middle of an import loses nothing and duplicates nothing.
- [x] Deleting a document removes it from Postgres, Qdrant and the file folder.
- [x] The index is rebuilt from Postgres and switched while searches keep working.
- [ ] The measuring rules pass on 20,000 documents, and the report is published. *Search passed, the answers rule was missed; the owner accepted this on 31 December 2026 ([report](../../evaluation/stage-2.md)).*
- [x] A fresh clone runs with Docker Compose by following the README.
- [ ] It runs on the owner's server, empty, within its memory and disk limits and reachable only over Tailscale.

**Part 2**
- [ ] Upload, status, asking, narrowing, citations, highlights and delete work in a browser.

**Part 3**
- [ ] A new project adds a document and gets a cited answer by following one short page.
- [ ] An MCP client gets the same citations as the API.

**Part 4**
- [ ] Every document in the full corpus is imported or listed with a reason, with no duplicates.
- [ ] Quality, speed, memory and disk use are published.

## Risks

- **The server and the mini are single points of failure.** If either is off, every project loses answers. Backups come in Stage 4; until then, files should also exist in the project that uploaded them.
- **Qdrant's keyword ranking isn't identical to today's.** The measuring rules exist for this.
- **Only the reranker's memory is measured so far.** The other limits and the disk use are estimates. A small test runs before Part 1 goes live, and one with a million generated passages before Part 4.
- **Reranking may be slow on the server.** It takes about 1.4 seconds per search on the laptop, one answer can run up to five searches, and the server has two shared cores. This is measured early. If it is too slow, reranking moves to the mini or scores fewer passages, and any change must pass the measuring rules.
- **All of English Wikipedia probably won't fit this server.** It is likely ten times the million passages planned for here. Simple English Wikipedia is the sensible first target, and its measured size and speed will show what the full one needs.
- **Embedding the full corpus** should take very roughly a day on the mini, judging by the 20,000-document run.

## Left to the builder

Library versions, table layout, compression settings, batch sizes, retry timings and module names. The roadmap's rule holds: search, jobs, models, file reading and file storage each sit behind a small interface.
