# Stage 1: Retrieval Quality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Measure Margin's search, fix the four suspected faults, and publish honest before/after results for $0.

**Architecture:** Split `retrieve_context()` into index, fusion and rerank steps driven by one `RetrievalConfig`. Today's behaviour stays available as a named config, so before and after can both be reproduced from one commit. A root-level `evals/` package calls the same code as the app.

**Tech stack:** Python 3.11+, FastAPI, Chroma, rank-bm25, FlashRank, OpenAI SDK, Ollama, Groq free tier. New eval-only dependency: `pyarrow`.

**Spec:** `docs/superpowers/specs/2026-12-27-stage-1-retrieval-quality-design.md`

## Decisions made (2026-12-27)

- **Downloads:** the benchmark (1.41 GB) is on the Mac mini at `~/margin-data/enterprise-rag-bench/<revision>/`, with both checksums verified. The FlashRank model also goes there. No Ollama downloads are needed.
- **Answer model:** `gemma4:latest`, already on the Mac mini (8B, Q4_K_M, digest `c6eb396dbd59`).
- **Mac mini:** the owner's machine. The full evaluation runs there, beside Ollama and the data. Agents write code on the MacBook; Claude copies commits to the mini over SSH.
- **Groq key:** needed only in Task 9. The owner adds it to the mini's `.env`; it is never given to coding agents.
- **How it is built:** Codex, Antigravity and OpenCode run as visible subagents in Herdr. Claude directs them, checks their work and makes every commit.

## What I found that the spec doesn't cover

- **Ollama would cut off our prompts.** It defaults to a 4k context on machines with under 24 GB of VRAM. Five of today's 4,000-character chunks can exceed that, making the "before" answers look unfairly bad. Task 9 sets 16,384.
- **`nomic-embed-text` has a 2K limit on Ollama.** Most 4,000-character chunks should fit, but dense ones may not. We count and report any that don't.
- **Switching embedding models breaks existing data.** Vectors from different models can't share a Chroma collection. Task 1 gives each model its own.
- **Smaller chunks give the answer model less text,** because the app still sends five. The answer scores will show whether that hurts.
- **470 of the 500 questions can be scored for search.** The 20 "info not found" and 10 "high level" questions have no expected document.
- **There is no CI in the repo.** I'll add a workflow, but it can't run until you approve a push.

## Global Constraints

- Budget is $0. `--max-cost` defaults to 0 and paid providers are refused.
- Never push without asking. Commit locally on `platform-spec`.
- Dataset: `onyx-dot-app/EnterpriseRAG-Bench`, revision `69916e31c68aa5963c00248fd7f0bc12d04fd235`. Never commit its data.
- Seed `20261227`. Sample 20,000 documents. Split 200 tuning and 300 held out.
- Held-out results never choose a setting.
- Every real evaluation run happens on the Mac mini (M2 Pro, 16 GB) with its local Ollama at `http://localhost:11434/v1`. The MacBook runs only fast tests and the smoke run.
- Same embedding, reranking and answer models before and after, on the same machine.
- An evaluation never falls back to another provider. Any reranker failure makes the run invalid.
- Only public benchmark text goes to Groq.
- Keep 1-indexed pages, `document_id` scoping, citation numbering, the FlashRank fallback and unbuffered SSE.
- `retrieve_context(question, k, document_id, use_reranker)` keeps its signature and return type.
- Code standards: every task follows the "Code standards" section, and every review checks it.
- Out of scope: Qdrant, Postgres, new file types, the v1 API and UI changes. The spec's optional second provider for the app is not built.

## Code standards


1. Structure: each module has one job and its name says what it is. HTTP code stays in routes/, business logic in services/, evaluation code in evals/. evals/ may import margin/; margin/ never imports evals/ or tests/.
2. Dependencies point one way: routes -> services -> storage and providers. No circular imports, and no importing a helper from an unrelated module that happens to hold it.
3. Readability: descriptive names, functions that do one thing, early returns over deep nesting. Split a function that mixes levels of detail or passes about 50 lines.
4. Types on every public function. Prefer a dataclass or TypedDict to an untyped dict for data shared between modules.
5. Comments and docstrings explain why, or a contract. They don't repeat the code.
6. Errors: no silent except. Catch specific exceptions; where a broad catch is needed for a fallback, log it and say why.
7. No dead code, unused imports, leftover compatibility wrappers, copy-pasted logic or unexplained constants.
8. Settings are read in one place. No secrets in code, logs, tests or error messages.
9. Tests check behaviour, not internals. Names state the expected result. No network. Clean output.
10. No speculative features or abstractions the task doesn't need.
11. Docs match the code and are short. README, docs/ and AGENTS.md agree on structure.
12. ruff (lint and format) and mypy pass once Task 2B adds them.

## Review Focus

- Embedding model changed after documents were indexed: old vectors are never mixed with new ones (Task 1).
- FlashRank can't download during an upload: the upload still succeeds, using a cautious size estimate, and logs it (Task 6).
- One table row or unbroken string longer than a whole chunk: it is split, never dropped or looped on (Task 6).
- A question made only of punctuation or unknown words: search returns meaning-based results without crashing (Task 7).
- Laptop sleeps or Groq returns 429 mid-run: rerunning resumes without repeating or losing finished work (Tasks 5, 9).

---

### Task 1: Choose a model provider per job

**Files:** create `margin/services/models.py`, `tests/test_models.py`; modify `ingestion.py`, `retrieval.py`, `generation.py`, `.env.example`

**Produces:**
- `ModelEndpoint(base_url: str | None, api_key: str, model: str)`, frozen dataclass
- `resolve_endpoint(job: Literal["embedding", "chat", "judge"]) -> ModelEndpoint`
- `get_client(endpoint: ModelEndpoint) -> AsyncOpenAI`, cached per endpoint
- `embed_texts(texts: list[str], kind: Literal["document", "query"]) -> list[list[float]]`
- `collection_name(model: str) -> str`

- [ ] Save this plan as `docs/superpowers/plans/2026-12-27-stage-1-retrieval-quality.md` and commit it.
- [ ] Write failing tests:
  - With only `OPENAI_API_KEY` set, embedding and chat resolve exactly as today.
  - `MARGIN_EMBEDDING_BASE_URL`, `_API_KEY` and `_MODEL` override embeddings only; the same pattern works for `CHAT` and `JUDGE`.
  - A localhost base URL needs no key. A remote one without a key raises the existing `OPENAI_API_KEY is not set` error.
  - `collection_name("text-embedding-3-small") == "margin_documents"`; any other model gets `margin_documents_<slug>`.
  - Indexing with one model, then switching, returns no old chunks and doesn't crash.
  - For `nomic-embed-text`, text is sent with `search_document: ` or `search_query: ` in front. Other models get no prefix.
- [ ] Run `uv run pytest tests/test_models.py -v`; expect failures. Implement; expect passes.
- [ ] Run both existing fast test files; expect 10 passed. Commit.

### Task 2: Split search into steps without changing results

**Files:** create `margin/services/search_config.py`, `margin/services/index.py`, `tests/test_retrieval_steps.py`; modify `retrieval.py`, `ingestion.py`

**Produces:**
- `RetrievalConfig(keyword: bool, dense: bool, rerank: bool, candidate_k: int, chunking: str, tokenizer: str)`, frozen, with `RetrievalConfig.baseline()` = all on, 25, `"chars-4000"`, `"whitespace"`
- `SearchIndex` protocol: `add(chunks, embeddings)`, `delete(document_id)`, `count()`, `keyword_search(question, limit, document_id)`, `dense_search(vector, limit, document_id)`
- `ChromaBm25Index(collection, tokenizer: str)` implementing it
- `SearchResult(items: list[dict], reranked: bool | None, timings_ms: dict[str, float])`
- `async search(question, k, document_id, config, index, query_vector=None) -> SearchResult`

- [ ] Before refactoring, record today's output for 12 fixed chunks, 6 questions, fake vectors and a fake ranker as `tests/fixtures/retrieval_golden.json`.
- [ ] Write failing tests: baseline output equals the golden file in order and score; keyword-only never embeds the question; meaning-only never calls BM25; fusion ranks an item found by both methods above one found by either at the same rank; duplicates appear once.
- [ ] Implement. `retrieve_context()` becomes a thin wrapper that returns `search(...).items`.
- [ ] Run all fast tests; expect passes. Commit.

### Task 2B: Tidy the structure and add automatic checks

**Files:** rename `margin/services/models.py` to `providers.py`; create `margin/services/vector_store.py`, `margin/services/extraction.py`, and `margin/services/search/` with `__init__.py`, `config.py`, `index.py`, `fusion.py`, `reranking.py`, `pipeline.py`; remove `search_config.py` and `index.py`; modify `ingestion.py`, `retrieval.py`, `generation.py`, `pyproject.toml`, `uv.lock`, the tests and docs

Done before more code builds on the current layout. Behaviour doesn't change.

**Produces:**
- `providers.py`: everything Task 1 produced. The old name clashed with `margin/models/`, which holds API schemas.
- `vector_store.py`: `get_chroma_path()`, `get_chroma_collection()`. Search no longer imports from ingestion.
- `extraction.py`: `extract_pages(file_bytes: bytes) -> list[Page]`
- `search/`: Task 2's names, exported from `margin.services.search`. `retrieval.py` keeps `retrieve_context()` with its original four parameters only.
- Later tasks: read `services/index.py` as `services/search/index.py`, and Task 6's and 7's search changes as belonging in `services/search/`.

- [ ] Add `ruff` and `mypy` to the dev group, with settings in `pyproject.toml`. Lint rules: `E, F, I, B, UP, SIM, C901`; line length 100.
- [ ] Move the code. Remove unused compatibility wrappers.
- [ ] The golden file must stay byte-identical, and no test may lose an assertion.
- [ ] Run `ruff check`, `ruff format --check`, `mypy margin` and every fast test; expect all to pass. Commit formatting separately from the moves.

### Task 3: Make reranker failures visible (fix 3)

**Files:** modify `retrieval.py`, `margin/models/schemas.py`, `margin/routes/chat.py`, `generation.py`, `docs/api-reference.md`; test `tests/test_reranker_failure.py`

This comes before the baseline because the runner needs it. It doesn't change rankings.

- [ ] Write failing tests: when the ranker raises, results keep fused order, `reranked is False` and one warning is logged; on success it is `True`; with one candidate it is `None`, meaning not needed.
- [ ] Add `reranked: bool | None = None` to `ChatResponse`. In the stream, send `event: retrieval` with `{"reranked": ...}` before `citations`. The current frontend ignores unknown events.
- [ ] Test the stream order: `retrieval`, `citations`, `delta`, `done`. Run fast tests and `npm test`. Commit.

### Task 4: Dataset and metrics

**Files:** create `evals/__init__.py`, `evals/__main__.py`, `evals/dataset.py`, `evals/metrics.py`, `evals/manifest.json`, `tests/evals/test_dataset.py`, `tests/evals/test_metrics.py`; modify `pyproject.toml` (group `evals`), `uv.lock`

**Produces:**
- `Question(id, type, text, expected_doc_ids, gold_answer, answer_facts)` and `Document(id, source, title, text)`
- `prepare(data_dir: Path, sample_size=20_000, seed=20261227) -> Manifest`
- `recall_at(ranked, expected, k)`, `mrr_at(ranked, expected, k)`, `ndcg_at(ranked, expected, k)`; `ranked` is document IDs, best first, no repeats
- `paired_bootstrap(before, after, samples=10_000, seed=20261227) -> (mean_diff, low, high)`

- [ ] Write failing metric tests with hand-worked answers. For ranked `[a, b, c]` and expected `{b, x}`: Recall@5 is 0.5, MRR@10 is 0.5, nDCG@10 is 0.6309 / 1.6309 = 0.3869. Identical before/after lists give `(0, 0, 0)`.
- [ ] Write failing dataset tests on a tiny made-up parquet file: every expected document is kept; random documents fill each source to its original share; the same seed gives the same IDs; the split is 200/300 and balanced by type; tuning and held-out never overlap.
- [ ] Implement. Read the parquet in batches so the full 2.5 GB is never in memory. The manifest stores the revision, seed, selected IDs and split.
- [ ] `prepare` uses files already in its data folder after checking their checksums, and downloads only what is missing.
- [ ] On the mini, run `uv run python -m evals prepare`; expect 20,000 documents, 722 of them expected ones, and 470 scorable questions. Commit the manifest only.

### Task 5: Runner, smoke test and baseline

**Files:** create `evals/embed_cache.py`, `evals/runner.py`, `evals/budget.py`, `evals/fixtures/smoke.json`, `.github/workflows/checks.yml`, `tests/evals/test_runner.py`

**Produces:**
- `SETUPS`: `keyword`, `dense`, `hybrid`, `hybrid-rerank`
- `run(setups, split: Literal["tuning", "heldout"], variant: str, max_cost=0.0) -> Path`
- `check_budget(endpoint, max_cost)`, which raises `PaidProviderRefused`

- [ ] Write failing tests:
  - An interrupted run resumes and makes no repeat embedding calls. The cache key is model, prefix and text.
  - A reranker failure marks the run `invalid`, and the report refuses it.
  - A non-free host is refused at `--max-cost 0`. Free hosts are localhost and `api.groq.com`.
  - Several chunks from one document count once, at the best rank.
  - Each result stores the commit, settings, dataset revision, model names and machine.
- [ ] Implement. `--smoke` uses fixed fake vectors and a fake ranker, needs no network, and finishes in under a minute.
- [ ] Add a CI workflow running `ruff`, `mypy`, the fast backend tests, the smoke run, `npm test` and `npm run build`.
- [ ] All setups use the app's 25 candidates. Report how many distinct documents those contain, since smaller chunks can crowd out documents.
- [ ] Copy the commit to `~/margin-eval` on the mini and set `MARGIN_EMBEDDING_BASE_URL=http://localhost:11434/v1`. If Ollama stops, the run pauses and can resume; it never switches provider.
- [ ] Time embedding on 500 documents and project the total. One pass is about 96 MB of text and three chunk sizes are needed. **Stop and ask you if the projection exceeds 24 hours.**
- [ ] Run all four setups on both splits with `--variant baseline`. Report chunks over the 2K embedding limit. Don't use held-out scores for decisions. Commit the result summaries.

### Task 6: Chunks the reranker can read in full (fix 1)

**Files:** create `margin/services/chunking.py`, `margin/services/tokens.py`, `tests/test_chunking.py`; modify `ingestion.py`, `retrieval.py`

**Produces:** `chunk_text(text: str, page: int, chunking: str) -> list[dict]` for `"chars-4000"`, `"tokens-256"`, `"tokens-384"`; `count_tokens(text) -> int`; `shorten(text, max_tokens) -> str`

- [ ] Write failing tests:
  - `"chars-4000"` matches today's `_chunk_page_text` exactly.
  - No chunk exceeds its limit, counted with FlashRank's own tokenizer with truncation and padding turned off.
  - A 384-token chunk plus a 400-token question fits in 512 with the whole chunk intact. The question gets at most `512 - 3 - chunk size` tokens, for reranking only.
  - A long table splits between rows, and every piece starts with the header.
  - One oversized row or a 9,500-character string is split with no text lost.
  - If the tokenizer can't load, chunks are capped at 2 characters per token and a warning is logged.
- [ ] Implement, then run fast tests; expect passes.
- [ ] Run 256 and 384 on tuning questions only. **Keep rule:** choose the better nDCG@10 for `hybrid-rerank`; keep it only if it beats the baseline and Recall@5 falls by no more than 0.01. Record the interval either way. Commit.

### Task 7: Better keyword matching (fix 2)

**Files:** modify `margin/services/index.py`; test `tests/test_keyword_tokens.py`

**Produces:** `keyword_tokens(text: str, mode: Literal["whitespace", "normalized"]) -> list[str]`

- [ ] Write failing tests for `"normalized"`: `"Revenue?"` gives `["revenue"]`; `"FERN-3"` gives `["fern-3", "fern", "3"]`; `"v6.2"` gives `["v6.2", "v6", "2"]`; `"$1,092"` gives `["1092"]`; `"café"` gives `["café"]`; `"???"` gives `[]`, and searching with it still returns meaning-based results.
- [ ] Implement, then test on tuning questions alone and with fix 1. Apply Task 6's keep rule. Commit.

### Task 8: Reuse the keyword index (fix 4)

**Files:** modify `margin/services/index.py`; test `tests/test_bm25_cache.py`

- [ ] Write failing tests: a second question on the same document doesn't rebuild BM25; adding or deleting refreshes it; scores match a fresh build exactly; no more than 8 scopes stay in memory.
- [ ] Implement one cached index per scope (one document, or all). This keeps today's scoring, which a single shared index would change.
- [ ] Confirm tuning rankings are identical, and record P50 and P95 keyword time before and after. Commit.

### Task 9: Answers and judging

**Files:** create `evals/answers.py`, `evals/judge.py`, `evals/Modelfile`, `tests/evals/test_answers.py`

**Produces:** `Grade(correct: bool, completeness: float, declined: bool)`; `evals answers`; `evals label`, which exports 50 random grades for you to check

- [ ] On the mini, create `margin-gemma4` from `gemma4:latest` (digest `c6eb396dbd59`) with `num_ctx 16384`. Record the exact tag and digest.
- [ ] Write failing tests with a fake server: a prompt longer than the context makes the run invalid; 429 waits as told; the daily cap stops cleanly and resumes; badly formed judge output is retried once, then recorded as failed; cited sources are read from `[1]` and `[1, 2]`.
- [ ] Implement. Finish all embedding before loading the answer model. The judge sees the question, reference answer, facts and Margin's answer, but not whether it is a before or after answer.
- [ ] Generate answers to 100 held-out questions, balanced by type, for baseline and final settings. Judge all 200 with `openai/gpt-oss-120b`, within 10 requests a minute, 100 a day and 200,000 tokens a day.
- [ ] You check 50 grades, which takes about an hour. Record the agreement rate. Commit.

### Task 10: Final results, docs and app check

**Files:** create `evals/report.py`, `docs/evaluation/stage-1.md`, `docs/evaluation/stage-1.json`, `tests/evals/test_report.py`; modify `README.md`, `AGENTS.md`, `docs/README.md`, and the architecture, retrieval, testing and getting-started docs

- [ ] Set the app's default config to the fixes that were kept. Run all four setups on held-out questions once with `--variant final`.
- [ ] Write failing report tests: an interval including zero prints "no clear improvement"; invalid or mismatched runs are refused; the sample-size caveat is always present.
- [ ] Generate the report: scores overall and by type, each fix's own effect including failures, speed per step with the machine named and Ollama time shown separately, tokens, and the equivalent paid cost at a named price.
- [ ] Add the main table, caveat and report link to the README. Say that existing documents must be uploaded again to get the new chunks.
- [ ] Run the app using Ollama on the mini, with a temporary data folder. Upload the sample PDF, ask a question, click a citation, and confirm the highlight in a browser.
- [ ] From a clean clone, run the documented commands with `--smoke`, then `report` from saved results. Run every fast test, the frontend build and `docker compose config --quiet`.
- [ ] Review the whole repository against the code standards, including older files, and fix what is found: layout, naming, dead code, frontend readability, docs and `CONTRIBUTING.md`.
- [ ] Check each acceptance item in the spec, commit, and ask before pushing.
