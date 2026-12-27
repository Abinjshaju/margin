# Stage 1: retrieval quality

Status: draft for review · 2026-12-27 · Part of the [platform roadmap](2026-12-27-margin-platform-roadmap.md)

## Intent

Find out how good Margin's search is, fix what the numbers expose, and publish honest before/after results. Every later stage is checked against this evaluation.

## What exists today

- `eval_benchmark.py` and `tests/test_rag_benchmark.py` ask seven questions about one synthetic PDF.
- `retrieve_context()` in `margin/services/retrieval.py` runs meaning search, BM25, rank fusion and reranking in one function, so the parts can't be measured separately.

Suspected faults, found by reading the code and not yet measured:

| Fault | Where | Likely effect |
|---|---|---|
| Chunks reach 4,000 characters, but FlashRank cuts input at 512 tokens | `ingestion.py`, `retrieval.py` | Answers late in a chunk are invisible to the reranker |
| BM25 splits on spaces only | `retrieval.py` | "revenue?" doesn't match "revenue" |
| Reranker errors are swallowed | `retrieval.py` | Quality drops with no sign of it |
| BM25 loads and indexes every chunk for each question | `retrieval.py` | Slower as the library grows |

## Scope

**In:** the evaluation, the four faults above, a published report.
**Out:** Qdrant, Postgres, new file types, the v1 API, UI changes, and comparing embedding or answer models. The same models are used before and after, so only the fixes can cause a change.

## Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| Public company-style benchmark, run on a fixed sample | Realistic, permissively licensed, small enough for a laptop; not comparable with the full leaderboard | **Recommended** |
| Public PDF benchmarks (FinanceBench, Open RAG Bench) | Tests real PDFs; non-commercial licences | Rejected |
| Write our own questions | Fits Margin exactly; slow, and results carry less weight | Rejected as the main set |

The existing synthetic PDF stays as the check on PDF parsing and page citations. Real PDF accuracy is measured in Stage 3.

## Dataset

[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) (MIT): 500 questions over 500,000+ simulated company documents, with expected documents, reference answers and answer facts.

- **Sample:** every document expected by any question, plus random others up to 20,000 in total, keeping the original mix of sources. Fixed random seed.
- **Split:** 200 questions for tuning and 300 held out, balanced by question type. Held-out results are not used to choose settings.
- **Pinned:** dataset revision, seed, and the list of selected IDs are recorded. Data is downloaded, never committed.
- **Text goes straight to the chunker,** because this dataset isn't PDFs.
- Questions with no expected document are left out of search scores. "Info not found" questions test whether Margin correctly declines to answer.

A 20,000-document sample is easier than the full corpus. The report must say so and must not compare its scores with the public leaderboard.

## Design

### Code structure

Split `retrieve_context()` into separate steps, keeping its current signature and API behaviour:

```text
question → keyword search ─┐
         → meaning search ─┴→ fuse → rerank → top k
```

| Unit | Job |
|---|---|
| `SearchIndex` interface | `add`, `delete`, `keyword_search`, `dense_search`. The first version wraps Chroma and BM25; Stage 2 adds Qdrant. |
| `RetrievalConfig` | Which steps run, how many candidates, chunk settings |
| `evals/` package | Dataset, metrics, runner, report. It uses the same code as the app. |

### Setups compared

1. Keyword only
2. Meaning only
3. Both combined
4. Both combined, then reranked (what the app does now)

All four run before any fix and again after all fixes.

### Fixes, tested one at a time on the tuning questions

1. **Reranker window:** chunk by tokens so that question plus chunk fits in 512. Compare 256 and 384 tokens with today's size. Split long tables by row and repeat the header.
2. **Keyword matching:** normalise case and punctuation, while keeping identifiers such as `FERN-3` and `v6.2` findable.
3. **Visible failures:** keep the fallback that `AGENTS.md` requires, but log it and return `reranked: false`. Any reranker failure makes an evaluation run invalid.
4. **BM25 reuse:** keep the index in memory and refresh it when documents change.

Fixes 1 and 2 are kept only if they improve tuning results. Fixes 3 and 4 are correctness and speed fixes, and must not lower quality.

### Models and budget: $0

| Job | Default | Why |
|---|---|---|
| Embeddings | `nomic-embed-text` on local Ollama | Free. Accepts long input, so today's 4,000-character chunks aren't cut off and the baseline is fair. |
| Reranking | FlashRank, as today | Already local |
| Answers | `gemma4` on Ollama | Free, with no daily limit |
| Judge | `openai/gpt-oss-120b` on Groq's free tier | Different maker from the answer model, so less risk of favouring it. 100 requests and 200,000 tokens a day when checked on 2026-12-27, so about 200 grades take two to three days. |

- **One client, many providers:** use the OpenAI Python SDK Margin already has, with a configurable base URL, key and model for each job. Ollama, Groq, Gemini and OpenRouter all offer OpenAI-compatible endpoints. OpenAI stays supported.
- **Where Ollama runs is only a setting.** Default: the MacBook (M2, 16 GB). Optional: a Mac mini (M2 Pro, 16 GB) through an SSH tunnel to `http://localhost:11435/v1`. **Open question for the owner:** the mini may belong to an employer. Don't use it until the owner confirms it is theirs.
- **Run embeddings and answers as separate steps,** so both models don't compete for 16 GB. Report search time separately from time waiting on Ollama, and don't change machine during a speed test.
- **LiteLLM is not used.** It would add a large dependency that had compromised PyPI releases in March and October 2026, and Margin doesn't need it.
- **The app** may fall back to a second provider if configured. **An evaluation run never does,** because mixing models would make its results invalid.
- **Free limits:** the runner respects rate-limit responses, stops cleanly at a daily cap and resumes later. Limits are settings, not hard-coded.
- Do not use an "abliterated" model for answers. Its refusal behaviour has been altered, and we measure correct refusals.
- Only the public benchmark goes to free APIs, which may use inputs for training. Never send private documents.

### Measurements

| Area | Measure |
|---|---|
| Search | Recall@5 and Recall@25, MRR@10, nDCG@10, counted by document |
| By type | The same scores for each question type |
| Answers | Correctness, completeness, correct refusals, and whether cited sources were expected |
| Speed | P50 and P95 per step, on a named machine |
| Cost | Tokens per question, and what they would cost at a named paid price |

- When several chunks come from one document, its best rank counts.
- Report 95% confidence intervals and paired before/after differences. If the interval includes zero, say there was no clear improvement.
- Answers are scored by a model judge. A person checks 50 of its decisions and the report gives the agreement rate.
- Answers are generated only for setup 4, before and after, on 100 held-out questions balanced by type. That is about 200 answers and 200 judge calls, which fits free limits over a day or two. Intervals will be wide, and the report says so. Search scores use all eligible held-out questions.

### Running it

```bash
uv run python -m evals prepare            # download and sample
uv run python -m evals run --smoke        # tiny offline set, under a minute, no paid calls
uv run python -m evals run --config all   # full search comparison
uv run python -m evals answers            # answer scoring, resumable
uv run python -m evals report             # Markdown and JSON
```

- Embeddings are cached by model and text, so repeat runs don't pay twice.
- `--max-cost` defaults to $0: a paid provider is refused unless the owner raises it.
- Interrupted runs resume.
- Every result stores the commit, settings, dataset revision and model names.

## Testing

- Unit tests for metrics with hand-worked answers, tokenising, chunk limits, fusion, and BM25 refresh after add and delete.
- A test that a full-size chunk plus a long question is not cut off by the reranker. Very long questions are shortened, not the chunk.
- A test that a reranker failure is logged and reported.
- The smoke evaluation runs in CI with fixed fake embeddings and no API key.
- Existing backend and frontend tests still pass.

## Acceptance

- [ ] One documented set of commands reproduces the report from a clean clone.
- [ ] All four setups have before and after results on the held-out questions.
- [ ] Each fix has its own measured effect, including any that didn't help.
- [ ] The README shows the main table, the sample-size caveat and a link to the full report.
- [ ] The app's PDF upload, answers and highlights still work.
- [ ] The full report can be produced with $0 spent.

No target score is set in advance. If the fixes don't help, that is published too.

## Needed from the owner

- A free Groq key as `GROQ_API_KEY` in `margin/.env`, for the judge only. Search results need no key.
- Whether the Mac mini may be used.
- About an hour to check 50 judge decisions.

## Left to the builder

File names inside `evals/`, the metrics library or own code, cache format, and the exact `gemma4` tag, which must be recorded in the results.
