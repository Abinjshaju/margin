# Retrieval pipeline

## Design goal

Margin prioritizes evidence recall and citation traceability across prose, tables, exact entities, and multi-fact questions. Each stage addresses a different failure mode.

The pipeline is orchestrated by `search` in `search/pipeline.py`, using the `SearchIndex`
protocol from `search/index.py`. `QdrantIndex` in `search/qdrant_index.py` searches the
vectors and reads passage text from Postgres. `RetrievalConfig.app_default()` selects the application's
dense + keyword + reranking behavior with 25 candidates and `chars-4000` chunking,
matching `RetrievalConfig.baseline()`. Chunking also accepts `tokens-256` and `tokens-384`;
unsupported values
raise `ValueError`. Retrieval switches also allow isolated
keyword-only and dense-only runs.
Fusion lives in `search/fusion.py`, FlashRank lifecycle in `ranker.py`, and scoring
and fallback in `search/reranking.py`. Explicitly configured searches use `margin.services.search`.

## 1. Page-preserving extraction

`margin/reading/pdf.py` uses pypdfium2 to keep page boundaries, joins words split at a line end (PDFium's `U+FFFE` break mark, or a plain `-` only when a letter precedes it and a lowercase letter starts the next line; a true compound broken at its hyphen may lose that hyphen), normalises `U+FB00`–`U+FB06` ligatures with NFKC without changing superscripts, removes other control characters, and renders geometrically aligned table rows as Markdown.

Why: financial tables lose meaning when column headers and rows are flattened or separated, and citations need page-accurate readable text.

Trade-off: extraction output can differ from the PDF.js text layer used for highlights; the frontend normalises Unicode and matches fragments split at a line-end hyphen. Scanned PDFs are not OCRed by default.

## 2. Page-scoped chunking

Pages up to 4,000 characters remain whole. Longer pages split on paragraph boundaries with up to 300 characters of overlap.

Why: preserving a table or related page section improves multi-fact answers and makes every chunk attributable to one page.

The app defaults to `chars-4000` via `RetrievalConfig.app_default()`. `chunk_text` in `chunking.py` also offers
`tokens-256` and `tokens-384`, counted without special tokens using a clone of
FlashRank's tokenizer. Paragraphs stay whole where possible; overlap is N // 8
tokens, carrying a previous paragraph only when it fits. Long paragraphs split
at tokenizer offsets into exact text slices and are checked again after cutting.
Tables split between rows and repeat their header and separator. Oversized rows
split beside that header; headers over half the budget use plain-text splitting.
All modes retain page numbers and ignore whitespace-only pages.

If tokenizer initialization fails, app counting uses ceil(characters / 2), with
one warning. Evaluation requires the strict loader and invalidates failures.
Token-mode reranking limits the question to 512 − 3 − N tokens so a bounded
chunk fits in its entirety. Dense and keyword search receive the full question;
character-mode reranking keeps its existing behavior. Retrieval metrics for these
options were measured and are reported in `docs/evaluation/stage-1.md`, but they
did not improve answers in our tests.

Trade-off: character counts are not model token counts, and larger chunks can reduce embedding specificity.

## 3. Dense retrieval

Embeddings from the configured OpenAI-compatible embedding provider represent semantic similarity. Qdrant returns up to 25 candidates from the library of the request, optionally from selected documents only. Compressed vectors stay in memory; the best matches are scored again with the full vectors on disk.

Document and query embedding calls share batching and provider resolution in
`providers.py`. For model names whose part before the first `:` is exactly
`nomic-embed-text` (including `:latest` and `:v1.5`), input text is prefixed with
`search_document: ` when indexing and `search_query: ` when querying; stored text
and citation evidence remain unchanged. Other models receive the original text.
The collection records its embedding model and vector size. Margin refuses to start with
a different model, because old and new vectors can't be compared: documents must be
imported again.

Why: semantic search retrieves paraphrases and related concepts even when exact words differ.

Trade-off: dense retrieval can miss rare identifiers, exact numbers, and vocabulary not represented well by the embedding model.

## 4. Keyword retrieval (BM25)

`search/sparse.py` turns each passage into a sparse vector of BM25 word weights, and Qdrant
multiplies them by how rare each word is within the library. Words come from
`keyword_tokens` in `search/keywords.py`: lower case, split at whitespace. There is no
stemming or stop-word removal. A question without words gives no keyword hits and
leaves the dense candidates to the combined search.

The weights use a fixed average passage length (345 words), so adding a document never
changes the weights of others.

Stage 1 also measured a tokenizer that drops punctuation and splits identifiers. It found
more documents but did not clearly improve answers, so it was not carried over; see
[the Stage 1 report](evaluation/stage-1.md).

Why: it complements embeddings for names, model numbers, financial terms, and exact phrases.

Trade-off: words must match exactly, so `Revenue?` does not find `revenue`. Dense retrieval covers most such cases.

## 5. Reciprocal Rank Fusion

RRF adds `1 / (60 + rank)` for each dense and sparse rank position.

Why: dense similarity and BM25 scores have incompatible numeric scales. Rank fusion combines them without brittle normalization.

Trade-off: RRF uses ordering rather than the magnitude of confidence and its constant/candidate size should be evaluated, not assumed optimal.

## 6. Cross-encoder reranking

FlashRank uses `ms-marco-MiniLM-L-12-v2` to score the question and each fused passage together.

Why: a cross-encoder can judge pairwise relevance more precisely than independent embedding vectors.

Passages are scored one at a time. Batches would need twice the memory without being faster, and in the quantized model a passage's score would depend on its neighbours.

Trade-off: it consumes CPU, about 4 seconds for 25 long passages on two cores, and each process loads its own ranker. Margin falls back to RRF if reranking fails.

The reranking service logs one warning with exception information on failure and
preserves the fused candidate order. Chat JSON and the stream's initial
`retrieval` event expose `reranked`: `true` for success, `false` for failure with
fallback, and `null` when reranking was disabled or unnecessary. Rankings and
citation scores are unchanged by this status reporting.

## 7. Search in steps (default)

By default (`RetrievalConfig.app_default()` sets `steps=True`, while `RetrievalConfig.baseline()` keeps `steps=False`), `plan_searches` in `planning.py` sends the question to the chat provider once more (with `temperature=0`, `seed=1`, up to 400 output tokens, and a 10 s timeout; skipping when the index is empty) to produce 2 to 4 short search queries. `search_in_steps` in `search/steps.py` runs the original question (weight 2) and each planned query (weight 1) through `search` (`candidate_k=25` each) and merges passages by `sum(weight / (10 + rank))`. On any planning failure, the application logs one warning without the question text and falls back to plain single-query search.

This extra short chat call sends the question to the chat provider a second time (which may cost a little on paid providers and makes answers take longer). Local thinking models should set `MARGIN_PLAN_REASONING_EFFORT=none`.

## 8. Context expansion (default)

By default (`RetrievalConfig.app_default()` sets `expand=True`, while `RetrievalConfig.baseline()` keeps `expand=False`), `expand_matches` in `search/expansion.py` expands matching passages with neighbouring chunks from the same document before generation:

- Search returns up to `candidate_k` (25) ranked candidates, and expansion keeps up to `k` (`DEFAULT_PASSAGES = 8` by default) / `--passages` distinct match regions (`max_matches`), skipping any passage already brought in by an earlier match.
- Each match grows nearest-first (previous before next on ties) within the same document up to 3,500 tokens, stopping at the first neighbour that does not fit.
- Passages on the same page merge into one numbered source, removing suffix/prefix overlaps of at least 20 characters once and joining shorter or non-overlapping passages with a blank line, while keeping 1-indexed page metadata (so one match crossing pages can produce multiple sources).
- Prompt size is bounded by `PROMPT_TOKEN_BUDGET` (`12,500` tokens by default, or `MARGIN_PROMPT_TOKENS`). Local models need about `16,384` tokens of context or a lower `MARGIN_PROMPT_TOKENS`. If a region exceeds the prompt budget, it shrinks to its matching passage; if that still does not fit, expansion stops (the first match is always returned).

Together with search in steps, this raised correct answers on the held-out questions from 49 to 59 of 100 ([report](evaluation/stage-1b.md)).

## 9. Grounded generation

The top passages are numbered and supplied to the chat model. Instructions require inline citations, prohibit unsupported extrapolation, and define an insufficient-evidence response.

Why: users need synthesized answers, but synthesis must remain auditable.

Trade-off: prompt instructions reduce but do not eliminate hallucination or prompt injection. Citation correctness remains an evaluation problem.

## Citation semantics

The relevance score shown in a citation is the final FlashRank score when reranking succeeds. If reranking fails, the returned score may originate from the fused candidate record and should not be compared as if it were the same calibrated measure.

Citations include:

- Source number used by generated `[n]` markers.
- Filename and document ID.
- 1-indexed page.
- Chunk ID.
- Relevance score when available.
- A bounded, question-relevant passage selected from the retrieved chunk for inspection and highlighting.

## Safe experiments

When changing extraction, chunking, embeddings, candidate count, fusion, reranking, or prompts:

1. State the hypothesis.
2. Keep a baseline result using fixed models.
3. Run all four benchmark levels.
4. Compare fact recall and cited pages, not answer style alone.
5. Record cost and latency changes.
6. Avoid tuning exclusively to the synthetic fixture or any one real-world document.
