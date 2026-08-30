# Grounded Document RAG

A grounded document question-answering app built with FastAPI, OpenAI, and ChromaDB featuring page-level citations and inline references.

## Features

- **Page-Aware Ingestion**: Preserves exact 1-indexed PDF page boundaries and extracts structured paragraphs.
- **Strict Grounding & Inline Citations**: Answers are generated with inline bracketed references (e.g. `[1]`, `[2]`) linked directly to source documents and page numbers.
- **Citation Metadata**: Returns document name, page number, relevance scores, and verifiable text snippet quotes.
- **Async Non-Blocking API**: Fast, concurrent async document indexing and context retrieval.
- **Interactive UI**: Clean browser interface displaying the generated answer and citation cards.

## Project Structure

- `app/` contains the API package
  - `app/main.py` boots the FastAPI app
  - `app/models/schemas.py` defines Pydantic request/response schemas and `CitationReference`
  - `app/routes/documents.py` handles PDF uploads and async indexing
  - `app/routes/chat.py` handles grounded Q&A with citations
  - `app/services/ingestion.py` extracts page text, chunks, embeds in batches, and persists in Chroma
  - `app/services/retrieval.py` performs vector search with normalized similarity scoring
  - `app/services/generation.py` generates grounded answers with inline source citations
- `frontend/index.html` contains the browser UI with citation cards
- `docker/` reserved for container deployment

## Environment Setup

Create a local `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Configure your OpenAI API credentials in `.env`:
```ini
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

## Run Locally

```bash
uv sync
uv run uvicorn app.main:app --reload
```

or:

```bash
uv run basic-rag
```

## Testing & Benchmark Evaluation

The project includes an automated test suite and a benchmark evaluation tool covering all 4 retrieval levels (Direct Fact Retrieval, Table Extraction, Multi-Hop Synthesis, and Technical Summarization) on [`data/sample_documents/TSLA-Q1-2026-Update.pdf`](file:///home/ben/Projects/test_projects/basic_rag/data/sample_documents/TSLA-Q1-2026-Update.pdf):

### Run Pytest Suite

```bash
uv run pytest
```

### Run Benchmark Evaluation CLI

```bash
uv run python eval_benchmark.py
```

This runs all 7 benchmark queries across the 4 complexity levels, validates exact entity extraction, verifies page grounding citations, and outputs a complete scorecard.

## Frontend Demo

Open `frontend/index.html` directly in your web browser or serve via any static HTTP server.


