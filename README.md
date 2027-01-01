# Margin

[![Checks](https://github.com/Abinjshaju/margin/actions/workflows/checks.yml/badge.svg?branch=master)](https://github.com/Abinjshaju/margin/actions/workflows/checks.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-1e624a)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1e624a)](pyproject.toml)

**Ask questions about your own documents, and check every answer.** Margin is a self-hosted question-answering engine for PDF, text and Markdown files. Each claim links to the page it came from, with the evidence highlighted.

![Three files are uploaded, a question is asked across them, and a citation opens the PDF with its source highlighted](docs/assets/margin-demo.gif)

<sub>Recorded against the Docker Compose stack with local models. Waiting time is shortened: this answer took 21 seconds. The documents are fictional.</sub>

## Why it's interesting

- **Answers you can check.** Page numbers survive from import to citation, and a citation opens the exact version it came from.
- **Measured, including what didn't work.** Changes were tested on a public benchmark, and the reports include the ones that failed.
- **An engine, not only an app.** Other programs use the same library through a [Python client, an MCP server](docs/connect.md) or the [HTTP API](docs/api-reference.md).
- **Small enough to run yourself.** Five services share 2 GB of memory. With local models, no document leaves your network.
- **Built to survive failure.** Killing the worker mid-import loses nothing, and the search index can be rebuilt while searches keep running. Both are tested.

## Quick start

You need Docker with Compose, 2 GB of free memory, and an OpenAI API key or a local model server such as Ollama.

```bash
git clone https://github.com/Abinjshaju/margin.git
cd margin
cp .env.example .env    # then put your OPENAI_API_KEY in it
docker compose up --build -d
docker compose exec api margin library create my-library
docker compose exec api margin key create my-library --write
```

Open [http://localhost:3000](http://localhost:3000) and enter the key that the last command printed. OpenAI charges for imports and questions. To run for free on your own models, see [Getting started](docs/getting-started.md#configure).

### Use it from Python

```bash
pip install "margin-client @ git+https://github.com/Abinjshaju/margin#subdirectory=clients/python"
```

```python
from margin_client import Margin

with Margin("http://localhost:8000", "margin_...") as margin:
    margin.add("handbook.pdf")
    answer = margin.ask("How many days of leave do we get?")

print(answer.answer)
for source in answer.citations:
    print(f"[{source.source_id}] {source.document}, page {source.page}")
```

[Connect a project or an AI agent](docs/connect.md) covers streaming, filters and the MCP server.

## How it works

```mermaid
flowchart TB
    clients["Web app · Python client · MCP server"] --> api["API (FastAPI)"]
    api --> pg[("Postgres<br/>documents, passages, jobs")]
    pg -- "job queue" --> worker["Worker"]
    api --> qd
    api --> models
    worker --> models["Model server<br/>OpenAI or local"]
    worker --> qd[("Qdrant<br/>search index")]
```

1. **Import.** The worker reads each page with its tables, splits it into passages, and stores the text in Postgres and the vectors in Qdrant.
2. **Search.** Margin plans a few extra searches, looks by meaning and by keyword, merges both lists and reranks them on the CPU.
3. **Answer.** The model sees the best passages with the text around them, and its answer streams back with numbered sources.

[Architecture](docs/architecture.md) and [Retrieval pipeline](docs/retrieval-pipeline.md) go deeper. [Design decisions](docs/design-decisions.md) explains what was chosen over what, and why.

## Results

On 100 held-out questions from the public EnterpriseRAG-Bench, over a 20,000-document sample, **the current pipeline answered 59 correctly. The original answered 49.**

| | Original | Current |
| --- | ---: | ---: |
| Correct answers | 49% | **59%** |
| Expected facts covered | 57% | **67%** |
| Wrongly declined to answer | 17% | **9%** |
| Median time to write an answer, without search | **27.5 s** | 43.1 s |

A separate AI model graded both sides without knowing which was which. In an earlier round, a person marked 50 answers blind and agreed with that grader on 48.

How far to trust this:

- **The gain is uncertain.** Its 95% interval runs from 1 to 18 points. Questions worded differently from the documents did not improve.
- **It was measured before the move to Postgres and Qdrant.** Search quality held after the move, but a separate answers check missed the limit set beforehand, so a small loss can't be ruled out.
- **It isn't comparable with the public leaderboard,** which uses 500,000 documents.
- **Answers are slow on small hardware.** These ran on a Mac mini (M2 Pro, 16 GB) with a local 8B model.

Reports: [search settings](docs/evaluation/stage-1.md) · [better answers](docs/evaluation/stage-1b.md) · [the storage move](docs/evaluation/stage-2.md) · [PDF readers](docs/evaluation/pdf-readers.md)

## Limits

- **Not for the public internet.** A key opens one whole library. There are no user accounts, TLS or quotas. See [Security](docs/security.md).
- **No backups yet.** Documents stay in local Docker volumes until you delete them.
- **No scanned PDFs, Word or Excel files yet.**
- **The default OpenAI models are untested against the real API.** Development and measurements used local models.
- **Highlights match text,** so unusual layouts can be approximate.

## Documentation

| | |
| --- | --- |
| **Run it** | [Getting started](docs/getting-started.md) · [Deployment](docs/deployment.md) · [Operations](docs/operations.md) · [Troubleshooting](docs/troubleshooting.md) |
| **Use it** | [Connect a project or agent](docs/connect.md) · [API reference](docs/api-reference.md) |
| **Understand it** | [Architecture](docs/architecture.md) · [Retrieval pipeline](docs/retrieval-pipeline.md) · [Design decisions](docs/design-decisions.md) · [Security](docs/security.md) |
| **Work on it** | [Development](docs/development.md) · [Testing](docs/testing.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](docs/roadmap.md) · [Agent guide](AGENTS.md) |

## License

[Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
