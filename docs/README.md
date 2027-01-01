# Margin documentation

These guides describe Margin as it is today, including its limits and unfinished work.

## Reading paths

### I want to run it

1. [Getting started](getting-started.md)
2. [Deployment on a private server](deployment.md)
3. [Connect a project or an AI agent](connect.md)
4. [Operations and CLI commands](operations.md)
5. [Troubleshooting](troubleshooting.md)
6. [Security model](security.md)

### I want to understand the RAG design

1. [Architecture](architecture.md)
2. [Design decisions](design-decisions.md)
3. [Retrieval pipeline](retrieval-pipeline.md)
4. [API reference](api-reference.md)
5. [Testing and evaluation](testing.md)
6. [PDF reader comparison](evaluation/pdf-readers.md)
7. [Stage 1 evaluation report](evaluation/stage-1.md)
8. [Stage 1b evaluation report](evaluation/stage-1b.md): the current default against the original pipeline
9. [Stage 2 evaluation report](evaluation/stage-2.md): the move to Postgres and Qdrant, with one missed check

### I want to change or extend the code

1. [Development guide](development.md)
2. [Agent guide](../AGENTS.md)
3. [Contributing](../CONTRIBUTING.md)
4. [Roadmap](roadmap.md)
5. [Security model](security.md)

## Source of truth

- Pydantic models in `margin/api/schemas.py` define request and response fields.
- `docker-compose.yml` defines the supported runtime.
- `.env.example` defines public configuration.
- `uv.lock` and `frontend/package-lock.json` define reproducible dependency graphs.
- Automated tests define security boundaries and benchmark expectations.

When documentation and code disagree, verify the current behavior, fix the code or docs together, and record any architectural change in the relevant guide.
