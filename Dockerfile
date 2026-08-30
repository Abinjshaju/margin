# Stage 1: Build dependencies with uv
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

# Install dependencies layer first
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Copy application files and install project package
COPY margin/ margin/
COPY src/ src/
COPY main.py README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Stage 2: Minimal runtime image
FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app

# Install curl for container health check
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# Create dedicated non-root user
RUN groupadd -g 10001 margin && \
    useradd -u 10001 -g margin -s /bin/bash -m marginuser

# Copy virtualenv and application from builder stage
COPY --from=builder --chown=marginuser:margin /app /app

# Ensure runtime environment
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Create persistent storage directory for ChromaDB vector embeddings
RUN mkdir -p /app/data/chroma && chown -R marginuser:margin /app/data

USER marginuser
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "margin.main:app", "--host", "0.0.0.0", "--port", "8000"]
