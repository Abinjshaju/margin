"""Resolve OpenAI-compatible model providers independently for each job."""

from dataclasses import dataclass
from functools import lru_cache
import os
import re
from typing import Literal
from urllib.parse import urlsplit

from fastapi import HTTPException
from openai import AsyncOpenAI


@dataclass(frozen=True)
class ModelEndpoint:
    base_url: str | None
    api_key: str
    model: str


def resolve_endpoint(job: Literal["embedding", "chat", "judge"]) -> ModelEndpoint:
    """Read settings at call time, keeping judge credentials separate."""
    if job not in ("embedding", "chat", "judge"):
        raise ValueError(f"Unknown model job: {job}")

    prefix = f"MARGIN_{job.upper()}"
    if job == "judge":
        base_url = os.getenv(f"{prefix}_BASE_URL") or "https://api.groq.com/openai/v1"
        model = os.getenv(f"{prefix}_MODEL") or "openai/gpt-oss-120b"
        api_key = os.getenv(f"{prefix}_API_KEY") or os.getenv("GROQ_API_KEY")
        missing_key = "GROQ_API_KEY is not set"
    else:
        base_url = os.getenv(f"{prefix}_BASE_URL") or None
        default_model = "text-embedding-3-small" if job == "embedding" else "gpt-4o-mini"
        model = os.getenv(f"{prefix}_MODEL") or os.getenv(f"OPENAI_{job.upper()}_MODEL") or default_model
        api_key = os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY")
        missing_key = "OPENAI_API_KEY is not set"

    if not api_key and base_url and urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}:
        api_key = "ollama"
    if not api_key:
        raise HTTPException(status_code=500, detail=missing_key)
    return ModelEndpoint(base_url=base_url, api_key=api_key, model=model)


@lru_cache(maxsize=None)
def get_client(endpoint: ModelEndpoint) -> AsyncOpenAI:
    """Reuse a client for each resolved endpoint, including credential changes."""
    return AsyncOpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key)


async def embed_texts(
    texts: list[str], kind: Literal["document", "query"]
) -> list[list[float]]:
    endpoint = resolve_endpoint("embedding")
    client = get_client(endpoint)
    prefix = f"search_{kind}: " if endpoint.model == "nomic-embed-text" else ""
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), 100):
        response = await client.embeddings.create(
            model=endpoint.model,
            input=[prefix + text for text in texts[start : start + 100]],
        )
        embeddings.extend(item.embedding for item in response.data)
    return embeddings


def collection_name(model: str) -> str:
    """Keep the existing default index and isolate other embedding models."""
    if model == "text-embedding-3-small":
        return "margin_documents"
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    return f"margin_documents_{slug}"
