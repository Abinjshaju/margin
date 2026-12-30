"""Local, model-specific Chroma persistence."""

import hashlib
import os
import re
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from margin.services.providers import get_model_name

_chroma_client: ClientAPI | None = None


def collection_name(model: str) -> str:
    """Keep the existing default index and isolate other embedding models."""
    if model == "nomic-embed-text:latest":
        model = "nomic-embed-text"
    if model == "text-embedding-3-small":
        return "margin_documents"
    if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", model) and len(model) <= 46:
        return f"margin_documents_{model}"
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    if not slug:
        digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
        return f"margin_documents__{digest}"
    bounded_slug = slug[:37].rstrip("-")
    digest = hashlib.sha256(model.encode("utf-8")).hexdigest()[:8]
    return f"margin_documents_{bounded_slug}_{digest}"


def get_chroma_path() -> Path:
    data_directory = Path(os.getenv("MARGIN_DATA_DIR", "data")).expanduser().resolve()
    chroma_path = data_directory / "chroma"
    chroma_path.mkdir(parents=True, exist_ok=True)
    return chroma_path


def get_chroma_collection() -> Collection:
    global _chroma_client
    model = get_model_name("embedding")
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(get_chroma_path()))
    return _chroma_client.get_or_create_collection(
        name=collection_name(model),
        metadata={"hnsw:space": "cosine"},
    )
