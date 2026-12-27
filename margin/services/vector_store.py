"""Local, model-specific Chroma persistence."""

import os
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from margin.services.providers import collection_name, get_model_name

_chroma_client: ClientAPI | None = None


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


