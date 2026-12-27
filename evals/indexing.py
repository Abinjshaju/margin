"""Build isolated evaluation indexes, publishing completion only after all adds."""

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chromadb import PersistentClient
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from tokenizers import Tokenizer

from evals.embed_cache import EmbeddingCache
from evals.identity import fingerprint
from evals.records import Document
from margin.services.ingestion import chunk_page_text
from margin.services.providers import ModelEndpoint
from margin.services.records import IndexedChunk
from margin.services.search import ChromaBm25Index
from margin.services.search.reranking import get_flashrank_ranker

EMBEDDING_TOKEN_LIMIT = 2048


@dataclass
class BuiltIndex:
    index: ChromaBm25Index
    chunk_count: int
    over_limit_chunks: int | None
    marker: Path


def token_counter() -> Callable[[str], int]:
    # Clone the tokenizer so counting never disables the ranker's own 512-token window.
    tokenizer = Tokenizer.from_str(get_flashrank_ranker().tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text).ids)


def _chunks(documents: Iterable[Document]) -> Iterator[IndexedChunk]:
    for document in documents:
        for position, page in enumerate(chunk_page_text(document.text, page=1)):
            yield IndexedChunk(
                text=page["text"],
                document_id=document.id,
                filename=document.title,
                page=1,
                chunk_id=position,
            )


def _marker(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text())
        required = {"fingerprint", "chunk_count", "over_limit_chunks"}
        return value if isinstance(value, dict) and required <= value.keys() else {}
    except json.JSONDecodeError:
        return {}


def _open_target(
    directory: Path, marker: Path, expected: str
) -> tuple[ClientAPI, Collection, dict[str, Any]]:
    # Chroma's signature omits the inherited BaseSettings dotenv override.
    settings = Settings(_env_file=None, anonymized_telemetry=False)  # type: ignore[call-arg]
    client = PersistentClient(path=str(directory), settings=settings)
    recorded = _marker(marker)
    if recorded.get("fingerprint") == expected:
        collection = client.get_or_create_collection(
            "evaluation_chunks", metadata={"hnsw:space": "cosine"}
        )
        if collection.count() == recorded["chunk_count"]:
            return client, collection, recorded
    marker.unlink(missing_ok=True)
    if "evaluation_chunks" in [collection.name for collection in client.list_collections()]:
        client.delete_collection("evaluation_chunks")
    collection = client.get_or_create_collection(
        "evaluation_chunks", metadata={"hnsw:space": "cosine"}
    )
    return client, collection, {}


async def _fill(
    index: ChromaBm25Index,
    documents: Iterable[Document],
    endpoint: ModelEndpoint,
    cache: EmbeddingCache,
    max_cost: float,
    limit: int,
    count_tokens: Callable[[str], int] | None,
) -> tuple[int, int]:
    count, over = 0, 0
    batch: list[IndexedChunk] = []
    prefix = "search_document: " if endpoint.model.split(":", 1)[0] == "nomic-embed-text" else ""
    for chunk in _chunks(documents):
        if count_tokens and count_tokens(prefix + chunk["text"]) > EMBEDDING_TOKEN_LIMIT:
            over += 1
        batch.append(chunk)
        count += 1
        if len(batch) == limit:
            await _add(index, batch, cache, endpoint, max_cost)
            batch = []
    if batch:
        await _add(index, batch, cache, endpoint, max_cost)
    return count, over


async def build_index(
    data_dir: Path,
    documents: Iterable[Document],
    endpoint: ModelEndpoint,
    cache: EmbeddingCache,
    max_cost: float,
    identity: dict[str, Any],
    count_tokens: Callable[[str], int] | None,
) -> BuiltIndex:
    directory = (
        data_dir / "indices" / fingerprint({"model": endpoint.model, "chunking": "chars-4000"})
    )
    directory.mkdir(parents=True, exist_ok=True)
    marker, expected = directory / "complete.json", fingerprint(identity)
    client, collection, recorded = _open_target(directory, marker, expected)
    index = ChromaBm25Index(collection, "whitespace")
    if recorded:
        return BuiltIndex(index, recorded["chunk_count"], recorded["over_limit_chunks"], marker)
    limit = min(100, client.get_max_batch_size())
    count, over = await _fill(index, documents, endpoint, cache, max_cost, limit, count_tokens)
    if index.count() != count:
        raise ValueError("Index is incomplete; rerun to rebuild from cached embeddings")
    marker.write_text(
        json.dumps(
            {
                "fingerprint": expected,
                "chunk_count": count,
                "over_limit_chunks": over if count_tokens else None,
            },
            sort_keys=True,
        )
    )
    return BuiltIndex(index, count, over if count_tokens else None, marker)


async def _add(
    index: ChromaBm25Index,
    batch: list[IndexedChunk],
    cache: EmbeddingCache,
    endpoint: ModelEndpoint,
    max_cost: float,
) -> None:
    vectors = await cache.embed([chunk["text"] for chunk in batch], "document", endpoint, max_cost)
    index.add(batch, vectors)
