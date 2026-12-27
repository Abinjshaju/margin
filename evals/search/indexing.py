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

from evals.identity import fingerprint
from evals.options import RunOptions
from evals.provenance import provider_dir
from evals.records import Document
from evals.search.embed_cache import EmbeddingCache
from margin.services.chunking import chunk_text
from margin.services.providers import ModelEndpoint
from margin.services.records import IndexedChunk
from margin.services.search import ChromaBm25Index
from margin.services.tokens import load_tokenizer

EMBEDDING_TOKEN_LIMIT = 2048


@dataclass
class BuiltIndex:
    index: ChromaBm25Index
    chunk_count: int
    over_limit_chunks: int | None
    marker: Path


@dataclass(frozen=True)
class IndexBuild:
    options: RunOptions
    endpoint: ModelEndpoint
    cache: EmbeddingCache
    identity: dict[str, Any]
    count_tokens: Callable[[str], int] | None


def token_counter() -> Callable[[str], int]:
    tokenizer = load_tokenizer()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids) + 2


def _chunks(documents: Iterable[Document], chunking: str) -> Iterator[IndexedChunk]:
    for document in documents:
        for position, page in enumerate(chunk_text(document.text, 1, chunking)):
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
    index: ChromaBm25Index, documents: Iterable[Document], build: IndexBuild, limit: int
) -> tuple[int, int]:
    count, over = 0, 0
    batch: list[IndexedChunk] = []
    prefix = (
        "search_document: " if build.endpoint.model.split(":", 1)[0] == "nomic-embed-text" else ""
    )
    for chunk in _chunks(documents, build.options.chunking):
        if (
            build.count_tokens
            and build.count_tokens(prefix + chunk["text"]) > EMBEDDING_TOKEN_LIMIT
        ):
            over += 1
        batch.append(chunk)
        count += 1
        if len(batch) == limit:
            await _add(index, batch, build)
            batch = []
    if batch:
        await _add(index, batch, build)
    return count, over


async def build_index(documents: Iterable[Document], build: IndexBuild) -> BuiltIndex:
    directory = (
        provider_dir(build.options.data_dir, build.endpoint.base_url)
        / "indices"
        / fingerprint({"model": build.endpoint.model, "chunking": build.options.chunking})
    )
    directory.mkdir(parents=True, exist_ok=True)
    marker, expected = directory / "complete.json", fingerprint(build.identity)
    client, collection, recorded = _open_target(directory, marker, expected)
    index = ChromaBm25Index(collection, build.options.tokenizer)
    if recorded:
        return BuiltIndex(index, recorded["chunk_count"], recorded["over_limit_chunks"], marker)
    limit = min(100, client.get_max_batch_size())
    count, over = await _fill(index, documents, build, limit)
    if index.count() != count:
        raise ValueError("Index is incomplete; rerun to rebuild from cached embeddings")
    marker.write_text(
        json.dumps(
            {
                "fingerprint": expected,
                "chunk_count": count,
                "over_limit_chunks": over if build.count_tokens else None,
            },
            sort_keys=True,
        )
    )
    return BuiltIndex(index, count, over if build.count_tokens else None, marker)


async def _add(index: ChromaBm25Index, batch: list[IndexedChunk], build: IndexBuild) -> None:
    vectors = await build.cache.embed(
        [chunk["text"] for chunk in batch], "document", build.endpoint, build.options.max_cost
    )
    index.add(batch, vectors)
