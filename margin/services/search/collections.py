"""Qdrant collection lifecycle, profile validation, and advisory collection locks."""

from __future__ import annotations

import json
import logging
from typing import Any

import asyncpg
from asyncpg.pool import PoolConnectionProxy
from qdrant_client import AsyncQdrantClient, models

from margin.services.providers import VECTOR_SIZE
from margin.services.search.config import RetrievalConfig
from margin.services.search.qdrant_errors import qdrant_call
from margin.services.search.sparse import SPARSE_AVERAGE_LENGTH, SPARSE_B, SPARSE_K1

logger = logging.getLogger(__name__)

ALIAS_NAME = "margin_passages"
DEFAULT_VECTOR_SIZE = VECTOR_SIZE
COLLECTION_LOCK_ID = 7_421_904

Conn = asyncpg.Connection | PoolConnectionProxy


async def lock_collections_shared(conn: Conn) -> None:
    await conn.execute("SELECT pg_advisory_xact_lock_shared($1)", COLLECTION_LOCK_ID)


async def lock_collections_exclusive(conn: Conn) -> None:
    await conn.execute("SELECT pg_advisory_xact_lock($1)", COLLECTION_LOCK_ID)


def normalize_embedding_model(embedding_model: str) -> str:
    """Treat Ollama's bare 'nomic-embed-text' and 'nomic-embed-text:latest' as one model."""
    return "nomic-embed-text:latest" if embedding_model == "nomic-embed-text" else embedding_model


def expected_profile(
    embedding_model: str, vector_size: int = DEFAULT_VECTOR_SIZE
) -> dict[str, Any]:
    defaults = RetrievalConfig.app_default()
    return {
        "embedding_model": normalize_embedding_model(embedding_model),
        "vector_size": vector_size,
        "distance": "cosine",
        "sparse_formula": f"bm25-tf-k1-{SPARSE_K1}-b-{SPARSE_B}",
        "sparse_average_length": SPARSE_AVERAGE_LENGTH,
        "chunking": defaults.chunking,
        "tokenizer": defaults.tokenizer,
    }


def _validate_profile(stored: dict[str, Any], expected: dict[str, Any]) -> None:
    diffs = [
        f"{key}: stored={stored.get(key)!r}, configured={expected.get(key)!r}"
        for key in sorted(set(stored) | set(expected))
        if stored.get(key) != expected.get(key)
    ]
    if diffs:
        raise RuntimeError(
            f"Index profile mismatch ({'; '.join(diffs)}); run 'margin index rebuild' to re-index."
        )


async def _ensure_payload_indexes(client: AsyncQdrantClient, name: str) -> None:
    await client.create_payload_index(
        collection_name=name,
        field_name="library_id",
        field_schema=models.KeywordIndexParams(
            type=models.KeywordIndexType.KEYWORD, is_tenant=True
        ),
        wait=True,
    )
    for field in ("document_id", "version_id", "access"):
        await client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
    await client.create_payload_index(
        collection_name=name,
        field_name="live",
        field_schema=models.PayloadSchemaType.BOOL,
        wait=True,
    )


async def create_qdrant_collection(
    client: AsyncQdrantClient, name: str, vector_size: int = DEFAULT_VECTOR_SIZE
) -> None:
    async with qdrant_call():
        if not await client.collection_exists(name):
            await client.create_collection(
                collection_name=name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                        on_disk=True,
                        hnsw_config=models.HnswConfigDiff(m=0, payload_m=16, on_disk=True),
                        quantization_config=models.TurboQuantization(
                            turbo=models.TurboQuantQuantizationConfig(
                                bits=models.TurboQuantBitSize.BITS4,
                                always_ram=True,
                            )
                        ),
                    )
                },
                sparse_vectors_config={
                    "words": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                        index=models.SparseIndexParams(on_disk=True),
                    )
                },
                on_disk_payload=True,
            )
        await _ensure_payload_indexes(client, name)


async def find_alias_target(client: AsyncQdrantClient, alias_name: str) -> str | None:
    async with qdrant_call():
        response = await client.get_aliases()
    for alias in response.aliases:
        if alias.alias_name == alias_name:
            return alias.collection_name
    return None


async def set_alias(
    client: AsyncQdrantClient, alias_name: str, collection_name: str, *, replace_existing: bool
) -> None:
    ops: list[models.AliasOperations] = []
    if replace_existing:
        ops.append(
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias_name))
        )
    ops.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=collection_name, alias_name=alias_name)
        )
    )
    async with qdrant_call():
        await client.update_collection_aliases(change_aliases_operations=ops)


async def next_collection_name(conn: Conn, client: AsyncQdrantClient, prefix: str) -> str:
    """Return a name used neither in Qdrant nor in the registry, which outlives lost collections."""
    rows = await conn.fetch(
        "SELECT name FROM index_collections WHERE starts_with(name, $1)", prefix
    )
    registered = {str(row["name"]) for row in rows}
    n = 0
    while True:
        n += 1
        collection_name = f"{prefix}{n}"
        if collection_name in registered:
            continue
        async with qdrant_call():
            if not await client.collection_exists(collection_name):
                return collection_name
        logger.warning("Skipping unregistered Qdrant collection %s", collection_name)


async def follow_existing_alias(
    conn: Conn, prefix: str, alias_target: str | None
) -> asyncpg.Record | None:
    if alias_target is not None and alias_target.startswith(prefix):
        aliased_row = await conn.fetchrow(
            "SELECT name, state, profile FROM index_collections WHERE name = $1",
            alias_target,
        )
        if aliased_row is not None:
            if aliased_row["state"] != "active":
                await conn.execute(
                    "UPDATE index_collections SET state = 'retired' "
                    "WHERE state = 'active' AND starts_with(name, $1)",
                    prefix,
                )
                await conn.execute(
                    "UPDATE index_collections SET state = 'active' WHERE name = $1",
                    alias_target,
                )
            return aliased_row
    return await conn.fetchrow(
        "SELECT name, state, profile FROM index_collections "
        "WHERE state = 'active' AND starts_with(name, $1) ORDER BY created_at DESC LIMIT 1",
        prefix,
    )


async def _require_no_published_docs(conn: Conn, collection_name: str) -> None:
    has_published = await conn.fetchval(
        "SELECT 1 FROM documents "
        "WHERE published_version_id IS NOT NULL AND deleted_at IS NULL LIMIT 1"
    )
    if has_published is not None:
        raise RuntimeError(
            f"Search index collection {collection_name!r} is missing; "
            "run 'margin index rebuild' to rebuild it."
        )


async def _ensure_existing_collection(
    conn: Conn,
    client: AsyncQdrantClient,
    row: asyncpg.Record,
    *,
    profile: dict[str, Any],
    alias_name: str,
    alias_target: str | None,
    vector_size: int,
) -> str:
    raw_profile = row["profile"]
    stored = json.loads(raw_profile) if isinstance(raw_profile, str) else dict(raw_profile)
    _validate_profile(stored, profile)
    active_name = str(row["name"])
    async with qdrant_call():
        exists = await client.collection_exists(active_name)
    if not exists:
        await _require_no_published_docs(conn, active_name)
    await create_qdrant_collection(client, active_name, vector_size)
    if alias_target != active_name:
        if alias_target is not None:
            logger.warning(
                "Moving alias %s from unregistered collection %s to %s",
                alias_name,
                alias_target,
                active_name,
            )
        await set_alias(client, alias_name, active_name, replace_existing=alias_target is not None)
    return active_name


async def _create_new_collection(
    conn: Conn,
    client: AsyncQdrantClient,
    *,
    prefix: str,
    profile: dict[str, Any],
    alias_name: str,
    alias_target: str | None,
    vector_size: int,
) -> str:
    collection_name = await next_collection_name(conn, client, prefix)

    await _require_no_published_docs(conn, collection_name)
    if alias_target is not None:
        logger.warning(
            "Moving alias %s from unregistered collection %s to %s",
            alias_name,
            alias_target,
            collection_name,
        )
    await create_qdrant_collection(client, collection_name, vector_size)
    await set_alias(client, alias_name, collection_name, replace_existing=alias_target is not None)
    await conn.execute(
        "INSERT INTO index_collections (name, state, profile) VALUES ($1, 'active', $2::jsonb)",
        collection_name,
        json.dumps(profile),
    )
    return collection_name


async def ensure_collection(
    pool: asyncpg.Pool,
    client: AsyncQdrantClient,
    *,
    embedding_model: str,
    alias_name: str = ALIAS_NAME,
    vector_size: int = DEFAULT_VECTOR_SIZE,
) -> str:
    """Ensure an active Qdrant collection and alias exist and match the configured profile."""
    profile = expected_profile(embedding_model, vector_size)
    prefix = f"{alias_name}_"

    async with pool.acquire() as conn, conn.transaction():
        await lock_collections_exclusive(conn)
        alias_target = await find_alias_target(client, alias_name)
        row = await follow_existing_alias(conn, prefix, alias_target)
        if row is not None:
            return await _ensure_existing_collection(
                conn,
                client,
                row,
                profile=profile,
                alias_name=alias_name,
                alias_target=alias_target,
                vector_size=vector_size,
            )
        return await _create_new_collection(
            conn,
            client,
            prefix=prefix,
            profile=profile,
            alias_name=alias_name,
            alias_target=alias_target,
            vector_size=vector_size,
        )


async def writable_collections(conn: Conn, alias_name: str | None = None) -> list[str]:
    """Return active and building collection names under the shared collection lock."""
    await lock_collections_shared(conn)
    if alias_name is None:
        rows = await conn.fetch(
            "SELECT name FROM index_collections WHERE state IN ('active', 'building')"
        )
    else:
        rows = await conn.fetch(
            "SELECT name FROM index_collections "
            "WHERE state IN ('active', 'building') AND starts_with(name, $1)",
            f"{alias_name}_",
        )
    names = [str(row["name"]) for row in rows]
    if not names:
        raise RuntimeError(
            "No active or building index collection is registered; "
            "run ensure_collection or 'margin index rebuild'."
        )
    return names
