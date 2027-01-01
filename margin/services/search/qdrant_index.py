"""Qdrant-backed SearchIndex and transactional IndexWriter."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from functools import partial
from uuid import UUID, uuid5

import asyncpg
from qdrant_client import AsyncQdrantClient, models

from margin.scope import SearchScope
from margin.services.records import Candidate
from margin.services.search.collections import (
    ALIAS_NAME,
    Conn,
    lock_collections_shared,
    writable_collections,
)
from margin.services.search.qdrant_errors import qdrant_call, qdrant_read
from margin.services.search.sparse import sparse_document, sparse_query
from margin.storage import documents as document_store
from margin.storage import passages as passage_store

DENSE_OVERSAMPLING = 2.0
# ef=512 with oversampling=2.0 measured at 99.6% top-25 recall (5 ms) on 40,146 real vectors.
DENSE_HNSW_EF = 512
WRITE_BATCH_SIZE = 100
SCROLL_PAGE_SIZE = 256


@dataclass(frozen=True)
class VersionTarget:
    library_id: UUID
    document_id: UUID
    version_id: UUID
    access: tuple[str, ...] = ("library",)
    passage_count: int = 0


def point_id(version_id: UUID | str, position: int) -> UUID:
    return uuid5(UUID(str(version_id)), str(position))


def _library_filter(library_id: UUID) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="library_id",
                match=models.MatchValue(value=str(library_id)),
            )
        ]
    )


def _version_filter(version_ids: Sequence[UUID]) -> models.Filter:
    if len(version_ids) == 1:
        cond = models.FieldCondition(
            key="version_id",
            match=models.MatchValue(value=str(version_ids[0])),
        )
    else:
        cond = models.FieldCondition(
            key="version_id",
            match=models.MatchAny(any=[str(vid) for vid in version_ids]),
        )
    return models.Filter(must=[cond])


def _scope_filter(scope: SearchScope) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(
            key="library_id",
            match=models.MatchValue(value=str(scope.library.library_id)),
        ),
        models.FieldCondition(
            key="access",
            match=models.MatchAny(any=list(scope.library.access)),
        ),
        models.FieldCondition(
            key="live",
            match=models.MatchValue(value=True),
        ),
    ]
    if scope.document_ids is not None:
        must.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(any=[str(doc_id) for doc_id in scope.document_ids]),
            )
        )
    return models.Filter(must=must)


async def count_live_points(
    client: AsyncQdrantClient, collection: str, version_ids: Sequence[UUID] | None = None
) -> int:
    """Count searchable points exactly, in the whole collection or in these versions only."""
    must: list[models.Condition] = [
        models.FieldCondition(key="live", match=models.MatchValue(value=True))
    ]
    if version_ids is not None:
        must.append(
            models.FieldCondition(
                key="version_id",
                match=models.MatchAny(any=[str(vid) for vid in version_ids]),
            )
        )
    async with qdrant_call():
        result = await client.count(
            collection_name=collection, count_filter=models.Filter(must=must), exact=True
        )
    return int(result.count)


async def scroll_version_ids(
    client: AsyncQdrantClient, collection: str
) -> AsyncIterator[list[UUID]]:
    """Yield, batch by batch, each version that has points in the collection once."""
    offset: int | str | UUID | None = None
    seen: set[UUID] = set()
    while True:
        async with qdrant_call():
            records, offset = await client.scroll(
                collection_name=collection,
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=["version_id"],
                with_vectors=False,
            )
        batch: list[UUID] = []
        for record in records:
            if record.payload and "version_id" in record.payload:
                version_id = UUID(str(record.payload["version_id"]))
                if version_id not in seen:
                    seen.add(version_id)
                    batch.append(version_id)
        if batch:
            yield batch
        if offset is None:
            return


class IndexWriter:
    def __init__(self, client: AsyncQdrantClient, alias_name: str | None = None) -> None:
        self.client = client
        self.alias_name = alias_name

    async def _target_collections(self, conn: Conn, collections: Sequence[str] | None) -> list[str]:
        if collections is None:
            return await writable_collections(conn, self.alias_name)
        await lock_collections_shared(conn)
        return list(collections)

    async def write(
        self,
        conn: Conn,
        version: VersionTarget,
        texts: Sequence[str],
        vectors: Sequence[Sequence[float]],
        *,
        positions: Sequence[int] | None = None,
        collections: Sequence[str] | None = None,
    ) -> None:
        """Write points with live=false; published versions must follow every write with publish."""
        if len(texts) != len(vectors):
            raise ValueError("texts and vectors must have the same length")
        pos_list = list(range(len(texts))) if positions is None else list(positions)
        if len(pos_list) != len(texts):
            raise ValueError("positions and texts must have the same length")
        if not texts:
            return

        target_cols = await self._target_collections(conn, collections)
        points = [
            models.PointStruct(
                id=str(point_id(version.version_id, pos)),
                vector={"dense": list(vec), "words": sparse_document(text)},
                payload={
                    "library_id": str(version.library_id),
                    "document_id": str(version.document_id),
                    "version_id": str(version.version_id),
                    "position": pos,
                    "access": list(version.access),
                    "live": False,
                },
            )
            for pos, text, vec in zip(pos_list, texts, vectors, strict=True)
        ]
        async with qdrant_call():
            for col in target_cols:
                for start in range(0, len(points), WRITE_BATCH_SIZE):
                    await self.client.upsert(
                        collection_name=col,
                        points=points[start : start + WRITE_BATCH_SIZE],
                        wait=True,
                    )

    async def publish(
        self,
        conn: Conn,
        version: VersionTarget,
        *,
        collections: Sequence[str] | None = None,
    ) -> None:
        target_cols = await self._target_collections(conn, collections)
        selector = models.FilterSelector(filter=_version_filter([version.version_id]))
        async with qdrant_call():
            for col in target_cols:
                await self.client.set_payload(
                    collection_name=col,
                    payload={"live": True},
                    points=selector,
                    wait=True,
                )

    async def remove(
        self,
        conn: Conn,
        version_ids: Sequence[UUID],
        *,
        collections: Sequence[str] | None = None,
    ) -> None:
        if not version_ids:
            return
        target_cols = await self._target_collections(conn, collections)
        selector = models.FilterSelector(filter=_version_filter(version_ids))
        async with qdrant_call():
            for col in target_cols:
                await self.client.delete(
                    collection_name=col,
                    points_selector=selector,
                    wait=True,
                )

    async def _present_positions(self, collection: str, version_id: UUID) -> set[int]:
        found: set[int] = set()
        offset: int | str | UUID | None = None
        flt = _version_filter([version_id])
        while True:
            records, offset = await self.client.scroll(
                collection_name=collection,
                scroll_filter=flt,
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=["position"],
                with_vectors=False,
            )
            for rec in records:
                if rec.payload and "position" in rec.payload:
                    found.add(int(rec.payload["position"]))
            if offset is None:
                break
        return found

    async def missing(
        self,
        conn: Conn,
        version: VersionTarget,
        *,
        collections: Sequence[str] | None = None,
    ) -> list[int]:
        target_cols = await self._target_collections(conn, collections)
        if version.passage_count <= 0:
            return []
        async with qdrant_call():
            present_per_col = [
                await self._present_positions(col, version.version_id) for col in target_cols
            ]
        return [
            pos
            for pos in range(version.passage_count)
            if any(pos not in col_set for col_set in present_per_col)
        ]


class QdrantIndex:
    def __init__(
        self,
        pool: asyncpg.Pool,
        client: AsyncQdrantClient,
        alias_name: str = ALIAS_NAME,
    ) -> None:
        self.pool = pool
        self.client = client
        self.alias_name = alias_name

    async def has_passages(self, scope: SearchScope) -> bool:
        return await document_store.has_published(self.pool, scope.library, scope.document_ids)

    async def _query_page(
        self,
        scope: SearchScope,
        *,
        query: list[float] | models.SparseVector,
        using: str,
        search_params: models.SearchParams,
        limit: int,
    ) -> tuple[list[Candidate], int]:
        response = await qdrant_read(
            partial(
                self.client.query_points,
                collection_name=self.alias_name,
                query=query,
                using=using,
                query_filter=_scope_filter(scope),
                search_params=search_params,
                limit=limit,
                with_payload=["version_id", "position"],
            )
        )
        hits = response.points
        refs: list[tuple[UUID, int]] = []
        scores: list[float] = []
        for pt in hits:
            payload = pt.payload or {}
            refs.append((UUID(str(payload["version_id"])), int(payload["position"])))
            scores.append(round(float(pt.score), 4))

        hydrated = await passage_store.hydrate(self.pool, scope.library, refs)
        items: list[Candidate] = []
        for ref, score in zip(refs, scores, strict=True):
            if ref in hydrated:
                cand = hydrated[ref].copy()
                cand["score"] = score
                items.append(cand)
        return items, len(hits)

    async def _query_and_hydrate(
        self,
        scope: SearchScope,
        *,
        query: list[float] | models.SparseVector,
        using: str,
        search_params: models.SearchParams,
        limit: int,
    ) -> list[Candidate]:
        if limit <= 0:
            return []
        current_limit = limit
        max_limit = limit * 4

        while True:
            items, hit_count = await self._query_page(
                scope, query=query, using=using, search_params=search_params, limit=current_limit
            )
            if len(items) >= limit:
                return items[:limit]
            if not (
                len(items) < hit_count and hit_count == current_limit and current_limit < max_limit
            ):
                return items
            current_limit = min(max_limit, current_limit * 2)

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]:
        params = models.SearchParams(
            hnsw_ef=DENSE_HNSW_EF,
            quantization=models.QuantizationSearchParams(
                rescore=True,
                oversampling=DENSE_OVERSAMPLING,
            ),
        )
        return await self._query_and_hydrate(
            scope, query=vector, using="dense", search_params=params, limit=limit
        )

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]:
        q_vec = sparse_query(question)
        if not q_vec.indices:
            return []
        params = models.SearchParams(
            idf=models.IdfCorpusParams(corpus=_library_filter(scope.library.library_id))
        )
        return await self._query_and_hydrate(
            scope, query=q_vec, using="words", search_params=params, limit=limit
        )

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]:
        try:
            ver_uuid = UUID(version_id)
        except ValueError:
            return []
        chunks = await passage_store.for_version(self.pool, scope.library, ver_uuid)
        if scope.document_ids is not None:
            allowed = {str(doc_id) for doc_id in scope.document_ids}
            chunks = [chunk for chunk in chunks if chunk["document_id"] in allowed]
        return chunks
