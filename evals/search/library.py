"""The benchmark as one library of the real engine: Postgres, Qdrant and the import job."""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal
from uuid import UUID

from evals.identity import fingerprint
from evals.records import Document
from evals.search.store import EmbedDocuments
from margin.engine import Engine
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.scope import LibraryScope, SearchScope
from margin.services.records import Candidate, Page
from margin.services.search import SearchIndex
from margin.services.search.qdrant_index import QdrantIndex, count_live_points
from margin.settings import Settings
from margin.startup import open_engine
from margin.storage import jobs, libraries, versions
from margin.storage.passages import save_passages

ALIAS_NAME = "margin_benchmark"
IMPORT_WORKERS = 4
DOCUMENT_BATCH_SIZE = 200
FINGERPRINT_LENGTH = 16


class DatasetIndex:
    """The engine's index, naming documents by their dataset ID as the questions do."""

    def __init__(self, index: SearchIndex, dataset_ids: dict[str, str]) -> None:
        self.index = index
        self.dataset_ids = dataset_ids

    def _named(self, items: list[Candidate]) -> list[Candidate]:
        named = [item.copy() for item in items]
        for item in named:
            item["document_id"] = self.dataset_ids[item["document_id"]]
        return named

    async def has_passages(self, scope: SearchScope) -> bool:
        return await self.index.has_passages(scope)

    async def dense_search(
        self, scope: SearchScope, vector: list[float], limit: int
    ) -> list[Candidate]:
        return self._named(await self.index.dense_search(scope, vector, limit))

    async def keyword_search(
        self, scope: SearchScope, question: str, limit: int
    ) -> list[Candidate]:
        return self._named(await self.index.keyword_search(scope, question, limit))

    async def document_chunks(self, scope: SearchScope, version_id: str) -> list[Candidate]:
        return self._named(await self.index.document_chunks(scope, version_id))


class LibraryStore:
    """Import documents through the engine's own jobs; finished documents are never repeated."""

    def __init__(self, engine: Engine, library: LibraryScope, embed: EmbedDocuments) -> None:
        self.engine = engine
        self.library = library
        self.scope = SearchScope(library=library)
        self._embed = embed
        self._batch: list[tuple[Document, list[Page]]] = []
        self._embedding_error: Exception | None = None

    async def add(self, document: Document, pages: list[Page]) -> None:
        # Postgres can't store null characters, which two Slack documents contain.
        clean: list[Page] = [{**page, "text": page["text"].replace("\x00", "")} for page in pages]
        self._batch.append((document, clean))
        if len(self._batch) == DOCUMENT_BATCH_SIZE:
            await self._import_batch()

    async def finish(self, chunk_count: int) -> SearchIndex:
        await self._import_batch()
        rows = await self.engine.pool.fetch(
            """
            SELECT d.id, d.source_id, v.id AS version_id, v.passage_count
            FROM documents d
            JOIN versions v ON v.id = d.published_version_id
            WHERE d.library_id = $1 AND d.deleted_at IS NULL
            """,
            self.library.library_id,
        )
        stored = sum(int(row["passage_count"]) for row in rows)
        searchable = await self._count_searchable([row["version_id"] for row in rows])
        if not stored == searchable == chunk_count:
            raise ValueError(
                f"The benchmark library is incomplete: {chunk_count} passages expected, "
                f"{stored} stored, {searchable} searchable; run the same command again"
            )
        assert self.engine.qdrant is not None
        return DatasetIndex(
            QdrantIndex(self.engine.pool, self.engine.qdrant, self.engine.alias_name),
            {str(row["id"]): str(row["source_id"]) for row in rows},
        )

    async def _count_searchable(self, version_ids: list[UUID]) -> int:
        assert self.engine.qdrant is not None
        return sum(
            [
                await count_live_points(
                    self.engine.qdrant,
                    self.engine.alias_name,
                    version_ids[start : start + DOCUMENT_BATCH_SIZE],
                )
                for start in range(0, len(version_ids), DOCUMENT_BATCH_SIZE)
            ]
        )

    async def _import_batch(self) -> None:
        batch, self._batch = self._batch, []
        async with self.engine.pool.acquire() as conn, conn.transaction():
            known = {
                row["source_id"]
                for row in await conn.fetch(
                    "SELECT source_id FROM documents "
                    "WHERE library_id = $1 AND source_id = ANY($2::text[])",
                    self.library.library_id,
                    [document.id for document, _ in batch],
                )
            }
            for document, pages in batch:
                if document.id in known:
                    continue
                document_id = await versions.create_document(
                    conn, self.library, source_id=document.id, source_url=None, metadata=None
                )
                encoded = document.text.encode()
                version_id, _ = await versions.create_version_and_job(
                    conn,
                    self.library,
                    document_id=document_id,
                    number=1,
                    filename=document.title,
                    media_type="text/plain",
                    sha256=hashlib.sha256(encoded).digest(),
                    size_bytes=len(encoded),
                )
                # The job skips reading for a version that already has its passages.
                await save_passages(conn, version_id, pages, page_count=1)
        await asyncio.gather(*(self._work() for _ in range(IMPORT_WORKERS)))
        await self._require_finished()

    async def _work(self) -> None:
        while self._embedding_error is None:
            job = await jobs.claim(self.engine.pool, IMPORT_LEASE)
            if job is None:
                return
            await run_import(self.engine, job, embed_fn=self._embed_documents)

    async def _embed_documents(
        self, texts: list[str], kind: Literal["document", "query"]
    ) -> list[list[float]]:
        assert kind == "document"
        try:
            return await self._embed(texts)
        except Exception as error:
            self._embedding_error = error
            raise

    async def _require_finished(self) -> None:
        if self._embedding_error is not None:
            raise self._embedding_error
        unfinished = await self.engine.pool.fetchrow(
            "SELECT state, reason FROM jobs WHERE library_id = $1 AND state <> 'ready' LIMIT 1",
            self.library.library_id,
        )
        if unfinished is not None:
            raise ValueError(
                f"A benchmark document is {unfinished['state']} "
                f"({unfinished['reason'] or 'no reason'}); run the same command again in a minute"
            )


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required: evaluations use their own database and index")
    return value


def library_name(identity: dict[str, object]) -> str:
    return f"benchmark-{fingerprint(identity)[:FINGERPRINT_LENGTH]}"


async def _library_id(engine: Engine, name: str) -> UUID:
    return await libraries.find(engine.pool, name) or await libraries.create(engine.pool, name)


@asynccontextmanager
async def open_library(
    identity: dict[str, object], data_dir: Path, embed: EmbedDocuments
) -> AsyncIterator[LibraryStore]:
    """Open the benchmark library named after what it contains, creating it when missing."""
    settings = replace(
        Settings.from_env(),
        database_url=_required("MARGIN_EVAL_DATABASE_URL"),
        qdrant_url=_required("MARGIN_EVAL_QDRANT_URL"),
        data_dir=data_dir,
    )
    async with open_engine(settings, alias_name=ALIAS_NAME) as engine:
        library_id = await _library_id(engine, library_name(identity))
        yield LibraryStore(engine, LibraryScope(library_id=library_id), embed)
