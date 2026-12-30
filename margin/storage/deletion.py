"""Hide a document at once and queue the removal of its stored copies."""

from __future__ import annotations

from uuid import UUID, uuid4

import asyncpg

from margin.errors import NotFound
from margin.scope import LibraryScope
from margin.storage.documents import DOCUMENT_VISIBLE


async def start(pool: asyncpg.Pool, scope: LibraryScope, document_id: UUID) -> UUID:
    """Return the delete job's ID. A second request finds no document, so there is one job."""
    job_id = uuid4()
    async with pool.acquire() as conn, conn.transaction():
        # The row lock makes a concurrent delete wait, then see deleted_at and find nothing.
        found = await conn.fetchval(
            f"SELECT d.id FROM documents d WHERE {DOCUMENT_VISIBLE} AND d.id = $3 FOR UPDATE",
            scope.library_id,
            list(scope.access),
            document_id,
        )
        if found is None:
            raise NotFound("Document not found")
        await conn.execute(
            "UPDATE documents SET deleted_at = now() WHERE id = $1",
            document_id,
        )
        await conn.execute(
            """
            INSERT INTO jobs (id, library_id, kind, document_id, state)
            VALUES ($1, $2, 'delete', $3, 'queued')
            """,
            job_id,
            scope.library_id,
            document_id,
        )
    return job_id
