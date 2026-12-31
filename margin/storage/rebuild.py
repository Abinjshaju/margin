"""Database queries for index rebuilds and index consistency checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

Conn = asyncpg.Pool | asyncpg.Connection | PoolConnectionProxy


@dataclass(frozen=True)
class PublishedVersionRow:
    document_id: UUID
    version_id: UUID
    library_id: UUID
    access: tuple[str, ...]
    passage_count: int


async def fetch_published_page(
    conn: Conn, after_doc_id: UUID | None, limit: int
) -> list[PublishedVersionRow]:
    """Return a keyset-paged slice of currently published, non-deleted versions."""
    rows = await conn.fetch(
        """
        SELECT d.id AS document_id, d.published_version_id AS version_id,
               d.library_id, d.access, v.passage_count
        FROM documents d
        JOIN versions v ON v.id = d.published_version_id
        WHERE d.published_version_id IS NOT NULL
          AND d.deleted_at IS NULL
          AND ($1::uuid IS NULL OR d.id > $1)
        ORDER BY d.id ASC
        LIMIT $2
        """,
        after_doc_id,
        limit,
    )
    return [
        PublishedVersionRow(
            document_id=r["document_id"],
            version_id=r["version_id"],
            library_id=r["library_id"],
            access=tuple(r["access"]),
            passage_count=int(r["passage_count"]),
        )
        for r in rows
    ]


async def published_passage_total(conn: Conn) -> int:
    """Return the exact sum of passage_count across all published, non-deleted documents."""
    total = await conn.fetchval(
        """
        SELECT COALESCE(SUM(v.passage_count), 0)
        FROM documents d
        JOIN versions v ON v.id = d.published_version_id
        WHERE d.published_version_id IS NOT NULL
          AND d.deleted_at IS NULL
        """
    )
    return int(total or 0)


async def fetch_changed_documents_since(
    conn: Conn, since: datetime
) -> tuple[list[PublishedVersionRow], list[UUID]]:
    """Return what was published, and which versions went away, at or after `since`."""
    # One branch per timestamp, so each can use its own index.
    pub_rows = await conn.fetch(
        """
        SELECT d.id AS document_id, v.id AS version_id,
               d.library_id, d.access, v.passage_count
        FROM versions v
        JOIN documents d ON d.published_version_id = v.id
        WHERE v.created_at >= $1 AND d.deleted_at IS NULL
        UNION
        SELECT d.id, v.id, d.library_id, d.access, v.passage_count
        FROM jobs j
        JOIN versions v ON v.id = j.version_id
        JOIN documents d ON d.published_version_id = v.id
        WHERE j.finished_at >= $1 AND d.deleted_at IS NULL
        """,
        since,
    )
    published = [
        PublishedVersionRow(
            document_id=r["document_id"],
            version_id=r["version_id"],
            library_id=r["library_id"],
            access=tuple(r["access"]),
            passage_count=int(r["passage_count"]),
        )
        for r in pub_rows
    ]
    gone_rows = await conn.fetch(
        """
        SELECT v.id AS version_id
        FROM documents d
        JOIN versions v ON v.document_id = d.id
        WHERE d.deleted_at >= $1
        UNION
        SELECT id FROM versions WHERE superseded_at >= $1
        """,
        since,
    )
    return published, [r["version_id"] for r in gone_rows]


async def fetch_importing_version_page(conn: Conn, after_id: UUID | None, limit: int) -> list[UUID]:
    """Page through versions still being imported; their points are not yet counted anywhere."""
    rows = await conn.fetch(
        "SELECT id FROM versions WHERE state = 'importing' AND ($1::uuid IS NULL OR id > $1) "
        "ORDER BY id LIMIT $2",
        after_id,
        limit,
    )
    return [r["id"] for r in rows]


async def versions_that_may_have_points(conn: Conn, version_ids: list[UUID]) -> set[UUID]:
    """Of these, return the versions whose points are expected to be in the index.

    Published and importing versions, plus superseded or failed ones and versions of deleted
    documents whose points the sweep or the delete job has not removed yet.
    """
    rows = await conn.fetch(
        """
        SELECT v.id
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.id = ANY($1::uuid[])
          AND (
              v.state = 'importing'
              OR (d.deleted_at IS NULL AND d.published_version_id = v.id)
              OR (v.state IN ('superseded', 'failed') AND NOT v.index_purged)
              OR (d.deleted_at IS NOT NULL AND EXISTS (
                  SELECT 1 FROM jobs j
                  WHERE j.document_id = d.id AND j.kind = 'delete'
                    AND j.state IN ('queued', 'processing')
              ))
          )
        """,
        version_ids,
    )
    return {r["id"] for r in rows}


async def lock_published_version(conn: Conn, document_id: UUID, version_id: UUID) -> bool:
    """Lock the document against replace and delete; True if this version is still published."""
    row = await conn.fetchrow(
        "SELECT published_version_id, deleted_at FROM documents WHERE id = $1 FOR SHARE",
        document_id,
    )
    return (
        row is not None and row["deleted_at"] is None and row["published_version_id"] == version_id
    )
