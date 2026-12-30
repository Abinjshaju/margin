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
    """Return (currently published, deleted) documents touched at or after `since`."""
    pub_rows = await conn.fetch(
        """
        SELECT d.id AS document_id, d.published_version_id AS version_id,
               d.library_id, d.access, v.passage_count
        FROM documents d
        JOIN versions v ON v.id = d.published_version_id
        WHERE d.deleted_at IS NULL
          AND d.published_version_id IS NOT NULL
          AND (
              v.created_at >= $1
              OR EXISTS (
                  SELECT 1 FROM jobs j
                  WHERE j.version_id = v.id AND j.finished_at >= $1
              )
          )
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
        FROM versions v
        JOIN documents d ON d.id = v.document_id
        WHERE (d.deleted_at IS NOT NULL AND d.deleted_at >= $1)
           OR (v.superseded_at IS NOT NULL AND v.superseded_at >= $1)
        """,
        since,
    )
    return published, [r["version_id"] for r in gone_rows]
