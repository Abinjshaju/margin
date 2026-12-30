"""Scoped passage hydration for published document versions."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

import asyncpg

from margin.scope import LibraryScope
from margin.services.records import Candidate


def _row_to_candidate(row: asyncpg.Record) -> Candidate:
    return {
        "text": str(row["text"]),
        "document": str(row["filename"]),
        "document_id": str(row["document_id"]),
        "version_id": str(row["version_id"]),
        "source_url": row["source_url"],
        "page": int(row["page"]),
        "chunk_id": int(row["position"]),
        "score": 0.0,
    }


async def hydrate(
    pool: asyncpg.Pool,
    scope: LibraryScope,
    refs: Sequence[tuple[UUID, int]],
) -> dict[tuple[UUID, int], Candidate]:
    if not refs:
        return {}
    version_ids = [ref[0] for ref in refs]
    positions = [ref[1] for ref in refs]
    rows = await pool.fetch(
        """
        SELECT
            p.version_id,
            p.position,
            p.page,
            p.text,
            v.filename,
            d.id AS document_id,
            d.source_url
        FROM UNNEST($3::uuid[], $4::int[]) AS r(version_id, position)
        JOIN passages p
            ON p.version_id = r.version_id AND p.position = r.position
        JOIN versions v
            ON v.id = p.version_id
        JOIN documents d
            ON d.id = v.document_id
        WHERE d.library_id = $1
          AND d.deleted_at IS NULL
          AND d.access && $2::text[]
          AND d.published_version_id = v.id
        """,
        scope.library_id,
        list(scope.access),
        version_ids,
        positions,
    )
    return {(row["version_id"], int(row["position"])): _row_to_candidate(row) for row in rows}


async def for_version(
    pool: asyncpg.Pool,
    scope: LibraryScope,
    version_id: UUID,
) -> list[Candidate]:
    rows = await pool.fetch(
        """
        SELECT
            p.version_id,
            p.position,
            p.page,
            p.text,
            v.filename,
            d.id AS document_id,
            d.source_url
        FROM passages p
        JOIN versions v
            ON v.id = p.version_id
        JOIN documents d
            ON d.id = v.document_id
        WHERE p.version_id = $3
          AND d.library_id = $1
          AND d.deleted_at IS NULL
          AND d.access && $2::text[]
          AND d.published_version_id = v.id
        ORDER BY p.position ASC
        """,
        scope.library_id,
        list(scope.access),
        version_id,
    )
    return [_row_to_candidate(row) for row in rows]
