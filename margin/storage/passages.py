"""Passage reads: scoped hydration for search, and stored vectors for indexing."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from uuid import UUID

import asyncpg
from asyncpg.pool import PoolConnectionProxy

from margin.scope import LibraryScope
from margin.services.records import Candidate, Page

_PASSAGE_SELECT = """
    p.version_id,
    p.position,
    p.page,
    p.text,
    v.filename,
    d.id AS document_id,
    d.source_url
"""

_PASSAGE_VISIBLE_WHERE = """
    d.library_id = $1
    AND d.deleted_at IS NULL
    AND d.access && $2::text[]
    AND d.published_version_id = v.id
"""


class DocumentDeleted(Exception):
    """The document went away while its passages were being worked on."""


def _unpack_vector(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


async def save_passages(
    conn: asyncpg.Connection | PoolConnectionProxy,
    version_id: UUID,
    passages: Sequence[Page],
    *,
    page_count: int,
) -> None:
    """Store a version's passages in order, with its counts."""
    await conn.executemany(
        "INSERT INTO passages (version_id, position, page, text) VALUES ($1, $2, $3, $4)",
        [(version_id, i, item["page"], item["text"]) for i, item in enumerate(passages)],
    )
    await conn.execute(
        "UPDATE versions SET page_count = $2, passage_count = $3 WHERE id = $1",
        version_id,
        page_count,
        len(passages),
    )


async def passages_with_vectors(
    conn: asyncpg.Connection | PoolConnectionProxy, version_id: UUID, positions: Sequence[int]
) -> tuple[list[int], list[str], list[list[float]]]:
    """Return positions, texts and stored vectors; every requested position must exist."""
    rows = await conn.fetch(
        """
        SELECT p.position, p.text, pv.vector
        FROM passages p
        JOIN passage_vectors pv
            ON pv.version_id = p.version_id AND pv.position = p.position
        WHERE p.version_id = $1 AND p.position = ANY($2::int[])
        ORDER BY p.position ASC
        """,
        version_id,
        list(positions),
    )
    if len(rows) != len(positions):
        doc_row = await conn.fetchrow(
            "SELECT d.deleted_at FROM versions v "
            "JOIN documents d ON d.id = v.document_id WHERE v.id = $1",
            version_id,
        )
        if doc_row is None or doc_row["deleted_at"] is not None:
            raise DocumentDeleted
        raise RuntimeError(
            f"Missing vector(s) for version {version_id}: "
            f"requested {len(positions)}, found {len(rows)}"
        )
    return (
        [int(r["position"]) for r in rows],
        [str(r["text"]) for r in rows],
        [_unpack_vector(bytes(r["vector"])) for r in rows],
    )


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
        f"""
        SELECT {_PASSAGE_SELECT}
        FROM UNNEST($3::uuid[], $4::int[]) AS r(version_id, position)
        JOIN passages p
            ON p.version_id = r.version_id AND p.position = r.position
        JOIN versions v
            ON v.id = p.version_id
        JOIN documents d
            ON d.id = v.document_id
        WHERE {_PASSAGE_VISIBLE_WHERE}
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
        f"""
        SELECT {_PASSAGE_SELECT}
        FROM passages p
        JOIN versions v
            ON v.id = p.version_id
        JOIN documents d
            ON d.id = v.document_id
        WHERE p.version_id = $3
          AND {_PASSAGE_VISIBLE_WHERE}
        ORDER BY p.position ASC
        """,
        scope.library_id,
        list(scope.access),
        version_id,
    )
    return [_row_to_candidate(row) for row in rows]
