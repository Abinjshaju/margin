"""Which version of a document's original file a library may open."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

import asyncpg

from margin.scope import LibraryScope
from margin.storage.documents import DOCUMENT_VISIBLE


@dataclass(frozen=True)
class Original:
    version_id: UUID
    filename: str
    media_type: str


async def find(
    pool: asyncpg.Pool, scope: LibraryScope, document_id: UUID, version_id: UUID | None = None
) -> Original | None:
    """The published version, or any version of the document that still exists."""
    row = await pool.fetchrow(
        f"""
        SELECT v.id, v.filename, v.media_type
        FROM documents d
        JOIN versions v
            ON v.document_id = d.id AND v.id = COALESCE($4::uuid, d.published_version_id)
        WHERE {DOCUMENT_VISIBLE} AND d.id = $3
        """,
        scope.library_id,
        list(scope.access),
        document_id,
        version_id,
    )
    if row is None:
        return None
    return Original(version_id=row["id"], filename=row["filename"], media_type=row["media_type"])
