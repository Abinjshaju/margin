"""Library CRUD operations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

import asyncpg

from margin.errors import Conflict, InvalidRequest, NotFound


@dataclass(frozen=True)
class LibraryRecord:
    library_id: UUID
    name: str
    created_at: datetime


async def create(pool: asyncpg.Pool, name: str) -> UUID:
    clean = name.strip()
    if not clean:
        raise InvalidRequest("Library name cannot be empty")
    library_id = uuid4()
    try:
        await pool.execute(
            "INSERT INTO libraries (id, name) VALUES ($1, $2)",
            library_id,
            clean,
        )
    except asyncpg.UniqueViolationError as exc:
        raise Conflict(f"Library {clean!r} already exists") from exc
    return library_id


async def find(pool: asyncpg.Pool, name: str) -> UUID | None:
    row = await pool.fetchrow("SELECT id FROM libraries WHERE name = $1", name.strip())
    return row["id"] if row is not None else None


async def get(pool: asyncpg.Pool, library_id: UUID) -> LibraryRecord | None:
    row = await pool.fetchrow(
        "SELECT id, name, created_at FROM libraries WHERE id = $1", library_id
    )
    if row is None:
        return None
    return LibraryRecord(library_id=row["id"], name=row["name"], created_at=row["created_at"])


async def list_all(pool: asyncpg.Pool) -> list[LibraryRecord]:
    rows = await pool.fetch("SELECT id, name, created_at FROM libraries ORDER BY name")
    return [
        LibraryRecord(library_id=row["id"], name=row["name"], created_at=row["created_at"])
        for row in rows
    ]


async def delete(pool: asyncpg.Pool, name: str) -> None:
    clean = name.strip()
    try:
        row = await pool.fetchrow("DELETE FROM libraries WHERE name = $1 RETURNING id", clean)
    except asyncpg.ForeignKeyViolationError as exc:
        raise Conflict(f"Library {clean!r} is not empty") from exc
    if row is None:
        raise NotFound(f"Library {clean!r} not found")
