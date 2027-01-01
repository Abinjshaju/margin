"""API key issuance, SHA-256 verification, and revocation."""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

import asyncpg

from margin.access import SHARED_GROUP, clean_groups
from margin.errors import NotFound
from margin.scope import LibraryScope, Principal


@dataclass(frozen=True)
class NewKey:
    key_id: UUID
    secret: str


@dataclass(frozen=True)
class KeyRecord:
    key_id: UUID
    library_id: UUID
    can_write: bool
    access: tuple[str, ...]
    created_at: datetime
    revoked_at: datetime | None


def _hash_secret(secret: str) -> bytes:
    return hashlib.sha256(secret.encode("utf-8")).digest()


async def create(
    pool: asyncpg.Pool,
    library_id: UUID,
    *,
    can_write: bool,
    access: Sequence[str] = (SHARED_GROUP,),
) -> NewKey:
    groups = clean_groups(access)
    key_id = uuid4()
    secret = f"margin_{secrets.token_urlsafe(32)}"
    token_hash = _hash_secret(secret)
    try:
        await pool.execute(
            """
            INSERT INTO api_keys (id, library_id, token_hash, can_write, access)
            VALUES ($1, $2, $3, $4, $5)
            """,
            key_id,
            library_id,
            token_hash,
            can_write,
            list(groups),
        )
    except asyncpg.ForeignKeyViolationError as exc:
        raise NotFound(f"Library {library_id} not found") from exc
    return NewKey(key_id=key_id, secret=secret)


async def authenticate(pool: asyncpg.Pool, secret: str) -> Principal | None:
    if not secret.startswith("margin_"):
        return None
    token_hash = _hash_secret(secret)
    row = await pool.fetchrow(
        """
        SELECT id, library_id, can_write, access
        FROM api_keys
        WHERE token_hash = $1 AND revoked_at IS NULL
        """,
        token_hash,
    )
    if row is None:
        return None
    return Principal(
        scope=LibraryScope(library_id=row["library_id"], access=tuple(row["access"])),
        key_id=row["id"],
        can_write=bool(row["can_write"]),
    )


async def revoke(pool: asyncpg.Pool, key_id: UUID) -> bool:
    row = await pool.fetchrow(
        """
        UPDATE api_keys
        SET revoked_at = now()
        WHERE id = $1 AND revoked_at IS NULL
        RETURNING id
        """,
        key_id,
    )
    return row is not None


async def list_for_library(pool: asyncpg.Pool, library_id: UUID) -> list[KeyRecord]:
    rows = await pool.fetch(
        """
        SELECT id, library_id, can_write, access, created_at, revoked_at
        FROM api_keys
        WHERE library_id = $1
        ORDER BY created_at
        """,
        library_id,
    )
    return [
        KeyRecord(
            key_id=row["id"],
            library_id=row["library_id"],
            can_write=bool(row["can_write"]),
            access=tuple(row["access"]),
            created_at=row["created_at"],
            revoked_at=row["revoked_at"],
        )
        for row in rows
    ]
