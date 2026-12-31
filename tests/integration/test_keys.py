"""Integration tests for libraries and API keys."""

from __future__ import annotations

from uuid import uuid4

import asyncpg
import pytest

from margin.errors import Conflict
from margin.storage import keys, libraries


@pytest.mark.asyncio
async def test_library_names_are_unique(db_pool: asyncpg.Pool) -> None:
    name = f"lib-{uuid4().hex[:8]}"
    lib_id = await libraries.create(db_pool, name)
    assert await libraries.find(db_pool, name) == lib_id
    with pytest.raises(Conflict):
        await libraries.create(db_pool, name)
    await libraries.delete(db_pool, name)
    assert await libraries.find(db_pool, name) is None


@pytest.mark.asyncio
async def test_secret_is_never_stored(db_pool: asyncpg.Pool) -> None:
    name = f"lib-{uuid4().hex[:8]}"
    lib_id = await libraries.create(db_pool, name)
    new_key = await keys.create(db_pool, lib_id, can_write=True)
    assert new_key.secret.startswith("margin_")

    async with db_pool.acquire() as conn:
        tables = await conn.fetch(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        )
        for table_row in tables:
            table = table_row["table_name"]
            rows = await conn.fetch(f'SELECT * FROM "{table}"')
            for row in rows:
                for val in row.values():
                    assert new_key.secret not in str(val)


@pytest.mark.asyncio
async def test_revoked_key_stops_working(db_pool: asyncpg.Pool) -> None:
    name = f"lib-{uuid4().hex[:8]}"
    lib_id = await libraries.create(db_pool, name)
    new_key = await keys.create(db_pool, lib_id, can_write=False)

    principal = await keys.authenticate(db_pool, new_key.secret)
    assert principal is not None
    assert principal.scope.library_id == lib_id
    assert principal.key_id == new_key.key_id

    assert await keys.revoke(db_pool, new_key.key_id) is True
    assert await keys.revoke(db_pool, new_key.key_id) is False
    assert await keys.authenticate(db_pool, new_key.secret) is None


@pytest.mark.asyncio
async def test_read_key_cannot_write(db_pool: asyncpg.Pool) -> None:
    name = f"lib-{uuid4().hex[:8]}"
    lib_id = await libraries.create(db_pool, name)
    read_key = await keys.create(db_pool, lib_id, can_write=False)
    write_key = await keys.create(db_pool, lib_id, can_write=True)

    read_principal = await keys.authenticate(db_pool, read_key.secret)
    write_principal = await keys.authenticate(db_pool, write_key.secret)
    assert read_principal is not None and read_principal.can_write is False
    assert write_principal is not None and write_principal.can_write is True


@pytest.mark.asyncio
async def test_unknown_key_returns_none(db_pool: asyncpg.Pool) -> None:
    assert await keys.authenticate(db_pool, "margin_nonexistent_secret") is None
    assert await keys.authenticate(db_pool, "not_a_margin_key") is None
