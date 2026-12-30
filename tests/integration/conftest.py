"""Session-isolated Postgres and Qdrant fixtures for integration tests."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterator
from urllib.parse import urlparse, urlunparse
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from margin.storage.database import migrate, open_database


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    if os.getenv("MARGIN_REQUIRE_INTEGRATION") == "1":
        pytest.fail(f"{name} is required when MARGIN_REQUIRE_INTEGRATION=1")
    pytest.skip(f"Integration tests skipped: {name} is not set")


def _with_db_name(url: str, db_name: str) -> str:
    parsed = urlparse(url)
    return urlunparse(parsed._replace(path=f"/{db_name}"))


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    admin_url = _require_env("MARGIN_TEST_DATABASE_URL")
    session_db = f"margin_test_{uuid4().hex[:12]}"

    async def _create() -> None:
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(f'CREATE DATABASE "{session_db}"')
        finally:
            await conn.close()

    async def _drop() -> None:
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = $1 AND pid <> pg_backend_pid()",
                session_db,
            )
            await conn.execute(f'DROP DATABASE IF EXISTS "{session_db}"')
        finally:
            await conn.close()

    asyncio.run(_create())
    session_url = _with_db_name(admin_url, session_db)
    try:
        yield session_url
    finally:
        asyncio.run(_drop())


@pytest.fixture(scope="session")
def test_qdrant_prefix() -> Iterator[str]:
    qdrant_url = _require_env("MARGIN_TEST_QDRANT_URL")
    prefix = f"test_{uuid4().hex[:10]}_"
    try:
        yield prefix
    finally:
        client = QdrantClient(url=qdrant_url)
        try:
            for collection in client.get_collections().collections:
                if collection.name.startswith(prefix):
                    client.delete_collection(collection.name)
        finally:
            client.close()


@pytest_asyncio.fixture
async def db_pool(test_database_url: str) -> AsyncIterator[asyncpg.Pool]:
    pool = await open_database(test_database_url)
    try:
        await migrate(pool)
        async with pool.acquire() as conn:
            tables = await conn.fetch(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name <> 'schema_migrations'"
            )
            names = [f'"{row["table_name"]}"' for row in tables]
            if names:
                await conn.execute(f"TRUNCATE TABLE {', '.join(names)} RESTART IDENTITY CASCADE")
        yield pool
    finally:
        await pool.close()
