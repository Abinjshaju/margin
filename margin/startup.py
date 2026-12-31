"""Open the Engine that both the API and the worker run on."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
from httpx import Limits
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.errors import ServiceUnavailable
from margin.services.providers import get_model_name
from margin.services.search.collections import ALIAS_NAME, ensure_collection
from margin.services.search.qdrant_index import IndexWriter
from margin.settings import Settings
from margin.storage.database import is_db_outage, migrate, open_database
from margin.storage.files import FileStore

# The client opens a new connection per request on localhost, and a large import then runs out of
# ports. Idle connections close before Qdrant's own 5 seconds, so none is reused as it goes away.
QDRANT_CONNECTIONS = Limits(max_keepalive_connections=20, keepalive_expiry=3.0)


class StartupError(ServiceUnavailable):
    """One plain line saying why the process cannot start; never carries an address."""

    def __init__(self, message: str, *, temporary: bool = False) -> None:
        super().__init__(message)
        self.temporary = temporary


async def _open_pool(url: str) -> asyncpg.Pool:
    if not url:
        raise StartupError("Margin cannot start: MARGIN_DATABASE_URL is required")
    try:
        return await open_database(url)
    except (ValueError, asyncpg.InvalidPasswordError, asyncpg.InvalidCatalogNameError) as exc:
        raise StartupError(
            f"Margin cannot start: invalid database configuration ({type(exc).__name__})",
            temporary=False,
        ) from exc
    except Exception as exc:
        if is_db_outage(exc):
            raise StartupError(
                f"Margin cannot start: Postgres is not reachable ({type(exc).__name__})",
                temporary=True,
            ) from exc
        if isinstance(exc, asyncpg.PostgresError):
            raise StartupError(
                f"Margin cannot start: Postgres is not reachable ({type(exc).__name__})",
                temporary=False,
            ) from exc
        raise


async def _prepare(
    pool: asyncpg.Pool, client: AsyncQdrantClient, alias_name: str, *, check_model: bool
) -> None:
    try:
        await migrate(pool)
        if check_model:
            await ensure_collection(
                pool, client, embedding_model=get_model_name("embedding"), alias_name=alias_name
            )
    except ServiceUnavailable as exc:
        raise StartupError("Margin cannot start: Qdrant is not reachable", temporary=True) from exc
    except Exception as exc:
        if is_db_outage(exc):
            raise StartupError(
                f"Margin cannot start: the Postgres connection failed ({type(exc).__name__})",
                temporary=True,
            ) from exc
        if isinstance(exc, (RuntimeError, asyncpg.PostgresError)):
            raise StartupError(f"Margin cannot start: {' '.join(str(exc).split())}") from exc
        raise


@asynccontextmanager
async def open_engine(
    settings: Settings, *, alias_name: str = ALIAS_NAME, check_model: bool = True
) -> AsyncIterator[Engine]:
    """Migrate, make sure the index exists, and close both connections afterwards.

    The index commands pass check_model=False: they exist to inspect and replace an index
    that may not match the settings.
    """
    pool = await _open_pool(settings.database_url)
    client = AsyncQdrantClient(url=settings.qdrant_url, limits=QDRANT_CONNECTIONS)
    try:
        await _prepare(pool, client, alias_name, check_model=check_model)
        yield Engine(
            pool=pool,
            files=FileStore(settings.data_dir),
            settings=settings,
            qdrant=client,
            writer=IndexWriter(client, alias_name),
            alias_name=alias_name,
        )
    finally:
        await client.close()
        await pool.close()
