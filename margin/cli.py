"""Command-line administration for libraries, keys, and serving the API."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import sys
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import urlparse
from uuid import UUID

import asyncpg
import uvicorn
from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.errors import MarginError, NotFound, ServiceUnavailable
from margin.services.providers import get_model_name
from margin.services.search.collections import ensure_collection
from margin.services.search.qdrant_index import IndexWriter
from margin.settings import Settings
from margin.storage import keys, libraries
from margin.storage.database import is_db_outage, migrate, open_database
from margin.storage.files import FileStore
from margin.worker.loop import MAX_ERROR_BACKOFF_SECONDS, run_worker

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="margin", description="Margin engine administration CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("serve", help="Start the Margin HTTP API")
    subparsers.add_parser("worker", help="Run the background import and cleanup worker")

    lib_parser = subparsers.add_parser("library", help="Manage document libraries")
    lib_sub = lib_parser.add_subparsers(dest="library_command", required=True)
    lib_create = lib_sub.add_parser("create", help="Create a library")
    lib_create.add_argument("name", help="Unique library name")
    lib_sub.add_parser("list", help="List libraries")
    lib_delete = lib_sub.add_parser("delete", help="Delete an empty library")
    lib_delete.add_argument("name", help="Library name")

    key_parser = subparsers.add_parser("key", help="Manage library API keys")
    key_sub = key_parser.add_subparsers(dest="key_command", required=True)
    key_create = key_sub.add_parser("create", help="Create an API key for a library")
    key_create.add_argument("library", help="Library name")
    key_create.add_argument("--write", action="store_true", help="Grant write permission")
    key_list = key_sub.add_parser("list", help="List API keys for a library")
    key_list.add_argument("library", help="Library name")
    key_revoke = key_sub.add_parser("revoke", help="Revoke an API key by ID")
    key_revoke.add_argument("id", help="Key UUID")

    return parser


async def _with_pool(settings: Settings, fn: Callable[[asyncpg.Pool], Awaitable[int]]) -> int:
    if not settings.database_url:
        print("MARGIN_DATABASE_URL is required", file=sys.stderr)
        return 1
    pool = await open_database(settings.database_url)
    try:
        await migrate(pool)
        return await fn(pool)
    finally:
        await pool.close()


async def _handle_library(args: argparse.Namespace, pool: asyncpg.Pool) -> int:
    if args.library_command == "create":
        library_id = await libraries.create(pool, args.name)
        print(f"Created library {args.name} ({library_id})", file=sys.stderr)
        return 0
    if args.library_command == "list":
        for lib in await libraries.list_all(pool):
            print(f"{lib.library_id}\t{lib.name}")
        return 0
    if args.library_command == "delete":
        await libraries.delete(pool, args.name)
        print(f"Deleted library {args.name}", file=sys.stderr)
        return 0
    return 1


async def _handle_key(args: argparse.Namespace, pool: asyncpg.Pool) -> int:
    if args.key_command == "create":
        library_id = await libraries.find(pool, args.library)
        if library_id is None:
            raise NotFound(f"Library {args.library!r} not found")
        created = await keys.create(pool, library_id, can_write=bool(args.write))
        mode = "read+write" if args.write else "read"
        print(f"Created {mode} key {created.key_id} for {args.library}", file=sys.stderr)
        print(created.secret)
        return 0
    if args.key_command == "list":
        library_id = await libraries.find(pool, args.library)
        if library_id is None:
            raise NotFound(f"Library {args.library!r} not found")
        for rec in await keys.list_for_library(pool, library_id):
            perm = "write" if rec.can_write else "read"
            state = f"revoked {rec.revoked_at.isoformat()}" if rec.revoked_at else "active"
            print(f"{rec.key_id}\t{perm}\t{state}")
        return 0
    if args.key_command == "revoke":
        key_id = UUID(args.id)
        if not await keys.revoke(pool, key_id):
            raise NotFound(f"Active key {key_id} not found")
        print(f"Revoked key {key_id}", file=sys.stderr)
        return 0
    return 1


def _redact_secret(message: str, database_url: str) -> str:
    if database_url:
        password = urlparse(database_url).password
        if password:
            message = message.replace(password, "***")
    return " ".join(message.splitlines())


async def _run_worker_cli(settings: Settings) -> int:
    if not settings.database_url:
        print("MARGIN_DATABASE_URL is required", file=sys.stderr)
        return 1

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    backoff = 1.0
    while not stop.is_set():
        pool: asyncpg.Pool | None = None
        client: AsyncQdrantClient | None = None
        try:
            pool = await open_database(settings.database_url)
            client = AsyncQdrantClient(url=settings.qdrant_url)
            await migrate(pool)
            await ensure_collection(pool, client, embedding_model=get_model_name("embedding"))
            engine = Engine(
                pool=pool,
                files=FileStore(settings.data_dir),
                settings=settings,
                qdrant=client,
                writer=IndexWriter(client),
            )
            await run_worker(engine, stop)
            return 0
        except Exception as exc:
            if isinstance(exc, RuntimeError) or (
                isinstance(exc, asyncpg.PostgresError) and not is_db_outage(exc)
            ):
                detail = _redact_secret(str(exc) or type(exc).__name__, settings.database_url)
                print(f"Error: {detail}", file=sys.stderr)
                return 1
            if not is_db_outage(exc) and not isinstance(exc, ServiceUnavailable):
                raise
            logger.warning("Worker startup failed: %s; retrying in %.1fs", exc, backoff)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            backoff = min(MAX_ERROR_BACKOFF_SECONDS, backoff * 2.0)
        finally:
            if client is not None:
                with contextlib.suppress(Exception):
                    await client.close()
            if pool is not None:
                with contextlib.suppress(Exception):
                    await pool.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    database_url = ""
    try:
        settings = Settings.from_env()
        database_url = settings.database_url
        if args.command == "serve":
            uvicorn.run("margin.main:app", host=settings.host, port=settings.port, reload=False)
            return 0
        if args.command == "worker":
            return asyncio.run(_run_worker_cli(settings))
        if args.command == "library":
            return asyncio.run(_with_pool(settings, lambda pool: _handle_library(args, pool)))
        if args.command == "key":
            return asyncio.run(_with_pool(settings, lambda pool: _handle_key(args, pool)))
    except (MarginError, ValueError, OSError, asyncpg.PostgresError, TimeoutError) as exc:
        detail = _redact_secret(str(exc) or type(exc).__name__, database_url)
        print(f"Error: {detail}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
