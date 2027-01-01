"""Command-line administration for libraries, keys, worker, index, and bulk imports."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable, Sequence

import asyncpg
import uvicorn

from margin.cli.admin import handle_cache, handle_key, handle_library, register_admin_commands
from margin.cli.importing import handle_import, register_import_command
from margin.cli.index import handle_index, register_index_commands
from margin.cli.worker import redact_secret, run_worker_cli
from margin.errors import MarginError
from margin.settings import Settings
from margin.storage.database import migrate, open_database


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="margin", description="Margin engine administration CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("serve", help="Start the Margin HTTP API")
    subparsers.add_parser("worker", help="Run the background import and cleanup worker")
    register_admin_commands(subparsers)
    register_index_commands(subparsers)
    register_import_command(subparsers)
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
            return asyncio.run(run_worker_cli(settings))
        if args.command == "library":
            return asyncio.run(_with_pool(settings, lambda pool: handle_library(args, pool)))
        if args.command == "key":
            return asyncio.run(_with_pool(settings, lambda pool: handle_key(args, pool)))
        if args.command == "cache":
            return asyncio.run(_with_pool(settings, lambda pool: handle_cache(args, pool)))
        if args.command == "index":
            return asyncio.run(handle_index(args, settings))
        if args.command == "import":
            return asyncio.run(handle_import(args, settings))
    except (
        MarginError,
        RuntimeError,
        ValueError,
        OSError,
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        TimeoutError,
    ) as exc:
        detail = redact_secret(str(exc) or type(exc).__name__, database_url)
        print(f"Error: {detail}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
