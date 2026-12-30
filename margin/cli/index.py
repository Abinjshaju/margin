"""Index administration CLI commands: rebuild and check."""

from __future__ import annotations

import argparse
import sys

from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.services.search.collections import ALIAS_NAME
from margin.services.search.qdrant_index import IndexWriter
from margin.services.search.rebuild import check_index, rebuild_index
from margin.settings import Settings
from margin.storage.database import migrate, open_database
from margin.storage.files import FileStore


def register_index_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    index_parser = subparsers.add_parser("index", help="Manage the search index")
    index_sub = index_parser.add_subparsers(dest="index_command", required=True)
    index_sub.add_parser("rebuild", help="Rebuild the Qdrant collection from Postgres")
    index_sub.add_parser("check", help="Check Postgres and Qdrant consistency")


def _stderr_report(message: str) -> None:
    print(message, file=sys.stderr)


async def handle_index(args: argparse.Namespace, settings: Settings) -> int:
    if not settings.database_url:
        print("MARGIN_DATABASE_URL is required", file=sys.stderr)
        return 1
    pool = await open_database(settings.database_url)
    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        await migrate(pool)
        engine = Engine(
            pool=pool,
            files=FileStore(settings.data_dir),
            settings=settings,
            qdrant=client,
            writer=IndexWriter(client, ALIAS_NAME),
            alias_name=ALIAS_NAME,
        )
        if args.index_command == "rebuild":
            result = await rebuild_index(engine, report=_stderr_report)
            print(
                f"Rebuilt {result.collection}: {result.versions} versions, "
                f"{result.passages} passages",
                file=sys.stderr,
            )
            return 0
        if args.index_command == "check":
            check = await check_index(engine, report=_stderr_report)
            if check.ok:
                return 0
            for vid in check.missing_versions:
                print(f"Mismatch: version {vid}", file=sys.stderr)
            return 1
        return 1
    finally:
        await client.close()
        await pool.close()
