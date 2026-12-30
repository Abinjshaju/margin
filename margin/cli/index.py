"""Index administration CLI commands: rebuild and check."""

from __future__ import annotations

import argparse
import sys

from margin.cli.output import stderr_report
from margin.engine import Engine
from margin.services.search.index_check import check_index
from margin.services.search.rebuild import rebuild_index
from margin.settings import Settings
from margin.startup import open_engine


def register_index_commands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    index_parser = subparsers.add_parser("index", help="Manage the search index")
    index_sub = index_parser.add_subparsers(dest="index_command", required=True)
    index_sub.add_parser("rebuild", help="Rebuild the Qdrant collection from Postgres")
    index_sub.add_parser("check", help="Check Postgres and Qdrant consistency")


async def _rebuild(engine: Engine) -> int:
    result = await rebuild_index(engine, report=stderr_report)
    print(
        f"Rebuilt {result.collection}: {result.versions} versions, {result.passages} passages",
        file=sys.stderr,
    )
    return 0


async def _check(engine: Engine) -> int:
    check = await check_index(engine, report=stderr_report)
    for version_id in check.missing_versions:
        print(f"Missing points: version {version_id}", file=sys.stderr)
    for version_id in check.stray_versions:
        print(f"Unexpected points: version {version_id}", file=sys.stderr)
    return 0 if check.ok else 1


async def handle_index(args: argparse.Namespace, settings: Settings) -> int:
    async with open_engine(settings, check_model=False) as engine:
        if args.index_command == "rebuild":
            return await _rebuild(engine)
        return await _check(engine)
