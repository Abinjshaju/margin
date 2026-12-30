"""Bulk folder import CLI command."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from pathlib import Path

from margin.imports.bulk import import_folder
from margin.settings import Settings
from margin.startup import open_engine


def register_import_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    imp = subparsers.add_parser("import", help="Import all supported files from a folder")
    imp.add_argument("library", help="Target library name")
    imp.add_argument("folder", help="Folder path to import")
    imp.add_argument(
        "--wait",
        action="store_true",
        help="Wait for background import jobs to finish and report failures",
    )


def _stderr_report(message: str) -> None:
    print(message, file=sys.stderr)


async def handle_import(args: argparse.Namespace, settings: Settings) -> int:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    async with open_engine(settings) as engine:
        result = await import_folder(
            engine,
            args.library,
            Path(args.folder),
            report=_stderr_report,
            wait=bool(args.wait),
            stop=stop,
        )
    for line in result.skipped_examples:
        print(f"Skipped: {line}", file=sys.stderr)
    for line in result.failed_examples:
        print(f"Failed: {line}", file=sys.stderr)
    return 1 if result.failed > 0 else 0
