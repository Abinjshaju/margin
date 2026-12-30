"""Bulk folder import CLI command."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from pathlib import Path

from margin.cli.output import stderr_report
from margin.imports.bulk import import_folder
from margin.settings import Settings
from margin.startup import open_engine

# What a shell reports for a command ended by Ctrl+C.
INTERRUPTED_EXIT_CODE = 130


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


def _stop_on_first_signal(stop: asyncio.Event) -> None:
    """Finish the current file on the first signal; let a second one end the process at once."""
    loop = asyncio.get_running_loop()
    signals = (signal.SIGINT, signal.SIGTERM)

    def request_stop() -> None:
        stop.set()
        for sig in signals:
            loop.remove_signal_handler(sig)
            signal.signal(sig, signal.SIG_DFL)

    for sig in signals:
        loop.add_signal_handler(sig, request_stop)


async def handle_import(args: argparse.Namespace, settings: Settings) -> int:
    stop = asyncio.Event()
    _stop_on_first_signal(stop)

    async with open_engine(settings) as engine:
        result = await import_folder(
            engine,
            args.library,
            Path(args.folder),
            report=stderr_report,
            wait=bool(args.wait),
            stop=stop,
        )
    for line in result.skipped_examples:
        print(f"Skipped: {line}", file=sys.stderr)
    for line in result.failed_examples:
        print(f"Failed: {line}", file=sys.stderr)
    if result.interrupted:
        return INTERRUPTED_EXIT_CODE
    return 1 if result.failed > 0 else 0
