"""Subprocess helper for crash-recovery integration tests."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
from pathlib import Path
from typing import Literal

from qdrant_client import AsyncQdrantClient

from margin.engine import Engine
from margin.imports.importing import IMPORT_LEASE, run_import
from margin.services.search.qdrant_index import IndexWriter
from margin.settings import Settings
from margin.storage import jobs
from margin.storage.database import open_database
from margin.storage.files import FileStore


async def _run(args: argparse.Namespace) -> None:
    pool = await open_database(args.db_url)
    client = AsyncQdrantClient(url=args.qdrant_url)
    count_path = Path(args.count_file) if args.count_file else None
    embedded_count = 0

    async def fake_embed(texts: list[str], kind: Literal["document", "query"]) -> list[list[float]]:
        nonlocal embedded_count
        del kind
        embedded_count += len(texts)
        if count_path is not None:
            count_path.write_text(str(embedded_count), encoding="utf-8")
        return [[1.0] + [0.0] * 767 for _ in texts]

    try:
        settings = Settings.from_env()
        engine = Engine(
            pool=pool,
            files=FileStore(Path(args.data_dir)),
            settings=settings,
            qdrant=client,
            writer=IndexWriter(client, args.alias_name),
            alias_name=args.alias_name,
        )
        job = await jobs.claim(pool, IMPORT_LEASE)
        if job is None:
            return

        def hook(stage: str) -> None:
            if args.crash_at and stage == args.crash_at:
                os.kill(os.getpid(), signal.SIGKILL)

        await run_import(engine, job, embed_fn=fake_embed, crash_hook=hook)
    finally:
        await client.close()
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-url", required=True)
    parser.add_argument("--qdrant-url", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--alias-name", required=True)
    parser.add_argument("--crash-at", default="")
    parser.add_argument("--count-file", default="")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
