"""Crash-recovery integration tests: SIGKILL at every boundary, then resume in fresh process."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID, uuid4

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient

from margin.imports.accept import Upload, accept_upload
from margin.scope import LibraryScope
from margin.services.search.qdrant_index import point_id
from margin.storage import libraries
from tests.integration.conftest import make_engine

ROOT = Path(__file__).resolve().parents[2]
CRASH_WORKER = Path(__file__).resolve().with_name("crash_worker.py")


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    yield data


def _run_worker_proc(
    *,
    db_url: str,
    qdrant_url: str,
    data_dir: Path,
    alias_name: str,
    count_file: Path,
    crash_at: str = "",
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            sys.executable,
            str(CRASH_WORKER),
            "--db-url",
            db_url,
            "--qdrant-url",
            qdrant_url,
            "--data-dir",
            str(data_dir),
            "--alias-name",
            alias_name,
            "--crash-at",
            crash_at,
            "--count-file",
            str(count_file),
        ],
        cwd=ROOT,
        capture_output=True,
    )


async def _snapshot(
    pool: asyncpg.Pool, client: AsyncQdrantClient, col_name: str, version_id: UUID
) -> tuple[list[tuple[int, int, str]], list[tuple[int, bytes]], set[str]]:
    p_rows = await pool.fetch(
        "SELECT position, page, text FROM passages WHERE version_id = $1 ORDER BY position",
        version_id,
    )
    v_rows = await pool.fetch(
        "SELECT position, vector FROM passage_vectors WHERE version_id = $1 ORDER BY position",
        version_id,
    )
    passages = [(int(r["position"]), int(r["page"]), str(r["text"])) for r in p_rows]
    vectors = [(int(r["position"]), bytes(r["vector"])) for r in v_rows]
    expected_ids = [str(point_id(version_id, pos)) for pos, _, _ in passages]
    pts = await client.retrieve(collection_name=col_name, ids=expected_ids, with_payload=False)
    return passages, vectors, {str(p.id) for p in pts}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "crash_at",
    [
        "after_read",
        "after_passages",
        "after_vector_batch",
        "after_index_batch",
        "after_all_index",
        "after_live",
    ],
)
async def test_worker_recovers_after_crash_at_each_boundary(
    db_pool: asyncpg.Pool,
    test_database_url: str,
    qdrant_env: tuple[AsyncQdrantClient, str, str],
    tmp_path: Path,
    crash_at: str,
) -> None:
    client, alias_name, col_name = qdrant_env
    qdrant_url = os.environ["MARGIN_TEST_QDRANT_URL"]
    lib_id = await libraries.create(db_pool, f"crash-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = make_engine(db_pool, client, alias_name, tmp_path)

    # > 32 chunks (40 paragraphs * ~1000 chars each -> > 32 chunks) to span multiple batches.
    body = ("\n\n".join(f"Paragraph {i}: " + ("word " * 200) for i in range(120))).encode("utf-8")

    # 1. Uninterrupted baseline import.
    base_accepted = await accept_upload(
        engine, scope, Upload(_chunks(body), "baseline.txt", source_id="base")
    )
    base_proc = _run_worker_proc(
        db_url=test_database_url,
        qdrant_url=qdrant_url,
        data_dir=tmp_path,
        alias_name=alias_name,
        count_file=tmp_path / "base_count.txt",
    )
    assert base_proc.returncode == 0
    base_passages, base_vectors, base_pts = await _snapshot(
        db_pool, client, col_name, base_accepted.version_id
    )
    assert len(base_passages) > 32
    assert len(base_pts) == len(base_passages)

    # 2. Crashing import + fresh worker resume.
    accepted = await accept_upload(
        engine, scope, Upload(_chunks(body), "crashed.txt", source_id="crashed")
    )
    c1 = tmp_path / "c1.txt"
    c2 = tmp_path / "c2.txt"
    c1.write_text("0", encoding="utf-8")
    c2.write_text("0", encoding="utf-8")

    crashed_proc = _run_worker_proc(
        db_url=test_database_url,
        qdrant_url=qdrant_url,
        data_dir=tmp_path,
        alias_name=alias_name,
        count_file=c1,
        crash_at=crash_at,
    )
    assert crashed_proc.returncode != 0

    await db_pool.execute(
        "UPDATE jobs SET lease_until = clock_timestamp() - interval '5 seconds' WHERE id = $1",
        accepted.job_id,
    )

    resumed_proc = _run_worker_proc(
        db_url=test_database_url,
        qdrant_url=qdrant_url,
        data_dir=tmp_path,
        alias_name=alias_name,
        count_file=c2,
    )
    assert resumed_proc.returncode == 0

    assert (
        await db_pool.fetchval("SELECT state FROM jobs WHERE id = $1", accepted.job_id) == "ready"
    )
    res_passages, res_vectors, res_pts = await _snapshot(
        db_pool, client, col_name, accepted.version_id
    )
    assert res_passages == base_passages
    assert res_vectors == base_vectors
    assert len(res_pts) == len(base_passages)

    total_embedded = int(c1.read_text()) + int(c2.read_text())
    assert total_embedded == len(base_passages)
