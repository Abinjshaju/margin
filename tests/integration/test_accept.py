"""Integration tests for upload acceptance, idempotency, deduplication, and room checks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest

from margin.engine import Engine
from margin.errors import Conflict, InvalidRequest, Overloaded, StorageFull
from margin.imports.accept import Upload, accept_upload
from margin.scope import LibraryScope
from margin.settings import Settings
from margin.storage import libraries
from margin.storage.files import FileStore


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    yield data


def _engine(pool: asyncpg.Pool, tmp_path: Path, **overrides: int) -> Engine:
    base = Settings.from_env()
    settings = Settings(
        database_url=base.database_url,
        qdrant_url=base.qdrant_url,
        data_dir=tmp_path,
        cors_origins=base.cors_origins,
        host=base.host,
        port=base.port,
        max_queued_imports=overrides.get("max_queued_imports", base.max_queued_imports),
        max_disk_gb=overrides.get("max_disk_gb", base.max_disk_gb),
        min_free_disk_gb=overrides.get("min_free_disk_gb", base.min_free_disk_gb),
    )
    return Engine(pool=pool, files=FileStore(tmp_path), settings=settings)


def _pdf_upload(
    body: bytes = b"%PDF-1.4 sample",
    *,
    filename: str = "report.pdf",
    source_id: str | None = None,
    source_url: str | None = None,
    metadata: dict[str, str] | None = None,
    idempotency_key: str | None = None,
) -> Upload:
    return Upload(
        chunks=_chunks(body),
        filename=filename,
        source_id=source_id,
        source_url=source_url,
        metadata=metadata,
        idempotency_key=idempotency_key,
    )


def test_field_limits_are_enforced_without_database(tmp_path: Path) -> None:
    engine = _engine(None, tmp_path)  # type: ignore[arg-type]
    scope = LibraryScope(library_id=uuid4())

    with pytest.raises(InvalidRequest):
        asyncio.run(accept_upload(engine, scope, _pdf_upload(source_id="x" * 501)))
    with pytest.raises(InvalidRequest):
        asyncio.run(accept_upload(engine, scope, _pdf_upload(source_url="ftp://example.com/a")))
    with pytest.raises(InvalidRequest):
        asyncio.run(
            accept_upload(engine, scope, _pdf_upload(metadata={f"k{i}": "v" for i in range(21)}))
        )
    with pytest.raises(InvalidRequest):
        asyncio.run(accept_upload(engine, scope, _pdf_upload(idempotency_key="k" * 201)))
    # NUL, control chars, lone surrogates, and urlparse ValueError must all be InvalidRequest.
    for bad in ("bad\x00id", "bad\nid", "bad\ud800id"):
        with pytest.raises(InvalidRequest):
            asyncio.run(accept_upload(engine, scope, _pdf_upload(source_id=bad)))
        with pytest.raises(InvalidRequest):
            asyncio.run(accept_upload(engine, scope, _pdf_upload(idempotency_key=bad)))
        with pytest.raises(InvalidRequest):
            asyncio.run(accept_upload(engine, scope, _pdf_upload(metadata={bad: "v"})))
        with pytest.raises(InvalidRequest):
            asyncio.run(accept_upload(engine, scope, _pdf_upload(metadata={"k": bad})))
        with pytest.raises(InvalidRequest):
            asyncio.run(
                accept_upload(engine, scope, _pdf_upload(source_url=f"https://example.com/{bad}"))
            )
    with pytest.raises(InvalidRequest):
        asyncio.run(accept_upload(engine, scope, _pdf_upload(source_url="https://[::1")))


@pytest.mark.asyncio
async def test_same_file_with_source_id_returns_existing_and_updates_metadata(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    first = await accept_upload(
        engine,
        scope,
        _pdf_upload(source_id="doc-1", source_url="https://example.com/v1", metadata={"a": "1"}),
    )
    assert first.created is True

    second = await accept_upload(
        engine,
        scope,
        _pdf_upload(source_id="doc-1", metadata={"a": "2"}),
    )
    assert second == type(first)(first.document_id, first.version_id, first.job_id, created=False)

    row = await db_pool.fetchrow(
        "SELECT source_url, metadata FROM documents WHERE id = $1", first.document_id
    )
    assert row is not None
    assert row["source_url"] == "https://example.com/v1"


@pytest.mark.asyncio
async def test_different_bytes_with_same_source_id_creates_new_version(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    first = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 one", source_id="doc-1"))
    second = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 two", source_id="doc-1"))
    assert second.created is True
    assert second.document_id == first.document_id
    assert second.version_id != first.version_id


@pytest.mark.asyncio
async def test_failed_version_is_retried_with_new_version(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    first = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 bad", source_id="doc-1"))
    await db_pool.execute("UPDATE versions SET state = 'failed' WHERE id = $1", first.version_id)

    retry = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 bad", source_id="doc-1"))
    assert retry.created is True
    assert retry.document_id == first.document_id
    assert retry.version_id != first.version_id


@pytest.mark.asyncio
async def test_same_bytes_without_source_id_and_with_different_source_ids(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    unnamed_a = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 shared"))
    unnamed_b = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 shared"))
    assert unnamed_a.created is True
    assert unnamed_b.created is False
    assert unnamed_b.document_id == unnamed_a.document_id

    named_1 = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 shared", source_id="s1"))
    named_2 = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 shared", source_id="s2"))
    assert named_1.created is True and named_2.created is True
    assert len({unnamed_a.document_id, named_1.document_id, named_2.document_id}) == 3


@pytest.mark.asyncio
async def test_simultaneous_identical_uploads_create_one_job(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    results = await asyncio.gather(
        *[
            accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 concurrent", source_id="same"))
            for _ in range(20)
        ]
    )
    assert sum(1 for res in results if res.created) == 1
    assert len({res.document_id for res in results}) == 1
    assert len({res.job_id for res in results}) == 1


@pytest.mark.asyncio
async def test_same_key_with_other_content_conflicts(db_pool: asyncpg.Pool, tmp_path: Path) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    first = await accept_upload(
        engine, scope, _pdf_upload(b"%PDF-1.4 one", idempotency_key="key-1")
    )
    replay = await accept_upload(
        engine, scope, _pdf_upload(b"%PDF-1.4 one", idempotency_key="key-1")
    )
    assert replay.created is False and replay.document_id == first.document_id

    with pytest.raises(Conflict):
        await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 other", idempotency_key="key-1"))


@pytest.mark.asyncio
async def test_key_can_be_reused_after_24_hours(db_pool: asyncpg.Pool, tmp_path: Path) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    first = await accept_upload(
        engine, scope, _pdf_upload(b"%PDF-1.4 one", idempotency_key="key-24h")
    )
    await db_pool.execute(
        "UPDATE idempotency_keys SET created_at = clock_timestamp() - interval '25 hours' "
        "WHERE library_id = $1 AND key = 'key-24h'",
        lib_id,
    )
    second = await accept_upload(
        engine, scope, _pdf_upload(b"%PDF-1.4 two", idempotency_key="key-24h")
    )
    assert second.created is True
    assert second.document_id != first.document_id


@pytest.mark.asyncio
async def test_same_bytes_in_two_libraries_stay_separate(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_a = await libraries.create(db_pool, f"a-{uuid4().hex[:6]}")
    lib_b = await libraries.create(db_pool, f"b-{uuid4().hex[:6]}")
    engine = _engine(db_pool, tmp_path)

    res_a = await accept_upload(engine, LibraryScope(lib_a), _pdf_upload(b"%PDF-1.4 common"))
    res_b = await accept_upload(engine, LibraryScope(lib_b), _pdf_upload(b"%PDF-1.4 common"))
    assert res_a.created is True and res_b.created is True
    assert res_a.document_id != res_b.document_id


@pytest.mark.asyncio
async def test_upload_is_refused_when_the_queue_is_full(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path, max_queued_imports=1)

    first = await accept_upload(
        engine, scope, _pdf_upload(b"%PDF-1.4 first", idempotency_key="replay-ok")
    )
    # Idempotent replay still succeeds when queue is full.
    replay = await accept_upload(
        engine, scope, _pdf_upload(b"%PDF-1.4 first", idempotency_key="replay-ok")
    )
    assert replay == type(first)(first.document_id, first.version_id, first.job_id, created=False)

    with pytest.raises(Overloaded):
        await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 second"))


@pytest.mark.asyncio
async def test_upload_is_refused_when_the_disk_budget_is_spent(
    db_pool: asyncpg.Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path, max_disk_gb=1)
    monkeypatch.setattr("margin.imports.accept.usage.used_bytes", lambda _pool: _const(2 * 1024**3))

    with pytest.raises(StorageFull):
        await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 over-budget"))


async def _const(val: int) -> int:
    return val


@pytest.mark.asyncio
async def test_failed_transaction_leaves_no_file(
    db_pool: asyncpg.Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    async def boom(*_args, **_kwargs):
        raise RuntimeError("tx failed")

    monkeypatch.setattr("margin.imports.accept.idempotency.save", boom)
    with pytest.raises(RuntimeError, match="tx failed"):
        await accept_upload(
            engine, scope, _pdf_upload(b"%PDF-1.4 rollback", idempotency_key="boom-key")
        )

    lib_files = (
        list((tmp_path / "libraries").rglob("*")) if (tmp_path / "libraries").exists() else []
    )
    assert [p for p in lib_files if p.is_file()] == []
    staging_files = (
        list((tmp_path / "staging").glob("*")) if (tmp_path / "staging").exists() else []
    )
    assert staging_files == []


@pytest.mark.asyncio
async def test_cancel_during_commit_never_loses_an_accepted_file(
    db_pool: asyncpg.Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    real_commit = asyncpg.transaction.Transaction.commit

    async def commit_then_cancel(self: asyncpg.transaction.Transaction) -> None:
        await real_commit(self)
        raise asyncio.CancelledError

    with monkeypatch.context() as patcher:
        patcher.setattr(asyncpg.transaction.Transaction, "commit", commit_then_cancel)
        with pytest.raises(asyncio.CancelledError):
            await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 cancel-commit"))

    ver_id = await db_pool.fetchval(
        "SELECT v.id FROM versions v JOIN documents d ON d.id = v.document_id "
        "WHERE d.library_id = $1",
        lib_id,
    )
    assert ver_id is not None
    assert engine.files.open(lib_id, ver_id).is_file()


@pytest.mark.asyncio
async def test_rejected_commit_removes_the_file(
    db_pool: asyncpg.Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    async def reject_commit(self: asyncpg.transaction.Transaction) -> None:
        await self.rollback()
        raise asyncpg.IntegrityConstraintViolationError("deferred constraint failed")

    with monkeypatch.context() as patcher:
        patcher.setattr(asyncpg.transaction.Transaction, "commit", reject_commit)
        with pytest.raises(asyncpg.IntegrityConstraintViolationError):
            await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 reject-commit"))

    lib_files = (
        list((tmp_path / "libraries").rglob("*")) if (tmp_path / "libraries").exists() else []
    )
    assert [p for p in lib_files if p.is_file()] == []


@pytest.mark.asyncio
async def test_upload_during_a_delete_creates_a_new_document(
    db_pool: asyncpg.Pool, tmp_path: Path
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    engine = _engine(db_pool, tmp_path)

    first = await accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 v1", source_id="doc-del"))

    async with db_pool.acquire() as del_conn:
        tr = del_conn.transaction()
        await tr.start()
        await del_conn.execute(
            "UPDATE documents SET deleted_at = clock_timestamp() WHERE id = $1",
            first.document_id,
        )
        upload_task = asyncio.create_task(
            accept_upload(engine, scope, _pdf_upload(b"%PDF-1.4 v2", source_id="doc-del"))
        )
        await asyncio.sleep(0.05)
        assert not upload_task.done()
        await tr.commit()

    second = await upload_task
    assert second.created is True
    assert second.document_id != first.document_id
