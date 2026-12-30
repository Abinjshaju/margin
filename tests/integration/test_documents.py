"""Integration tests for scoped documents, passages, cursors, and usage."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import asyncpg
import pytest

from margin.errors import Conflict, InvalidRequest, NotFound
from margin.scope import LibraryScope
from margin.storage import documents, libraries, passages, usage


async def _seed_doc(
    pool: asyncpg.Pool,
    library_id: UUID,
    *,
    filename: str = "report.pdf",
    text: str = "Evidence text",
    access: tuple[str, ...] = ("library",),
    published: bool = True,
    deleted: bool = False,
    created_at: datetime | None = None,
) -> tuple[UUID, UUID]:
    doc_id = uuid4()
    version_id = uuid4()
    ts = created_at or datetime.now(UTC)
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            """
            INSERT INTO documents (
                id, library_id, source_url, access, newest_number,
                published_version_id, deleted_at, created_at
            )
            VALUES ($1, $2, $3, $4, 1, $5, $6, $7)
            """,
            doc_id,
            library_id,
            f"https://example.com/{doc_id}",
            list(access),
            version_id if published else None,
            ts if deleted else None,
            ts,
        )
        await conn.execute(
            """
            INSERT INTO versions (
                id, document_id, number, filename, media_type,
                sha256, size_bytes, page_count, passage_count, state
            )
            VALUES ($1, $2, 1, $3, 'application/pdf', $4, 1024, 1, 1, $5)
            """,
            version_id,
            doc_id,
            filename,
            hashlib.sha256(text.encode("utf-8")).digest(),
            "ready" if published else "importing",
        )
        await conn.execute(
            "INSERT INTO passages (version_id, position, page, text) VALUES ($1, 0, 1, $2)",
            version_id,
            text,
        )
    return doc_id, version_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fn_name",
    [
        "documents.get",
        "documents.list_page",
        "documents.require_all",
        "passages.hydrate",
        "passages.for_version",
    ],
)
async def test_every_read_is_limited_to_its_library(db_pool: asyncpg.Pool, fn_name: str) -> None:
    lib_a = await libraries.create(db_pool, f"a-{uuid4().hex[:6]}")
    lib_b = await libraries.create(db_pool, f"b-{uuid4().hex[:6]}")
    doc_a, ver_a = await _seed_doc(db_pool, lib_a, text="Secret A")
    scope_b = LibraryScope(library_id=lib_b)

    if fn_name == "documents.get":
        assert await documents.get(db_pool, scope_b, doc_a) is None
    elif fn_name == "documents.list_page":
        page = await documents.list_page(db_pool, scope_b)
        assert page.items == []
    elif fn_name == "documents.require_all":
        with pytest.raises(NotFound):
            await documents.require_all(db_pool, scope_b, [doc_a])
    elif fn_name == "passages.hydrate":
        assert await passages.hydrate(db_pool, scope_b, [(ver_a, 0)]) == {}
    elif fn_name == "passages.for_version":
        assert await passages.for_version(db_pool, scope_b, ver_a) == []


@pytest.mark.asyncio
async def test_cursor_is_stable_while_documents_are_added(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    base = datetime(2026, 1, 1, tzinfo=UTC)
    created_ids: list[UUID] = []
    for i in range(5):
        doc_id, _ = await _seed_doc(
            db_pool, lib_id, filename=f"doc-{i}.pdf", created_at=base + timedelta(seconds=i)
        )
        created_ids.append(doc_id)

    page1 = await documents.list_page(db_pool, scope, limit=2)
    assert [d.id for d in page1.items] == [created_ids[4], created_ids[3]]
    assert page1.next_cursor is not None

    # Insert a newer document after page 1 was fetched; page 2 must not shift or duplicate.
    await _seed_doc(db_pool, lib_id, filename="newest.pdf", created_at=base + timedelta(seconds=99))
    page2 = await documents.list_page(db_pool, scope, cursor=page1.next_cursor, limit=2)
    assert [d.id for d in page2.items] == [created_ids[2], created_ids[1]]


def test_malformed_cursor_raises_invalid_request() -> None:
    import base64
    import json

    with pytest.raises(InvalidRequest):
        documents.decode_cursor("not-valid-base64!!!")

    for bad_ts in ("2026-01-01T00:00:00", "9999-12-31T23:59:59-05:00"):
        payload = json.dumps({"t": bad_ts, "id": str(uuid4())}).encode("utf-8")
        cursor = base64.urlsafe_b64encode(payload).decode("ascii")
        with pytest.raises(InvalidRequest):
            documents.decode_cursor(cursor)

    non_str_id = json.dumps({"t": "2026-01-01T00:00:00+00:00", "id": 1}).encode("utf-8")
    with pytest.raises(InvalidRequest):
        documents.decode_cursor(base64.urlsafe_b64encode(non_str_id).decode("ascii"))


@pytest.mark.asyncio
async def test_library_with_documents_cannot_be_deleted(db_pool: asyncpg.Pool) -> None:
    name = f"lib-{uuid4().hex[:6]}"
    lib_id = await libraries.create(db_pool, name)
    await _seed_doc(db_pool, lib_id)
    with pytest.raises(Conflict):
        await libraries.delete(db_pool, name)


@pytest.mark.asyncio
async def test_deleted_and_unpublished_docs_are_invisible_to_scoped_reads(
    db_pool: asyncpg.Pool,
) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    deleted_doc, deleted_ver = await _seed_doc(db_pool, lib_id, deleted=True)
    unpub_doc, unpub_ver = await _seed_doc(db_pool, lib_id, published=False)

    assert await documents.get(db_pool, scope, deleted_doc) is None
    assert (await documents.list_page(db_pool, scope)).items == [
        await documents.get(db_pool, scope, unpub_doc)
    ]
    with pytest.raises(NotFound):
        await documents.require_all(db_pool, scope, [unpub_doc])
    with pytest.raises(NotFound):
        await documents.require_all(db_pool, scope, [deleted_doc])
    assert await passages.hydrate(db_pool, scope, [(deleted_ver, 0), (unpub_ver, 0)]) == {}
    assert await passages.for_version(db_pool, scope, deleted_ver) == []
    assert await passages.for_version(db_pool, scope, unpub_ver) == []


@pytest.mark.asyncio
async def test_used_bytes_accounts_for_database_versions_and_passages(
    db_pool: asyncpg.Pool,
) -> None:
    before = await usage.used_bytes(db_pool)
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    await _seed_doc(db_pool, lib_id)
    after = await usage.used_bytes(db_pool)
    assert after >= before + 1024 + usage.BYTES_PER_PASSAGE


@pytest.mark.asyncio
async def test_access_filters_every_scoped_read(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    doc_id, ver_id = await _seed_doc(
        db_pool, lib_id, filename="team.pdf", text="Team secret", access=("team-x",)
    )
    default_scope = LibraryScope(library_id=lib_id)
    team_scope = LibraryScope(library_id=lib_id, access=("team-x",))

    assert await documents.get(db_pool, default_scope, doc_id) is None
    assert (await documents.list_page(db_pool, default_scope)).items == []
    with pytest.raises(NotFound):
        await documents.require_all(db_pool, default_scope, [doc_id])
    assert await passages.hydrate(db_pool, default_scope, [(ver_id, 0)]) == {}
    assert await passages.for_version(db_pool, default_scope, ver_id) == []

    assert await documents.get(db_pool, team_scope, doc_id) is not None
    assert [d.id for d in (await documents.list_page(db_pool, team_scope)).items] == [doc_id]
    await documents.require_all(db_pool, team_scope, [doc_id])
    assert (ver_id, 0) in await passages.hydrate(db_pool, team_scope, [(ver_id, 0)])
    assert len(await passages.for_version(db_pool, team_scope, ver_id)) == 1


@pytest.mark.asyncio
async def test_passages_return_only_published_version(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    doc_id = uuid4()
    v1, v2, v3 = uuid4(), uuid4(), uuid4()
    async with db_pool.acquire() as conn, conn.transaction():
        await conn.execute(
            """
            INSERT INTO documents (
                id, library_id, source_url, access, newest_number, published_version_id
            )
            VALUES ($1, $2, $3, ARRAY['library'], 3, $4)
            """,
            doc_id,
            lib_id,
            f"https://example.com/{doc_id}",
            v2,
        )
        for num, vid, fname, state in (
            (1, v1, "v1.pdf", "superseded"),
            (2, v2, "v2.pdf", "ready"),
            (3, v3, "v3.pdf", "importing"),
        ):
            await conn.execute(
                """
                INSERT INTO versions (
                    id, document_id, number, filename, media_type,
                    sha256, size_bytes, page_count, passage_count, state
                )
                VALUES ($1, $2, $3, $4, 'application/pdf', $5, 100, 2, 1, $6)
                """,
                vid,
                doc_id,
                num,
                fname,
                hashlib.sha256(fname.encode("utf-8")).digest(),
                state,
            )
            await conn.execute(
                "INSERT INTO passages (version_id, position, page, text) VALUES ($1, 0, $2, $3)",
                vid,
                num + 1,
                f"text-{fname}",
            )

    hydrated = await passages.hydrate(db_pool, scope, [(v1, 0), (v2, 0), (v3, 0)])
    assert set(hydrated.keys()) == {(v2, 0)}
    item = hydrated[(v2, 0)]
    assert item["document"] == "v2.pdf"
    assert item["page"] == 3
    assert item["chunk_id"] == 0

    assert await passages.for_version(db_pool, scope, v1) == []
    assert await passages.for_version(db_pool, scope, v3) == []
    v2_rows = await passages.for_version(db_pool, scope, v2)
    assert len(v2_rows) == 1
    assert v2_rows[0]["document"] == "v2.pdf"
    assert v2_rows[0]["page"] == 3
    assert v2_rows[0]["chunk_id"] == 0


@pytest.mark.asyncio
async def test_cursor_tiebreaks_by_id_when_timestamps_match(db_pool: asyncpg.Pool) -> None:
    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = LibraryScope(library_id=lib_id)
    same_ts = datetime(2026, 2, 1, tzinfo=UTC)
    created: list[UUID] = []
    for i in range(5):
        doc_id, _ = await _seed_doc(db_pool, lib_id, filename=f"tie-{i}.pdf", created_at=same_ts)
        created.append(doc_id)

    seen: list[UUID] = []
    cursor: str | None = None
    while True:
        page = await documents.list_page(db_pool, scope, cursor=cursor, limit=2)
        seen.extend(item.id for item in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break

    assert seen == sorted(created, reverse=True)
