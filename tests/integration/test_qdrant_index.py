"""Integration tests for QdrantIndex, IndexWriter, and collection management."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import random
from uuid import UUID, uuid4

import asyncpg
import pytest
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)

from margin.errors import ServiceUnavailable
from margin.scope import LibraryScope, SearchScope
from margin.services.search import collections
from margin.services.search.qdrant_index import (
    IndexWriter,
    QdrantIndex,
    VersionTarget,
    _scope_filter,
    point_id,
)
from margin.services.search.sparse import sparse_query
from margin.storage import libraries


async def _seed_and_index(
    pool: asyncpg.Pool,
    writer: IndexWriter,
    library_id: UUID,
    passages_list: list[tuple[int, str, list[float]]],
    *,
    publish: bool = True,
    deleted: bool = False,
) -> tuple[UUID, UUID]:
    doc_id = uuid4()
    version_id = uuid4()
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            """
            INSERT INTO documents (
                id, library_id, newest_number, published_version_id, deleted_at
            )
            VALUES ($1, $2, 1, $3, CASE WHEN $4 THEN now() ELSE NULL END)
            """,
            doc_id,
            library_id,
            version_id if publish else None,
            deleted,
        )
        await conn.execute(
            """
            INSERT INTO versions (
                id, document_id, number, filename, media_type,
                sha256, size_bytes, page_count, passage_count, state
            )
            VALUES ($1, $2, 1, 'doc.pdf', 'application/pdf', $3, 100, 1, $4, $5)
            """,
            version_id,
            doc_id,
            hashlib.sha256(str(version_id).encode()).digest(),
            len(passages_list),
            "ready" if publish else "importing",
        )
        for pos, text, _ in passages_list:
            await conn.execute(
                "INSERT INTO passages (version_id, position, page, text) VALUES ($1, $2, 1, $3)",
                version_id,
                pos,
                text,
            )
        target = VersionTarget(
            library_id=library_id,
            document_id=doc_id,
            version_id=version_id,
            passage_count=len(passages_list),
        )
        await writer.write(
            conn,
            target,
            [text for _, text, _ in passages_list],
            [vec for _, _, vec in passages_list],
            positions=[pos for pos, _, _ in passages_list],
        )
        if publish:
            await writer.publish(conn, target)
    return doc_id, version_id


def _vec(first: float, second: float = 0.0) -> list[float]:
    return [first, second] + [0.0] * 766


@pytest.mark.asyncio
async def test_no_query_can_see_another_library(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)

    lib_a = await libraries.create(db_pool, f"a-{uuid4().hex[:6]}")
    lib_b = await libraries.create(db_pool, f"b-{uuid4().hex[:6]}")
    doc_a, ver_a = await _seed_and_index(
        db_pool, writer, lib_a, [(0, "identical target evidence", _vec(1.0))]
    )
    doc_b, ver_b = await _seed_and_index(
        db_pool, writer, lib_b, [(0, "identical target evidence", _vec(1.0))]
    )

    scope_a = SearchScope(library=LibraryScope(library_id=lib_a))
    raw = await client.query_points(
        collection_name=alias_name,
        query=_vec(1.0),
        using="dense",
        query_filter=_scope_filter(scope_a),
        limit=10,
        with_payload=True,
    )
    assert len(raw.points) == 1
    assert raw.points[0].payload is not None
    assert raw.points[0].payload["library_id"] == str(lib_a)

    dense_hits = await index.dense_search(scope_a, _vec(1.0), 5)
    kw_hits = await index.keyword_search(scope_a, "identical target", 5)
    assert [h["document_id"] for h in dense_hits] == [str(doc_a)]
    assert [h["document_id"] for h in kw_hits] == [str(doc_a)]

    # Spy on query_points to prove Qdrant itself never returns lib_b even before Postgres hydration.
    ver_to_lib = {str(ver_a): str(lib_a), str(ver_b): str(lib_b)}
    raw_seen: list[str] = []
    orig_query = client.query_points

    async def spy_query_points(*args, **kwargs):
        resp = await orig_query(*args, **kwargs)
        for pt in resp.points:
            if pt.payload and "version_id" in pt.payload:
                raw_seen.append(ver_to_lib[str(pt.payload["version_id"])])
        return resp

    client.query_points = spy_query_points  # type: ignore[method-assign]
    try:
        assert [h["document_id"] for h in await index.dense_search(scope_a, _vec(1.0), 5)] == [
            str(doc_a)
        ]
        assert [
            h["document_id"] for h in await index.keyword_search(scope_a, "identical target", 5)
        ] == [str(doc_a)]
    finally:
        client.query_points = orig_query  # type: ignore[method-assign]
    assert raw_seen and all(lid == str(lib_a) for lid in raw_seen)

    assert await index.document_chunks(scope_a, str(ver_b)) == []
    assert len(await index.document_chunks(scope_a, str(ver_a))) == 1
    assert doc_b != doc_a


@pytest.mark.asyncio
async def test_other_libraries_do_not_change_keyword_scores(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)

    lib_a = await libraries.create(db_pool, f"a-{uuid4().hex[:6]}")
    await _seed_and_index(
        db_pool,
        writer,
        lib_a,
        [
            (0, "rareterm alpha", _vec(1.0)),
            (1, "commonword beta", _vec(0.5, 0.5)),
        ],
    )
    scope_a = SearchScope(library=LibraryScope(library_id=lib_a))
    before = await index.keyword_search(scope_a, "rareterm commonword", 5)
    assert len(before) == 2

    lib_b = await libraries.create(db_pool, f"b-{uuid4().hex[:6]}")
    await _seed_and_index(
        db_pool,
        writer,
        lib_b,
        [(i, "rareterm filler", _vec(0.2, 0.8)) for i in range(25)],
    )
    after = await index.keyword_search(scope_a, "rareterm commonword", 5)
    assert [(h["chunk_id"], h["score"]) for h in after] == [
        (h["chunk_id"], h["score"]) for h in before
    ]


@pytest.mark.asyncio
async def test_unpublished_and_deleted_passages_are_hidden(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)

    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = SearchScope(library=LibraryScope(library_id=lib_id))
    await _seed_and_index(
        db_pool, writer, lib_id, [(0, "unpublished secret", _vec(1.0))], publish=False
    )
    assert await index.has_passages(scope) is False
    assert await index.dense_search(scope, _vec(1.0), 5) == []

    doc_id, _ = await _seed_and_index(
        db_pool, writer, lib_id, [(0, "live then deleted", _vec(1.0))], publish=True
    )
    assert len(await index.dense_search(scope, _vec(1.0), 5)) == 1

    await db_pool.execute("UPDATE documents SET deleted_at = now() WHERE id = $1", doc_id)
    assert await index.has_passages(scope) is False
    assert await index.dense_search(scope, _vec(1.0), 5) == []


@pytest.mark.asyncio
async def test_results_are_refilled_when_hits_are_stale(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)

    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    scope = SearchScope(library=LibraryScope(library_id=lib_id))

    # Three stale (deleted in Postgres, still live=true in Qdrant) docs with higher similarity.
    for _ in range(3):
        stale_doc, _ = await _seed_and_index(
            db_pool, writer, lib_id, [(0, "stale match", _vec(1.0))], publish=True
        )
        await db_pool.execute("UPDATE documents SET deleted_at = now() WHERE id = $1", stale_doc)

    await _seed_and_index(
        db_pool,
        writer,
        lib_id,
        [(0, "live match one", _vec(0.8, 0.2)), (1, "live match two", _vec(0.7, 0.3))],
        publish=True,
    )
    results = await index.dense_search(scope, _vec(1.0), 2)
    assert len(results) == 2


@pytest.mark.asyncio
async def test_document_filter_and_idempotent_writes(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)

    lib_id = await libraries.create(db_pool, f"lib-{uuid4().hex[:6]}")
    doc_a, ver_a = await _seed_and_index(
        db_pool, writer, lib_id, [(0, "shared token", _vec(1.0))], publish=True
    )
    doc_b, ver_b = await _seed_and_index(
        db_pool, writer, lib_id, [(0, "shared token", _vec(1.0))], publish=True
    )

    # Write ver_a a second time and verify no duplicates and missing() == [].
    async with db_pool.acquire() as conn, conn.transaction():
        target = VersionTarget(
            library_id=lib_id, document_id=doc_a, version_id=ver_a, passage_count=1
        )
        await writer.write(conn, target, ["shared token"], [_vec(1.0)], positions=[0])
        await writer.publish(conn, target)
        assert await writer.missing(conn, target) == []

    scope_a = SearchScope(library=LibraryScope(library_id=lib_id), document_ids=(doc_a,))
    assert [h["document_id"] for h in await index.dense_search(scope_a, _vec(1.0), 5)] == [
        str(doc_a)
    ]
    assert [h["document_id"] for h in await index.keyword_search(scope_a, "shared token", 5)] == [
        str(doc_a)
    ]
    assert await index.document_chunks(scope_a, str(ver_b)) == []
    assert doc_b != doc_a


@pytest.mark.asyncio
async def test_profile_mismatch_names_differing_fields(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, col_name = qdrant_env
    with pytest.raises(RuntimeError, match="embedding_model"):
        await collections.ensure_collection(
            db_pool, client, embedding_model="text-embedding-3-small", alias_name=alias_name
        )

    await db_pool.execute(
        "UPDATE index_collections SET profile = jsonb_set(profile, '{chunking}', '\"tokens-256\"') "
        "WHERE name = $1",
        col_name,
    )
    with pytest.raises(RuntimeError, match="chunking"):
        await collections.ensure_collection(
            db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
        )


@pytest.mark.asyncio
async def test_missing_collection_with_published_document_refuses_to_start(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, col_name = qdrant_env
    writer = IndexWriter(client, alias_name)
    lib_id = await libraries.create(db_pool, f"missing-pub-{uuid4().hex[:6]}")
    await _seed_and_index(db_pool, writer, lib_id, [(0, "published", _vec(1.0))], publish=True)

    await client.delete_collection(col_name)
    with pytest.raises(RuntimeError, match="margin index rebuild"):
        await collections.ensure_collection(
            db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
        )

    # Also test the _create_new_collection path when the registry row itself is gone.
    await db_pool.execute("DELETE FROM index_collections WHERE name = $1", col_name)
    with pytest.raises(RuntimeError, match="margin index rebuild"):
        await collections.ensure_collection(
            db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
        )


@pytest.mark.asyncio
async def test_missing_collection_without_published_documents_is_recreated(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, col_name = qdrant_env
    await client.delete_collection(col_name)
    recreated = await collections.ensure_collection(
        db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
    )
    assert recreated == col_name
    assert await client.collection_exists(col_name)


@pytest.mark.asyncio
async def test_ensure_collection_follows_existing_alias_after_crash(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, old_col = qdrant_env
    new_col = f"{alias_name}_2"
    await collections.create_qdrant_collection(client, new_col)
    profile = collections.expected_profile("nomic-embed-text:latest")
    import json

    await db_pool.execute(
        "INSERT INTO index_collections (name, state, profile) VALUES ($1, 'building', $2::jsonb)",
        new_col,
        json.dumps(profile),
    )
    await collections._set_alias(client, alias_name, new_col, replace_existing=True)

    chosen = await collections.ensure_collection(
        db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
    )
    assert chosen == new_col
    assert (
        await db_pool.fetchval("SELECT state FROM index_collections WHERE name = $1", new_col)
        == "active"
    )
    assert (
        await db_pool.fetchval("SELECT state FROM index_collections WHERE name = $1", old_col)
        == "retired"
    )


@pytest.mark.asyncio
async def test_alias_to_an_unknown_collection_is_moved(
    db_pool: asyncpg.Pool, test_qdrant_prefix: str
) -> None:
    url = os.environ["MARGIN_TEST_QDRANT_URL"]
    alias_name = f"{test_qdrant_prefix}unknown_alias"
    unknown_col = f"{alias_name}_99"
    client = AsyncQdrantClient(url=url)
    try:
        await collections.create_qdrant_collection(client, unknown_col)
        await collections._set_alias(client, alias_name, unknown_col, replace_existing=False)

        chosen = await collections.ensure_collection(
            db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
        )
        assert chosen == f"{alias_name}_1"
        assert await collections._find_alias_target(client, alias_name) == chosen

        lib_id = await libraries.create(db_pool, f"alias-{uuid4().hex[:6]}")
        writer = IndexWriter(client, alias_name)
        index = QdrantIndex(db_pool, client, alias_name)
        doc_id, _ = await _seed_and_index(
            db_pool, writer, lib_id, [(0, "moved alias passage", _vec(1.0))], publish=True
        )
        scope = SearchScope(library=LibraryScope(library_id=lib_id))
        hits = await index.dense_search(scope, _vec(1.0), 5)
        assert [h["document_id"] for h in hits] == [str(doc_id)]
    finally:
        with contextlib.suppress(Exception):
            await client.update_collection_aliases(
                change_aliases_operations=[
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias_name)
                    )
                ]
            )
        with contextlib.suppress(Exception):
            for col in (await client.get_collections()).collections:
                if col.name.startswith(alias_name):
                    await client.delete_collection(col.name)
        await client.close()


@pytest.mark.asyncio
async def test_compressed_search_finds_the_exact_neighbours(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)
    lib_id = await libraries.create(db_pool, f"cluster-{uuid4().hex[:6]}")

    rng = random.Random(42)
    projection = [[rng.gauss(0, 1) for _ in range(32)] for _ in range(768)]

    def make_vec(noise: float) -> list[float]:
        latent = [rng.gauss(0, 1) for _ in range(32)]
        raw = [
            sum(row[j] * latent[j] for j in range(32)) + rng.gauss(0, noise) for row in projection
        ]
        norm = sum(x * x for x in raw) ** 0.5
        return [x / norm for x in raw]

    vectors = [make_vec(0.05) for _ in range(2000)]
    passages_data = [(i, f"cluster passage {i}", vec) for i, vec in enumerate(vectors)]
    await _seed_and_index(db_pool, writer, lib_id, passages_data, publish=True)
    scope = SearchScope(library=LibraryScope(library_id=lib_id))

    recalls: list[float] = []
    for _ in range(20):
        query_vec = make_vec(0.05)
        exact_top_25 = set(
            sorted(
                range(len(vectors)),
                key=lambda idx: sum(a * b for a, b in zip(query_vec, vectors[idx], strict=True)),
                reverse=True,
            )[:25]
        )
        approx = await index.dense_search(scope, query_vec, 25)
        approx_ids = {item["chunk_id"] for item in approx}
        recalls.append(len(approx_ids.intersection(exact_top_25)) / 25.0)
    assert sum(recalls) / len(recalls) >= 0.95


def test_point_id_is_deterministic_uuid5() -> None:
    vid = uuid4()
    assert point_id(vid, 3) == point_id(vid, 3)
    assert point_id(vid, 3) != point_id(vid, 4)


@pytest.mark.asyncio
async def test_document_chunks_non_uuid_returns_empty() -> None:
    index = QdrantIndex(None, None, "alias")  # type: ignore[arg-type]
    scope = SearchScope(library=LibraryScope(library_id=uuid4()))
    assert await index.document_chunks(scope, "not-a-uuid") == []


@pytest.mark.asyncio
async def test_qdrant_errors_map_503_and_connection_but_reraise_400() -> None:
    class _FakeClient:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        async def query_points(self, **_kwargs):
            raise self.exc

    scope = SearchScope(library=LibraryScope(library_id=uuid4()))
    vec = [0.1] * 768

    conn_index = QdrantIndex(
        None,
        _FakeClient(ResponseHandlingException(OSError("connection refused"))),
        "alias",  # type: ignore[arg-type]
    )
    with pytest.raises(ServiceUnavailable):
        await conn_index.dense_search(scope, vec, 5)

    outage_index = QdrantIndex(
        None,
        _FakeClient(UnexpectedResponse(503, "Service Unavailable", b"", {})),  # type: ignore[arg-type]
        "alias",
    )
    with pytest.raises(ServiceUnavailable):
        await outage_index.dense_search(scope, vec, 5)

    rate_limited_index = QdrantIndex(
        None,
        _FakeClient(ResourceExhaustedResponse("rate limited", retry_after_s=1)),  # type: ignore[arg-type]
        "alias",
    )
    with pytest.raises(ServiceUnavailable):
        await rate_limited_index.dense_search(scope, vec, 5)

    for status in (401, 403, 404):
        err_index = QdrantIndex(
            None,
            _FakeClient(UnexpectedResponse(status, "Error", b"", {})),  # type: ignore[arg-type]
            "alias",
        )
        with pytest.raises(ServiceUnavailable):
            await err_index.dense_search(scope, vec, 5)

    bad_req_index = QdrantIndex(
        None,
        _FakeClient(UnexpectedResponse(400, "Bad Request", b"", {})),  # type: ignore[arg-type]
        "alias",
    )
    with pytest.raises(UnexpectedResponse):
        await bad_req_index.dense_search(scope, vec, 5)

    assert sparse_query("hello").indices


@pytest.mark.asyncio
async def test_writable_collections_raises_when_empty() -> None:
    class _EmptyConn:
        async def execute(self, *_args):
            return None

        async def fetch(self, *_args):
            return []

    with pytest.raises(RuntimeError, match="No active or building index collection"):
        await collections.writable_collections(_EmptyConn(), "alias")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_unpublished_crowding_does_not_starve_published_results(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)
    lib_id = await libraries.create(db_pool, f"crowd-{uuid4().hex[:6]}")
    scope = SearchScope(library=LibraryScope(library_id=lib_id))

    # 25 (> 4 * 5) unpublished passages with higher score than the 1 published passage.
    await _seed_and_index(
        db_pool,
        writer,
        lib_id,
        [(i, f"crowding unpublished {i}", _vec(1.0)) for i in range(25)],
        publish=False,
    )
    pub_doc, _ = await _seed_and_index(
        db_pool,
        writer,
        lib_id,
        [(0, "crowding published target", _vec(0.6, 0.4))],
        publish=True,
    )

    hits = await index.dense_search(scope, _vec(1.0), 5)
    assert [h["document_id"] for h in hits] == [str(pub_doc)]


@pytest.mark.asyncio
async def test_writer_missing_remove_and_building_collection(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, active_col = qdrant_env
    writer = IndexWriter(client, alias_name)
    lib_id = await libraries.create(db_pool, f"bldg-{uuid4().hex[:6]}")
    building_col = f"{alias_name}_building"
    await collections.create_qdrant_collection(client, building_col)
    profile = collections.expected_profile("nomic-embed-text:latest")
    import json

    await db_pool.execute(
        "INSERT INTO index_collections (name, state, profile) VALUES ($1, 'building', $2::jsonb)",
        building_col,
        json.dumps(profile),
    )

    doc_id, ver_id = await _seed_and_index(
        db_pool,
        writer,
        lib_id,
        [(0, "p0", _vec(1.0)), (1, "p1", _vec(0.9, 0.1)), (2, "p2", _vec(0.8, 0.2))],
        publish=True,
    )
    target = VersionTarget(
        library_id=lib_id, document_id=doc_id, version_id=ver_id, passage_count=3
    )

    # Verify points exist in BOTH active and building collections before removal.
    for col in (active_col, building_col):
        pts = await client.retrieve(
            collection_name=col,
            ids=[point_id(ver_id, 0), point_id(ver_id, 1), point_id(ver_id, 2)],
        )
        assert len(pts) == 3

    # Delete point 1 from active_col -> missing() must report [1].
    await client.delete(
        collection_name=active_col,
        points_selector=models.PointIdsList(points=[point_id(ver_id, 1)]),
    )
    async with db_pool.acquire() as conn, conn.transaction():
        assert await writer.missing(conn, target) == [1]

    # Remove removes from both active and building collections.
    async with db_pool.acquire() as conn, conn.transaction():
        await writer.remove(conn, [ver_id])
    for col in (active_col, building_col):
        pts = await client.retrieve(
            collection_name=col,
            ids=[point_id(ver_id, 0), point_id(ver_id, 1), point_id(ver_id, 2)],
        )
        assert pts == []


@pytest.mark.asyncio
async def test_access_filter_isolates_passages_in_qdrant(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, _ = qdrant_env
    writer = IndexWriter(client, alias_name)
    index = QdrantIndex(db_pool, client, alias_name)
    lib_id = await libraries.create(db_pool, f"acc-{uuid4().hex[:6]}")

    doc_id = uuid4()
    ver_id = uuid4()
    async with db_pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "INSERT INTO documents (id, library_id, newest_number, published_version_id, access) "
            "VALUES ($1, $2, 1, $3, ARRAY['team-a'])",
            doc_id,
            lib_id,
            ver_id,
        )
        await conn.execute(
            "INSERT INTO versions (id, document_id, number, filename, media_type, sha256, "
            "size_bytes, page_count, passage_count, state) "
            "VALUES ($1, $2, 1, 'a.pdf', 'application/pdf', $3, 10, 1, 1, 'ready')",
            ver_id,
            doc_id,
            hashlib.sha256(b"acc").digest(),
        )
        await conn.execute(
            "INSERT INTO passages (version_id, position, page, text) VALUES ($1, 0, 1, 'secret')",
            ver_id,
        )
        target = VersionTarget(
            library_id=lib_id,
            document_id=doc_id,
            version_id=ver_id,
            passage_count=1,
            access=("team-a",),
        )
        await writer.write(conn, target, ["secret"], [_vec(1.0)], positions=[0])
        await writer.publish(conn, target)

    scope_b = SearchScope(library=LibraryScope(library_id=lib_id, access=("team-b",)))
    assert await index.dense_search(scope_b, _vec(1.0), 5) == []
    scope_a = SearchScope(library=LibraryScope(library_id=lib_id, access=("team-a",)))
    assert len(await index.dense_search(scope_a, _vec(1.0), 5)) == 1


@pytest.mark.asyncio
async def test_concurrent_ensure_collection_and_writer_waits_for_lock(
    db_pool: asyncpg.Pool, qdrant_env: tuple[AsyncQdrantClient, str, str]
) -> None:
    client, alias_name, col_name = qdrant_env
    # Clear existing collection and registry row so all 4 callers race on creation.
    await db_pool.execute("DELETE FROM index_collections WHERE name = $1", col_name)
    await client.delete_collection(col_name)
    results = await asyncio.gather(
        *[
            collections.ensure_collection(
                db_pool, client, embedding_model="nomic-embed-text:latest", alias_name=alias_name
            )
            for _ in range(4)
        ]
    )
    assert len(set(results)) == 1

    writer = IndexWriter(client, alias_name)
    lib_id = await libraries.create(db_pool, f"lock-{uuid4().hex[:6]}")
    doc_id = uuid4()
    ver_id = uuid4()
    target = VersionTarget(
        library_id=lib_id, document_id=doc_id, version_id=ver_id, passage_count=1
    )

    async with db_pool.acquire() as lock_conn:
        tr = lock_conn.transaction()
        await tr.start()
        await collections.lock_collections_exclusive(lock_conn)

        async def _try_write() -> None:
            async with db_pool.acquire() as wconn, wconn.transaction():
                await writer.write(wconn, target, ["locked"], [_vec(1.0)], positions=[0])

        write_task = asyncio.create_task(_try_write())
        await asyncio.sleep(0.05)
        assert not write_task.done()
        await tr.commit()
    await write_task
