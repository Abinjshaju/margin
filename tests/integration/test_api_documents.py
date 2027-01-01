"""Upload, list, read, download and delete, through the real app."""

from __future__ import annotations

import json
from dataclasses import replace
from uuid import uuid4

import pytest

from margin.storage import keys
from tests.integration import api_support
from tests.integration.api_support import Api

api = pytest.fixture(api_support.run_api)

_DOCUMENT_FIELDS = {
    "id",
    "version_id",
    "source_id",
    "source_url",
    "filename",
    "media_type",
    "metadata",
    "access",
    "status",
    "pages",
    "passages",
    "latest_job",
    "created_at",
}
_JOB_FIELDS = {
    "id",
    "kind",
    "document_id",
    "version_id",
    "status",
    "phase",
    "done",
    "total",
    "reason",
    "next_attempt_at",
    "created_at",
    "finished_at",
}


def test_upload_is_accepted_then_becomes_ready(api: Api) -> None:
    library = api.library()
    response = api.upload(
        library.writer,
        source_id="ticket-1",
        source_url="https://example.com/ticket-1",
        metadata=json.dumps({"team": "launch"}),
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert set(body) == {"document", "job"}
    assert set(body["document"]) == _DOCUMENT_FIELDS
    assert set(body["job"]) == _JOB_FIELDS
    assert body["document"]["status"] == "importing"
    assert body["document"]["latest_job"] == body["job"]
    assert body["job"]["status"] == "queued"
    assert body["job"]["reason"] is None
    assert body["document"]["metadata"] == {"team": "launch"}
    assert body["document"]["source_url"] == "https://example.com/ticket-1"

    api.drain()

    document = api.client.get(
        f"/v1/documents/{body['document']['id']}", headers=library.reader
    ).json()
    assert document["status"] == "ready"
    assert document["passages"] == 1
    assert document["filename"] == "plan.txt"
    assert document["media_type"] == "text/plain"
    assert document["version_id"] == body["document"]["version_id"]
    assert document["latest_job"]["status"] == "ready"
    job = api.client.get(f"/v1/jobs/{body['job']['id']}", headers=library.reader).json()
    assert job == document["latest_job"]


def test_a_new_version_shows_its_own_progress_but_keeps_the_published_id(api: Api) -> None:
    library = api.library()
    document_id = api.ready_document(library, source_id="s", content=b"first text")
    published = api.client.get(f"/v1/documents/{document_id}", headers=library.reader).json()

    second = api.upload(library.writer, source_id="s", content=b"second text", filename="new.txt")
    assert second.status_code == 202, second.text

    document = second.json()["document"]
    assert document["id"] == document_id
    assert document["status"] == "importing"
    assert document["filename"] == "new.txt"
    assert document["version_id"] == published["version_id"]
    assert document["latest_job"]["version_id"] != published["version_id"]


def test_the_list_pages_and_filters_by_status(api: Api) -> None:
    library = api.library()
    ready = api.ready_document(library, source_id="a", content=b"alpha")
    waiting = api.upload(library.writer, source_id="b", content=b"beta").json()["document"]["id"]

    first = api.client.get("/v1/documents?limit=1", headers=library.reader).json()
    assert [item["id"] for item in first["items"]] == [waiting]
    second = api.client.get(
        "/v1/documents",
        params={"limit": 1, "cursor": first["next_cursor"]},
        headers=library.reader,
    ).json()
    assert [item["id"] for item in second["items"]] == [ready]
    assert second["next_cursor"] is None

    only_ready = api.client.get("/v1/documents?status=ready", headers=library.reader).json()
    assert [item["id"] for item in only_ready["items"]] == [ready]
    assert api.client.get("/v1/documents?limit=101", headers=library.reader).status_code == 422
    assert api.client.get("/v1/documents?status=gone", headers=library.reader).status_code == 422


def test_missing_wrong_and_revoked_keys_get_the_same_401(api: Api) -> None:
    library = api.library()
    wrong = {"Authorization": "Bearer margin_not-a-real-key"}
    api.call(keys.revoke, api.engine.pool, library.write_key_id)
    replies = []
    for headers in ({}, wrong, library.writer):
        response = api.client.get("/v1/documents", headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        replies.append({**response.json(), "request_id": None})
    assert replies[0] == replies[1] == replies[2]


def test_a_read_key_cannot_upload_or_delete(api: Api) -> None:
    library = api.library()
    document_id = api.ready_document(library)

    upload = api.upload(library.reader, content=b"other")
    delete = api.client.delete(f"/v1/documents/{document_id}", headers=library.reader)

    assert upload.status_code == 403, upload.text
    assert delete.status_code == 403, delete.text
    assert len(api.sql("SELECT 1 FROM documents WHERE deleted_at IS NULL")) == 1


def test_the_same_idempotency_key_returns_the_same_job(api: Api) -> None:
    library = api.library()
    headers = {**library.writer, "Idempotency-Key": "once"}
    first = api.upload(headers).json()
    second = api.upload(headers).json()
    assert second["job"]["id"] == first["job"]["id"]
    assert second["document"]["id"] == first["document"]["id"]


def test_oversized_and_unsupported_uploads_are_refused(api: Api) -> None:
    library = api.library()
    too_large = api.upload(library.writer, content=b"a" * (25 * 1024 * 1024 + 1))
    unsupported = api.upload(library.writer, content=b"\x00\x01", filename="tool.exe")
    assert (too_large.status_code, too_large.json()["code"]) == (413, "too_large")
    assert (unsupported.status_code, unsupported.json()["code"]) == (415, "unsupported_type")
    assert api.sql("SELECT 1 FROM documents") == []


def test_the_file_is_sent_as_inert_text_with_its_name(api: Api) -> None:
    library = api.library()
    document_id = api.ready_document(
        library, content=b"<script>alert(1)</script>", filename="naïve plan.md"
    )

    response = api.client.get(f"/v1/documents/{document_id}/file", headers=library.reader)

    assert response.content == b"<script>alert(1)</script>"
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.headers["content-disposition"] == (
        "inline; filename*=UTF-8''na%C3%AFve%20plan.md"
    )
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-security-policy"].startswith("sandbox")
    part = api.client.get(
        f"/v1/documents/{document_id}/file", headers={**library.reader, "Range": "bytes=0-6"}
    )
    assert (part.status_code, part.content) == (206, b"<script")


def test_a_replaced_version_can_still_be_downloaded(api: Api) -> None:
    library = api.library()
    document_id = api.ready_document(library, source_id="s", content=b"first text")
    url = f"/v1/documents/{document_id}"
    old = api.client.get(url, headers=library.reader).json()["version_id"]
    api.ready_document(library, source_id="s", content=b"second text")

    current = api.client.get(f"{url}/file", headers=library.reader)
    previous = api.client.get(f"{url}/file?version_id={old}", headers=library.reader)
    unknown = api.client.get(f"{url}/file?version_id={uuid4()}", headers=library.reader)

    assert current.content == b"second text"
    assert previous.content == b"first text"
    assert unknown.status_code == 404


def test_a_version_of_another_document_is_not_served(api: Api) -> None:
    library = api.library()
    one = api.ready_document(library, source_id="a", content=b"alpha")
    two = api.ready_document(library, source_id="b", content=b"beta")
    other = api.client.get(f"/v1/documents/{two}", headers=library.reader).json()["version_id"]

    response = api.client.get(
        f"/v1/documents/{one}/file?version_id={other}", headers=library.reader
    )

    assert response.status_code == 404


def test_delete_hides_the_document_at_once_and_keeps_its_jobs_readable(api: Api) -> None:
    library = api.library()
    document_id = api.ready_document(library)
    url = f"/v1/documents/{document_id}"

    response = api.client.delete(url, headers=library.writer)
    assert response.status_code == 202, response.text
    job = response.json()["job"]
    assert (job["kind"], job["status"], job["document_id"]) == ("delete", "queued", document_id)

    assert api.client.get(url, headers=library.reader).status_code == 404
    assert api.client.get(f"{url}/file", headers=library.reader).status_code == 404
    assert api.client.delete(url, headers=library.writer).status_code == 404
    api.drain()
    after = api.client.get(f"/v1/jobs/{job['id']}", headers=library.reader)
    assert (after.status_code, after.json()["status"]) == (200, "ready")


def test_two_deletes_at_once_give_one_202_and_one_404(api: Api) -> None:
    import asyncio

    from margin.errors import NotFound
    from margin.scope import LibraryScope
    from margin.storage import deletion

    library = api.library()
    scope = LibraryScope(library.library_id)

    async def delete_twice(document_id: str) -> list[object]:
        return await asyncio.gather(
            *(deletion.start(api.engine.pool, scope, document_id) for _ in range(2)),
            return_exceptions=True,
        )

    # Repeated, because without the row lock the two only sometimes overlap.
    for number in range(10):
        document_id = api.upload(library.writer, content=f"text {number}".encode()).json()[
            "document"
        ]["id"]
        results = api.call(delete_twice, document_id)
        assert sum(isinstance(result, NotFound) for result in results) == 1
    assert len(api.sql("SELECT 1 FROM jobs WHERE kind = 'delete'")) == 10


def test_ready_reports_the_failing_part(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    assert api.client.get("/health").json() == {"status": "ok"}
    assert api.client.get("/ready").status_code == 200

    with monkeypatch.context() as patch:
        patch.setattr(api.app.state, "engine", replace(api.engine, alias_name="missing_alias"))
        response = api.client.get("/ready")
    assert (response.status_code, response.json()["message"]) == (503, "Not ready: qdrant")

    applied = api.sql("SELECT version, checksum FROM schema_migrations")
    try:
        api.sql("UPDATE schema_migrations SET checksum = 'changed'")
        response = api.client.get("/ready")
        assert (response.status_code, response.json()["message"]) == (503, "Not ready: postgres")
    finally:
        # The database is shared by the whole session.
        for row in applied:
            api.sql(
                "UPDATE schema_migrations SET checksum = $2 WHERE version = $1",
                row["version"],
                row["checksum"],
            )


def test_repeated_idempotency_key_after_soft_delete_creates_new_document(api: Api) -> None:
    library = api.library()
    headers = {**library.writer, "Idempotency-Key": f"reuse-{uuid4().hex}"}
    first = api.upload(headers, content=b"deleted soon")
    assert first.status_code == 202
    doc_id = first.json()["document"]["id"]

    deleted = api.client.delete(f"/v1/documents/{doc_id}", headers=library.writer)
    assert deleted.status_code == 202

    # Before the delete job runs, repeating the same Idempotency-Key must create a new document.
    second = api.upload(headers, content=b"deleted soon")
    assert second.status_code == 202
    assert second.json()["document"]["id"] != doc_id
