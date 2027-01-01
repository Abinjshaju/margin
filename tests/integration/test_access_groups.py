"""Within one library, a key sees only documents of its own access groups, on every route."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

import pytest

from tests.integration import api_support
from tests.integration.api_support import Api, Library

api = pytest.fixture(api_support.run_api)

SALARIES = b"The launch bonus is forty thousand."


@dataclass(frozen=True)
class Setup:
    library: Library
    finance: dict[str, str]
    shared_id: str
    secret_id: str
    secret_job: str


@pytest.fixture
def setup(api: Api) -> Setup:
    library = api.library()
    shared = api.ready_document(library)
    finance = api.key(library, "library", "finance", can_write=True)
    response = api.upload(finance, content=SALARIES, filename="pay.txt", access="finance")
    assert response.status_code == 202, response.text
    api.drain()
    body = response.json()
    return Setup(library, finance, shared, body["document"]["id"], body["job"]["id"])


def _ask(api: Api, headers: dict[str, str], path: str, **body: object):
    return api.client.post(path, headers=headers, json={"question": "launch", **body})


def test_an_ordinary_key_never_meets_a_restricted_document(api: Api, setup: Setup) -> None:
    writer = setup.library.writer
    document = f"/v1/documents/{setup.secret_id}"
    nowhere = f"/v1/documents/{uuid4()}"

    for method, suffix in (("GET", ""), ("GET", "/file"), ("DELETE", "")):
        hidden = api.client.request(method, document + suffix, headers=writer)
        missing = api.client.request(method, nowhere + suffix, headers=writer)
        assert hidden.status_code == missing.status_code == 404
        assert hidden.json()["message"] == missing.json()["message"]
    assert api.client.get(f"/v1/jobs/{setup.secret_job}", headers=writer).status_code == 404

    listed = api.client.get("/v1/documents", headers=writer).json()["items"]
    assert [item["id"] for item in listed] == [setup.shared_id]

    found = _ask(api, writer, "/v1/search").json()["passages"]
    assert [passage["document_id"] for passage in found] == [setup.shared_id]
    cited = _ask(api, writer, "/v1/answers").json()["citations"]
    assert [citation["document_id"] for citation in cited] == [setup.shared_id]
    for path in ("/v1/search", "/v1/answers"):
        assert _ask(api, writer, path, document_ids=[setup.secret_id]).status_code == 404


def test_a_key_with_the_group_sees_both_and_one_without_the_shared_group_only_its_own(
    api: Api, setup: Setup
) -> None:
    only_finance = api.key(setup.library, "finance")

    both = _ask(api, setup.finance, "/v1/search").json()["passages"]
    own = _ask(api, only_finance, "/v1/search").json()["passages"]

    assert {passage["document_id"] for passage in both} == {setup.shared_id, setup.secret_id}
    assert [passage["document_id"] for passage in own] == [setup.secret_id]
    assert api.client.get("/v1/library", headers=only_finance).json()["access"] == ["finance"]


def test_a_key_with_several_groups_must_name_the_one_it_means(api: Api, setup: Setup) -> None:
    response = api.upload(setup.finance, content=b"Unlabelled")
    assert response.status_code == 400
    assert "access" in response.json()["message"]


@pytest.mark.parametrize("access, status", [("legal", 403), ("finance,legal", 403), ("Öl", 400)])
def test_a_key_cannot_use_groups_it_does_not_hold(
    api: Api, setup: Setup, access: str, status: int
) -> None:
    response = api.upload(setup.finance, content=b"Contract", access=access)
    assert response.status_code == status, response.text


def test_an_idempotency_key_does_not_reach_into_another_group(api: Api, setup: Setup) -> None:
    only_finance = api.key(setup.library, "finance", can_write=True)
    upload = {"content": b"Board minutes", "filename": "minutes.txt"}

    def send(headers: dict[str, str]):
        return api.upload({**headers, "Idempotency-Key": "k1"}, **upload)

    first = send(only_finance)
    assert first.status_code == 202
    assert send(only_finance).json()["document"]["id"] == first.json()["document"]["id"]
    assert send(setup.library.writer).status_code == 409


def test_the_same_file_for_another_group_is_another_document(api: Api, setup: Setup) -> None:
    again = api.upload(setup.library.writer, content=SALARIES, filename="pay.txt").json()
    assert again["document"]["id"] != setup.secret_id
    assert again["document"]["access"] == ["library"]

    same = api.upload(setup.finance, content=SALARIES, filename="pay.txt", access="finance").json()
    assert same["document"]["id"] == setup.secret_id


def test_replacing_a_document_keeps_its_groups_and_cannot_change_them(api: Api) -> None:
    library = api.library()
    finance = api.key(library, "library", "finance", can_write=True)
    first = api.upload(finance, source_id="pay", access="finance").json()["document"]["id"]
    api.drain()

    replaced = api.upload(finance, content=b"Second launch", source_id="pay")
    widened = api.upload(finance, content=b"Third launch", source_id="pay", access="library")

    assert replaced.status_code == 202, replaced.text
    assert replaced.json()["document"]["id"] == first
    assert replaced.json()["document"]["access"] == ["finance"]
    assert widened.status_code == 409


def test_a_document_does_not_name_groups_the_reader_lacks(api: Api, setup: Setup) -> None:
    both = api.upload(setup.finance, content=b"For all", access="library,finance").json()
    seen = api.client.get(
        f"/v1/documents/{both['document']['id']}", headers=setup.library.reader
    ).json()
    assert seen["access"] == ["library"]
