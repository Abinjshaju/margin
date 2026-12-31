import httpx
import pytest

from evals import live
from evals.live import LiveMargin, LiveMarginError


def _margin(monkeypatch, handler) -> LiveMargin:
    monkeypatch.setattr(live, "POLL_SECONDS", 0)
    margin = LiveMargin("http://margin.test/", "secret")
    margin._client = httpx.Client(
        base_url="http://margin.test",
        headers=margin._client.headers,
        transport=httpx.MockTransport(handler),
    )
    return margin


def test_upload_waits_until_the_document_can_be_searched(tmp_path, monkeypatch) -> None:
    states = iter(["queued", "processing", "ready"])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret"
        if request.url.path == "/v1/documents":
            return httpx.Response(202, json={"document": {"id": "doc"}, "job": {"id": "job"}})
        assert request.url.path == "/v1/jobs/job"
        return httpx.Response(200, json={"status": next(states), "reason": None})

    file = tmp_path / "a.txt"
    file.write_text("text")
    assert _margin(monkeypatch, handler).upload(file) == "doc"
    assert next(states, "used up") == "used up"


def test_a_failed_import_gives_its_reason(tmp_path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"document": {"id": "doc"}, "job": {"id": "job"}})
        reason = {"code": "no_text", "message": "No readable text"}
        return httpx.Response(200, json={"status": "failed", "reason": reason})

    file = tmp_path / "a.txt"
    file.write_text("text")
    with pytest.raises(LiveMarginError, match="No readable text"):
        _margin(monkeypatch, handler).upload(file)


def test_a_missing_key_is_named(monkeypatch) -> None:
    monkeypatch.delenv("MARGIN_BENCHMARK_KEY", raising=False)
    with pytest.raises(LiveMarginError, match="MARGIN_BENCHMARK_KEY is not set"):
        LiveMargin.from_env()
