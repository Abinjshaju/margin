"""Ask a running Margin over its public API, as any other project would."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import httpx

from margin.services.records import CitationReference

IMPORT_TIMEOUT_SECONDS = 300.0
ANSWER_TIMEOUT_SECONDS = 300.0
POLL_SECONDS = 0.5


class LiveMarginError(RuntimeError):
    pass


@dataclass(frozen=True)
class LiveUpload:
    document_id: str
    job_id: str


@dataclass(frozen=True)
class LiveAnswer:
    answer: str
    citations: list[CitationReference]


class LiveMargin:
    def __init__(self, base_url: str, api_key: str) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=ANSWER_TIMEOUT_SECONDS,
        )

    @classmethod
    def from_env(cls) -> "LiveMargin":
        api_key = os.getenv("MARGIN_BENCHMARK_KEY", "").strip()
        if not api_key:
            raise LiveMarginError(
                "MARGIN_BENCHMARK_KEY is not set; create one with "
                "'margin key create LIBRARY --write'"
            )
        return cls(os.getenv("MARGIN_BENCHMARK_URL", "http://localhost:8000"), api_key)

    def __enter__(self) -> "LiveMargin":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._client.close()

    def _send(self, method: str, path: str, **request: Any) -> Any:
        response = self._client.request(method, path, **request)
        response.raise_for_status()
        return response.json()

    def start_upload(self, path: Path) -> LiveUpload:
        with path.open("rb") as stream:
            accepted = self._send("POST", "/v1/documents", files={"file": (path.name, stream)})
        return LiveUpload(accepted["document"]["id"], accepted["job"]["id"])

    def wait_for(self, uploads: list[LiveUpload]) -> None:
        """Return once every document can be searched."""
        for upload in uploads:
            deadline = time.monotonic() + IMPORT_TIMEOUT_SECONDS
            while (job := self._send("GET", f"/v1/jobs/{upload.job_id}"))["status"] != "ready":
                if job["status"] == "failed":
                    reason = (job["reason"] or {}).get("message")
                    raise LiveMarginError(f"The import failed: {reason}")
                if time.monotonic() > deadline:
                    raise LiveMarginError("The import did not finish; is the worker running?")
                time.sleep(POLL_SECONDS)

    def upload(self, path: Path) -> str:
        """Upload one file and return its document ID once it can be searched."""
        upload = self.start_upload(path)
        self.wait_for([upload])
        return upload.document_id

    def search(self, question: str) -> list[dict[str, Any]]:
        passages: list[dict[str, Any]] = self._send(
            "POST", "/v1/search", json={"question": question}
        )["passages"]
        return passages

    def ask(self, question: str, document_id: str | None = None) -> LiveAnswer:
        """Ask about one document, or about the key's whole library."""
        request: dict[str, Any] = {"question": question}
        if document_id is not None:
            request["document_ids"] = [document_id]
        body = self._send("POST", "/v1/answers", json=request)
        return LiveAnswer(
            answer=body["answer"],
            citations=[CitationReference.model_validate(row) for row in body["citations"]],
        )
