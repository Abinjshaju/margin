"""Ask a running Margin over its public API, as any other project would."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import httpx

from margin.services.records import CitationReference

IMPORT_TIMEOUT_SECONDS = 300.0
ANSWER_TIMEOUT_SECONDS = 300.0


class LiveMarginError(RuntimeError):
    pass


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

    def upload(self, path: Path) -> str:
        """Upload one file and return its document ID once it can be searched."""
        with path.open("rb") as stream:
            response = self._client.post("/v1/documents", files={"file": (path.name, stream)})
        response.raise_for_status()
        accepted = response.json()
        job = accepted["job"]
        deadline = time.monotonic() + IMPORT_TIMEOUT_SECONDS
        while job["status"] not in {"ready", "failed"}:
            if time.monotonic() > deadline:
                raise LiveMarginError("The import did not finish; is the worker running?")
            time.sleep(1)
            polled = self._client.get(f"/v1/jobs/{job['id']}")
            polled.raise_for_status()
            job = polled.json()
        if job["status"] == "failed":
            raise LiveMarginError(f"The import failed: {(job['reason'] or {}).get('message')}")
        return str(accepted["document"]["id"])

    def ask(self, question: str, document_id: str, limit: int = 5) -> LiveAnswer:
        response = self._client.post(
            "/v1/answers",
            json={"question": question, "document_ids": [document_id], "limit": limit},
        )
        response.raise_for_status()
        body = response.json()
        return LiveAnswer(
            answer=body["answer"],
            citations=[CitationReference.model_validate(row) for row in body["citations"]],
        )
