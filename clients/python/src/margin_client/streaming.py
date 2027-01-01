"""Read an answer while it is being written."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from typing import Any

from margin_client.errors import ApiError, MarginError
from margin_client.models import Answer, Citation


def _lines(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Split at line feeds only; text may hold other characters that look like line ends."""
    buffer = b""
    for chunk in chunks:
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            yield line.removesuffix(b"\r")
    if buffer:
        yield buffer


def read_events(chunks: Iterable[bytes]) -> Iterator[tuple[str, Any]]:
    """The name and JSON content of each server-sent event."""
    name, data = "message", b""
    for line in _lines(chunks):
        if line.startswith(b"event:"):
            name = line[6:].strip().decode()
        elif line.startswith(b"data:"):
            data += line[5:].strip()
        elif not line and data:
            yield name, json.loads(data)
            name, data = "message", b""


class AnswerStream:
    """Loop over it to get the text piece by piece.

    `citations` is complete before the first piece. `answer` holds the text so far.
    """

    def __init__(self, chunks: Iterable[bytes]) -> None:
        self.answer = ""
        self.citations: list[Citation] = []
        self.reranked: bool | None = None
        # Everything else Margin says about the answer, complete once the text has ended.
        self._details: dict[str, Any] = {}
        self._events = read_events(chunks)
        self._finished = False
        # Everything up to the citations comes at once, before the model starts writing.
        for name, data in self._events:
            self._take(name, data)
            if name == "citations":
                break

    def _take(self, name: str, data: Any) -> str:
        """Keep what an event brings, and return its new text."""
        if name == "retrieval":
            self.reranked = data["reranked"]
            self._details |= data
        elif name == "citations":
            self.citations = [Citation.parse(item) for item in data]
        elif name == "delta":
            self.answer += data["text"]
            return str(data["text"])
        elif name == "error":
            raise ApiError(
                data["message"], status=200, code=data["code"], request_id=data["request_id"]
            )
        elif name == "done":
            self._finished = True
            self._details |= data
        return ""

    def __iter__(self) -> Iterator[str]:
        for name, data in self._events:
            if text := self._take(name, data):
                yield text
        if not self._finished:
            raise MarginError("The answer stopped before it was complete")

    def finish(self) -> Answer:
        """Read the rest and return the whole answer."""
        for _ in self:
            pass
        citations = [asdict(citation) for citation in self.citations]
        return Answer.parse({**self._details, "answer": self.answer, "citations": citations})
