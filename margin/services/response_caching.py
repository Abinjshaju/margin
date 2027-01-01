"""Reuse a finished answer or search when nothing that shaped it has changed."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import asyncpg

from margin.scope import SearchScope
from margin.services.providers import ModelUnavailable
from margin.services.similar_questions import cosine, same_key_words
from margin.storage import response_cache
from margin.storage.database import is_db_outage
from margin.storage.response_cache import Entry, Kind

logger = logging.getLogger(__name__)

Match = Literal["exact", "similar"]
Embed = Callable[[str], Awaitable[list[float]]]
# How many recent questions a new one is compared with.
NEIGHBOUR_LIMIT = 500


@dataclass(frozen=True)
class CachePolicy:
    ttl_seconds: int
    max_entries: int
    similar_threshold: float | None


@dataclass(frozen=True)
class Ticket:
    """Where the response in progress may be stored, and for which state of the library."""

    kind: Kind
    scope: SearchScope
    question: str
    key: bytes
    context_key: bytes
    revision: int
    vector: list[float] | None


@dataclass(frozen=True)
class Lookup:
    payload: dict[str, Any] | None = None
    match: Match | None = None
    ticket: Ticket | None = None


def _digest(value: object) -> bytes:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()


def _context(kind: Kind, scope: SearchScope, settings: Mapping[str, Any]) -> list[Any]:
    """Everything but the question that decides the response, the reader's rights included."""
    ids = scope.document_ids
    return [
        kind,
        str(scope.library.library_id),
        sorted(scope.library.access),
        None if ids is None else sorted(str(document_id) for document_id in ids),
        dict(settings),
    ]


class ResponseCache:
    """A failing cache never fails a request: it only makes it slower."""

    def __init__(self, pool: asyncpg.Pool, policy: CachePolicy, embed: Embed) -> None:
        self._pool = pool
        self._policy = policy
        self._embed = embed

    async def find(
        self,
        kind: Kind,
        scope: SearchScope,
        question: str,
        settings: Mapping[str, Any],
        *,
        fresh: bool = False,
    ) -> Lookup:
        """Return a stored response, or a ticket to store a new one with."""
        if self._policy.ttl_seconds == 0:
            return Lookup()
        try:
            return await self._find(kind, scope, " ".join(question.split()), settings, fresh)
        except Exception as exc:
            self._note_failure("read", exc)
            return Lookup()

    async def _find(
        self,
        kind: Kind,
        scope: SearchScope,
        question: str,
        settings: Mapping[str, Any],
        fresh: bool,
    ) -> Lookup:
        library_id = scope.library.library_id
        context = _context(kind, scope, settings)
        key, context_key = _digest([*context, question]), _digest(context)
        # Read before the search starts, so a change during the work is noticed when storing.
        revision = await response_cache.revision(self._pool, library_id)
        if revision is None:
            return Lookup()
        if not fresh:
            payload = await response_cache.take(self._pool, library_id, key)
            if payload is not None:
                return Lookup(payload, "exact")
        vector = await self._vector(kind, question)
        if vector is not None and not fresh:
            payload = await self._take_similar(scope, context_key, question, vector)
            if payload is not None:
                return Lookup(payload, "similar")
        ticket = Ticket(kind, scope, question, key, context_key, revision, vector)
        return Lookup(ticket=ticket)

    async def _vector(self, kind: Kind, question: str) -> list[float] | None:
        if kind != "answer" or self._policy.similar_threshold is None:
            return None
        try:
            return await self._embed(question)
        except ModelUnavailable:
            return None

    async def _take_similar(
        self, scope: SearchScope, context_key: bytes, question: str, vector: list[float]
    ) -> dict[str, Any] | None:
        library_id = scope.library.library_id
        candidates = await response_cache.neighbours(
            self._pool, library_id, context_key, NEIGHBOUR_LIMIT
        )
        scored = [
            (cosine(vector, other.vector), other.key)
            for other in candidates
            if same_key_words(question, other.question)
        ]
        best, key = max(scored, default=(0.0, b""))
        if self._policy.similar_threshold is None or best < self._policy.similar_threshold:
            return None
        return await response_cache.take(self._pool, library_id, key)

    async def store(self, ticket: Ticket | None, payload: dict[str, Any]) -> None:
        if ticket is None:
            return
        entry = Entry(
            ticket.key, ticket.context_key, ticket.kind, ticket.question, ticket.vector, payload
        )
        try:
            await response_cache.save(
                self._pool,
                ticket.scope.library.library_id,
                entry,
                seen_revision=ticket.revision,
                ttl_seconds=self._policy.ttl_seconds,
                max_entries=self._policy.max_entries,
            )
        except Exception as exc:
            self._note_failure("write", exc)

    def _note_failure(self, action: str, exc: Exception) -> None:
        if not isinstance(exc, asyncpg.PostgresError) and not is_db_outage(exc):
            raise exc
        # Only the type: a database message can quote the question.
        logger.warning("Response cache %s failed: %s", action, type(exc).__name__)
