"""Scope types that carry library, access, and optional document filters."""

from dataclasses import dataclass
from uuid import UUID

from margin.access import SHARED_GROUP


@dataclass(frozen=True)
class LibraryScope:
    library_id: UUID
    access: tuple[str, ...] = (SHARED_GROUP,)


@dataclass(frozen=True)
class Principal:
    scope: LibraryScope
    key_id: UUID
    can_write: bool


@dataclass(frozen=True)
class SearchScope:
    library: LibraryScope
    document_ids: tuple[UUID, ...] | None = None

    def __post_init__(self) -> None:
        if self.document_ids is not None and len(self.document_ids) == 0:
            raise ValueError("document_ids cannot be empty; use None for the whole library")
