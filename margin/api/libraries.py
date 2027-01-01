"""Say which library a key opens."""

from __future__ import annotations

from fastapi import APIRouter

from margin.api.auth import CurrentEngine, Reader
from margin.api.schemas import LibraryOut
from margin.errors import NotFound
from margin.storage import libraries

router = APIRouter(prefix="/v1/library", tags=["library"])


@router.get("", response_model=LibraryOut)
async def get_library(principal: Reader, engine: CurrentEngine) -> LibraryOut:
    record = await libraries.get(engine.pool, principal.scope.library_id)
    if record is None:
        raise NotFound("Library not found")
    return LibraryOut(
        id=record.library_id,
        name=record.name,
        can_write=principal.can_write,
        access=list(principal.scope.access),
    )
