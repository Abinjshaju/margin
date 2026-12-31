"""Read a job's progress."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from margin.api.auth import CurrentEngine, Reader
from margin.api.schemas import JobOut
from margin.errors import NotFound
from margin.storage import job_views

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobOut)
async def get_job(job_id: UUID, principal: Reader, engine: CurrentEngine) -> JobOut:
    record = await job_views.get(engine.pool, principal.scope, job_id)
    if record is None:
        raise NotFound("Job not found")
    return JobOut.of(record)
