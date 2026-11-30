"""Background job status, cancellation and real run progress (docs/18 E-1, E-3)."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.api.dependencies import AnalysisServiceDep, JobServiceDep
from app.schemas.common import ErrorResponse
from app.schemas.saas import JobListResponse, JobView, RunEventsResponse, RunEventView

router = APIRouter(prefix="/api/v1", tags=["jobs"])
_ERR: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
}


@router.get("/jobs", response_model=JobListResponse, responses=_ERR, summary="Recent jobs")
def list_jobs(
    service: JobServiceDep,
    kind: Annotated[str | None, Query(pattern=r"^[a-z_]{1,30}$")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> JobListResponse:
    return service.list(kind=kind, limit=limit)


@router.get("/jobs/{job_id}", response_model=JobView, responses=_ERR, summary="Job status")
def get_job(job_id: uuid.UUID, service: JobServiceDep) -> JobView:
    return service.get(job_id)


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=JobView,
    responses=_ERR,
    summary="Cancel a queued job, or request cancellation of a running one",
)
def cancel_job(job_id: uuid.UUID, service: JobServiceDep) -> JobView:
    return service.cancel(job_id)


@router.get(
    "/runs/{run_id}/events",
    response_model=RunEventsResponse,
    responses=_ERR,
    summary="Nodes the run has actually finished (persisted progress)",
)
def run_events(run_id: uuid.UUID, service: AnalysisServiceDep) -> RunEventsResponse:
    events = service.run_events(run_id)
    return RunEventsResponse(
        run_id=run_id,
        events=[
            RunEventView(
                attempt=e.attempt,
                seq=e.seq,
                node=e.node,
                status=e.status,
                duration_ms=e.duration_ms,
                created_at=e.created_at,
            )
            for e in events
        ],
    )
