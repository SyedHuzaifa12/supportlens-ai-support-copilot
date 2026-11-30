"""Analysis endpoints: start/return a run for a ticket, list a ticket's runs, and read a run.

All are tenant-scoped through the server-resolved identity. The request body carries only
``force_refresh``; a ``tenant_id``, ``role`` or ``approved`` field is a 422, not ignored.

``POST .../analyse`` executes **synchronously** for the MVP and returns the run resource in its
final status (``COMPLETED_*`` or ``FAILED_*``); see :mod:`app.services.analysis_service`.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Response, status

from app.api.dependencies import AnalysisServiceDep
from app.api.routes.actions import resolve_idempotency_key
from app.schemas.analysis import (
    AnalyseRequest,
    AnalyseResponse,
    AnalysisRunResponse,
    TicketRunsResponse,
)
from app.schemas.common import ErrorResponse

router = APIRouter(prefix="/api/v1", tags=["analysis"])

_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}


@router.post(
    "/tickets/{ticket_id}/analyse",
    response_model=AnalyseResponse,
    responses={
        **_ERRORS,
        202: {"model": AnalyseResponse, "description": "customer workspace: run queued"},
        409: {"model": ErrorResponse, "description": "ANALYSIS_IN_PROGRESS"},
        429: {"model": ErrorResponse, "description": "QUOTA_EXCEEDED / RATE_LIMITED"},
        503: {"model": ErrorResponse, "description": "LLM_NOT_CONFIGURED"},
    },
    summary="Analyse a ticket (demo: synchronous; customer workspace: queued, 202)",
)
def analyse_ticket(
    ticket_id: uuid.UUID,
    service: AnalysisServiceDep,
    response: Response,
    body: AnalyseRequest | None = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> AnalyseResponse:
    """Run the evidence-grounded workflow for a ticket of the caller's tenant.

    A ticket of another tenant is a 404. With no usable Groq key/model the response is a clear
    ``503 LLM_NOT_CONFIGURED``; there is no mocked fallback. In a customer workspace the run is
    queued for the worker and the answer is ``202`` with ``run_id`` + ``job_id``; an
    ``Idempotency-Key`` makes duplicate submissions return the same job.
    """
    if idempotency_key is not None:
        idempotency_key = resolve_idempotency_key(None, idempotency_key)
    request = body or AnalyseRequest()
    result = service.analyse(
        ticket_id, force_refresh=request.force_refresh, idempotency_key=idempotency_key
    )
    if result.queued and not result.reused:
        response.status_code = status.HTTP_202_ACCEPTED
    return result


@router.get(
    "/tickets/{ticket_id}/runs",
    response_model=TicketRunsResponse,
    responses=_ERRORS,
    summary="List a ticket's analysis runs (read-only)",
)
def list_ticket_runs(
    ticket_id: uuid.UUID,
    service: AnalysisServiceDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> TicketRunsResponse:
    """The ticket's runs, newest first, as lifecycle summaries (no result documents).

    Read-only: it never starts, reuses or abandons a run, so a client can discover existing runs
    without triggering an analysis. A ticket of another tenant is a 404.
    """
    return service.list_runs(ticket_id, limit=limit)


@router.get(
    "/runs/{run_id}",
    response_model=AnalysisRunResponse,
    responses=_ERRORS,
    summary="Get an analysis run",
)
def get_run(run_id: uuid.UUID, service: AnalysisServiceDep) -> AnalysisRunResponse:
    """A run of another tenant is indistinguishable from a missing one (404)."""
    return service.get_run(run_id)
