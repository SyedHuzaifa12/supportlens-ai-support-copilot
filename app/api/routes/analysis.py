"""Analysis endpoints: start/return a run for a ticket, and read a run.

Both are tenant-scoped through the server-resolved identity. The request body carries only
``force_refresh``; a ``tenant_id``, ``role`` or ``approved`` field is a 422, not ignored.

``POST .../analyse`` executes **synchronously** for the MVP and returns the run resource in its
final status (``COMPLETED_*`` or ``FAILED_*``); see :mod:`app.services.analysis_service`.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter

from app.api.dependencies import AnalysisServiceDep
from app.schemas.analysis import AnalyseRequest, AnalyseResponse, AnalysisRunResponse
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
        409: {"model": ErrorResponse, "description": "ANALYSIS_IN_PROGRESS"},
        503: {"model": ErrorResponse, "description": "LLM_NOT_CONFIGURED"},
    },
    summary="Analyse a ticket (synchronous)",
)
def analyse_ticket(
    ticket_id: uuid.UUID, service: AnalysisServiceDep, body: AnalyseRequest | None = None
) -> AnalyseResponse:
    """Run the evidence-grounded workflow for a ticket of the caller's tenant.

    A ticket of another tenant is a 404. With no usable Groq key/model the response is a clear
    ``503 LLM_NOT_CONFIGURED``; there is no mocked fallback.
    """
    request = body or AnalyseRequest()
    return service.analyse(ticket_id, force_refresh=request.force_refresh)


@router.get(
    "/runs/{run_id}",
    response_model=AnalysisRunResponse,
    responses=_ERRORS,
    summary="Get an analysis run",
)
def get_run(run_id: uuid.UUID, service: AnalysisServiceDep) -> AnalysisRunResponse:
    """A run of another tenant is indistinguishable from a missing one (404)."""
    return service.get_run(run_id)
