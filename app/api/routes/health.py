"""Liveness and readiness endpoints (unauthenticated, no tenant data)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status

from app.schemas.health import HealthResponse, ReadinessResponse
from app.services.health_service import ReadinessService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
def health() -> HealthResponse:
    """Process is up. Intentionally does not touch the database."""
    return HealthResponse()


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe (database, pgvector, migrations)",
    responses={503: {"model": ReadinessResponse}},
)
def ready(request: Request, response: Response) -> ReadinessResponse:
    report = ReadinessService(request.app.state.engine, request.app.state.settings).check()
    if report.status != "ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report
