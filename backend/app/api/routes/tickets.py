"""Ticket inbox and detail endpoints. Thin: validate input, delegate to the service."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.api.dependencies import TicketServiceDep
from app.core.enums import TicketStatus
from app.schemas.common import ErrorResponse
from app.schemas.tickets import TicketDetail, TicketList

router = APIRouter(prefix="/api/v1/tickets", tags=["tickets"])

_AUTH_ERRORS: dict[int | str, dict[str, Any]] = {401: {"model": ErrorResponse}}


@router.get("", response_model=TicketList, responses=_AUTH_ERRORS, summary="List tickets")
def list_tickets(
    service: TicketServiceDep,
    status: Annotated[TicketStatus | None, Query(description="Filter by ticket status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TicketList:
    """Tickets of the caller's tenant, newest first. The tenant is never a request parameter."""
    return service.list_tickets(status=status, limit=limit, offset=offset)


@router.get(
    "/{ticket_id}",
    response_model=TicketDetail,
    responses={**_AUTH_ERRORS, 404: {"model": ErrorResponse}},
    summary="Ticket detail with safe customer summary",
)
def get_ticket(ticket_id: uuid.UUID, service: TicketServiceDep) -> TicketDetail:
    """A ticket owned by another tenant is indistinguishable from a missing one (404)."""
    return service.get_ticket_detail(ticket_id)
