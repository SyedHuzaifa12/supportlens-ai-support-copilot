"""Customer-owned customers, tickets (manual + CSV) and ticket conversations (docs/18 C-1)."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool

from app.api.body import read_limited_body
from app.api.dependencies import TicketManagementDep
from app.schemas.common import ErrorResponse
from app.schemas.saas import (
    CreateCustomerRequest,
    CreateMessageRequest,
    CreateTicketRequest,
    CustomerListResponse,
    CustomerView,
    ImportResult,
    TicketCreatedResponse,
    TicketMessagesResponse,
    TicketMessageView,
    UpdateTicketRequest,
)
from app.services.ticket_management_service import MAX_IMPORT_BYTES

router = APIRouter(prefix="/api/v1", tags=["workspace"])
_ERR: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
}


@router.get("/customers", response_model=CustomerListResponse, responses=_ERR, summary="Customers")
def list_customers(
    service: TicketManagementDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> CustomerListResponse:
    return service.list_customers(limit, offset)


@router.post(
    "/customers",
    response_model=CustomerView,
    status_code=201,
    responses=_ERR,
    summary="Create a customer",
)
def create_customer(body: CreateCustomerRequest, service: TicketManagementDep) -> CustomerView:
    return service.create_customer(body)


@router.post(
    "/tickets",
    response_model=TicketCreatedResponse,
    status_code=201,
    responses=_ERR,
    summary="Create a ticket",
)
def create_ticket(body: CreateTicketRequest, service: TicketManagementDep) -> TicketCreatedResponse:
    return service.create_ticket(body)


@router.post(
    "/tickets/import",
    response_model=ImportResult,
    responses=_ERR,
    summary="Import tickets from CSV (text/csv body; all-or-nothing)",
)
async def import_tickets(request: Request, service: TicketManagementDep) -> ImportResult:
    data = await read_limited_body(request, MAX_IMPORT_BYTES)
    return await run_in_threadpool(service.import_csv, data)


@router.patch(
    "/tickets/{ticket_id}",
    response_model=TicketCreatedResponse,
    responses=_ERR,
    summary="Change a ticket's status or priority",
)
def update_ticket(
    ticket_id: uuid.UUID, body: UpdateTicketRequest, service: TicketManagementDep
) -> TicketCreatedResponse:
    return service.update_ticket(ticket_id, body)


@router.delete(
    "/tickets/{ticket_id}",
    status_code=204,
    responses=_ERR,
    summary="Delete a ticket without analysis history",
)
def delete_ticket(ticket_id: uuid.UUID, service: TicketManagementDep) -> Response:
    service.delete_ticket(ticket_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/tickets/{ticket_id}/messages",
    response_model=TicketMessagesResponse,
    responses=_ERR,
    summary="A ticket's conversation",
)
def list_messages(ticket_id: uuid.UUID, service: TicketManagementDep) -> TicketMessagesResponse:
    return service.list_messages(ticket_id)


@router.post(
    "/tickets/{ticket_id}/messages",
    response_model=TicketMessageView,
    status_code=201,
    responses=_ERR,
    summary="Add a message to a ticket's conversation",
)
def add_message(
    ticket_id: uuid.UUID, body: CreateMessageRequest, service: TicketManagementDep
) -> TicketMessageView:
    return service.add_message(ticket_id, body)
