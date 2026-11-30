"""Ticket queries for the inbox and detail screens.

All data access is through tenant-scoped repositories built from the server-resolved
``RequestContext``; this class has no way to read another tenant's rows.
"""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from app.core.enums import TicketStatus
from app.core.exceptions import TicketNotFoundError
from app.core.security import RequestContext
from app.db.repositories import (
    IntegrationRepository,
    SyncEventRepository,
    TicketRepository,
)
from app.schemas.tickets import (
    ConnectorSummary,
    CustomerSummary,
    SyncEventSummary,
    TicketDetail,
    TicketList,
    TicketSummary,
)

RECENT_EVENTS_IN_DETAIL = 5


class TicketService:
    def __init__(self, session: Session, ctx: RequestContext) -> None:
        self._ctx = ctx
        self._tickets = TicketRepository(session, ctx.tenant_id)
        self._integrations = IntegrationRepository(session, ctx.tenant_id)
        self._events = SyncEventRepository(session, ctx.tenant_id)

    def list_tickets(
        self, *, status: TicketStatus | None = None, limit: int = 50, offset: int = 0
    ) -> TicketList:
        rows = self._tickets.list_with_customer(status=status, limit=limit, offset=offset)
        items = [
            TicketSummary(
                id=t.id,
                ticket_ref=t.ticket_ref,
                subject=t.subject,
                customer_name=t.customer.name,
                customer_ref=t.customer.external_ref,
                integration_key=t.integration_key,
                priority=t.priority,
                status=t.status,
                created_at=t.created_at,
            )
            for t in rows
        ]
        return TicketList(items=items, limit=limit, offset=offset)

    def get_ticket_detail(self, ticket_id: uuid.UUID) -> TicketDetail:
        """Ticket + safe customer summary. A ticket of another tenant is reported as not found."""
        ticket = self._tickets.get_with_customer(ticket_id)
        if ticket is None:
            raise TicketNotFoundError()

        connectors = self._integrations.list_for_customer(ticket.customer_id)
        events = (
            self._events.recent_for_integration(
                customer_id=ticket.customer_id,
                integration_key=ticket.integration_key,
                limit=RECENT_EVENTS_IN_DETAIL,
            )
            if ticket.integration_key
            else []
        )
        return TicketDetail(
            id=ticket.id,
            ticket_ref=ticket.ticket_ref,
            subject=ticket.subject,
            message=ticket.message,
            integration_key=ticket.integration_key,
            priority=ticket.priority,
            status=ticket.status,
            created_at=ticket.created_at,
            customer=CustomerSummary.model_validate(ticket.customer),
            connectors=[ConnectorSummary.model_validate(c) for c in connectors],
            recent_sync_events=[SyncEventSummary.model_validate(e) for e in events],
            source=ticket.source,
        )
