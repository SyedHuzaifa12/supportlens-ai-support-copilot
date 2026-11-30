"""Ticket access (tenant-scoped)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import desc, func
from sqlalchemy.orm import joinedload

from app.core.enums import TicketStatus
from app.db.models import Ticket
from app.db.repositories.base import TenantScopedRepository


class TicketRepository(TenantScopedRepository[Ticket]):
    model = Ticket
    customer_key = "customer_id"

    def get_with_customer(self, ticket_id: uuid.UUID) -> Ticket | None:
        stmt = self._select().where(Ticket.id == ticket_id).options(joinedload(Ticket.customer))
        return self.session.execute(stmt).scalar_one_or_none()

    def get_by_ref(self, ticket_ref: str) -> Ticket | None:
        stmt = self._select().where(Ticket.ticket_ref == ticket_ref)
        return self.session.execute(stmt).scalar_one_or_none()

    def list_with_customer(
        self, *, status: TicketStatus | None = None, limit: int = 50, offset: int = 0
    ) -> Sequence[Ticket]:
        """Newest first; ties broken by ``ticket_ref`` so pagination is deterministic."""
        stmt = self._select().options(joinedload(Ticket.customer))
        if status is not None:
            stmt = stmt.where(Ticket.status == status.value)
        stmt = stmt.order_by(desc(Ticket.created_at), Ticket.ticket_ref).limit(limit).offset(offset)
        return self.session.execute(stmt).scalars().unique().all()

    def list_related(
        self,
        *,
        customer_id: uuid.UUID,
        integration_key: str | None,
        exclude_ticket_id: uuid.UUID | None = None,
        limit: int = 5,
    ) -> Sequence[Ticket]:
        """Earlier tickets of the same customer (optionally the same integration)."""
        stmt = self._select().where(Ticket.customer_id == customer_id)
        if integration_key is not None:
            stmt = stmt.where(Ticket.integration_key == integration_key)
        if exclude_ticket_id is not None:
            stmt = stmt.where(Ticket.id != exclude_ticket_id)
        stmt = stmt.order_by(desc(Ticket.created_at), Ticket.ticket_ref).limit(limit)
        return self.session.execute(stmt).scalars().all()

    def get_by_external(self, source: str, external_id: str) -> Ticket | None:
        stmt = self._select().where(Ticket.source == source, Ticket.external_id == external_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def count(self) -> int:
        stmt = self._select(func.count())
        return int(self.session.execute(stmt).scalar_one())
