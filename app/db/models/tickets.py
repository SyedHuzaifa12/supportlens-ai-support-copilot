"""Support tickets."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.enums import TicketPriority, TicketStatus
from app.db.base import Base, check_in, uuid_pk
from app.db.models.customers import Customer


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "customer_id"],
            ["customers.tenant_id", "customers.id"],
            name="fk_tickets_tenant_customer",
        ),
        UniqueConstraint("tenant_id", "id", name="uq_tickets_tenant_id_id"),
        UniqueConstraint("tenant_id", "ticket_ref", name="uq_tickets_tenant_ticket_ref"),
        CheckConstraint(check_in("priority", TicketPriority), name="priority"),
        CheckConstraint(check_in("status", TicketStatus), name="status"),
        Index("ix_tickets_inbox", "tenant_id", "status", text("created_at DESC")),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    ticket_ref: Mapped[str] = mapped_column(String(40), nullable=False)
    subject: Mapped[str] = mapped_column(String(250), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    integration_key: Mapped[str | None] = mapped_column(String(80))
    priority: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # `lazy="raise"`: relationships must be loaded explicitly (joinedload) in repositories,
    # so an accidental N+1 or an un-scoped implicit load fails loudly instead of silently.
    customer: Mapped[Customer] = relationship(
        Customer,
        lazy="raise",
        viewonly=True,
        primaryjoin="and_(Ticket.tenant_id == Customer.tenant_id, "
        "Ticket.customer_id == Customer.id)",
        foreign_keys="[Ticket.tenant_id, Ticket.customer_id]",
    )
