"""Support tickets."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.enums import MessageAuthor, TicketPriority, TicketSource, TicketStatus
from app.db.base import Base, check_in, created_at_column, uuid_pk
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
        CheckConstraint(check_in("source", TicketSource), name="source"),
        Index("ix_tickets_inbox", "tenant_id", "status", text("created_at DESC")),
        # Phase 5: an imported/synced ticket is keyed by (tenant, source, provider id) - re-syncs
        # update it instead of creating a duplicate.
        Index(
            "uq_tickets_tenant_source_external",
            "tenant_id",
            "source",
            "external_id",
            unique=True,
            postgresql_where=text("external_id IS NOT NULL"),
        ),
        ForeignKeyConstraint(
            ["tenant_id", "connection_id"],
            ["integration_connections.tenant_id", "integration_connections.id"],
            name="fk_tickets_tenant_connection",
        ),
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
    # --- Phase 5 (migration 0004) -----------------------------------------------------------
    source: Mapped[str] = mapped_column(
        String(20), nullable=False, default=TicketSource.SEED.value, server_default="seed"
    )
    external_id: Mapped[str | None] = mapped_column(String(100))
    connection_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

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


class TicketMessage(Base):
    """One message of a ticket's conversation (customer, agent or system), tenant-owned."""

    __tablename__ = "ticket_messages"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "ticket_id"],
            ["tickets.tenant_id", "tickets.id"],
            name="fk_ticket_messages_tenant_ticket",
            ondelete="CASCADE",
        ),
        CheckConstraint(check_in("author_type", MessageAuthor), name="author_type"),
        Index("ix_ticket_messages_ticket", "tenant_id", "ticket_id", "created_at"),
        Index(
            "uq_ticket_messages_external",
            "tenant_id",
            "ticket_id",
            "external_id",
            unique=True,
            postgresql_where=text("external_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    ticket_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    author_type: Mapped[str] = mapped_column(String(20), nullable=False)
    author_name: Mapped[str | None] = mapped_column(String(150))
    body: Mapped[str] = mapped_column(Text, nullable=False)
    #: Internal (agent-only) note, e.g. a Zendesk private comment.
    is_internal: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    external_id: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = created_at_column()
