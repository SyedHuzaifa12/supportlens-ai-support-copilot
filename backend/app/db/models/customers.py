"""Customers and their integrations (connectors)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    String,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import CustomerStatus, IntegrationStatus
from app.db.base import Base, check_in, created_at_column, uuid_pk


class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (
        # (tenant_id, id) is the target of composite FKs from child tables, so the database
        # itself refuses a child row whose tenant differs from its parent's.
        UniqueConstraint("tenant_id", "id", name="uq_customers_tenant_id_id"),
        UniqueConstraint("tenant_id", "external_ref", name="uq_customers_tenant_external_ref"),
        CheckConstraint(check_in("status", CustomerStatus), name="status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    external_ref: Mapped[str] = mapped_column(String(100), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    plan: Mapped[str] = mapped_column(String(50), nullable=False)
    product_version: Mapped[str | None] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = created_at_column()


class Integration(Base):
    __tablename__ = "integrations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "customer_id"],
            ["customers.tenant_id", "customers.id"],
            name="fk_integrations_tenant_customer",
        ),
        UniqueConstraint(
            "tenant_id", "customer_id", "integration_key", name="uq_integrations_customer_key"
        ),
        # Target for events: an event's customer must be the integration's own customer.
        UniqueConstraint(
            "tenant_id", "customer_id", "id", name="uq_integrations_tenant_customer_id"
        ),
        CheckConstraint(check_in("status", IntegrationStatus), name="status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    integration_key: Mapped[str] = mapped_column(String(80), nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    last_success_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Safe synthetic metadata only. Never store credentials, tokens or secrets here.
    config_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
