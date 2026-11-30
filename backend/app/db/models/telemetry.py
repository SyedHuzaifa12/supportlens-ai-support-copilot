"""Operational evidence: sync events, application logs and release events."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import LogSeverity, SyncOutcome
from app.db.base import Base, check_in, uuid_pk


class SyncEvent(Base):
    __tablename__ = "sync_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "customer_id", "integration_id"],
            ["integrations.tenant_id", "integrations.customer_id", "integrations.id"],
            name="fk_sync_events_tenant_customer_integration",
        ),
        CheckConstraint(check_in("outcome", SyncOutcome), name="outcome"),
        Index("ix_sync_events_lookup", "tenant_id", "integration_id", text("occurred_at DESC")),
        # Day 4: a simulated retry is recorded at most once per approved action, enforced by the
        # database so a duplicate approval can never append a second event.
        Index(
            "uq_sync_events_retry_scheduled_action",
            text("(metadata ->> 'action_id')"),
            unique=True,
            postgresql_where=text("event_type = 'retry_scheduled'"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    customer_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    integration_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    outcome: Mapped[str] = mapped_column(String(30), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(80))
    message: Mapped[str | None] = mapped_column(Text)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # `metadata` is reserved on declarative classes, hence the attribute alias.
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )


class ApplicationLog(Base):
    __tablename__ = "application_logs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "customer_id"],
            ["customers.tenant_id", "customers.id"],
            name="fk_application_logs_tenant_customer",
        ),
        CheckConstraint(check_in("severity", LogSeverity), name="severity"),
        Index(
            "ix_application_logs_lookup",
            "tenant_id",
            "customer_id",
            "integration_key",
            text("occurred_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    customer_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    integration_key: Mapped[str | None] = mapped_column(String(80))
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(80))
    message: Mapped[str] = mapped_column(Text, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )


class ReleaseEvent(Base):
    """Product-level release/incident notes. Global by design (no tenant column).

    The spec allows ``visibility`` to be tenant-specific "if needed"; the MVP only needs
    global release events, so the CHECK constraint pins it to ``global`` until a tenant
    column and policy are introduced deliberately.
    """

    __tablename__ = "release_events"
    __table_args__ = (
        CheckConstraint("visibility = 'global'", name="visibility_global_only"),
        Index("ix_release_events_lookup", "integration_key", text("occurred_at DESC")),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    integration_key: Mapped[str] = mapped_column(String(80), nullable=False)
    product_version: Mapped[str | None] = mapped_column(String(50))
    release_name: Mapped[str | None] = mapped_column(String(150))
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    visibility: Mapped[str] = mapped_column(
        String(20), nullable=False, default="global", server_default="global"
    )
