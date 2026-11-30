"""External ticketing connections (docs/18 D: Zendesk), OAuth state, webhook dedupe and
approved writes.

Credentials are stored only as AES-GCM ciphertext (``app.core.crypto``) whose keys are external
secrets; nothing in these tables is ever returned to a browser.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import ConnectionStatus, IntegrationWriteStatus
from app.db.base import Base, check_in, created_at_column, uuid_pk


class IntegrationConnection(Base):
    __tablename__ = "integration_connections"
    __table_args__ = (
        UniqueConstraint("tenant_id", "id", name="uq_integration_connections_tenant_id_id"),
        CheckConstraint("provider IN ('zendesk')", name="provider"),
        CheckConstraint(check_in("status", ConnectionStatus), name="status"),
        CheckConstraint(
            "status <> 'disconnected' OR (access_token_enc IS NULL AND refresh_token_enc IS NULL)",
            name="disconnected_has_no_credentials",
        ),
        # one live connection per provider per organization
        Index(
            "uq_integration_connections_live",
            "tenant_id",
            "provider",
            unique=True,
            postgresql_where=text("status <> 'disconnected'"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    provider: Mapped[str] = mapped_column(String(20), nullable=False)
    subdomain: Mapped[str] = mapped_column(String(63), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    scopes: Mapped[str] = mapped_column(String(300), nullable=False, server_default="")
    access_token_enc: Mapped[str | None] = mapped_column(Text)
    refresh_token_enc: Mapped[str | None] = mapped_column(Text)
    token_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    webhook_secret_enc: Mapped[str | None] = mapped_column(Text)
    #: Incremental-export checkpoint (opaque provider cursor), committed with each synced page.
    sync_cursor: Mapped[str | None] = mapped_column(Text)
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_sync_status: Mapped[str | None] = mapped_column(String(20))
    last_error_code: Mapped[str | None] = mapped_column(String(80))
    last_error_message: Mapped[str | None] = mapped_column(Text)
    tickets_synced: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    connected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    disconnected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class OAuthState(Base):
    """Single-use, expiring OAuth ``state`` bound to one organization and one account."""

    __tablename__ = "oauth_states"

    state_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    user_account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("user_accounts.id"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(20), nullable=False)
    subdomain: Mapped[str] = mapped_column(String(63), nullable=False)
    #: PKCE verifier, encrypted like any other credential.
    code_verifier_enc: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = created_at_column()
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class WebhookDelivery(Base):
    """Every accepted webhook invocation id, so a redelivery or replay is a no-op."""

    __tablename__ = "webhook_deliveries"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "connection_id"],
            ["integration_connections.tenant_id", "integration_connections.id"],
            name="fk_webhook_deliveries_tenant_connection",
        ),
        UniqueConstraint("connection_id", "delivery_id", name="uq_webhook_deliveries_delivery"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    connection_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    delivery_id: Mapped[str] = mapped_column(String(200), nullable=False)
    received_at: Mapped[datetime] = created_at_column()


class IntegrationWrite(Base):
    """An approved write to the provider (D-3: one internal note per run). The unique constraints
    make concurrent approvals collapse onto one row, so the provider is called at most once."""

    __tablename__ = "integration_writes"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "connection_id"],
            ["integration_connections.tenant_id", "integration_connections.id"],
            name="fk_integration_writes_tenant_connection",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "run_id"],
            ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_integration_writes_tenant_run",
        ),
        UniqueConstraint("tenant_id", "run_id", "kind", name="uq_integration_writes_run_kind"),
        UniqueConstraint("tenant_id", "idempotency_key", name="uq_integration_writes_key"),
        CheckConstraint("kind IN ('zendesk_internal_note')", name="kind"),
        CheckConstraint(check_in("status", IntegrationWriteStatus), name="status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    connection_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    external_ticket_id: Mapped[str] = mapped_column(String(100), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    requested_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    error_code: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = created_at_column()
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
