"""Usage metering (docs/18 F-1) and the shared rate-limit counters (F-3)."""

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
    Integer,
    String,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import TokenSource, UsageKind
from app.db.base import Base, check_in, created_at_column, uuid_pk


class UsageRecord(Base):
    """Append-only (database trigger). Token counts are exactly what the provider reported; when it
    reported nothing the counts are NULL and ``token_source`` says so - nothing is estimated."""

    __tablename__ = "usage_records"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "run_id"],
            ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_usage_records_tenant_run",
        ),
        CheckConstraint(check_in("kind", UsageKind), name="kind"),
        CheckConstraint(check_in("token_source", TokenSource), name="token_source"),
        CheckConstraint(
            "quantity >= 0 AND (input_tokens IS NULL OR input_tokens >= 0)"
            " AND (output_tokens IS NULL OR output_tokens >= 0)",
            name="non_negative",
        ),
        CheckConstraint(
            "token_source = 'provider_reported'"
            " OR (input_tokens IS NULL AND output_tokens IS NULL)",
            name="tokens_only_when_reported",
        ),
        Index("ix_usage_records_tenant_created", "tenant_id", text("created_at DESC")),
        Index("ix_usage_records_created", "created_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    token_source: Mapped[str] = mapped_column(String(30), nullable=False)
    provider: Mapped[str | None] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(120))
    run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    job_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    user_account_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = created_at_column()


class RateLimitCounter(Base):
    """Fixed-window counters shared by every API instance (``INSERT .. ON CONFLICT``)."""

    __tablename__ = "rate_limit_counters"

    bucket_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, nullable=False)
