"""Persistent background jobs (docs/18 E-1), real progress events (E-3) and worker heartbeats."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import JobKind, JobStatus
from app.db.base import Base, check_in, created_at_column, uuid_pk


class BackgroundJob(Base):
    """One unit of asynchronous work, claimed by a worker with ``FOR UPDATE SKIP LOCKED``.

    Fencing: a worker may only finish a job it still holds (``status='running'`` and its own
    ``locked_by`` and ``attempts``), so a job recovered from a crashed worker can never be completed
    twice.
    """

    __tablename__ = "background_jobs"
    __table_args__ = (
        UniqueConstraint("tenant_id", "id", name="uq_background_jobs_tenant_id_id"),
        CheckConstraint(check_in("kind", JobKind), name="kind"),
        CheckConstraint(check_in("status", JobStatus), name="status"),
        CheckConstraint("attempts >= 0 AND max_attempts >= 1", name="attempt_bounds"),
        CheckConstraint(
            "kind <> 'analysis' OR (ticket_id IS NOT NULL AND run_id IS NOT NULL)",
            name="analysis_has_ticket_and_run",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "ticket_id"],
            ["tickets.tenant_id", "tickets.id"],
            name="fk_background_jobs_tenant_ticket",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "run_id"],
            ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_background_jobs_tenant_run",
        ),
        # duplicate client submissions with the same key resolve to the same job
        Index(
            "uq_background_jobs_idempotency",
            "tenant_id",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
        # at most one live analysis job per ticket ("duplicate clicks -> one job")
        Index(
            "uq_background_jobs_active_analysis",
            "tenant_id",
            "ticket_id",
            unique=True,
            postgresql_where=text("kind = 'analysis' AND status IN ('queued', 'running')"),
        ),
        Index(
            "ix_background_jobs_claim",
            "run_after",
            "created_at",
            postgresql_where=text("status = 'queued'"),
        ),
        Index("ix_background_jobs_tenant_created", "tenant_id", text("created_at DESC")),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    ticket_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    #: For ingestion jobs (no FK: a deleted document simply makes the job a no-op).
    document_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    #: For sync jobs (no FK, same reason).
    connection_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    requested_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    idempotency_key: Mapped[str | None] = mapped_column(String(120))
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    run_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    locked_by: Mapped[str | None] = mapped_column(String(100))
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error_code: Mapped[str | None] = mapped_column(String(80))
    #: Short, sanitised message (never ticket text, document content or provider bodies).
    last_error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at_column()
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class RunEvent(Base):
    """A graph node finished (written by the node wrapper, never synthesised)."""

    __tablename__ = "run_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "run_id"],
            ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_run_events_tenant_run",
        ),
        CheckConstraint("seq >= 0", name="seq_non_negative"),
        UniqueConstraint("run_id", "attempt", "seq", name="uq_run_events_run_attempt_seq"),
        Index("ix_run_events_run", "tenant_id", "run_id", "attempt", "seq"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("tenants.id"), nullable=False)
    run_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    node: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = created_at_column()


class WorkerHeartbeat(Base):
    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    jobs_processed: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
