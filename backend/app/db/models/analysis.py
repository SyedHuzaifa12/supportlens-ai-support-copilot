"""Analysis runs, proposed actions and the audit log."""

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
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import ActionType, ApprovalStatus, RiskLevel, RunStatus
from app.db.base import Base, check_in, created_at_column, uuid_pk


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "ticket_id"],
            ["tickets.tenant_id", "tickets.id"],
            name="fk_analysis_runs_tenant_ticket",
        ),
        UniqueConstraint("tenant_id", "id", name="uq_analysis_runs_tenant_id_id"),
        CheckConstraint(check_in("status", RunStatus), name="status"),
        Index("ix_analysis_runs_ticket", "tenant_id", "ticket_id", text("created_at DESC")),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    requested_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    issue_category: Mapped[str | None] = mapped_column(String(80))
    input_snapshot: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(80))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = created_at_column()


class ProposedAction(Base):
    __tablename__ = "proposed_actions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "analysis_run_id"],
            ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_proposed_actions_tenant_run",
        ),
        UniqueConstraint("tenant_id", "id", name="uq_proposed_actions_tenant_id_id"),
        UniqueConstraint("idempotency_key", name="uq_proposed_actions_idempotency_key"),
        # Defence in depth behind the application allowlist: the table cannot even hold an
        # action type that is not on the allowlist.
        CheckConstraint(check_in("action_type", ActionType), name="action_type_allowlisted"),
        CheckConstraint(check_in("risk_level", RiskLevel), name="risk_level"),
        CheckConstraint(check_in("approval_status", ApprovalStatus), name="approval_status"),
        CheckConstraint("decision IS NULL OR decision IN ('approve', 'reject')", name="decision"),
        # The state machine is enforced by the database, not only by the service: an action is
        # pending with no decision, rejected by a "reject", or approved/executed/failed by an
        # "approve"; and every decision records who made it and when. (``IS NOT NULL`` is
        # explicit because a CHECK that evaluates to NULL passes.)
        CheckConstraint(
            "(approval_status = 'pending' AND decision IS NULL)"
            " OR (approval_status = 'rejected' AND decision IS NOT NULL AND decision = 'reject')"
            " OR (approval_status IN ('approved', 'executed', 'failed')"
            " AND decision IS NOT NULL AND decision = 'approve')",
            name="decision_matches_status",
        ),
        CheckConstraint(
            "(decision IS NULL) = (decided_by IS NULL)"
            " AND (decision IS NULL) = (decided_at IS NULL)",
            name="decision_has_actor_and_time",
        ),
        CheckConstraint(
            "executed_at IS NULL OR approval_status IN ('executed', 'failed')",
            name="executed_at_only_after_execution",
        ),
        Index("ix_proposed_actions_run", "tenant_id", "analysis_run_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    analysis_run_id: Mapped[uuid.UUID] = mapped_column(Uuid, nullable=False)
    action_type: Mapped[str] = mapped_column(String(80), nullable=False)
    parameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    approval_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default=ApprovalStatus.PENDING.value, server_default="pending"
    )
    idempotency_key: Mapped[str] = mapped_column(String(150), nullable=False)
    created_at: Mapped[datetime] = created_at_column()
    # --- Day 4: verification snapshot, the human decision and the simulated execution ---------
    #: Grounding-verification outcome for this action (disposition, passed checks, evidence IDs).
    verification: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    decision: Mapped[str | None] = mapped_column(String(10))
    decided_by: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Reviewer's reason, masked and bounded before it is stored.
    decision_reason: Mapped[str | None] = mapped_column(Text)
    #: Client-supplied key of the request that decided this action (scoped to this action).
    decision_idempotency_key: Mapped[str | None] = mapped_column(String(120))
    executed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    #: Safe summary of the simulated effect (never a raw record or a secret).
    execution_result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class AuditEvent(Base):
    """Append-only. UPDATE, DELETE and TRUNCATE are rejected by database triggers."""

    __tablename__ = "audit_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "analysis_run_id"],
            ["analysis_runs.tenant_id", "analysis_runs.id"],
            name="fk_audit_events_tenant_run",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "action_id"],
            ["proposed_actions.tenant_id", "proposed_actions.id"],
            name="fk_audit_events_tenant_action",
        ),
        Index("ix_audit_events_run", "tenant_id", "analysis_run_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("tenants.id"), nullable=False, index=True
    )
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user_accounts.id"))
    analysis_run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    action_id: Mapped[uuid.UUID | None] = mapped_column(Uuid)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    event_payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = created_at_column()
