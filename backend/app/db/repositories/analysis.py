"""Analysis runs, proposed actions and the append-only audit log (tenant-scoped)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import desc, func, text

from app.core.enums import RunStatus
from app.db.models import AnalysisRun, AuditEvent, ProposedAction
from app.db.repositories.base import TenantScopedRepository

ACTIVE_RUN_STATUSES = (RunStatus.QUEUED.value, RunStatus.RUNNING.value)
COMPLETED_RUN_STATUSES = (
    RunStatus.COMPLETED_AWAITING_REVIEW.value,
    RunStatus.COMPLETED_NEEDS_ESCALATION.value,
)


class AnalysisRunRepository(TenantScopedRepository[AnalysisRun]):
    model = AnalysisRun

    def lock_ticket(self, ticket_id: uuid.UUID) -> None:
        """Serialise run creation for one ticket (released at the end of the transaction)."""
        self.session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": f"analysis:{self.tenant_id}:{ticket_id}"},
        )

    def list_active_for_ticket(self, ticket_id: uuid.UUID) -> Sequence[AnalysisRun]:
        stmt = (
            self._select()
            .where(AnalysisRun.ticket_id == ticket_id, AnalysisRun.status.in_(ACTIVE_RUN_STATUSES))
            .order_by(desc(AnalysisRun.created_at), AnalysisRun.id)
        )
        return self.session.execute(stmt).scalars().all()

    def latest_completed_for_ticket(
        self,
        ticket_id: uuid.UUID,
        *,
        orchestration_key: str | None = None,
        baseline_key: str | None = None,
    ) -> AnalysisRun | None:
        """The newest completed run of the ticket, optionally only one produced by the same
        orchestration configuration. A run stored before the key existed has none and counts as
        ``baseline_key``, so alternating between configurations never hides a still-valid cached
        run."""
        stmt = self._select().where(
            AnalysisRun.ticket_id == ticket_id, AnalysisRun.status.in_(COMPLETED_RUN_STATUSES)
        )
        if orchestration_key is not None:
            stored = AnalysisRun.input_snapshot["orchestration"]["key"].as_string()
            stmt = stmt.where(func.coalesce(stored, baseline_key or "") == orchestration_key)
        stmt = stmt.order_by(desc(AnalysisRun.created_at), AnalysisRun.id).limit(1)
        return self.session.execute(stmt).scalar_one_or_none()

    def abandon_stale(self, ticket_id: uuid.UUID, cutoff: datetime) -> int:
        """Mark active runs created before ``cutoff`` as abandoned (their process must be gone)."""
        stale = [r for r in self.list_active_for_ticket(ticket_id) if r.created_at < cutoff]
        for run in stale:
            run.status = RunStatus.FAILED_RETRYABLE.value
            run.error_code = "RUN_ABANDONED"
            run.completed_at = datetime.now(UTC)
        if stale:
            # Sessions run with autoflush off: flush so the very next "active runs" query in the
            # same transaction no longer sees the abandoned runs as active.
            self.session.flush()
        return len(stale)

    def list_for_ticket(self, ticket_id: uuid.UUID, limit: int = 20) -> Sequence[AnalysisRun]:
        stmt = (
            self._select()
            .where(AnalysisRun.ticket_id == ticket_id)
            .order_by(desc(AnalysisRun.created_at), AnalysisRun.id)
            .limit(limit)
        )
        return self.session.execute(stmt).scalars().all()


class ProposedActionRepository(TenantScopedRepository[ProposedAction]):
    model = ProposedAction

    def list_for_run(self, analysis_run_id: uuid.UUID) -> Sequence[ProposedAction]:
        stmt = (
            self._select()
            .where(ProposedAction.analysis_run_id == analysis_run_id)
            .order_by(ProposedAction.created_at, ProposedAction.id)
        )
        return self.session.execute(stmt).scalars().all()

    def get_by_idempotency_key(self, key: str) -> ProposedAction | None:
        stmt = self._select().where(ProposedAction.idempotency_key == key)
        return self.session.execute(stmt).scalar_one_or_none()

    def get_in_run(
        self, analysis_run_id: uuid.UUID, action_id: uuid.UUID, *, for_update: bool = False
    ) -> ProposedAction | None:
        """An action of *this tenant and this run*. ``for_update`` takes a row lock, which is what
        serialises two reviewers deciding the same action at the same moment."""
        stmt = self._select().where(
            ProposedAction.id == action_id, ProposedAction.analysis_run_id == analysis_run_id
        )
        if for_update:
            stmt = stmt.with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()


class AuditEventRepository(TenantScopedRepository[AuditEvent]):
    """Append-only by design: there is intentionally no update or delete method, and the
    database rejects those operations with triggers as a second line of defence.
    """

    model = AuditEvent

    def append(self, event: AuditEvent) -> AuditEvent:
        return self.add(event)

    def list_for_run(self, analysis_run_id: uuid.UUID) -> Sequence[AuditEvent]:
        stmt = (
            self._select()
            .where(AuditEvent.analysis_run_id == analysis_run_id)
            .order_by(AuditEvent.created_at, AuditEvent.id)
        )
        return self.session.execute(stmt).scalars().all()

    def list_recent(
        self, *, limit: int = 100, before: datetime | None = None
    ) -> Sequence[AuditEvent]:
        """Organization-wide audit history, newest first (membership, content, integrations...)."""
        stmt = self._select()
        if before is not None:
            stmt = stmt.where(AuditEvent.created_at < before)
        stmt = stmt.order_by(desc(AuditEvent.created_at), AuditEvent.id).limit(limit)
        return self.session.execute(stmt).scalars().all()
