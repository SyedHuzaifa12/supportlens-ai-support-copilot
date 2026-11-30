"""Operational evidence access: sync events, application logs, release events."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import ApplicationLog, Integration, ReleaseEvent, SyncEvent
from app.db.repositories.base import TenantScopedRepository


class SyncEventRepository(TenantScopedRepository[SyncEvent]):
    model = SyncEvent
    customer_key = "customer_id"

    def recent_for_integration(
        self,
        *,
        customer_id: uuid.UUID,
        integration_key: str,
        limit: int = 20,
        error_code: str | None = None,
        since: datetime | None = None,
    ) -> Sequence[SyncEvent]:
        """Most recent events first.

        The integration is resolved through a tenant-filtered join, so an ``integration_key``
        from another tenant's customer can never match even if keys coincide. ``error_code`` and
        ``since`` are optional narrowing filters (``None`` leaves the query exactly as it was).
        """
        stmt = (
            self._select()
            .join(
                Integration,
                (Integration.tenant_id == SyncEvent.tenant_id)
                & (Integration.customer_id == SyncEvent.customer_id)
                & (Integration.id == SyncEvent.integration_id),
            )
            .where(
                SyncEvent.customer_id == customer_id,
                Integration.integration_key == integration_key,
                Integration.tenant_id == self.tenant_id,
            )
        )
        if error_code is not None:
            stmt = stmt.where(SyncEvent.error_code == error_code)
        if since is not None:
            stmt = stmt.where(SyncEvent.occurred_at >= since)
        stmt = stmt.order_by(desc(SyncEvent.occurred_at), SyncEvent.id).limit(limit)
        return self.session.execute(stmt).scalars().all()

    def recent_for_customer(
        self, *, customer_id: uuid.UUID, limit: int = 20
    ) -> Sequence[SyncEvent]:
        stmt = (
            self._select()
            .where(SyncEvent.customer_id == customer_id)
            .order_by(desc(SyncEvent.occurred_at), SyncEvent.id)
            .limit(limit)
        )
        return self.session.execute(stmt).scalars().all()


class ApplicationLogRepository(TenantScopedRepository[ApplicationLog]):
    model = ApplicationLog
    customer_key = "customer_id"

    def recent(
        self,
        *,
        customer_id: uuid.UUID,
        integration_key: str | None = None,
        limit: int = 20,
        error_code: str | None = None,
        severity: str | None = None,
        since: datetime | None = None,
    ) -> Sequence[ApplicationLog]:
        stmt = self._select().where(ApplicationLog.customer_id == customer_id)
        if integration_key is not None:
            stmt = stmt.where(ApplicationLog.integration_key == integration_key)
        if error_code is not None:
            stmt = stmt.where(ApplicationLog.error_code == error_code)
        if severity is not None:
            stmt = stmt.where(ApplicationLog.severity == severity)
        if since is not None:
            stmt = stmt.where(ApplicationLog.occurred_at >= since)
        stmt = stmt.order_by(desc(ApplicationLog.occurred_at), ApplicationLog.id).limit(limit)
        return self.session.execute(stmt).scalars().all()


class ReleaseEventRepository:
    """Release events are global product facts (no tenant column), so this repository is the
    one deliberate exception to :class:`TenantScopedRepository`.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    def existing_global_ids(self, ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
        """Which of ``ids`` are global release events (the only visibility the table allows)."""
        if not ids:
            return set()
        stmt = select(ReleaseEvent.id).where(
            ReleaseEvent.id.in_(list(ids)), ReleaseEvent.visibility == "global"
        )
        return set(self.session.execute(stmt).scalars())

    def recent(
        self, *, integration_key: str, since: datetime | None = None, limit: int = 10
    ) -> Sequence[ReleaseEvent]:
        stmt = select(ReleaseEvent).where(
            ReleaseEvent.integration_key == integration_key,
            ReleaseEvent.visibility == "global",
        )
        if since is not None:
            stmt = stmt.where(ReleaseEvent.occurred_at >= since)
        stmt = stmt.order_by(desc(ReleaseEvent.occurred_at), ReleaseEvent.id).limit(limit)
        return self.session.execute(stmt).scalars().all()
