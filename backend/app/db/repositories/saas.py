"""Tenant-scoped repositories for the Phase 5 tables.

Same rules as :mod:`app.db.repositories.base`: the tenant is fixed at construction from the
server-resolved context, every query starts from ``self._select()``, and
``tests/security/test_repository_discipline.py`` statically refuses ``select()``/``session.get``.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import desc, func

from app.core.enums import (
    ConnectionStatus,
    JobKind,
    JobStatus,
    MembershipStatus,
    OrgRole,
    UsageKind,
    Visibility,
)
from app.db.models import (
    BackgroundJob,
    DocumentObject,
    IntegrationConnection,
    IntegrationWrite,
    Invitation,
    KnowledgeDocument,
    Membership,
    OAuthState,
    Organization,
    RunEvent,
    TicketMessage,
    UsageRecord,
    WebhookDelivery,
)
from app.db.repositories.base import TenantScopedRepository


class OrganizationRepository(TenantScopedRepository[Organization]):
    model = Organization

    def current(self, *, for_update: bool = False) -> Organization | None:
        stmt = self._select()
        if for_update:
            stmt = stmt.with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()


class MembershipRepository(TenantScopedRepository[Membership]):
    model = Membership

    def list(self) -> Sequence[Membership]:
        stmt = self._select().order_by(Membership.created_at, Membership.id)
        return self.session.execute(stmt).scalars().all()

    def get_for_update(self, membership_id: uuid.UUID) -> Membership | None:
        stmt = self._select().where(Membership.id == membership_id).with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()

    def for_account(self, account_id: uuid.UUID) -> Membership | None:
        stmt = self._select().where(Membership.user_account_id == account_id)
        return self.session.execute(stmt).scalar_one_or_none()

    def lock_active_owners(self) -> Sequence[Membership]:
        """Row-lock every active owner: serialises concurrent role changes and removals so the
        last-owner rule cannot be raced."""
        stmt = (
            self._select()
            .where(
                Membership.role == OrgRole.OWNER.value,
                Membership.status == MembershipStatus.ACTIVE.value,
            )
            .order_by(Membership.id)
            .with_for_update()
        )
        return self.session.execute(stmt).scalars().all()

    def active_count(self) -> int:
        stmt = self._select(func.count()).where(Membership.status == MembershipStatus.ACTIVE.value)
        return int(self.session.execute(stmt).scalar_one())


class InvitationRepository(TenantScopedRepository[Invitation]):
    model = Invitation

    def list_open(self, now: datetime) -> Sequence[Invitation]:
        stmt = (
            self._select()
            .where(
                Invitation.accepted_at.is_(None),
                Invitation.revoked_at.is_(None),
                Invitation.expires_at > now,
            )
            .order_by(desc(Invitation.created_at))
        )
        return self.session.execute(stmt).scalars().all()


class TicketMessageRepository(TenantScopedRepository[TicketMessage]):
    model = TicketMessage

    def list_for_ticket(self, ticket_id: uuid.UUID, limit: int = 200) -> Sequence[TicketMessage]:
        stmt = (
            self._select()
            .where(TicketMessage.ticket_id == ticket_id)
            .order_by(TicketMessage.created_at, TicketMessage.id)
            .limit(limit)
        )
        return self.session.execute(stmt).scalars().all()

    def by_external_id(self, ticket_id: uuid.UUID, external_id: str) -> TicketMessage | None:
        stmt = self._select().where(
            TicketMessage.ticket_id == ticket_id, TicketMessage.external_id == external_id
        )
        return self.session.execute(stmt).scalar_one_or_none()


class BackgroundJobRepository(TenantScopedRepository[BackgroundJob]):
    model = BackgroundJob

    def by_idempotency_key(self, key: str) -> BackgroundJob | None:
        stmt = self._select().where(BackgroundJob.idempotency_key == key)
        return self.session.execute(stmt).scalar_one_or_none()

    def active_analysis_for_ticket(self, ticket_id: uuid.UUID) -> BackgroundJob | None:
        stmt = self._select().where(
            BackgroundJob.kind == JobKind.ANALYSIS.value,
            BackgroundJob.ticket_id == ticket_id,
            BackgroundJob.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def for_run(self, run_id: uuid.UUID) -> BackgroundJob | None:
        stmt = (
            self._select()
            .where(BackgroundJob.run_id == run_id)
            .order_by(desc(BackgroundJob.created_at))
            .limit(1)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_for_update(self, job_id: uuid.UUID) -> BackgroundJob | None:
        stmt = self._select().where(BackgroundJob.id == job_id).with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()

    def count_active(self) -> int:
        stmt = self._select(func.count()).where(
            BackgroundJob.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
            BackgroundJob.kind == JobKind.ANALYSIS.value,
        )
        return int(self.session.execute(stmt).scalar_one())

    def count_analysis_since(self, since: datetime) -> int:
        """Analysis jobs created since ``since``, whatever their outcome (the daily quota)."""
        stmt = self._select(func.count()).where(
            BackgroundJob.kind == JobKind.ANALYSIS.value,
            BackgroundJob.created_at >= since,
            BackgroundJob.status != JobStatus.CANCELLED.value,
        )
        return int(self.session.execute(stmt).scalar_one())

    def queued_sync_for_connection(self, connection_id: uuid.UUID) -> BackgroundJob | None:
        stmt = self._select().where(
            BackgroundJob.kind == JobKind.ZENDESK_SYNC.value,
            BackgroundJob.connection_id == connection_id,
            BackgroundJob.status == JobStatus.QUEUED.value,
        )
        return self.session.execute(stmt).scalars().first()

    def list_recent(self, *, kind: str | None = None, limit: int = 50) -> Sequence[BackgroundJob]:
        stmt = self._select()
        if kind:
            stmt = stmt.where(BackgroundJob.kind == kind)
        stmt = stmt.order_by(desc(BackgroundJob.created_at), BackgroundJob.id).limit(limit)
        return self.session.execute(stmt).scalars().all()


class RunEventRepository(TenantScopedRepository[RunEvent]):
    model = RunEvent

    def list_for_run(self, run_id: uuid.UUID) -> Sequence[RunEvent]:
        stmt = (
            self._select().where(RunEvent.run_id == run_id).order_by(RunEvent.attempt, RunEvent.seq)
        )
        return self.session.execute(stmt).scalars().all()

    def next_seq(self, run_id: uuid.UUID, attempt: int) -> int:
        stmt = self._select(func.coalesce(func.max(RunEvent.seq) + 1, 0)).where(
            RunEvent.run_id == run_id, RunEvent.attempt == attempt
        )
        return int(self.session.execute(stmt).scalar_one())


class UsageRecordRepository(TenantScopedRepository[UsageRecord]):
    """Append-only: no update/delete methods (the database refuses them too)."""

    model = UsageRecord

    def append(self, record: UsageRecord) -> UsageRecord:
        return self.add(record)

    def tokens_since(self, since: datetime) -> int:
        stmt = self._select(
            func.coalesce(
                func.sum(
                    func.coalesce(UsageRecord.input_tokens, 0)
                    + func.coalesce(UsageRecord.output_tokens, 0)
                ),
                0,
            )
        ).where(UsageRecord.kind == UsageKind.LLM_TOKENS.value, UsageRecord.created_at >= since)
        return int(self.session.execute(stmt).scalar_one())

    def summary_since(self, since: datetime) -> list[tuple[str, int, int, int, int]]:
        """(kind, records, quantity, input_tokens, output_tokens) since ``since``."""
        stmt = (
            self._select(
                UsageRecord.kind,
                func.count(),
                func.coalesce(func.sum(UsageRecord.quantity), 0),
                func.coalesce(func.sum(UsageRecord.input_tokens), 0),
                func.coalesce(func.sum(UsageRecord.output_tokens), 0),
            )
            .where(UsageRecord.created_at >= since)
            .group_by(UsageRecord.kind)
            .order_by(UsageRecord.kind)
        )
        return [
            (r[0], int(r[1]), int(r[2]), int(r[3]), int(r[4])) for r in self.session.execute(stmt)
        ]

    def list_recent(self, limit: int = 100) -> Sequence[UsageRecord]:
        stmt = self._select().order_by(desc(UsageRecord.created_at), UsageRecord.id).limit(limit)
        return self.session.execute(stmt).scalars().all()


class IntegrationConnectionRepository(TenantScopedRepository[IntegrationConnection]):
    model = IntegrationConnection

    def list(self) -> Sequence[IntegrationConnection]:
        stmt = self._select().order_by(desc(IntegrationConnection.created_at))
        return self.session.execute(stmt).scalars().all()

    def live(self, provider: str) -> IntegrationConnection | None:
        stmt = self._select().where(
            IntegrationConnection.provider == provider,
            IntegrationConnection.status != ConnectionStatus.DISCONNECTED.value,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def get_for_update(self, connection_id: uuid.UUID) -> IntegrationConnection | None:
        stmt = self._select().where(IntegrationConnection.id == connection_id).with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()


class OAuthStateRepository(TenantScopedRepository[OAuthState]):
    model = OAuthState

    def get_for_update(self, state_hash: str) -> OAuthState | None:
        stmt = self._select().where(OAuthState.state_hash == state_hash).with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()


class WebhookDeliveryRepository(TenantScopedRepository[WebhookDelivery]):
    model = WebhookDelivery


class IntegrationWriteRepository(TenantScopedRepository[IntegrationWrite]):
    model = IntegrationWrite

    def for_run(self, run_id: uuid.UUID, kind: str) -> IntegrationWrite | None:
        stmt = self._select().where(
            IntegrationWrite.run_id == run_id, IntegrationWrite.kind == kind
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def by_key(self, key: str) -> IntegrationWrite | None:
        stmt = self._select().where(IntegrationWrite.idempotency_key == key)
        return self.session.execute(stmt).scalar_one_or_none()


class UploadedDocumentRepository(TenantScopedRepository[KnowledgeDocument]):
    """Documents *owned* by this tenant (never global ones): the upload-management view.

    Retrieval keeps using :func:`app.db.repositories.knowledge.visible_to`; this class only exists
    so a tenant can list, inspect and delete what it uploaded.
    """

    model = KnowledgeDocument

    def list(self, limit: int = 200) -> Sequence[KnowledgeDocument]:
        stmt = (
            self._select()
            .where(KnowledgeDocument.visibility == Visibility.TENANT.value)
            .order_by(desc(KnowledgeDocument.created_at), KnowledgeDocument.id)
            .limit(limit)
        )
        return self.session.execute(stmt).scalars().all()

    def get_for_update(self, document_id: uuid.UUID) -> KnowledgeDocument | None:
        stmt = self._select().where(KnowledgeDocument.id == document_id).with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()

    def usage(self) -> tuple[int, int]:
        """(document count, stored bytes) for quota checks."""
        stmt = self._select(
            func.count(), func.coalesce(func.sum(KnowledgeDocument.size_bytes), 0)
        ).where(KnowledgeDocument.storage_key.is_not(None))
        count, size = self.session.execute(stmt).one()
        return int(count), int(size)


class DocumentObjectRepository(TenantScopedRepository[DocumentObject]):
    model = DocumentObject

    def get(self, entity_id: uuid.UUID) -> DocumentObject | None:  # keyed by document_id
        stmt = self._select().where(DocumentObject.document_id == entity_id)
        return self.session.execute(stmt).scalar_one_or_none()
