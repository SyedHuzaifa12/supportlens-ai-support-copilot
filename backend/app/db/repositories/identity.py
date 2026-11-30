"""Identity lookups used to bootstrap a ``RequestContext``.

These are the only repositories that are not tenant-scoped: they exist to *discover* which
tenant a request belongs to. Their results are consumed solely by the identity service, which
converts them into an immutable ``RequestContext``.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.core.enums import (
    AccountStatus,
    MembershipStatus,
    OrganizationKind,
    OrganizationStatus,
    Role,
)
from app.db.models import (
    DemoUser,
    IntegrationConnection,
    Invitation,
    Membership,
    Organization,
    Tenant,
    UserAccount,
)


class TenantRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, tenant_id: uuid.UUID) -> Tenant | None:
        return self.session.get(Tenant, tenant_id)

    def get_by_slug(self, slug: str) -> Tenant | None:
        return self.session.execute(select(Tenant).where(Tenant.slug == slug)).scalar_one_or_none()


class DemoUserRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get_active_by_email(self, email: str) -> DemoUser | None:
        stmt = select(DemoUser).where(
            DemoUser.email == email.strip().lower(), DemoUser.is_active.is_(True)
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def first_active_agent_for_tenant(self, tenant: Tenant) -> DemoUser | None:
        """Deterministic default demo user: the first active support agent by email."""
        stmt = (
            select(DemoUser)
            .where(
                DemoUser.tenant_id == tenant.id,
                DemoUser.is_active.is_(True),
                DemoUser.role == Role.SUPPORT_AGENT.value,
            )
            .order_by(DemoUser.email)
            .limit(1)
        )
        return self.session.execute(stmt).scalar_one_or_none()


# --------------------------------------------------------------------------------------------
# Phase 5: permanent accounts and membership discovery (identity bootstrap - before a tenant is
# known). Every query here is keyed by a *verified* subject or account id, never by client input
# alone, and the results only ever feed the identity service.
# --------------------------------------------------------------------------------------------
class UserAccountRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, account_id: uuid.UUID) -> UserAccount | None:
        return self.session.get(UserAccount, account_id)

    def get_by_subject(self, subject: str) -> UserAccount | None:
        stmt = select(UserAccount).where(UserAccount.auth_subject == subject)
        return self.session.execute(stmt).scalar_one_or_none()

    def ensure(self, subject: str, email: str | None) -> UserAccount:
        """The account of a verified subject, created on first sight. ``last_seen_at`` is refreshed
        at most every five minutes so ordinary reads do not write on every request."""
        stmt = (
            pg_insert(UserAccount)
            .values(
                id=uuid.uuid4(),
                auth_subject=subject,
                email=email,
                status=AccountStatus.ACTIVE.value,
                is_demo=False,
                last_seen_at=func.now(),
            )
            .on_conflict_do_update(
                index_elements=["auth_subject"],
                set_={
                    "last_seen_at": func.now(),
                    "email": text(
                        "CASE WHEN user_accounts.status = 'active' THEN EXCLUDED.email "
                        "ELSE user_accounts.email END"
                    ),
                },
                where=text(
                    "user_accounts.last_seen_at IS NULL "
                    "OR user_accounts.last_seen_at < now() - interval '5 minutes' "
                    "OR (user_accounts.status = 'active' "
                    "AND user_accounts.email IS DISTINCT FROM EXCLUDED.email)"
                ),
            )
        )
        self.session.execute(stmt)
        account = self.get_by_subject(subject)
        if account is None:  # pragma: no cover - the upsert above guarantees a row
            raise RuntimeError("account upsert failed")
        return account


class MembershipDirectory:
    """The caller's own memberships (keyed by the verified account id)."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def active(
        self, account_id: uuid.UUID, tenant_id: uuid.UUID
    ) -> tuple[Membership, Organization, Tenant] | None:
        """The active membership of ``account_id`` in an *active customer* organization, or None."""
        stmt = (
            select(Membership, Organization, Tenant)
            .join(Organization, Organization.tenant_id == Membership.tenant_id)
            .join(Tenant, Tenant.id == Membership.tenant_id)
            .where(
                Membership.user_account_id == account_id,
                Membership.tenant_id == tenant_id,
                Membership.status == MembershipStatus.ACTIVE.value,
                Organization.status == OrganizationStatus.ACTIVE.value,
                Organization.kind == OrganizationKind.CUSTOMER.value,
            )
        )
        row = self.session.execute(stmt).one_or_none()
        return None if row is None else (row[0], row[1], row[2])

    def for_account(
        self, account_id: uuid.UUID
    ) -> Sequence[tuple[Membership, Organization, Tenant]]:
        stmt = (
            select(Membership, Organization, Tenant)
            .join(Organization, Organization.tenant_id == Membership.tenant_id)
            .join(Tenant, Tenant.id == Membership.tenant_id)
            .where(Membership.user_account_id == account_id)
            .order_by(Tenant.name, Tenant.id)
        )
        return [(r[0], r[1], r[2]) for r in self.session.execute(stmt).all()]

    def owned_count(self, account_id: uuid.UUID) -> int:
        stmt = (
            select(func.count())
            .select_from(Organization)
            .where(Organization.created_by == account_id)
        )
        return int(self.session.execute(stmt).scalar_one())


class InvitationDirectory:
    """Invitation lookup by token hash (the accepting user is not a member yet)."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def by_token_hash(self, token_hash: str, *, for_update: bool = False) -> Invitation | None:
        stmt = select(Invitation).where(Invitation.token_hash == token_hash)
        if for_update:
            stmt = stmt.with_for_update()
        return self.session.execute(stmt).scalar_one_or_none()


class ConnectionDirectory:
    """Webhook bootstrap: an unauthenticated request names a connection id; the tenant comes from
    that row and the request is accepted only if its signature verifies with that row's secret."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, connection_id: uuid.UUID) -> IntegrationConnection | None:
        return self.session.get(IntegrationConnection, connection_id)
