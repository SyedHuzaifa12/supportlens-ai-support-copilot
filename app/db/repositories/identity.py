"""Identity lookups used to bootstrap a ``RequestContext``.

These are the only repositories that are not tenant-scoped: they exist to *discover* which
tenant a request belongs to. Their results are consumed solely by the identity service, which
converts them into an immutable ``RequestContext``.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import Role
from app.db.models import DemoUser, Tenant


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
