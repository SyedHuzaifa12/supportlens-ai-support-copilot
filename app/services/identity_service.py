"""Demo identity resolution - explicitly NOT production authentication.

The server decides who the caller is:

* A request may *name* a demo user with the ``X-Demo-User`` header (an email). That is only a
  selector: the tenant and role come from the ``demo_users`` row, never from the client. It
  exists so the demo can switch between tenants and roles and so isolation can be tested.
* Unknown or inactive users are rejected with 401.
* With no header, the first active support agent of ``DEFAULT_DEMO_TENANT_ID`` is used.
* With ``DEMO_AUTH_MODE=false`` there is no authentication provider, so every request is
  rejected (fail closed) until a real OIDC/JWT provider implements :class:`IdentityProvider`.
"""

from __future__ import annotations

from typing import Protocol

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.enums import Role
from app.core.exceptions import UnauthenticatedError
from app.core.security import RequestContext
from app.db.repositories import DemoUserRepository, TenantRepository

DEMO_USER_HEADER = "X-Demo-User"


class IdentityProvider(Protocol):
    """Seam for replacing the demo mechanism with real OIDC/JWT authentication."""

    def resolve(self, session: Session, claimed_user: str | None) -> RequestContext: ...


class DemoIdentityProvider:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def resolve(self, session: Session, claimed_user: str | None) -> RequestContext:
        if not self._settings.demo_auth_mode:
            raise UnauthenticatedError("Authentication is required but no provider is configured.")

        users = DemoUserRepository(session)
        tenants = TenantRepository(session)

        if claimed_user:
            user = users.get_active_by_email(claimed_user)
        else:
            default_tenant = tenants.get_by_slug(self._settings.default_demo_tenant_id)
            user = users.first_active_agent_for_tenant(default_tenant) if default_tenant else None
        if user is None:
            raise UnauthenticatedError("Unknown or inactive demo user.")

        tenant = tenants.get(user.tenant_id)
        if tenant is None:  # FK makes this impossible; fail closed regardless
            raise UnauthenticatedError("Demo user has no tenant.")
        return RequestContext(
            user_id=user.id,
            tenant_id=tenant.id,
            tenant_slug=tenant.slug,
            role=Role(user.role),
            email=user.email,
        )
