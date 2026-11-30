"""Request identity primitives.

``RequestContext`` is the *only* source of ``tenant_id``, role and permissions for services and
repositories. It is created by server code from trusted rows (``demo_users`` in development, or a
verified Supabase token plus an active ``memberships`` row) - never from client-supplied or
LLM-supplied values.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal

from app.core.enums import OrganizationKind, OrgRole, Role
from app.core.exceptions import DemoReadOnlyError, ForbiddenError
from app.core.permissions import (
    DEMO_VISITOR_PERMISSIONS,
    LEGACY_ROLE_MAP,
    Permission,
    permissions_for,
)

#: Shown when a public demo visitor tries to change state. Kept in one place so the API and the
#: docs say the same thing.
DEMO_READ_ONLY_MESSAGE = (
    "The public demo is read-only: starting analyses and approving or rejecting actions are "
    "disabled for demo visitors. Existing synthetic investigations remain fully viewable."
)

#: Who is calling:
#: ``demo_user``      - development ``X-Demo-User`` selector (AUTH_MODE=demo_header only);
#: ``anonymous_demo`` - verified *anonymous* Supabase session: read-only demo visitor;
#: ``permanent_demo`` - verified permanent account looking at the demo workspace: read-only;
#: ``saas_member``    - verified permanent account acting in an organization via an active
#: membership.
Principal = Literal["demo_user", "anonymous_demo", "permanent_demo", "saas_member"]


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Immutable, server-resolved identity for one request."""

    user_id: uuid.UUID
    tenant_id: uuid.UUID
    tenant_slug: str
    role: Role
    email: str
    #: Verified ``sub`` of a Supabase JWT (``None`` for the development demo-header identity).
    auth_subject: str | None = None
    #: Verified ``is_anonymous`` claim of that JWT. A policy signal only, never a privilege.
    is_anonymous: bool = False
    #: Public demo principals may read the demo tenant's synthetic records but never write.
    read_only: bool = False
    principal: Principal = "demo_user"
    #: Organization role (``None`` for read-only demo visitors).
    org_role: OrgRole | None = None
    organization_kind: OrganizationKind = OrganizationKind.DEMO
    membership_id: uuid.UUID | None = None
    #: ``user_accounts.id`` of a permanent account (``None`` for anonymous visitors).
    account_id: uuid.UUID | None = None
    permissions: frozenset[Permission] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        # Contexts built without an explicit permission set (development demo users, ops scripts)
        # get the matrix row of their legacy role; read-only visitors get the visitor row. An
        # explicitly passed set is never widened here.
        if not self.permissions:
            perms = (
                DEMO_VISITOR_PERMISSIONS
                if self.read_only
                else permissions_for(LEGACY_ROLE_MAP[self.role])
            )
            object.__setattr__(self, "permissions", perms)
        if self.read_only:
            # defence in depth: a read-only principal can never hold a write permission
            object.__setattr__(
                self, "permissions", frozenset(self.permissions) & DEMO_VISITOR_PERMISSIONS
            )

    @property
    def is_customer_org(self) -> bool:
        return self.organization_kind is OrganizationKind.CUSTOMER

    def require_write(self) -> None:
        """Raise :class:`DemoReadOnlyError` for a read-only (public demo) principal."""
        if self.read_only:
            raise DemoReadOnlyError(DEMO_READ_ONLY_MESSAGE)

    def require(self, permission: Permission) -> None:
        """Raise unless the caller holds ``permission`` in the current organization.

        A read-only demo principal gets ``DEMO_READ_ONLY`` for anything beyond reading, so the
        public demo keeps its documented error; everyone else gets ``FORBIDDEN``.
        """
        if permission in self.permissions:
            return
        if self.read_only:
            raise DemoReadOnlyError(DEMO_READ_ONLY_MESSAGE)
        raise ForbiddenError("Your role does not permit this operation.")

    def can(self, permission: Permission) -> bool:
        return permission in self.permissions

    def require_role(self, *allowed: Role) -> None:
        """Raise :class:`ForbiddenError` unless the caller holds one of ``allowed``.

        ``support_admin`` inherits every ``support_agent`` capability (architecture 8). Kept for the
        approval-by-risk policy (:func:`app.safety.actions.required_approval_role`).
        """
        effective = {self.role}
        if self.role is Role.SUPPORT_ADMIN:
            effective.add(Role.SUPPORT_AGENT)
        if not effective.intersection(allowed):
            raise ForbiddenError("Your role does not permit this operation.")


def legacy_permissions(role: Role) -> frozenset[Permission]:
    """Permissions of a development demo user (``demo_users.role``)."""
    return permissions_for(LEGACY_ROLE_MAP[role])


def visitor_permissions() -> frozenset[Permission]:
    return DEMO_VISITOR_PERMISSIONS
