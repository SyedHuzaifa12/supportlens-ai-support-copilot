"""Request identity primitives.

``RequestContext`` is the *only* source of ``tenant_id`` and ``role`` for services and
repositories. It is created by server code from a trusted ``demo_users`` row - never from
client-supplied or LLM-supplied values.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.core.enums import Role
from app.core.exceptions import ForbiddenError


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Immutable, server-resolved identity for one request."""

    user_id: uuid.UUID
    tenant_id: uuid.UUID
    tenant_slug: str
    role: Role
    email: str

    def require_role(self, *allowed: Role) -> None:
        """Raise :class:`ForbiddenError` unless the caller holds one of ``allowed``.

        ``support_admin`` inherits every ``support_agent`` capability (architecture 8).
        """
        effective = {self.role}
        if self.role is Role.SUPPORT_ADMIN:
            effective.add(Role.SUPPORT_AGENT)
        if not effective.intersection(allowed):
            raise ForbiddenError("Your role does not permit this operation.")
