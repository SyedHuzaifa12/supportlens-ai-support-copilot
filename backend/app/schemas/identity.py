"""The caller's own, server-resolved identity and capabilities (``GET /api/v1/me``)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.core.enums import Role


class Capabilities(BaseModel):
    """What the server will actually allow this caller to do (the UI disables everything else)."""

    start_analysis: bool
    decide_actions: bool
    manage_tickets: bool = False
    manage_knowledge: bool = False
    manage_members: bool = False
    manage_integrations: bool = False
    delete_organization: bool = False


class IdentityResponse(BaseModel):
    auth_mode: Literal["demo_header", "supabase"]
    #: ``demo_user`` = development selector identity; ``public_demo_visitor`` = verified JWT caller
    #: looking at the read-only demo; ``saas_member`` = permanent account acting in an organization.
    principal: Literal["demo_user", "public_demo_visitor", "saas_member"]
    #: ``anonymous_demo`` | ``permanent_demo`` | ``saas_member`` | ``demo_user`` (finer than
    #: principal).
    principal_kind: str = "demo_user"
    #: True for a verified permanent (non-anonymous) account.
    permanent_account: bool = False
    #: Selected workspace: ``None`` = the demo workspace.
    organization_id: str | None = None
    organization_kind: Literal["demo", "customer"] = "demo"
    org_role: str | None = None
    #: Server-side permission names (``app.core.permissions``); the UI only hides controls with
    #: them.
    permissions: list[str] = Field(default_factory=list)
    is_anonymous: bool
    read_only: bool
    tenant_slug: str
    role: Role
    #: Demo-user email in development; ``None`` for public visitors (no personal data is held).
    email: str | None = None
    capabilities: Capabilities
    #: Plain-language statement of the limits that apply to this caller.
    notice: str | None = Field(default=None, max_length=400)
