"""``GET /api/v1/me`` - the caller's server-resolved identity and capabilities (no tenant data).

Returns nothing the caller did not already prove (no token claims echoed back, no subject id, no
secrets). The capability flags are derived from the same :class:`RequestContext` checks that the
write endpoints enforce, so the UI can disable controls honestly instead of guessing.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.api.dependencies import ContextDep, SettingsDep
from app.core.enums import Role
from app.core.permissions import Permission
from app.core.security import DEMO_READ_ONLY_MESSAGE
from app.schemas.common import ErrorResponse
from app.schemas.identity import Capabilities, IdentityResponse

router = APIRouter(prefix="/api/v1", tags=["identity"])

_ERRORS: dict[int | str, dict[str, Any]] = {401: {"model": ErrorResponse}}


@router.get("/me", response_model=IdentityResponse, responses=_ERRORS, summary="Who am I")
def who_am_i(ctx: ContextDep, settings: SettingsDep) -> IdentityResponse:
    is_visitor = ctx.auth_subject is not None and ctx.principal != "saas_member"
    can_work = not ctx.read_only and ctx.role in (Role.SUPPORT_AGENT, Role.SUPPORT_ADMIN)
    member = ctx.principal == "saas_member"
    return IdentityResponse(
        auth_mode=settings.auth_mode,
        principal="saas_member"
        if member
        else ("public_demo_visitor" if is_visitor else "demo_user"),
        principal_kind=ctx.principal,
        permanent_account=ctx.account_id is not None and not ctx.is_anonymous,
        is_anonymous=ctx.is_anonymous,
        read_only=ctx.read_only,
        tenant_slug=ctx.tenant_slug,
        role=ctx.role,
        email=None if is_visitor else (ctx.email or None),
        organization_id=str(ctx.tenant_id) if member else None,
        organization_kind="customer" if ctx.is_customer_org else "demo",
        org_role=ctx.org_role.value if ctx.org_role else None,
        permissions=sorted(p.value for p in ctx.permissions),
        capabilities=Capabilities(
            start_analysis=can_work and ctx.can(Permission.ANALYSIS_RUN),
            decide_actions=can_work and ctx.can(Permission.ACTION_DECIDE),
            manage_tickets=can_work and ctx.can(Permission.TICKET_WRITE),
            manage_knowledge=member and ctx.can(Permission.KNOWLEDGE_WRITE),
            manage_members=member and ctx.can(Permission.MEMBERS_MANAGE),
            manage_integrations=member and ctx.can(Permission.INTEGRATION_MANAGE),
            delete_organization=member and ctx.can(Permission.ORG_DELETE),
        ),
        notice=DEMO_READ_ONLY_MESSAGE if ctx.read_only else None,
    )
