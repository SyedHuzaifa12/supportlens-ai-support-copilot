"""Workspaces, members, invitations, account deletion, usage and organization-wide audit.

Account-level routes (``/organizations``, ``/invitations/accept``, ``/account``) need a verified
permanent account. ``/organization/...`` routes act on the organization selected with
``X-Organization`` *and* resolved through the caller's active membership; no route takes an
organization id from the URL or body as a grant.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import (
    AccountDep,
    AccountOrgServiceDep,
    ContextDep,
    OrganizationServiceDep,
    SessionFactoryDep,
    SettingsDep,
)
from app.core.exceptions import RateLimitedError
from app.core.permissions import Permission
from app.db.repositories import AuditEventRepository
from app.db.repositories.saas import IntegrationConnectionRepository
from app.schemas.common import ErrorResponse
from app.schemas.saas import (
    AcceptInvitationRequest,
    AcceptInvitationResponse,
    AccountDeletionReport,
    AuditEventsResponse,
    CreateOrganizationRequest,
    DeleteAccountRequest,
    DeleteOrganizationRequest,
    DeletionReport,
    InvitationCreatedResponse,
    InvitationCreateRequest,
    InvitationsResponse,
    MembersResponse,
    MemberView,
    OrganizationDetail,
    OrganizationListResponse,
    OrganizationSummary,
    UpdateMemberRequest,
    UpdateOrganizationRequest,
    UsageResponse,
)
from app.services.data_lifecycle_service import AccountService, OrganizationDataService
from app.services.integration_service import CredentialStore, IntegrationDeps
from app.services.organization_service import require_customer_org
from app.services.usage_service import QuotaService

router = APIRouter(prefix="/api/v1", tags=["organizations"])
_ERR: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
}


def _limit(request: Request, key: str) -> None:
    limiter = request.app.state.write_limiter
    retry = limiter.hit(key) if limiter is not None else None
    if retry is not None:
        raise RateLimitedError("Too many requests. Retry shortly.", retry_after_seconds=retry)


# ---------------------------------------------------------------- account level
@router.get(
    "/organizations",
    response_model=OrganizationListResponse,
    responses=_ERR,
    summary="My workspaces",
)
def list_organizations(service: AccountOrgServiceDep) -> OrganizationListResponse:
    return service.list()


@router.post(
    "/organizations",
    response_model=OrganizationSummary,
    status_code=201,
    responses=_ERR,
    summary="Create a workspace (you become its owner)",
)
def create_organization(
    body: CreateOrganizationRequest,
    service: AccountOrgServiceDep,
    account: AccountDep,
    request: Request,
) -> OrganizationSummary:
    _limit(request, f"org-create:{account.account_id}")
    return service.create(body)


@router.post(
    "/invitations/accept",
    response_model=AcceptInvitationResponse,
    responses=_ERR,
    summary="Accept an invitation (the signed-in email must match)",
)
def accept_invitation(
    body: AcceptInvitationRequest,
    service: AccountOrgServiceDep,
    account: AccountDep,
    request: Request,
) -> AcceptInvitationResponse:
    _limit(request, f"invite-accept:{account.account_id}")
    return service.accept_invitation(body.token)


@router.delete(
    "/account", response_model=AccountDeletionReport, responses=_ERR, summary="Delete my account"
)
def delete_account(
    body: DeleteAccountRequest,
    account: AccountDep,
    factory: SessionFactoryDep,
    settings: SettingsDep,
) -> AccountDeletionReport:
    return AccountService(factory, settings, account).delete()


# ---------------------------------------------------------------- current organization
@router.get(
    "/organization",
    response_model=OrganizationDetail,
    responses=_ERR,
    summary="The selected workspace",
)
def get_organization(service: OrganizationServiceDep) -> OrganizationDetail:
    return service.detail()


@router.patch(
    "/organization",
    response_model=OrganizationDetail,
    responses=_ERR,
    summary="Update workspace settings",
)
def update_organization(
    body: UpdateOrganizationRequest, service: OrganizationServiceDep
) -> OrganizationDetail:
    return service.update(body)


@router.get("/organization/export", responses=_ERR, summary="Export all workspace data (JSON)")
def export_organization(ctx: ContextDep, factory: SessionFactoryDep) -> dict[str, Any]:
    return OrganizationDataService(factory, ctx).export()


@router.delete(
    "/organization",
    response_model=DeletionReport,
    responses=_ERR,
    summary="Delete the workspace and all of its data (owners only)",
)
def delete_organization(
    body: DeleteOrganizationRequest, ctx: ContextDep, factory: SessionFactoryDep, request: Request
) -> DeletionReport:
    deps: IntegrationDeps = request.app.state.integration_deps

    def revoke(tenant: uuid.UUID, connection_id: uuid.UUID) -> str:
        try:
            with factory() as session, session.begin():
                conn = IntegrationConnectionRepository(session, tenant).get(connection_id)
                if conn is None or conn.access_token_enc is None:
                    return "no_credentials"
                token = CredentialStore(deps).access_token(session, conn)
                deps.client(conn.subdomain).revoke(token)
            return "revoked"
        except Exception as exc:  # erasure proceeds; the outcome is reported
            return f"revoke_failed:{type(exc).__name__}"

    return OrganizationDataService(factory, ctx, revoke=revoke).delete(body.confirm_name)


@router.get(
    "/organization/members",
    response_model=MembersResponse,
    responses=_ERR,
    summary="Members (admins and owners)",
)
def list_members(service: OrganizationServiceDep) -> MembersResponse:
    return service.members()


@router.patch(
    "/organization/members/{membership_id}",
    response_model=MemberView,
    responses=_ERR,
    summary="Change a member's role or status",
)
def update_member(
    membership_id: uuid.UUID, body: UpdateMemberRequest, service: OrganizationServiceDep
) -> MemberView:
    return service.update_member(membership_id, body)


@router.delete(
    "/organization/members/{membership_id}",
    status_code=204,
    responses=_ERR,
    summary="Remove a member (or leave, with your own membership id)",
)
def remove_member(membership_id: uuid.UUID, service: OrganizationServiceDep) -> Response:
    service.remove_member(membership_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/organization/invitations",
    response_model=InvitationsResponse,
    responses=_ERR,
    summary="Open invitations",
)
def list_invitations(service: OrganizationServiceDep) -> InvitationsResponse:
    return service.invitations()


@router.post(
    "/organization/invitations",
    response_model=InvitationCreatedResponse,
    status_code=201,
    responses=_ERR,
    summary="Invite someone by email",
)
def create_invitation(
    body: InvitationCreateRequest,
    service: OrganizationServiceDep,
    ctx: ContextDep,
    request: Request,
) -> InvitationCreatedResponse:
    _limit(request, f"invite:{ctx.tenant_id}")
    return service.invite(body)


@router.delete(
    "/organization/invitations/{invitation_id}",
    status_code=204,
    responses=_ERR,
    summary="Revoke an invitation",
)
def revoke_invitation(invitation_id: uuid.UUID, service: OrganizationServiceDep) -> Response:
    service.revoke_invitation(invitation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/organization/usage",
    response_model=UsageResponse,
    responses=_ERR,
    summary="Today's usage and plan limits",
)
def usage(ctx: ContextDep, factory: SessionFactoryDep, settings: SettingsDep) -> UsageResponse:
    ctx.require(Permission.USAGE_READ)
    require_customer_org(ctx)
    with factory() as session:
        return QuotaService(session, settings, ctx.tenant_id).report()


@router.get(
    "/organization/audit",
    response_model=AuditEventsResponse,
    responses=_ERR,
    summary="Workspace-wide audit history (newest first)",
)
async def organization_audit(
    ctx: ContextDep,
    factory: SessionFactoryDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> AuditEventsResponse:
    ctx.require(Permission.AUDIT_READ)

    def load() -> AuditEventsResponse:
        with factory() as session:
            rows = AuditEventRepository(session, ctx.tenant_id).list_recent(limit=limit)
            return AuditEventsResponse(
                events=[
                    {
                        "event_id": str(e.id),
                        "event_type": e.event_type,
                        "actor_user_id": str(e.actor_user_id) if e.actor_user_id else None,
                        "run_id": str(e.analysis_run_id) if e.analysis_run_id else None,
                        "action_id": str(e.action_id) if e.action_id else None,
                        "created_at": e.created_at.isoformat(),
                        "payload": dict(e.event_payload),
                    }
                    for e in rows
                ]
            )

    return await run_in_threadpool(load)
