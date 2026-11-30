"""FastAPI dependencies: settings, DB session, server-resolved identity, services."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import RequestContext
from app.services.action_service import ActionService
from app.services.analysis_service import AnalysisDeps, AnalysisService
from app.services.document_service import DocumentDeps, DocumentService
from app.services.identity_service import (
    DEMO_USER_HEADER,
    ORGANIZATION_HEADER,
    AccountContext,
    IdentityProvider,
    RequestCredentials,
    build_identity_provider,
)
from app.services.integration_service import IntegrationDeps, IntegrationService
from app.services.job_service import JobService
from app.services.organization_service import AccountOrganizationService, OrganizationService
from app.services.ticket_management_service import TicketManagementService
from app.services.ticket_service import TicketService


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_session(request: Request) -> Iterator[Session]:
    """One session per request, always closed. Services commit explicitly when they write."""
    with request.app.state.session_factory() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_identity_provider(request: Request) -> IdentityProvider:
    """The provider chosen at startup from ``AUTH_MODE`` (dev demo header or Supabase JWT)."""
    provider: IdentityProvider = request.app.state.identity_provider
    return provider


def get_request_context(
    session: SessionDep,
    provider: Annotated[IdentityProvider, Depends(get_identity_provider)],
    x_demo_user: Annotated[str | None, Header(alias=DEMO_USER_HEADER)] = None,
    authorization: Annotated[str | None, Header()] = None,
    x_organization: Annotated[str | None, Header(alias=ORGANIZATION_HEADER)] = None,
) -> RequestContext:
    """The only place tenant and role are decided - from a trusted server-side record.

    X-Organization is a *selector* among the caller's own active memberships, never a grant.
    """
    return provider.resolve_request(
        session,
        RequestCredentials(
            demo_user=x_demo_user, authorization=authorization, organization=x_organization
        ),
    )


ContextDep = Annotated[RequestContext, Depends(get_request_context)]


def get_account_context(
    session: SessionDep,
    provider: Annotated[IdentityProvider, Depends(get_identity_provider)],
    x_demo_user: Annotated[str | None, Header(alias=DEMO_USER_HEADER)] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> AccountContext:
    """A verified *permanent* account (workspace list/creation, invitations, account deletion)."""
    return provider.resolve_account(
        session, RequestCredentials(demo_user=x_demo_user, authorization=authorization)
    )


AccountDep = Annotated[AccountContext, Depends(get_account_context)]


def get_ticket_service(session: SessionDep, ctx: ContextDep) -> TicketService:
    return TicketService(session, ctx)


TicketServiceDep = Annotated[TicketService, Depends(get_ticket_service)]


def get_analysis_service(request: Request, session: SessionDep, ctx: ContextDep) -> AnalysisService:
    deps: AnalysisDeps = request.app.state.analysis_deps
    return AnalysisService(session, ctx, deps)


AnalysisServiceDep = Annotated[AnalysisService, Depends(get_analysis_service)]


def get_action_service(request: Request, session: SessionDep, ctx: ContextDep) -> ActionService:
    deps: AnalysisDeps = request.app.state.analysis_deps
    return ActionService(session, ctx, deps)


ActionServiceDep = Annotated[ActionService, Depends(get_action_service)]


def build_default_identity_provider(settings: Settings, engine: Any = None) -> IdentityProvider:
    return build_identity_provider(settings, engine)


# --------------------------------------------------------------------------------------------
# Phase 5 services (all built from app.state; tenant/role always from the resolved context)
# --------------------------------------------------------------------------------------------
def get_document_service(request: Request, ctx: ContextDep) -> DocumentService:
    deps: DocumentDeps = request.app.state.document_deps
    return DocumentService(deps, ctx)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]


def get_integration_deps(request: Request) -> IntegrationDeps:
    deps: IntegrationDeps = request.app.state.integration_deps
    return deps


IntegrationDepsDep = Annotated[IntegrationDeps, Depends(get_integration_deps)]


def get_integration_service(deps: IntegrationDepsDep, ctx: ContextDep) -> IntegrationService:
    return IntegrationService(deps, ctx)


IntegrationServiceDep = Annotated[IntegrationService, Depends(get_integration_service)]


def get_session_factory(request: Request) -> Any:
    return request.app.state.session_factory


SessionFactoryDep = Annotated[Any, Depends(get_session_factory)]


def get_organization_service(
    factory: SessionFactoryDep, settings: SettingsDep, ctx: ContextDep
) -> OrganizationService:
    return OrganizationService(factory, settings, ctx)


OrganizationServiceDep = Annotated[OrganizationService, Depends(get_organization_service)]


def get_account_org_service(
    factory: SessionFactoryDep, settings: SettingsDep, account: AccountDep
) -> AccountOrganizationService:
    return AccountOrganizationService(factory, settings, account)


AccountOrgServiceDep = Annotated[AccountOrganizationService, Depends(get_account_org_service)]


def get_ticket_management(
    request: Request, factory: SessionFactoryDep, ctx: ContextDep
) -> TicketManagementService:
    return TicketManagementService(factory, ctx, request.app.state.write_limiter)


TicketManagementDep = Annotated[TicketManagementService, Depends(get_ticket_management)]


def get_job_service(factory: SessionFactoryDep, ctx: ContextDep) -> JobService:
    return JobService(factory, ctx)


JobServiceDep = Annotated[JobService, Depends(get_job_service)]
