"""FastAPI dependencies: settings, DB session, server-resolved identity, services."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import RequestContext
from app.services.analysis_service import AnalysisDeps, AnalysisService
from app.services.identity_service import (
    DEMO_USER_HEADER,
    DemoIdentityProvider,
    IdentityProvider,
)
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
    """Overridable seam: swap in an OIDC/JWT provider without touching routes."""
    provider: IdentityProvider = request.app.state.identity_provider
    return provider


def get_request_context(
    session: SessionDep,
    provider: Annotated[IdentityProvider, Depends(get_identity_provider)],
    x_demo_user: Annotated[str | None, Header(alias=DEMO_USER_HEADER)] = None,
) -> RequestContext:
    """The only place tenant and role are decided - from a trusted server-side record."""
    return provider.resolve(session, x_demo_user)


ContextDep = Annotated[RequestContext, Depends(get_request_context)]


def get_ticket_service(session: SessionDep, ctx: ContextDep) -> TicketService:
    return TicketService(session, ctx)


TicketServiceDep = Annotated[TicketService, Depends(get_ticket_service)]


def get_analysis_service(request: Request, session: SessionDep, ctx: ContextDep) -> AnalysisService:
    deps: AnalysisDeps = request.app.state.analysis_deps
    return AnalysisService(session, ctx, deps)


AnalysisServiceDep = Annotated[AnalysisService, Depends(get_analysis_service)]


def build_default_identity_provider(settings: Settings) -> DemoIdentityProvider:
    return DemoIdentityProvider(settings)
