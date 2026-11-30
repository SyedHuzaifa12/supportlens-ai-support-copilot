"""Request identity resolution.

Two providers, chosen by ``AUTH_MODE`` at startup (never per request):

``demo_header`` (:class:`DemoIdentityProvider`) - development/test only; NOT authentication.
    A request may *name* a demo user with the ``X-Demo-User`` header (an email). That is only a
    selector: the tenant and role come from the ``demo_users`` row, never from the client.
    Unknown or inactive users are rejected with 401. With no header, the first active support
    agent of ``DEFAULT_DEMO_TENANT_ID`` is used. With ``DEMO_AUTH_MODE=false`` every request is
    rejected. Configuration refuses this provider when ``APP_ENV`` is ``demo`` or
    ``production``. It has no SaaS accounts: workspace endpoints answer
    ``403 PERMANENT_ACCOUNT_REQUIRED``.

``supabase`` (:class:`SupabaseIdentityProvider`) - public deployments and the SaaS.
    Every protected request must carry a Supabase access token, verified by
    :class:`~app.services.supabase_auth.SupabaseTokenVerifier`. ``X-Demo-User`` is refused.

    * **Anonymous** session -> read-only visitor of the demo tenant
      (``DEFAULT_DEMO_TENANT_ID``). It cannot select an organization (403).
    * **Permanent** account, no ``X-Organization`` (or ``X-Organization: demo``) -> the same
      read-only demo view (an account with no membership keeps demo access only; docs/18 A-2).
    * **Permanent** account with ``X-Organization: <organization id>`` -> tenant and role come
      from an *active* ``memberships`` row of that account in an *active customer*
      organization. The header is a selector among the caller's own memberships: anything else
      is ``403 ORGANIZATION_ACCESS_DENIED`` (missing and foreign organizations look the same).

    Nothing from the token's ``user_metadata``/``app_metadata`` is used for authorization; the
    token contributes only its verified ``sub``, ``is_anonymous`` and ``email``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.enums import AccountStatus, OrganizationKind, OrgRole, Role
from app.core.exceptions import (
    AppError,
    ErrorCode,
    OrganizationAccessDeniedError,
    PermanentAccountRequiredError,
    RateLimitedError,
    UnauthenticatedError,
)
from app.core.permissions import legacy_role_for, permissions_for
from app.core.rate_limit import RateLimiter, SlidingWindowLimiter, build_limiter
from app.core.security import RequestContext, visitor_permissions
from app.db.models import UserAccount
from app.db.repositories import DemoUserRepository, TenantRepository
from app.db.repositories.identity import MembershipDirectory, UserAccountRepository
from app.services.supabase_auth import (
    CachedJWKS,
    SupabaseTokenVerifier,
    VerifiedToken,
    bearer_token,
)

DEMO_USER_HEADER = "X-Demo-User"
ORGANIZATION_HEADER = "X-Organization"
#: ``X-Organization`` value that explicitly selects the read-only demo workspace.
DEMO_WORKSPACE_SELECTOR = "demo"


@dataclass(frozen=True, slots=True)
class RequestCredentials:
    """The raw identity-bearing headers of one request (unverified until a provider checks them)."""

    demo_user: str | None = None
    authorization: str | None = None
    #: Organization *selector* (an id); never a grant.
    organization: str | None = None


@dataclass(frozen=True, slots=True)
class AccountContext:
    """A verified permanent account, for account-level endpoints (no organization selected)."""

    account_id: uuid.UUID
    auth_subject: str
    email: str | None


class IdentityProvider(Protocol):
    """Seam between the HTTP layer and identity resolution."""

    def resolve_request(
        self, session: Session, credentials: RequestCredentials
    ) -> RequestContext: ...

    def resolve_account(
        self, session: Session, credentials: RequestCredentials
    ) -> AccountContext: ...


class DemoWorkspaceUnavailableError(AppError):
    status_code = 503
    code = ErrorCode.NOT_READY


class DemoIdentityProvider:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def resolve_request(self, session: Session, credentials: RequestCredentials) -> RequestContext:
        if credentials.organization and credentials.organization.strip().lower() not in (
            "",
            DEMO_WORKSPACE_SELECTOR,
        ):
            # the development selector has no organizations: never silently ignore a selector
            raise PermanentAccountRequiredError()
        return self.resolve(session, credentials.demo_user)

    def resolve_account(self, session: Session, credentials: RequestCredentials) -> AccountContext:
        raise PermanentAccountRequiredError()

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
            principal="demo_user",
        )


class SupabaseIdentityProvider:
    def __init__(
        self,
        settings: Settings,
        verifier: SupabaseTokenVerifier,
        limiter: RateLimiter | SlidingWindowLimiter,
        *,
        engine: Engine | None = None,
    ) -> None:
        self._settings = settings
        self._verifier = verifier
        self._limiter = limiter
        self._engine = engine

    # ------------------------------------------------------------------ verification
    def _verify(self, credentials: RequestCredentials) -> VerifiedToken:
        if credentials.demo_user is not None:
            # Never silently ignored: a client still sending the dev selector is misconfigured.
            raise UnauthenticatedError(
                f"{DEMO_USER_HEADER} is not accepted by this deployment. "
                "Sign in to the demo instead."
            )
        verified = self._verifier.verify(bearer_token(credentials.authorization))
        retry_after = self._limiter.hit(verified.subject)
        if retry_after is not None:
            raise RateLimitedError(
                "Too many requests from this session. Retry shortly.",
                retry_after_seconds=retry_after,
            )
        return verified

    def _account(self, session: Session, verified: VerifiedToken) -> UserAccount:
        """Find-or-create the account in its own short transaction (the request session stays
        read-only), then refuse a tombstoned one."""
        bind = self._engine or session.get_bind()
        with Session(bind=bind, expire_on_commit=False) as own, own.begin():
            account = UserAccountRepository(own).ensure(verified.subject, verified.email)
        if account.status != AccountStatus.ACTIVE.value:
            raise UnauthenticatedError(
                "This account was deleted. Sign up again to continue.",
                code=ErrorCode.ACCOUNT_DELETED,
            )
        return account

    # ------------------------------------------------------------------ resolution
    def resolve_account(self, session: Session, credentials: RequestCredentials) -> AccountContext:
        verified = self._verify(credentials)
        if verified.is_anonymous:
            raise PermanentAccountRequiredError()
        account = self._account(session, verified)
        return AccountContext(
            account_id=account.id, auth_subject=verified.subject, email=account.email
        )

    def resolve_request(self, session: Session, credentials: RequestCredentials) -> RequestContext:
        verified = self._verify(credentials)
        selector = (credentials.organization or "").strip()
        wants_demo = selector == "" or selector.lower() == DEMO_WORKSPACE_SELECTOR
        if verified.is_anonymous:
            if not wants_demo:
                raise PermanentAccountRequiredError()
            return self._visitor(session, verified, principal="anonymous_demo", account_id=None)

        account = self._account(session, verified)
        if wants_demo:
            return self._visitor(
                session, verified, principal="permanent_demo", account_id=account.id
            )
        try:
            organization_id = uuid.UUID(selector)
        except ValueError:
            raise OrganizationAccessDeniedError() from None
        found = MembershipDirectory(session).active(account.id, organization_id)
        if found is None:
            raise OrganizationAccessDeniedError()
        membership, _organization, tenant = found
        role = OrgRole(membership.role)
        return RequestContext(
            user_id=account.id,
            tenant_id=tenant.id,
            tenant_slug=tenant.slug,
            role=legacy_role_for(role),
            email=account.email or "",
            auth_subject=verified.subject,
            is_anonymous=False,
            read_only=False,
            principal="saas_member",
            org_role=role,
            organization_kind=OrganizationKind.CUSTOMER,
            membership_id=membership.id,
            account_id=account.id,
            permissions=permissions_for(role),
        )

    def _visitor(
        self,
        session: Session,
        verified: VerifiedToken,
        *,
        principal: str,
        account_id: uuid.UUID | None,
    ) -> RequestContext:
        tenant = TenantRepository(session).get_by_slug(self._settings.default_demo_tenant_id)
        users = DemoUserRepository(session)
        anchor = users.first_active_agent_for_tenant(tenant) if tenant else None
        if tenant is None or anchor is None:
            raise DemoWorkspaceUnavailableError("The demo workspace is not available yet.")
        # ``user_id`` anchors tenant-scoped reads to a real row of the demo tenant; it is never
        # written anywhere because a read-only principal cannot reach a write path.
        return RequestContext(
            user_id=anchor.id,
            tenant_id=tenant.id,
            tenant_slug=tenant.slug,
            role=Role.SUPPORT_AGENT,
            email="",
            auth_subject=verified.subject,
            is_anonymous=verified.is_anonymous,
            read_only=True,
            principal=principal,  # type: ignore[arg-type]
            org_role=None,
            organization_kind=OrganizationKind.DEMO,
            account_id=account_id,
            permissions=visitor_permissions(),
        )


def build_identity_provider(settings: Settings, engine: Engine | None = None) -> IdentityProvider:
    if settings.auth_mode == "supabase":
        verifier = SupabaseTokenVerifier(
            issuer=settings.supabase_issuer,
            audience=settings.supabase_jwt_audience,
            keys=CachedJWKS(
                settings.supabase_jwks_url, cache_seconds=settings.supabase_jwks_cache_seconds
            ),
            leeway_seconds=settings.supabase_jwt_leeway_seconds,
        )
        limiter = build_limiter(
            settings.rate_limit_backend,
            engine,
            settings.public_demo_rate_limit_per_minute,
            prefix="subject",
        )
        return SupabaseIdentityProvider(settings, verifier, limiter, engine=engine)
    return DemoIdentityProvider(settings)
