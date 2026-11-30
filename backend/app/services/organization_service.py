"""Workspaces (organizations), memberships and invitations (docs/18 B-1..B-3).

Authorization rules enforced here, server-side, whatever the client sends:

* Account-level operations (list/create organizations, accept an invitation) need a verified
  *permanent* account; anonymous sessions and the development selector are refused.
* Organization operations act on the organization the caller's *membership* resolved to
  (``RequestContext``); an organization id in a URL or body is never trusted.
* Admins manage admins, agents and viewers; only owners can grant, change or remove the owner role.
* No change may leave an organization without an active owner: owner rows are locked
  (``FOR UPDATE``) for the whole transaction, so two concurrent demotions cannot both succeed.
* Invitation tokens are 256-bit random values shown once; only their SHA-256 is stored. They are
  single-use, expire, and only the account whose verified email equals the invited address can
  accept. Unknown/expired/used/foreign tokens all return the same 404 (no enumeration).
* Every change writes an audit event in the organization's append-only trail.
"""

from __future__ import annotations

import re
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.enums import MembershipStatus, OrganizationKind, OrganizationStatus, OrgRole
from app.core.exceptions import (
    ConflictError,
    ForbiddenError,
    InvitationInvalidError,
    LastOwnerError,
    NotFoundError,
    QuotaExceededError,
)
from app.core.hashing import sha256_text
from app.core.permissions import Permission, can_assign
from app.core.security import RequestContext
from app.db.models import Invitation, Membership, Organization, Tenant
from app.db.repositories import TenantRepository
from app.db.repositories.identity import (
    InvitationDirectory,
    MembershipDirectory,
    UserAccountRepository,
)
from app.db.repositories.saas import (
    InvitationRepository,
    MembershipRepository,
    OrganizationRepository,
)
from app.schemas.saas import (
    AcceptInvitationResponse,
    CreateOrganizationRequest,
    InvitationCreatedResponse,
    InvitationCreateRequest,
    InvitationsResponse,
    InvitationView,
    MembersResponse,
    MemberView,
    OrganizationDetail,
    OrganizationListResponse,
    OrganizationSummary,
    UpdateMemberRequest,
    UpdateOrganizationRequest,
)
from app.services.audit_service import AuditEventType, AuditService
from app.services.identity_service import AccountContext

_SLUG_CHARS = re.compile(r"[^a-z0-9]+")


def require_customer_org(ctx: RequestContext) -> None:
    """Workspace management exists only in customer organizations (never the demo tenant)."""
    if not ctx.is_customer_org or ctx.membership_id is None:
        if ctx.read_only:
            ctx.require_write()
        raise ForbiddenError("Select one of your workspaces to manage it.")


def hash_token(token: str) -> str:
    return sha256_text(token)


def _slug(name: str) -> str:
    base = _SLUG_CHARS.sub("-", name.lower()).strip("-")[:40] or "workspace"
    return f"{base}-{secrets.token_hex(3)}"


def _summary(m: Membership, org: Organization, tenant: Tenant) -> OrganizationSummary:
    return OrganizationSummary(
        organization_id=tenant.id,
        name=tenant.name,
        slug=tenant.slug,
        kind=org.kind,
        plan=org.plan,
        role=OrgRole(m.role),
        membership_status=MembershipStatus(m.status),
    )


class AccountOrganizationService:
    """Operations of a verified permanent account that do not run inside an organization."""

    def __init__(
        self, session_factory: sessionmaker[Session], settings: Settings, account: AccountContext
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._account = account

    def list(self) -> OrganizationListResponse:
        with self._factory() as session:
            rows = MembershipDirectory(session).for_account(self._account.account_id)
            created = MembershipDirectory(session).owned_count(self._account.account_id)
        limit = self._settings.max_organizations_per_account
        return OrganizationListResponse(
            organizations=[
                _summary(m, o, t)
                for m, o, t in rows
                if o.kind == OrganizationKind.CUSTOMER.value
                and m.status == MembershipStatus.ACTIVE.value
                and o.status == OrganizationStatus.ACTIVE.value
            ],
            can_create=created < limit,
            max_organizations=limit,
        )

    def create(self, body: CreateOrganizationRequest) -> OrganizationSummary:
        account_id = self._account.account_id
        with self._factory() as session, session.begin():
            directory = MembershipDirectory(session)
            if directory.owned_count(account_id) >= self._settings.max_organizations_per_account:
                raise QuotaExceededError(
                    "You have reached the number of workspaces one account may create.",
                    retry_after_seconds=86_400,
                )
            tenant = Tenant(id=uuid.uuid4(), slug=_slug(body.name), name=body.name)
            session.add(tenant)
            session.flush()
            org = Organization(
                tenant_id=tenant.id,
                kind=OrganizationKind.CUSTOMER.value,
                status=OrganizationStatus.ACTIVE.value,
                plan="trial",
                created_by=account_id,
                settings={},
            )
            membership = Membership(
                id=uuid.uuid4(),
                tenant_id=tenant.id,
                user_account_id=account_id,
                role=OrgRole.OWNER.value,
                status=MembershipStatus.ACTIVE.value,
            )
            session.add_all([org, membership])
            session.flush()
            AuditService(session, tenant.id).append(
                AuditEventType.ORGANIZATION_CREATED,
                actor_user_id=account_id,
                payload={"plan": "trial"},
            )
            return _summary(membership, org, tenant)

    def accept_invitation(self, token: str) -> AcceptInvitationResponse:
        now = datetime.now(UTC)
        with self._factory() as session, session.begin():
            invitation = InvitationDirectory(session).by_token_hash(
                hash_token(token), for_update=True
            )
            account = UserAccountRepository(session).get(self._account.account_id)
            if (
                invitation is None
                or account is None
                or invitation.accepted_at is not None
                or invitation.revoked_at is not None
                or invitation.expires_at <= now
                or not account.email
                or account.email.lower() != invitation.email.lower()
            ):
                raise InvitationInvalidError()
            org = OrganizationRepository(session, invitation.tenant_id).current()
            tenant = TenantRepository(session).get(invitation.tenant_id)
            if (
                org is None
                or tenant is None
                or org.kind != OrganizationKind.CUSTOMER.value
                or org.status != OrganizationStatus.ACTIVE.value
            ):
                raise InvitationInvalidError()
            members = MembershipRepository(session, invitation.tenant_id)
            existing = members.for_account(account.id)
            if existing is not None and existing.status == MembershipStatus.ACTIVE.value:
                raise ConflictError("You are already a member of this workspace.")
            if existing is not None:  # a disabled member re-invited: reactivate with the new role
                existing.role = invitation.role
                existing.status = MembershipStatus.ACTIVE.value
                existing.invited_by = invitation.invited_by
                existing.updated_at = now
                membership = existing
            else:
                membership = Membership(
                    id=uuid.uuid4(),
                    tenant_id=invitation.tenant_id,
                    user_account_id=account.id,
                    role=invitation.role,
                    status=MembershipStatus.ACTIVE.value,
                    invited_by=invitation.invited_by,
                )
                members.add(membership)
            invitation.accepted_at = now
            invitation.accepted_by = account.id
            session.flush()
            AuditService(session, invitation.tenant_id).append(
                AuditEventType.MEMBER_JOINED,
                actor_user_id=account.id,
                payload={"role": invitation.role, "invitation_id": str(invitation.id)},
            )
            return AcceptInvitationResponse(organization=_summary(membership, org, tenant))


class OrganizationService:
    """Operations inside the caller's current organization."""

    def __init__(
        self, session_factory: sessionmaker[Session], settings: Settings, ctx: RequestContext
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._ctx = ctx

    # ---------------------------------------------------------------- organization
    def detail(self) -> OrganizationDetail:
        self._ctx.require(Permission.READ)
        require_customer_org(self._ctx)
        with self._factory() as session:
            org = OrganizationRepository(session, self._ctx.tenant_id).current()
            tenant = TenantRepository(session).get(self._ctx.tenant_id)
            active = MembershipRepository(session, self._ctx.tenant_id).active_count()
        if org is None or tenant is None:
            raise NotFoundError("Organization not found.")
        return OrganizationDetail(
            organization_id=tenant.id,
            name=tenant.name,
            slug=tenant.slug,
            kind=org.kind,
            status=org.status,
            plan=org.plan,
            data_retention_days=org.data_retention_days,
            created_at=org.created_at,
            role=self._ctx.org_role or OrgRole.VIEWER,
            active_members=active,
        )

    def update(self, body: UpdateOrganizationRequest) -> OrganizationDetail:
        self._ctx.require(Permission.ORG_SETTINGS)
        require_customer_org(self._ctx)
        changes: dict[str, object] = {}
        with self._factory() as session, session.begin():
            org = OrganizationRepository(session, self._ctx.tenant_id).current(for_update=True)
            tenant = TenantRepository(session).get(self._ctx.tenant_id)
            if org is None or tenant is None:
                raise NotFoundError("Organization not found.")
            if body.name is not None and body.name != tenant.name:
                tenant.name = body.name
                changes["name"] = True
            if "data_retention_days" in body.model_fields_set:
                org.data_retention_days = body.data_retention_days
                changes["data_retention_days"] = body.data_retention_days
            org.updated_at = datetime.now(UTC)
            if changes:
                AuditService(session, self._ctx.tenant_id).append(
                    AuditEventType.ORGANIZATION_UPDATED,
                    actor_user_id=self._ctx.user_id,
                    payload=changes,
                )
        return self.detail()

    # ---------------------------------------------------------------- members
    def members(self) -> MembersResponse:
        self._ctx.require(Permission.MEMBERS_MANAGE)
        require_customer_org(self._ctx)
        with self._factory() as session:
            rows = MembershipRepository(session, self._ctx.tenant_id).list()
            accounts = UserAccountRepository(session)
            views = []
            for m in rows:
                acct = accounts.get(m.user_account_id)
                views.append(
                    MemberView(
                        membership_id=m.id,
                        email=acct.email if acct else None,
                        display_name=acct.display_name if acct else None,
                        role=OrgRole(m.role),
                        status=MembershipStatus(m.status),
                        joined_at=m.created_at,
                        is_you=m.id == self._ctx.membership_id,
                    )
                )
        return MembersResponse(members=views)

    def update_member(self, membership_id: uuid.UUID, body: UpdateMemberRequest) -> MemberView:
        self._ctx.require(Permission.MEMBERS_MANAGE)
        require_customer_org(self._ctx)
        actor = self._ctx.org_role or OrgRole.VIEWER
        with self._factory() as session, session.begin():
            repo = MembershipRepository(session, self._ctx.tenant_id)
            owners = repo.lock_active_owners()
            member = repo.get_for_update(membership_id)
            if member is None:
                raise NotFoundError("Member not found.")
            current_role = OrgRole(member.role)
            new_role = body.role or current_role
            new_status = body.status or MembershipStatus(member.status)
            if current_role is OrgRole.OWNER and actor is not OrgRole.OWNER:
                raise ForbiddenError("Only an owner can change an owner's membership.")
            if not can_assign(actor, new_role):
                raise ForbiddenError("Your role cannot grant that role.")
            if (
                member.id == self._ctx.membership_id
                and new_role != current_role
                and (actor is not OrgRole.OWNER or new_role is OrgRole.OWNER)
            ):
                raise ForbiddenError("You cannot change your own role.")
            if member.id == self._ctx.membership_id and new_status != MembershipStatus.ACTIVE:
                raise ForbiddenError("You cannot disable your own membership; leave instead.")
            was_active_owner = (
                current_role is OrgRole.OWNER and member.status == MembershipStatus.ACTIVE.value
            )
            stays_active_owner = new_role is OrgRole.OWNER and new_status is MembershipStatus.ACTIVE
            if was_active_owner and not stays_active_owner and len(owners) <= 1:
                raise LastOwnerError()
            audit = AuditService(session, self._ctx.tenant_id)
            if new_role != current_role:
                audit.append(
                    AuditEventType.MEMBER_ROLE_CHANGED,
                    actor_user_id=self._ctx.user_id,
                    payload={
                        "membership_id": str(member.id),
                        "from": current_role.value,
                        "to": new_role.value,
                    },
                )
            if new_status.value != member.status:
                audit.append(
                    AuditEventType.MEMBER_STATUS_CHANGED,
                    actor_user_id=self._ctx.user_id,
                    payload={
                        "membership_id": str(member.id),
                        "from": member.status,
                        "to": new_status.value,
                    },
                )
            member.role = new_role.value
            member.status = new_status.value
            member.updated_at = datetime.now(UTC)
            session.flush()
            acct = UserAccountRepository(session).get(member.user_account_id)
            return MemberView(
                membership_id=member.id,
                email=acct.email if acct else None,
                display_name=acct.display_name if acct else None,
                role=new_role,
                status=new_status,
                joined_at=member.created_at,
                is_you=member.id == self._ctx.membership_id,
            )

    def remove_member(self, membership_id: uuid.UUID) -> None:
        """Remove a member (admins/owners) or leave (any member removing their own membership).
        The removed account loses access on its very next request."""
        require_customer_org(self._ctx)
        leaving = membership_id == self._ctx.membership_id
        if not leaving:
            self._ctx.require(Permission.MEMBERS_MANAGE)
        actor = self._ctx.org_role or OrgRole.VIEWER
        with self._factory() as session, session.begin():
            repo = MembershipRepository(session, self._ctx.tenant_id)
            owners = repo.lock_active_owners()
            member = repo.get_for_update(membership_id)
            if member is None:
                raise NotFoundError("Member not found.")
            is_owner = member.role == OrgRole.OWNER.value
            if is_owner and not leaving and actor is not OrgRole.OWNER:
                raise ForbiddenError("Only an owner can remove an owner.")
            if is_owner and member.status == MembershipStatus.ACTIVE.value and len(owners) <= 1:
                raise LastOwnerError()
            AuditService(session, self._ctx.tenant_id).append(
                AuditEventType.MEMBER_REMOVED,
                actor_user_id=self._ctx.user_id,
                payload={"membership_id": str(member.id), "role": member.role, "left": leaving},
            )
            session.delete(member)

    # ---------------------------------------------------------------- invitations
    def invitations(self) -> InvitationsResponse:
        self._ctx.require(Permission.MEMBERS_MANAGE)
        require_customer_org(self._ctx)
        with self._factory() as session:
            rows = InvitationRepository(session, self._ctx.tenant_id).list_open(datetime.now(UTC))
        return InvitationsResponse(invitations=[self._invitation_view(i) for i in rows])

    def invite(self, body: InvitationCreateRequest) -> InvitationCreatedResponse:
        self._ctx.require(Permission.MEMBERS_MANAGE)
        require_customer_org(self._ctx)
        actor = self._ctx.org_role or OrgRole.VIEWER
        if not can_assign(actor, body.role):
            raise ForbiddenError("Your role cannot invite someone with that role.")
        token = secrets.token_urlsafe(32)
        now = datetime.now(UTC)
        limits = self._settings.plan_limits
        with self._factory() as session, session.begin():
            org = OrganizationRepository(session, self._ctx.tenant_id).current()
            plan = limits.get(org.plan if org else "trial", limits["trial"])
            max_members = plan.get("max_members", 0)
            members = MembershipRepository(session, self._ctx.tenant_id)
            pending = len(InvitationRepository(session, self._ctx.tenant_id).list_open(now))
            if max_members and members.active_count() + pending >= max_members:
                raise QuotaExceededError(
                    "This workspace has reached its member limit for its plan.",
                    retry_after_seconds=86_400,
                )
            invitation = Invitation(
                id=uuid.uuid4(),
                tenant_id=self._ctx.tenant_id,
                email=body.email.lower(),
                role=body.role.value,
                token_hash=hash_token(token),
                invited_by=self._ctx.user_id,
                created_at=now,
                expires_at=now + timedelta(hours=self._settings.invitation_ttl_hours),
            )
            InvitationRepository(session, self._ctx.tenant_id).add(invitation)
            session.flush()
            AuditService(session, self._ctx.tenant_id).append(
                AuditEventType.MEMBER_INVITED,
                actor_user_id=self._ctx.user_id,
                # the address is masked by the audit redactor; the token is never logged
                payload={"invitation_id": str(invitation.id), "role": body.role.value},
            )
            view = self._invitation_view(invitation)
        # The token travels in the URL *fragment*, which browsers never send to any server.
        path = f"/invite#token={token}"
        base = self._settings.frontend_base_url.rstrip("/")
        return InvitationCreatedResponse(
            invitation=view,
            token=token,
            accept_path=path,
            accept_url=f"{base}{path}" if base else None,
        )

    def revoke_invitation(self, invitation_id: uuid.UUID) -> None:
        self._ctx.require(Permission.MEMBERS_MANAGE)
        require_customer_org(self._ctx)
        with self._factory() as session, session.begin():
            result = session.execute(
                update(Invitation)
                .where(
                    Invitation.tenant_id == self._ctx.tenant_id,
                    Invitation.id == invitation_id,
                    Invitation.accepted_at.is_(None),
                    Invitation.revoked_at.is_(None),
                )
                .values(revoked_at=datetime.now(UTC))
            )
            if result.rowcount == 0:  # type: ignore[attr-defined]
                raise NotFoundError("Invitation not found.")
            AuditService(session, self._ctx.tenant_id).append(
                AuditEventType.INVITATION_REVOKED,
                actor_user_id=self._ctx.user_id,
                payload={"invitation_id": str(invitation_id)},
            )

    @staticmethod
    def _invitation_view(i: Invitation) -> InvitationView:
        return InvitationView(
            invitation_id=i.id,
            email=i.email,
            role=OrgRole(i.role),
            created_at=i.created_at,
            expires_at=i.expires_at,
        )


__all__ = [
    "AccountOrganizationService",
    "OrganizationService",
    "hash_token",
    "require_customer_org",
]
