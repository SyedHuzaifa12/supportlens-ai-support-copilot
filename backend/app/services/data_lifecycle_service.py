"""Organization export and erasure (docs/18 C-4) and account deletion (A-3).

Export (``organization.export``): every row the organization owns, as JSON, minus secrets
(credential ciphertexts, token hashes, OAuth verifiers) and embedding vectors. Uploaded document
text is included (it is the customer's own data). An audit event records that an export happened.

Erasure (``organization.delete``, owners only, typed confirmation): Zendesk tokens are revoked (best
effort), then one transaction deletes every row of the tenant in foreign-key order. The append-only
triggers on ``audit_events`` and ``usage_records`` allow DELETE only for the tenant named in the
transaction-local setting ``supportlens.purge_tenant`` (migration 0004), so the erasure path cannot
touch another tenant and nothing else can delete history. A platform row in
``organization_deletions`` keeps the row counts (no content).

Account deletion: refused while the account is the last active owner of an organization (transfer
or delete the organization first). Otherwise its memberships are removed and the account is
tombstoned (email and name erased, status ``deleted``); tenant audit rows keep their actor id, which
now resolves to "deleted user". Tokens of a deleted account are refused (401). If a service-role key
is configured, the Supabase Auth user is deleted too (which also revokes its refresh tokens);
otherwise that step is reported as ``not_configured``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.enums import AccountStatus, ConnectionStatus, MembershipStatus, OrgRole
from app.core.exceptions import ConflictError, ForbiddenError, LastOwnerError, NotFoundError
from app.core.logging import get_logger
from app.core.permissions import Permission
from app.core.security import RequestContext
from app.db.models import OrganizationDeletion
from app.db.repositories import TenantRepository
from app.db.repositories.identity import MembershipDirectory, UserAccountRepository
from app.db.repositories.saas import IntegrationConnectionRepository, MembershipRepository
from app.schemas.saas import AccountDeletionReport, DeletionReport
from app.services.audit_service import AuditEventType, AuditService
from app.services.identity_service import AccountContext
from app.services.organization_service import require_customer_org

log = get_logger(__name__)

#: (table, export columns or None for all, secret columns never exported), in FK-safe delete order.
TENANT_TABLES: list[tuple[str, frozenset[str]]] = [
    ("integration_writes", frozenset()),
    ("webhook_deliveries", frozenset()),
    ("oauth_states", frozenset({"code_verifier_enc", "state_hash"})),
    ("run_events", frozenset()),
    ("usage_records", frozenset()),
    ("background_jobs", frozenset()),
    ("audit_events", frozenset()),
    ("proposed_actions", frozenset()),
    ("analysis_runs", frozenset()),
    ("ticket_messages", frozenset()),
    ("tickets", frozenset()),
    (
        "integration_connections",
        frozenset({"access_token_enc", "refresh_token_enc", "webhook_secret_enc", "sync_cursor"}),
    ),
    ("document_objects", frozenset({"content"})),
    ("document_chunks", frozenset({"embedding"})),
    ("knowledge_documents", frozenset()),
    ("sync_events", frozenset()),
    ("application_logs", frozenset()),
    ("integrations", frozenset()),
    ("customers", frozenset()),
    ("invitations", frozenset({"token_hash"})),
    ("memberships", frozenset()),
]


def _jsonable(value: Any) -> Any:
    if isinstance(value, uuid.UUID | datetime):
        return str(value)
    if isinstance(value, bytes | memoryview):
        return None
    return value


class OrganizationDataService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        ctx: RequestContext,
        revoke: Callable[[uuid.UUID, uuid.UUID], str] | None = None,
    ) -> None:
        self._factory = session_factory
        self._ctx = ctx
        #: (tenant, connection) -> revocation outcome; injected by the route (Zendesk client).
        self._revoke = revoke

    def export(self) -> dict[str, Any]:
        self._ctx.require(Permission.ORG_EXPORT)
        require_customer_org(self._ctx)
        tenant = self._ctx.tenant_id
        out: dict[str, Any] = {
            "format": "supportlens.organization_export.v1",
            "organization_id": str(tenant),
            "exported_at": datetime.now(UTC).isoformat(),
            "excluded": "credential ciphertexts, token hashes, OAuth verifiers, embedding vectors",
            "tables": {},
        }
        with self._factory() as session, session.begin():
            t = TenantRepository(session).get(tenant)
            out["organization"] = {"name": t.name if t else None, "slug": t.slug if t else None}
            for table, secret in reversed(TENANT_TABLES):
                if table == "document_objects":
                    rows = (
                        session.execute(
                            text(
                                "SELECT document_id, size_bytes, sha256, "
                                "convert_from(content, 'UTF8') AS text "
                                "FROM document_objects WHERE tenant_id = :t"
                            ),
                            {"t": tenant},
                        )
                        .mappings()
                        .all()
                    )
                else:
                    rows = (
                        session.execute(
                            text(f"SELECT * FROM {table} WHERE tenant_id = :t"),  # noqa: S608 - fixed names
                            {"t": tenant},
                        )
                        .mappings()
                        .all()
                    )
                out["tables"][table] = [
                    {k: _jsonable(v) for k, v in r.items() if k not in secret} for r in rows
                ]
            AuditService(session, tenant).append(
                AuditEventType.ORGANIZATION_EXPORTED,
                actor_user_id=self._ctx.user_id,
                payload={"tables": len(TENANT_TABLES)},
            )
        return out

    def delete(self, confirm_name: str) -> DeletionReport:
        self._ctx.require(Permission.ORG_DELETE)
        require_customer_org(self._ctx)
        tenant = self._ctx.tenant_id
        with self._factory() as session:
            t = TenantRepository(session).get(tenant)
            if t is None:
                raise NotFoundError("Organization not found.")
            if confirm_name.strip() != t.name:
                raise ConflictError("Type the organization's exact name to confirm deletion.")
            live = [
                c.id
                for c in IntegrationConnectionRepository(session, tenant).list()
                if c.status != ConnectionStatus.DISCONNECTED.value
            ]
        revocations = [self._revoke(tenant, cid) for cid in live] if self._revoke else []
        counts: dict[str, int] = {}
        with self._factory() as session, session.begin():
            session.execute(
                text("SELECT set_config('supportlens.purge_tenant', :t, true)"), {"t": str(tenant)}
            )
            for table, _secret in TENANT_TABLES:
                result = session.execute(
                    text(f"DELETE FROM {table} WHERE tenant_id = :t"),  # noqa: S608 - fixed names
                    {"t": tenant},
                )
                counts[table] = int(result.rowcount or 0)  # type: ignore[attr-defined]
            session.execute(text("DELETE FROM organizations WHERE tenant_id = :t"), {"t": tenant})
            session.execute(text("DELETE FROM tenants WHERE id = :t"), {"t": tenant})
            session.add(
                OrganizationDeletion(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    deleted_by=self._ctx.user_id,
                    row_counts=counts,
                )
            )
        log.info("organization_deleted", tenant_id=str(tenant), rows=sum(counts.values()))
        return DeletionReport(
            organization_id=tenant,
            deleted=True,
            row_counts=counts,
            integration_revocations=revocations,
        )


class AccountService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        account: AccountContext,
        http: httpx.Client | None = None,
    ) -> None:
        self._factory = session_factory
        self._settings = settings
        self._account = account
        self._http = http

    def delete(self) -> AccountDeletionReport:
        account_id = self._account.account_id
        removed = 0
        with self._factory() as session, session.begin():
            for membership, _org, _tenant in MembershipDirectory(session).for_account(account_id):
                repo = MembershipRepository(session, membership.tenant_id)
                owners = repo.lock_active_owners()
                if (
                    membership.role == OrgRole.OWNER.value
                    and membership.status == MembershipStatus.ACTIVE.value
                    and len(owners) <= 1
                ):
                    raise LastOwnerError()
            for membership, _org, _tenant in MembershipDirectory(session).for_account(account_id):
                AuditService(session, membership.tenant_id).append(
                    AuditEventType.MEMBER_REMOVED,
                    actor_user_id=account_id,
                    payload={"membership_id": str(membership.id), "account_deleted": True},
                )
                session.delete(membership)
                removed += 1
            account = UserAccountRepository(session).get(account_id)
            if account is None or account.is_demo:
                raise ForbiddenError("This account cannot be deleted here.")
            account.status = AccountStatus.DELETED.value
            account.email = None
            account.display_name = None
            account.deleted_at = datetime.now(UTC)
        return AccountDeletionReport(
            deleted=True, memberships_removed=removed, identity_provider=self._delete_auth_user()
        )

    def _delete_auth_user(self) -> str:
        key = self._settings.supabase_service_role_key
        if key is None or not self._settings.supabase_url:
            return "not_configured"
        secret = key.get_secret_value()
        client = self._http or httpx.Client(timeout=10.0)
        try:
            response = client.delete(
                f"{self._settings.supabase_url}/auth/v1/admin/users/{self._account.auth_subject}",
                headers={"Authorization": f"Bearer {secret}", "apikey": secret},
            )
            return (
                "deleted" if response.status_code < 300 or response.status_code == 404 else "failed"
            )
        except httpx.HTTPError:
            return "failed"
