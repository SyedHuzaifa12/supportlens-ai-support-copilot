"""Zendesk connections, sync, webhooks and the one approved write (docs/18 D-1..D-3).

Connection lifecycle (``integrations.manage``, customer organizations only):

1. ``start`` stores a single-use OAuth ``state`` (SHA-256 only) bound to this organization *and*
   this account, plus an encrypted PKCE verifier, valid 10 minutes; returns the authorize URL.
2. Zendesk redirects the browser to the frontend callback, which POSTs ``code`` + ``state`` with
   the user's bearer token. ``complete`` accepts the state only in the same organization, for the
   same account, unexpired and unused (consumed before the code exchange, so a replay fails).
   Tokens are stored AES-GCM encrypted (``app.core.crypto``) and never returned.
3. ``test`` calls ``/users/me``; ``disconnect`` revokes the token at Zendesk (best effort) and
   wipes every credential; a revoked token surfaces as ``error`` / ``ZENDESK_AUTH_REVOKED``.

Sync (worker): cursor-based incremental export, one transaction per page that upserts customers,
tickets (keyed by ``(tenant, 'zendesk', external id)``) and comments *and* advances the stored
cursor, so a crash resumes from the last committed page without duplicates. 429 reschedules the
job after ``Retry-After``; an auth failure stops it permanently and marks the connection.

Webhooks: ``POST /api/v1/webhooks/zendesk/{connection_id}`` is unauthenticated by nature; it is
accepted only with a valid HMAC-SHA256 signature over ``timestamp + body`` made with that
connection's signing secret, a timestamp within 5 minutes, and a not-yet-seen invocation id. Its
only effect is to queue (coalesce) a sync: a webhook never writes ticket data itself.

The approved write (D-3, off unless ``ZENDESK_NOTE_WRITE_ENABLED``): post a reviewed run's draft
as an *internal* note, never a public reply. The ``integration_writes`` row (unique per run and
per idempotency key) is committed before the provider call, so concurrent or repeated approvals
call Zendesk at most once; an unknown outcome (timeout) is stored as ``unknown`` and never
retried automatically.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.crypto import CryptoError, Keyring
from app.core.enums import (
    ConnectionStatus,
    CustomerStatus,
    IntegrationWriteStatus,
    JobKind,
    JobStatus,
    MessageAuthor,
    RunStatus,
    TicketSource,
    UsageKind,
)
from app.core.exceptions import (
    ConflictError,
    ForbiddenError,
    IdempotencyConflictError,
    IntegrationError,
    IntegrationNotConfiguredError,
    IntegrationNotFoundError,
    OAuthStateInvalidError,
    RateLimitedError,
    RunNotFoundError,
    WebhookSignatureError,
)
from app.core.logging import get_logger
from app.core.permissions import Permission
from app.core.rate_limit import RateLimiter
from app.core.security import RequestContext
from app.db.models import (
    BackgroundJob,
    Customer,
    IntegrationConnection,
    IntegrationWrite,
    OAuthState,
    Ticket,
    TicketMessage,
    WebhookDelivery,
)
from app.db.repositories import AnalysisRunRepository, CustomerRepository, TicketRepository
from app.db.repositories.identity import ConnectionDirectory
from app.db.repositories.saas import (
    BackgroundJobRepository,
    IntegrationConnectionRepository,
    IntegrationWriteRepository,
    OAuthStateRepository,
    TicketMessageRepository,
    WebhookDeliveryRepository,
)
from app.integrations.zendesk import (
    SUBDOMAIN,
    ZendeskAuthError,
    ZendeskClient,
    ZendeskError,
    ZendeskRateLimited,
    scopes_for,
)
from app.schemas.saas import (
    ConnectCompleteRequest,
    ConnectionView,
    ConnectStartRequest,
    ConnectStartResponse,
    IntegrationsResponse,
    NoteRequest,
    NoteResponse,
    SyncResponse,
)
from app.services.audit_service import AuditEventType, AuditService
from app.services.job_service import job_view
from app.services.organization_service import require_customer_org
from app.services.usage_service import record_usage

log = get_logger(__name__)

PROVIDER = "zendesk"
STATE_TTL = timedelta(minutes=10)
WEBHOOK_TOLERANCE_SECONDS = 300
MAX_WEBHOOK_BYTES = 65_536
NOTE_HEADER = (
    "[SupportLens draft - reviewed and approved by a support agent. "
    "Internal note: not visible to the customer.]"
)
_STATUS_MAP = {
    "new": "open",
    "open": "open",
    "pending": "in_progress",
    "hold": "in_progress",
    "solved": "resolved",
    "closed": "resolved",
}
_PRIORITY = {"low", "normal", "high", "urgent"}

ClientFactory = Callable[[str], ZendeskClient]


def _aad(tenant: uuid.UUID, ref: uuid.UUID | str, field: str) -> str:
    return f"{tenant}:{ref}:{field}"


@dataclass(slots=True)
class IntegrationDeps:
    settings: Settings
    session_factory: sessionmaker[Session]
    #: Builds a client for a subdomain (tests inject one over ``httpx.MockTransport``).
    client_factory: ClientFactory | None = None
    webhook_limiter: RateLimiter | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    @property
    def configured(self) -> bool:
        s = self.settings
        return bool(
            s.zendesk_client_id and s.zendesk_client_secret and s.integration_encryption_keys
        )

    def keyring(self) -> Keyring:
        keys = self.settings.integration_encryption_keys
        if keys is None:
            raise IntegrationNotConfiguredError(
                "Integration credentials encryption is not configured."
            )
        try:
            return Keyring.parse(keys.get_secret_value())
        except CryptoError as exc:
            raise IntegrationNotConfiguredError(
                f"Invalid encryption key configuration: {exc}"
            ) from None

    def client(self, subdomain: str) -> ZendeskClient:
        if self.client_factory is not None:
            return self.client_factory(subdomain)
        s = self.settings
        if not (s.zendesk_client_id and s.zendesk_client_secret):
            raise IntegrationNotConfiguredError("Zendesk is not configured on this server.")
        return ZendeskClient(
            subdomain,
            client_id=s.zendesk_client_id,
            client_secret=s.zendesk_client_secret.get_secret_value(),
            http=httpx.Client(timeout=s.zendesk_http_timeout_seconds, follow_redirects=False),
        )


def connection_view(conn: IntegrationConnection, settings: Settings) -> ConnectionView:
    return ConnectionView(
        connection_id=conn.id,
        provider=conn.provider,
        subdomain=conn.subdomain,
        status=conn.status,
        scopes=[s for s in conn.scopes.split() if s],
        created_at=conn.created_at,
        connected_at=conn.connected_at,
        last_sync_at=conn.last_sync_at,
        last_sync_status=conn.last_sync_status,
        last_error_code=conn.last_error_code,
        last_error_message=conn.last_error_message,
        tickets_synced=conn.tickets_synced,
        webhook_configured=conn.webhook_secret_enc is not None,
        webhook_path=f"/api/v1/webhooks/zendesk/{conn.id}",
        note_write_enabled=settings.zendesk_note_write_enabled,
    )


class CredentialStore:
    """Decrypt/refresh/store the tokens of one connection (keys never leave this object)."""

    def __init__(self, deps: IntegrationDeps) -> None:
        self._deps = deps
        self._keys = deps.keyring()

    def store(self, conn: IntegrationConnection, access: str, refresh: str | None) -> None:
        conn.access_token_enc = self._keys.encrypt(access, _aad(conn.tenant_id, conn.id, "access"))
        conn.refresh_token_enc = (
            self._keys.encrypt(refresh, _aad(conn.tenant_id, conn.id, "refresh"))
            if refresh
            else None
        )

    def access_token(self, session: Session, conn: IntegrationConnection) -> str:
        if conn.access_token_enc is None:
            raise ZendeskAuthError("The connection has no stored credential.")
        try:
            token = self._keys.decrypt(
                conn.access_token_enc, _aad(conn.tenant_id, conn.id, "access")
            )
        except CryptoError:
            raise ZendeskAuthError("The stored credential could not be decrypted.") from None
        expires = conn.token_expires_at
        if expires is not None and expires <= self._deps.clock() + timedelta(seconds=60):
            if conn.refresh_token_enc is None:
                raise ZendeskAuthError("The Zendesk access token expired.")
            refresh = self._keys.decrypt(
                conn.refresh_token_enc, _aad(conn.tenant_id, conn.id, "refresh")
            )
            tokens = self._deps.client(conn.subdomain).refresh(refresh)
            self.store(conn, tokens.access_token, tokens.refresh_token or refresh)
            conn.token_expires_at = tokens.expires_at
            conn.updated_at = self._deps.clock()
            session.flush()
            token = tokens.access_token
        elif self._keys.needs_rotation(conn.access_token_enc):
            refresh_plain = (
                self._keys.decrypt(conn.refresh_token_enc, _aad(conn.tenant_id, conn.id, "refresh"))
                if conn.refresh_token_enc
                else None
            )
            self.store(conn, token, refresh_plain)  # re-encrypt under the active key
        return token

    def webhook_secret(self, conn: IntegrationConnection) -> str | None:
        if conn.webhook_secret_enc is None:
            return None
        try:
            return self._keys.decrypt(
                conn.webhook_secret_enc, _aad(conn.tenant_id, conn.id, "webhook")
            )
        except CryptoError:
            return None

    def set_webhook_secret(self, conn: IntegrationConnection, secret: str) -> None:
        conn.webhook_secret_enc = self._keys.encrypt(
            secret, _aad(conn.tenant_id, conn.id, "webhook")
        )


def _sanitise(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, ZendeskError):
        return exc.code, exc.message[:300]
    return "INTEGRATION_ERROR", f"{type(exc).__name__}"


def _enqueue_sync(
    session: Session,
    tenant: uuid.UUID,
    conn_id: uuid.UUID,
    settings: Settings,
    requested_by: uuid.UUID | None,
    delay_seconds: int = 0,
) -> tuple[BackgroundJob, bool]:
    jobs = BackgroundJobRepository(session, tenant)
    existing = jobs.queued_sync_for_connection(conn_id)
    if existing is not None:
        return existing, True
    job = BackgroundJob(
        id=uuid.uuid4(),
        tenant_id=tenant,
        kind=JobKind.ZENDESK_SYNC.value,
        status=JobStatus.QUEUED.value,
        connection_id=conn_id,
        requested_by=requested_by,
        max_attempts=settings.sync_job_attempt_limit,
        run_after=datetime.now(UTC) + timedelta(seconds=delay_seconds),
        payload={},
    )
    jobs.add(job)
    session.flush()
    return job, False


# ==============================================================================================
# organization-facing connection management
# ==============================================================================================
class IntegrationService:
    def __init__(self, deps: IntegrationDeps, ctx: RequestContext) -> None:
        self._d = deps
        self._ctx = ctx

    def _manage(self) -> None:
        self._ctx.require_write()
        self._ctx.require(Permission.INTEGRATION_MANAGE)
        require_customer_org(self._ctx)

    def list(self) -> IntegrationsResponse:
        self._ctx.require(Permission.READ)
        if not self._ctx.is_customer_org:
            # the public demo / demo tenant never sees (or reaches) a customer integration
            return IntegrationsResponse(zendesk_configured=False, connections=[])
        with self._d.session_factory() as session:
            rows = IntegrationConnectionRepository(session, self._ctx.tenant_id).list()
            return IntegrationsResponse(
                zendesk_configured=self._d.configured,
                connections=[connection_view(c, self._d.settings) for c in rows],
            )

    def start(self, body: ConnectStartRequest) -> ConnectStartResponse:
        self._manage()
        if not self._d.configured:
            raise IntegrationNotConfiguredError(
                "Zendesk is not configured on this server (ZENDESK_CLIENT_ID, "
                "ZENDESK_CLIENT_SECRET, ZENDESK_REDIRECT_URI, INTEGRATION_ENCRYPTION_KEYS)."
            )
        if not SUBDOMAIN.match(body.subdomain):
            raise ConflictError("Invalid Zendesk subdomain.")
        keys = self._d.keyring()
        tenant = self._ctx.tenant_id
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        now = self._d.clock()
        scopes = scopes_for(self._d.settings.zendesk_note_write_enabled)
        with self._d.session_factory() as session, session.begin():
            repo = IntegrationConnectionRepository(session, tenant)
            conn = repo.live(PROVIDER)
            if conn is not None and conn.status == ConnectionStatus.CONNECTED.value:
                raise ConflictError("Zendesk is already connected. Disconnect it first.")
            if conn is None:
                conn = IntegrationConnection(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    provider=PROVIDER,
                    subdomain=body.subdomain,
                    status=ConnectionStatus.PENDING.value,
                    scopes=" ".join(scopes),
                    created_by=self._ctx.user_id,
                )
                repo.add(conn)
            else:  # pending/error: restart on the (possibly corrected) subdomain
                conn.subdomain = body.subdomain
                conn.status = ConnectionStatus.PENDING.value
                conn.scopes = " ".join(scopes)
                conn.updated_at = now
            session.flush()
            OAuthStateRepository(session, tenant).add(
                OAuthState(
                    state_hash=hashlib.sha256(state.encode()).hexdigest(),
                    tenant_id=tenant,
                    user_account_id=self._ctx.user_id,
                    provider=PROVIDER,
                    subdomain=body.subdomain,
                    code_verifier_enc=keys.encrypt(verifier, _aad(tenant, "oauth", "verifier")),
                    created_at=now,
                    expires_at=now + STATE_TTL,
                )
            )
            AuditService(session, tenant).append(
                AuditEventType.INTEGRATION_CONNECT_STARTED,
                actor_user_id=self._ctx.user_id,
                payload={"provider": PROVIDER, "connection_id": str(conn.id)},
            )
        url = self._d.client(body.subdomain).authorize_url(
            redirect_uri=self._d.settings.zendesk_redirect_uri,
            state=state,
            code_verifier=verifier,
            scopes=scopes,
        )
        return ConnectStartResponse(authorize_url=url, expires_at=now + STATE_TTL)

    def complete(self, body: ConnectCompleteRequest) -> ConnectionView:
        self._manage()
        keys = self._d.keyring()
        tenant = self._ctx.tenant_id
        now = self._d.clock()
        state_hash = hashlib.sha256(body.state.encode()).hexdigest()
        # 1. consume the state (committed first: a replayed callback finds it used)
        with self._d.session_factory() as session, session.begin():
            row = OAuthStateRepository(session, tenant).get_for_update(state_hash)
            if (
                row is None  # unknown, or issued to another organization
                or row.user_account_id != self._ctx.user_id
                or row.consumed_at is not None
                or row.expires_at <= now
                or row.provider != PROVIDER
            ):
                raise OAuthStateInvalidError()
            row.consumed_at = now
            subdomain = row.subdomain
            try:
                verifier = keys.decrypt(row.code_verifier_enc, _aad(tenant, "oauth", "verifier"))
            except CryptoError:
                raise OAuthStateInvalidError() from None
        # 2. exchange the code (network, outside any transaction)
        try:
            tokens = self._d.client(subdomain).exchange_code(
                code=body.code,
                redirect_uri=self._d.settings.zendesk_redirect_uri,
                code_verifier=verifier,
            )
            error: tuple[str, str] | None = None
        except ZendeskError as exc:
            tokens, error = None, _sanitise(exc)
        # 3. store
        with self._d.session_factory() as session, session.begin():
            repo = IntegrationConnectionRepository(session, tenant)
            conn = repo.live(PROVIDER)
            if conn is None or conn.subdomain != subdomain:
                raise OAuthStateInvalidError()
            conn = repo.get_for_update(conn.id)
            assert conn is not None  # noqa: S101
            if tokens is None:
                assert error is not None  # noqa: S101
                conn.status = ConnectionStatus.ERROR.value
                conn.last_error_code, conn.last_error_message = error
                conn.updated_at = now
                session.flush()
                failed = True
            else:
                CredentialStore(self._d).store(conn, tokens.access_token, tokens.refresh_token)
                conn.token_expires_at = tokens.expires_at
                if tokens.scopes:
                    conn.scopes = " ".join(tokens.scopes)
                conn.status = ConnectionStatus.CONNECTED.value
                conn.connected_at = now
                conn.updated_at = now
                conn.last_error_code = conn.last_error_message = None
                AuditService(session, tenant).append(
                    AuditEventType.INTEGRATION_CONNECTED,
                    actor_user_id=self._ctx.user_id,
                    payload={"provider": PROVIDER, "connection_id": str(conn.id)},
                )
                failed = False
            view = connection_view(conn, self._d.settings)
        if failed:
            raise IntegrationError(
                f"Zendesk did not complete the connection: {view.last_error_message}"
            )
        return view

    def _connection(self, session: Session, connection_id: uuid.UUID) -> IntegrationConnection:
        conn = IntegrationConnectionRepository(session, self._ctx.tenant_id).get_for_update(
            connection_id
        )
        if conn is None:
            raise IntegrationNotFoundError()  # another organization's id looks the same
        return conn

    def test(self, connection_id: uuid.UUID) -> ConnectionView:
        self._manage()
        with self._d.session_factory() as session, session.begin():
            conn = self._connection(session, connection_id)
            if conn.status == ConnectionStatus.DISCONNECTED.value:
                raise ConflictError("This connection is disconnected.")
            try:
                token = CredentialStore(self._d).access_token(session, conn)
                self._d.client(conn.subdomain).me(token)
                conn.status = ConnectionStatus.CONNECTED.value
                conn.last_error_code = conn.last_error_message = None
            except ZendeskError as exc:
                code, message = _sanitise(exc)
                conn.last_error_code, conn.last_error_message = code, message
                if isinstance(exc, ZendeskAuthError):
                    conn.status = ConnectionStatus.ERROR.value
            conn.updated_at = self._d.clock()
            return connection_view(conn, self._d.settings)

    def disconnect(self, connection_id: uuid.UUID) -> ConnectionView:
        self._manage()
        tenant = self._ctx.tenant_id
        with self._d.session_factory() as session, session.begin():
            conn = self._connection(session, connection_id)
            revoked = "not_attempted"
            if conn.access_token_enc is not None:
                try:
                    token = CredentialStore(self._d).access_token(session, conn)
                    self._d.client(conn.subdomain).revoke(token)
                    revoked = "revoked"
                except (ZendeskError, CryptoError, IntegrationNotConfiguredError) as exc:
                    revoked = f"revoke_failed:{_sanitise(exc)[0]}"
            conn.access_token_enc = conn.refresh_token_enc = conn.webhook_secret_enc = None
            conn.token_expires_at = None
            conn.status = ConnectionStatus.DISCONNECTED.value
            conn.disconnected_at = conn.updated_at = self._d.clock()
            session.execute(
                update(BackgroundJob)
                .where(
                    BackgroundJob.tenant_id == tenant,
                    BackgroundJob.connection_id == conn.id,
                    BackgroundJob.status == JobStatus.QUEUED.value,
                )
                .values(status=JobStatus.CANCELLED.value, finished_at=self._d.clock())
            )
            AuditService(session, tenant).append(
                AuditEventType.INTEGRATION_DISCONNECTED,
                actor_user_id=self._ctx.user_id,
                payload={
                    "provider": PROVIDER,
                    "connection_id": str(conn.id),
                    "revocation": revoked,
                },
            )
            return connection_view(conn, self._d.settings)

    def set_webhook_secret(self, connection_id: uuid.UUID, secret: str) -> ConnectionView:
        self._manage()
        with self._d.session_factory() as session, session.begin():
            conn = self._connection(session, connection_id)
            if conn.status == ConnectionStatus.DISCONNECTED.value:
                raise ConflictError("This connection is disconnected.")
            CredentialStore(self._d).set_webhook_secret(conn, secret)
            conn.updated_at = self._d.clock()
            AuditService(session, self._ctx.tenant_id).append(
                AuditEventType.INTEGRATION_WEBHOOK_SECRET_SET,
                actor_user_id=self._ctx.user_id,
                payload={"connection_id": str(conn.id)},
            )
            return connection_view(conn, self._d.settings)

    def request_sync(self, connection_id: uuid.UUID) -> SyncResponse:
        self._manage()
        tenant = self._ctx.tenant_id
        with self._d.session_factory() as session, session.begin():
            conn = self._connection(session, connection_id)
            if conn.status != ConnectionStatus.CONNECTED.value:
                raise ConflictError("Connect Zendesk (and fix any error) before syncing.")
            job, already = _enqueue_sync(
                session, tenant, conn.id, self._d.settings, self._ctx.user_id
            )
            if not already:
                AuditService(session, tenant).append(
                    AuditEventType.INTEGRATION_SYNC_REQUESTED,
                    actor_user_id=self._ctx.user_id,
                    payload={"connection_id": str(conn.id), "job_id": str(job.id)},
                )
            return SyncResponse(job=job_view(job), already_queued=already)

    # ---------------------------------------------------------------- D-3: the approved write
    def post_internal_note(self, run_id: uuid.UUID, body: NoteRequest) -> NoteResponse:
        self._ctx.require_write()
        self._ctx.require(Permission.INTEGRATION_WRITE_NOTE)
        require_customer_org(self._ctx)
        if not self._d.settings.zendesk_note_write_enabled:
            raise ForbiddenError("Posting internal notes to Zendesk is not enabled on this server.")
        tenant = self._ctx.tenant_id
        kind = "zendesk_internal_note"
        with self._d.session_factory() as session, session.begin():
            writes = IntegrationWriteRepository(session, tenant)
            prior = writes.by_key(body.idempotency_key)
            if prior is not None:
                if prior.run_id != run_id:
                    raise IdempotencyConflictError()
                return NoteResponse(write_id=prior.id, status=prior.status, idempotent_replay=True)
            run = AnalysisRunRepository(session, tenant).get(run_id)
            if run is None:
                raise RunNotFoundError()
            if run.status != RunStatus.COMPLETED_AWAITING_REVIEW.value:
                raise ConflictError(
                    "Only a completed, reviewable analysis can be posted as a note."
                )
            resolution = (run.result or {}).get("resolution") or {}
            draft = resolution.get("customer_reply_draft")
            if not isinstance(draft, str) or not draft.strip():
                raise ConflictError("This analysis has no drafted resolution to post.")
            ticket = TicketRepository(session, tenant).get(run.ticket_id)
            if (
                ticket is None
                or ticket.source != TicketSource.ZENDESK.value
                or not ticket.external_id
            ):
                raise ConflictError("This ticket did not come from Zendesk.")
            conn = (
                IntegrationConnectionRepository(session, tenant).get(ticket.connection_id)
                if ticket.connection_id
                else None
            )
            if conn is None or conn.status != ConnectionStatus.CONNECTED.value:
                raise ConflictError("The Zendesk connection is not active.")
            if writes.for_run(run_id, kind) is not None:
                raise ConflictError("A note for this analysis was already requested.")
            write = IntegrationWrite(
                id=uuid.uuid4(),
                tenant_id=tenant,
                connection_id=conn.id,
                run_id=run_id,
                kind=kind,
                external_ticket_id=ticket.external_id,
                idempotency_key=body.idempotency_key,
                status=IntegrationWriteStatus.PENDING.value,
                requested_by=self._ctx.user_id,
            )
            try:
                with session.begin_nested():
                    writes.add(write)
                    session.flush()
            except IntegrityError:  # a concurrent approval won the race
                raise ConflictError("A note for this analysis was already requested.") from None
            AuditService(session, tenant).append(
                AuditEventType.INTEGRATION_NOTE_REQUESTED,
                actor_user_id=self._ctx.user_id,
                run_id=run_id,
                payload={"write_id": str(write.id), "connection_id": str(conn.id)},
            )
            summary = str(resolution.get("resolution_summary") or "").strip()
            note = f"{NOTE_HEADER}\n\n{summary}\n\nSuggested reply:\n{draft.strip()}"[:20_000]
            write_id, conn_id = write.id, conn.id
        # provider call after the pending row is committed (at most once)
        status, code = IntegrationWriteStatus.SUCCEEDED.value, None
        with self._d.session_factory() as session, session.begin():
            conn = IntegrationConnectionRepository(session, tenant).get_for_update(conn_id)
            try:
                assert conn is not None  # noqa: S101
                token = CredentialStore(self._d).access_token(session, conn)
                self._d.client(conn.subdomain).add_private_note(
                    token, ticket_external(write_id, session, tenant), note
                )
            except ZendeskError as exc:
                timed_out = exc.status is None and "time" in exc.message
                status = (
                    IntegrationWriteStatus.UNKNOWN.value
                    if timed_out
                    else IntegrationWriteStatus.FAILED.value
                )
                code = exc.code
                if isinstance(exc, ZendeskAuthError) and conn is not None:
                    conn.status = ConnectionStatus.ERROR.value
                    conn.last_error_code, conn.last_error_message = _sanitise(exc)
            row = IntegrationWriteRepository(session, tenant).get(write_id)
            assert row is not None  # noqa: S101
            row.status, row.error_code, row.completed_at = status, code, self._d.clock()
            AuditService(session, tenant).append(
                AuditEventType.INTEGRATION_NOTE_SUCCEEDED
                if status == IntegrationWriteStatus.SUCCEEDED.value
                else AuditEventType.INTEGRATION_NOTE_FAILED,
                actor_user_id=self._ctx.user_id,
                run_id=run_id,
                payload={"write_id": str(write_id), "status": status, "error_code": code},
            )
        if status != IntegrationWriteStatus.SUCCEEDED.value:
            raise IntegrationError(
                "Zendesk did not confirm the note."
                + (" Check the ticket before retrying." if status == "unknown" else "")
            )
        return NoteResponse(write_id=write_id, status=status)


def ticket_external(write_id: uuid.UUID, session: Session, tenant: uuid.UUID) -> str:
    row = IntegrationWriteRepository(session, tenant).get(write_id)
    if row is None:  # pragma: no cover - created in this request
        raise IntegrationNotFoundError()
    return row.external_ticket_id


# ==============================================================================================
# worker: incremental sync
# ==============================================================================================
class SyncRetryLater(Exception):
    def __init__(self, delay_seconds: int, code: str, message: str) -> None:
        super().__init__(message)
        self.delay_seconds = delay_seconds
        self.code = code
        self.message = message


class SyncFailed(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class ZendeskSyncService:
    def __init__(self, deps: IntegrationDeps) -> None:
        self._d = deps

    def run(self, tenant: uuid.UUID, connection_id: uuid.UUID, job_id: uuid.UUID) -> dict[str, Any]:
        settings = self._d.settings
        synced = pages = 0
        end = False
        for _ in range(settings.zendesk_sync_max_pages_per_job):
            with self._d.session_factory() as session, session.begin():
                conn = IntegrationConnectionRepository(session, tenant).get_for_update(
                    connection_id
                )
                if conn is None or conn.status != ConnectionStatus.CONNECTED.value:
                    raise SyncFailed(
                        "INTEGRATION_NOT_CONNECTED",
                        "The connection is not active.",
                        retryable=False,
                    )
                try:
                    token = CredentialStore(self._d).access_token(session, conn)
                    client = self._d.client(conn.subdomain)
                    page = client.incremental_tickets(token, cursor=conn.sync_cursor, start_time=0)
                    n = self._apply_page(session, client, token, conn, page)
                except ZendeskRateLimited as exc:
                    conn.last_sync_status = "rate_limited"
                    raise SyncRetryLater(exc.retry_after, exc.code, exc.message) from None
                except ZendeskAuthError as exc:
                    raise SyncFailed(exc.code, exc.message, retryable=False) from None
                except ZendeskError as exc:
                    raise SyncFailed(exc.code, exc.message, retryable=exc.retryable) from None
                conn.sync_cursor = page.get("after_cursor") or conn.sync_cursor
                conn.tickets_synced += n
                conn.last_sync_at = conn.updated_at = self._d.clock()
                end = bool(page.get("end_of_stream")) or not page.get("after_cursor")
                conn.last_sync_status = "complete" if end else "partial"
                conn.last_error_code = conn.last_error_message = None
                record_usage(
                    session,
                    tenant_id=tenant,
                    kind=UsageKind.INTEGRATION_SYNC,
                    quantity=n,
                    job_id=job_id,
                    details={"provider": PROVIDER, "page": pages},
                )
                synced += n
                pages += 1
                if not end and pages >= settings.zendesk_sync_max_pages_per_job:
                    _enqueue_sync(session, tenant, conn.id, settings, None, delay_seconds=5)
            if end:
                break
        return {"tickets": synced, "pages": pages, "end_of_stream": end}

    def mark_failed(
        self, tenant: uuid.UUID, connection_id: uuid.UUID, code: str, message: str, *, auth: bool
    ) -> None:
        with self._d.session_factory() as session, session.begin():
            conn = IntegrationConnectionRepository(session, tenant).get_for_update(connection_id)
            if conn is None or conn.status == ConnectionStatus.DISCONNECTED.value:
                return
            conn.last_sync_status = "failed"
            conn.last_error_code, conn.last_error_message = code, message[:300]
            if auth:
                conn.status = ConnectionStatus.ERROR.value
            conn.updated_at = self._d.clock()

    # -- mapping ----------------------------------------------------------------------------
    def _apply_page(
        self,
        session: Session,
        client: ZendeskClient,
        token: str,
        conn: IntegrationConnection,
        page: dict[str, Any],
    ) -> int:
        tickets = [t for t in page.get("tickets") or [] if isinstance(t, dict) and t.get("id")]
        tickets = [t for t in tickets if t.get("status") != "deleted"]
        requester_ids = sorted({int(t["requester_id"]) for t in tickets if t.get("requester_id")})
        org_ids = sorted({int(t["organization_id"]) for t in tickets if t.get("organization_id")})
        users = {
            int(u["id"]): u for u in client.show_many(token, "users", requester_ids) if u.get("id")
        }
        orgs = {
            int(o["id"]): o
            for o in client.show_many(token, "organizations", org_ids)
            if o.get("id")
        }
        tenant = conn.tenant_id
        customers = CustomerRepository(session, tenant)
        ticket_repo = TicketRepository(session, tenant)
        messages = TicketMessageRepository(session, tenant)
        comment_budget = self._d.settings.zendesk_sync_max_comment_fetches
        count = 0
        for raw in tickets:
            zid = int(raw["id"])
            org_id = raw.get("organization_id")
            req_id = raw.get("requester_id")
            if org_id:
                ref, name = (
                    f"zd-org-{int(org_id)}",
                    str((orgs.get(int(org_id)) or {}).get("name") or ""),
                )
            else:
                ref, name = (
                    f"zd-user-{int(req_id or 0)}",
                    str((users.get(int(req_id or 0)) or {}).get("name") or ""),
                )
            customer = customers.get_by_external_ref(ref)
            if customer is None:
                customer = Customer(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    external_ref=ref,
                    name=(name or ref)[:200],
                    plan="unknown",
                    status=CustomerStatus.ACTIVE.value,
                )
                customers.add(customer)
                session.flush()
            elif name and customer.name != name[:200]:
                customer.name = name[:200]
            subject = (str(raw.get("subject") or raw.get("raw_subject") or "(no subject)"))[:250]
            if len(subject) < 3:
                subject = (subject + " (Zendesk)")[:250]
            message = str(raw.get("description") or "(no description)")[:20_000]
            status = _STATUS_MAP.get(str(raw.get("status") or "open"), "open")
            priority = str(raw.get("priority") or "normal")
            priority = priority if priority in _PRIORITY else "normal"
            created = _parse_time(raw.get("created_at")) or self._d.clock()
            ticket = ticket_repo.get_by_external(TicketSource.ZENDESK.value, str(zid))
            if ticket is None:
                ref_t = f"ZD-{zid}"[:40]
                if ticket_repo.get_by_ref(ref_t) is not None:
                    ref_t = f"ZD-{zid}-{secrets.token_hex(2)}"[:40]
                ticket = Ticket(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    customer_id=customer.id,
                    ticket_ref=ref_t,
                    subject=subject,
                    message=message,
                    priority=priority,
                    status=status,
                    created_at=created,
                    source=TicketSource.ZENDESK.value,
                    external_id=str(zid),
                    connection_id=conn.id,
                )
                ticket_repo.add(ticket)
            else:
                ticket.subject, ticket.message = subject, message
                ticket.status, ticket.priority = status, priority
                ticket.customer_id = customer.id
                ticket.updated_at = self._d.clock()
            session.flush()
            if comment_budget > 0:
                comment_budget -= 1
                for c in client.ticket_comments(token, zid):
                    cid = c.get("id")
                    if cid is None or messages.by_external_id(ticket.id, str(cid)) is not None:
                        continue
                    author = (
                        MessageAuthor.CUSTOMER.value
                        if req_id and c.get("author_id") == req_id
                        else MessageAuthor.AGENT.value
                    )
                    messages.add(
                        TicketMessage(
                            id=uuid.uuid4(),
                            tenant_id=tenant,
                            ticket_id=ticket.id,
                            author_type=author,
                            author_name=None,
                            body=str(c.get("plain_body") or c.get("body") or "")[:20_000]
                            or "(empty)",
                            is_internal=c.get("public") is False,
                            external_id=str(cid),
                            created_at=_parse_time(c.get("created_at")) or self._d.clock(),
                        )
                    )
                session.flush()
            count += 1
        return count


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


# ==============================================================================================
# webhooks (unauthenticated endpoint; signature is the authentication)
# ==============================================================================================
def zendesk_signature(secret: str, timestamp: str, body: bytes) -> str:
    mac = hmac.new(secret.encode(), timestamp.encode() + body, hashlib.sha256).digest()
    return base64.b64encode(mac).decode()


class WebhookService:
    def __init__(self, deps: IntegrationDeps) -> None:
        self._d = deps

    def handle(
        self,
        connection_id: uuid.UUID,
        *,
        signature: str | None,
        timestamp: str | None,
        invocation_id: str | None,
        body: bytes,
        now: float | None = None,
    ) -> str:
        invalid = WebhookSignatureError("The webhook signature is not valid.")
        if not signature or not timestamp or not invocation_id or len(invocation_id) > 200:
            raise invalid
        try:
            ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
        except ValueError:
            raise invalid from None
        if abs((now if now is not None else time.time()) - ts) > WEBHOOK_TOLERANCE_SECONDS:
            raise invalid
        with self._d.session_factory() as session, session.begin():
            conn = ConnectionDirectory(session).get(connection_id)
            if conn is None or conn.status == ConnectionStatus.DISCONNECTED.value:
                raise invalid
            secret = CredentialStore(self._d).webhook_secret(conn)
            if secret is None or not hmac.compare_digest(
                zendesk_signature(secret, timestamp, body), signature
            ):
                raise invalid
            if self._d.webhook_limiter is not None:
                retry = self._d.webhook_limiter.hit(f"webhook:{conn.id}")
                if retry is not None:
                    raise RateLimitedError(
                        "Too many webhook deliveries.", retry_after_seconds=retry
                    )
            tenant = conn.tenant_id
            try:
                with session.begin_nested():
                    WebhookDeliveryRepository(session, tenant).add(
                        WebhookDelivery(
                            id=uuid.uuid4(),
                            tenant_id=tenant,
                            connection_id=conn.id,
                            delivery_id=invocation_id,
                        )
                    )
                    session.flush()
            except IntegrityError:
                return "duplicate"
            if conn.status == ConnectionStatus.CONNECTED.value:
                _enqueue_sync(session, tenant, conn.id, self._d.settings, None)
            return "accepted"
