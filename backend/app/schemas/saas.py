"""Request/response contracts of the Phase 5 SaaS endpoints.

Request bodies are strict (``extra="forbid"``): a ``tenant_id``, ``organization_id``, ``owner`` or
``permissions`` field that an endpoint does not define is a 422, never silently ignored. Responses
never carry credentials, token hashes, storage keys or other organizations' data.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.core.enums import DocumentType, MembershipStatus, OrgRole, TicketPriority, TicketStatus
from app.schemas._base import _Strict

Name = Annotated[str, StringConstraints(min_length=2, max_length=120, strip_whitespace=True)]
#: Deliberately simple: a syntactically plausible address; ownership is proven by Supabase sign-in.
Email = Annotated[
    str,
    StringConstraints(
        min_length=3, max_length=320, strip_whitespace=True, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    ),
]
Key = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{8,100}$")]


# ---------------------------------------------------------------- organizations
class OrganizationSummary(BaseModel):
    organization_id: uuid.UUID
    name: str
    slug: str
    kind: str
    plan: str
    role: OrgRole
    membership_status: MembershipStatus


class OrganizationListResponse(BaseModel):
    organizations: list[OrganizationSummary]
    can_create: bool
    max_organizations: int


class CreateOrganizationRequest(_Strict):
    name: Name


class OrganizationDetail(BaseModel):
    organization_id: uuid.UUID
    name: str
    slug: str
    kind: str
    status: str
    plan: str
    data_retention_days: int | None = None
    created_at: datetime
    role: OrgRole
    active_members: int


class UpdateOrganizationRequest(_Strict):
    name: Name | None = None
    data_retention_days: Annotated[int, Field(ge=30, le=3650)] | None = None


class DeleteOrganizationRequest(_Strict):
    #: Must equal the organization's current name (typed confirmation).
    confirm_name: Annotated[str, StringConstraints(min_length=1, max_length=200)]


class DeletionReport(BaseModel):
    organization_id: uuid.UUID
    deleted: bool
    row_counts: dict[str, int]
    integration_revocations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- members / invitations
class MemberView(BaseModel):
    membership_id: uuid.UUID
    email: str | None
    display_name: str | None
    role: OrgRole
    status: MembershipStatus
    joined_at: datetime
    is_you: bool


class MembersResponse(BaseModel):
    members: list[MemberView]


class UpdateMemberRequest(_Strict):
    role: OrgRole | None = None
    status: MembershipStatus | None = None


class InvitationCreateRequest(_Strict):
    email: Email
    role: OrgRole


class InvitationView(BaseModel):
    invitation_id: uuid.UUID
    email: str
    role: OrgRole
    created_at: datetime
    expires_at: datetime


class InvitationsResponse(BaseModel):
    invitations: list[InvitationView]


class InvitationCreatedResponse(BaseModel):
    invitation: InvitationView
    #: Shown exactly once; only its SHA-256 is stored. Share it with the invitee directly.
    token: str
    accept_path: str
    accept_url: str | None = None


class AcceptInvitationRequest(_Strict):
    token: Annotated[str, StringConstraints(min_length=20, max_length=200)]


class AcceptInvitationResponse(BaseModel):
    organization: OrganizationSummary


class DeleteAccountRequest(_Strict):
    confirm: Literal["DELETE MY ACCOUNT"]


class AccountDeletionReport(BaseModel):
    deleted: bool
    memberships_removed: int
    #: ``deleted`` | ``not_configured`` (no service-role key) | ``failed`` (local data still erased)
    identity_provider: str


# ---------------------------------------------------------------- customers / tickets
class CustomerView(BaseModel):
    id: uuid.UUID
    external_ref: str
    name: str
    plan: str
    product_version: str | None = None
    status: str
    created_at: datetime


class CustomerListResponse(BaseModel):
    items: list[CustomerView]


class CreateCustomerRequest(_Strict):
    external_ref: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,100}$")]
    name: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    plan: Annotated[str, StringConstraints(min_length=1, max_length=50)] = "standard"
    product_version: Annotated[str, StringConstraints(max_length=50)] | None = None
    status: Literal["active", "trial", "suspended", "churned"] = "active"


class CreateTicketRequest(_Strict):
    customer_id: uuid.UUID | None = None
    customer_external_ref: (
        Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,100}$")] | None
    ) = None
    customer_name: Annotated[str, StringConstraints(min_length=1, max_length=200)] | None = None
    ticket_ref: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,40}$")] | None = None
    subject: Annotated[str, StringConstraints(min_length=3, max_length=250)]
    message: Annotated[str, StringConstraints(min_length=3, max_length=20_000)]
    priority: TicketPriority = TicketPriority.NORMAL
    integration_key: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,80}$")] | None = None


class UpdateTicketRequest(_Strict):
    status: TicketStatus | None = None
    priority: TicketPriority | None = None


class TicketCreatedResponse(BaseModel):
    id: uuid.UUID
    ticket_ref: str
    customer_id: uuid.UUID


class ImportRowError(BaseModel):
    row: int
    field: str | None = None
    message: str


class ImportResult(BaseModel):
    imported: int
    customers_created: int
    errors: list[ImportRowError] = Field(default_factory=list)


class TicketMessageView(BaseModel):
    id: uuid.UUID
    author_type: str
    author_name: str | None = None
    body: str
    is_internal: bool
    created_at: datetime


class TicketMessagesResponse(BaseModel):
    ticket_id: uuid.UUID
    messages: list[TicketMessageView]


class CreateMessageRequest(_Strict):
    author_type: Literal["customer", "agent"] = "agent"
    body: Annotated[str, StringConstraints(min_length=1, max_length=20_000)]
    is_internal: bool = False


# ---------------------------------------------------------------- documents
DocumentState = Literal["queued", "processing", "ready", "failed", "duplicate"]


class DocumentView(BaseModel):
    document_id: uuid.UUID
    title: str
    document_type: str
    original_filename: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    state: DocumentState
    #: Sanitised failure reason (exception class + first line; never document content).
    error: str | None = None
    chunk_count: int
    created_at: datetime
    ingested_at: datetime | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentView]
    max_upload_bytes: int
    allowed_extensions: list[str]


class DocumentLinkResponse(BaseModel):
    url: str
    expires_at: datetime


class UploadParams(_Strict):
    title: Annotated[str, StringConstraints(min_length=1, max_length=250)]
    document_type: DocumentType = DocumentType.FAQ
    filename: Annotated[str, StringConstraints(min_length=1, max_length=255)]


# ---------------------------------------------------------------- jobs / progress
class JobErrorView(BaseModel):
    code: str
    message: str


class JobView(BaseModel):
    job_id: uuid.UUID
    kind: str
    status: str
    ticket_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None
    document_id: uuid.UUID | None = None
    connection_id: uuid.UUID | None = None
    attempts: int
    max_attempts: int
    cancel_requested: bool
    created_at: datetime
    updated_at: datetime | None = None
    finished_at: datetime | None = None
    run_after: datetime | None = None
    error: JobErrorView | None = None


class JobListResponse(BaseModel):
    items: list[JobView]


class RunEventView(BaseModel):
    attempt: int
    seq: int
    node: str
    status: str
    duration_ms: float | None = None
    created_at: datetime


class RunEventsResponse(BaseModel):
    run_id: uuid.UUID
    events: list[RunEventView]


# ---------------------------------------------------------------- usage
class UsageKindTotal(BaseModel):
    kind: str
    records: int
    quantity: int
    input_tokens: int
    output_tokens: int


class UsageResponse(BaseModel):
    plan: str
    period: Literal["utc_day"] = "utc_day"
    period_start: datetime
    resets_at: datetime
    limits: dict[str, int]
    used: dict[str, int]
    today_by_kind: list[UsageKindTotal]
    #: Token counts are exactly what the provider reported; runs without a report count as 0
    #: tokens and are listed under ``token_source=unavailable``.
    token_counting: str = "provider_reported"  # noqa: S105 - a label, not a secret


# ---------------------------------------------------------------- integrations
class ConnectionView(BaseModel):
    connection_id: uuid.UUID
    provider: str
    subdomain: str
    status: str
    scopes: list[str]
    created_at: datetime
    connected_at: datetime | None = None
    last_sync_at: datetime | None = None
    last_sync_status: str | None = None
    last_error_code: str | None = None
    last_error_message: str | None = None
    tickets_synced: int
    webhook_configured: bool
    webhook_path: str
    note_write_enabled: bool


class IntegrationsResponse(BaseModel):
    zendesk_configured: bool
    connections: list[ConnectionView]


class ConnectStartRequest(_Strict):
    subdomain: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]


class ConnectStartResponse(BaseModel):
    authorize_url: str
    expires_at: datetime


class ConnectCompleteRequest(_Strict):
    code: Annotated[str, StringConstraints(min_length=4, max_length=2000)]
    state: Annotated[str, StringConstraints(min_length=20, max_length=200)]


class WebhookSecretRequest(_Strict):
    secret: Annotated[str, StringConstraints(min_length=16, max_length=500)]


class NoteRequest(_Strict):
    idempotency_key: Key
    #: The reviewer explicitly confirmed posting the reviewed draft as an internal note.
    confirm: Literal[True]


class NoteResponse(BaseModel):
    write_id: uuid.UUID
    status: str
    idempotent_replay: bool = False


class SyncResponse(BaseModel):
    job: JobView
    already_queued: bool


class AuditEventsResponse(BaseModel):
    events: list[dict[str, Any]]
