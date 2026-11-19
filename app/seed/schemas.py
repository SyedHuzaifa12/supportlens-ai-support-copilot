"""Pydantic models validating seed files before anything touches the database.

Seed data is hand-edited JSON/Markdown; validating it here gives precise error messages
(file, record, field) instead of an opaque constraint violation halfway through a transaction.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.enums import (
    CustomerStatus,
    DocumentStatus,
    DocumentType,
    IntegrationStatus,
    LogSeverity,
    Role,
    SyncOutcome,
    TicketPriority,
    TicketStatus,
    Visibility,
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SeedTenant(_Strict):
    slug: str
    name: str
    created_at: datetime


class SeedUser(_Strict):
    tenant: str
    email: str
    display_name: str
    role: Role

    @model_validator(mode="after")
    def _normalise_email(self) -> SeedUser:
        self.email = self.email.strip().lower()
        return self


class SeedCustomer(_Strict):
    tenant: str
    external_ref: str
    name: str
    plan: str
    product_version: str | None = None
    status: CustomerStatus
    created_at: datetime


class SeedIntegration(_Strict):
    tenant: str
    customer: str  # customer external_ref
    integration_key: str
    display_name: str
    status: IntegrationStatus
    last_success_at: datetime | None = None
    last_attempt_at: datetime | None = None
    config_summary: dict[str, Any] = Field(default_factory=dict)


class SeedSyncEvent(_Strict):
    tenant: str
    customer: str
    integration_key: str
    key: str  # stable slug, unique per tenant; drives the deterministic ID
    event_type: str
    outcome: SyncOutcome
    error_code: str | None = None
    message: str | None = None
    occurred_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeedAppLog(_Strict):
    tenant: str
    customer: str | None = None
    integration_key: str | None = None
    key: str
    severity: LogSeverity
    error_code: str | None = None
    message: str
    occurred_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeedReleaseEvent(_Strict):
    key: str
    integration_key: str
    product_version: str | None = None
    release_name: str | None = None
    summary: str
    occurred_at: datetime
    visibility: str = "global"


class SeedTicket(_Strict):
    tenant: str
    customer: str
    ticket_ref: str
    subject: str
    message: str
    integration_key: str | None = None
    priority: TicketPriority
    status: TicketStatus
    created_at: datetime


class DocumentManifest(_Strict):
    """YAML front matter of a seed document."""

    source_id: str
    title: str
    document_type: DocumentType
    visibility: Visibility
    tenant: str | None = None  # tenant slug; required iff visibility == tenant
    integration_key: str | None = None
    product_version: str | None = None
    effective_from: datetime | None = None
    effective_to: datetime | None = None
    status: DocumentStatus = DocumentStatus.ACTIVE

    @model_validator(mode="after")
    def _visibility_matches_tenant(self) -> DocumentManifest:
        if self.visibility is Visibility.GLOBAL and self.tenant is not None:
            raise ValueError("a global document must not name a tenant")
        if self.visibility is Visibility.TENANT and not self.tenant:
            raise ValueError("a tenant-private document must name its tenant")
        return self
