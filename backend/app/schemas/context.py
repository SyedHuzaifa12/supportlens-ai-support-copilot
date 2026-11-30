"""Typed outputs of the deterministic customer-context tools (docs/02 4.5, docs/03 section 8).

Nothing here is an arbitrary dictionary: every field is named, typed and bounded, and the free
text that does appear (event/log messages, ticket subjects) has been masked and truncated by
:mod:`app.core.sanitize` before it is placed in a model. Credential values and raw JSON payloads
never reach these objects.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CustomerProfile(_Frozen):
    customer_id: uuid.UUID
    external_ref: str
    name: str
    plan: str
    product_version: str | None = None
    status: str


class ConnectorConfig(_Frozen):
    """Allowlisted, non-secret connector settings."""

    crm_vendor: str | None = None
    auth_method: str | None = None
    sync_direction: str | None = None
    sync_interval_minutes: int | None = None
    batch_size: int | None = None


class ConnectorStatus(_Frozen):
    integration_id: uuid.UUID
    integration_key: str
    display_name: str
    status: str
    last_success_at: datetime | None = None
    last_attempt_at: datetime | None = None
    config: ConnectorConfig = Field(default_factory=ConnectorConfig)


class EventDetails(_Frozen):
    """Allowlisted scalar facts from an event's metadata (the raw JSON is never exposed)."""

    http_status: int | None = None
    retry_after_seconds: int | None = None
    seconds_since_previous_attempt: int | None = None
    attempt: int | None = None
    consecutive_failures: int | None = None
    provider_error: str | None = None
    field: str | None = None
    rejected_count: int | None = None
    total_count: int | None = None
    sample_values: list[str] = Field(default_factory=list, max_length=3)
    from_status: str | None = None
    to_status: str | None = None
    new_consent_granted: bool | None = None
    initiated_by: str | None = None
    method: str | None = None
    contacts_synced: int | None = None

    def is_empty(self) -> bool:
        return not any(self.model_dump(exclude_none=True).values())


class SyncEventView(_Frozen):
    event_id: uuid.UUID
    event_type: str
    outcome: str
    error_code: str | None = None
    message: str | None = None
    occurred_at: datetime
    details: EventDetails = Field(default_factory=EventDetails)


class ApplicationLogView(_Frozen):
    log_id: uuid.UUID
    severity: str
    error_code: str | None = None
    message: str
    occurred_at: datetime
    component: str | None = None


class RelatedTicketView(_Frozen):
    ticket_id: uuid.UUID
    ticket_ref: str
    subject: str
    status: str
    priority: str
    created_at: datetime


class ReleaseEventView(_Frozen):
    release_event_id: uuid.UUID
    release_name: str | None = None
    product_version: str | None = None
    summary: str
    occurred_at: datetime


class TicketSnapshot(_Frozen):
    """The safe ticket snapshot that enters the workflow (and ``analysis_runs.input_snapshot``)."""

    ticket_id: uuid.UUID
    ticket_ref: str
    subject: str
    message: str
    integration_key: str | None = None
    priority: str
    status: str
    created_at: datetime
    customer_id: uuid.UUID
    customer_ref: str


class CustomerContext(_Frozen):
    """Everything the deterministic tools found for one ticket. No causal inference here."""

    profile: CustomerProfile | None = None
    integration_key: str | None = None
    connector: ConnectorStatus | None = None
    sync_events: list[SyncEventView] = Field(default_factory=list)
    application_logs: list[ApplicationLogView] = Field(default_factory=list)
    related_tickets: list[RelatedTicketView] = Field(default_factory=list)
    release_events: list[ReleaseEventView] = Field(default_factory=list)
    #: Explicit "we looked and found nothing" markers, e.g. ``connector_status``.
    missing_data: list[str] = Field(default_factory=list)
    #: End of the most recent rate-limit cooldown, when the evidence states one.
    cooldown_ends_at: datetime | None = None

    @property
    def has_structured_evidence(self) -> bool:
        """True when there is any customer-specific operational record beyond the ticket text."""
        return bool(self.connector or self.sync_events or self.application_logs)


class CredentialStateView(_Frozen):
    """Credential state *derived* from connector status and event/log error codes.

    No credential value is ever read: this only classifies what the records say.
    ``NO_AUTH_ERRORS_OBSERVED``
    deliberately does not claim the credential is valid (absence of errors is not proof).
    """

    state: Literal["EXPIRED_OR_REJECTED", "NO_AUTH_ERRORS_OBSERVED", "UNKNOWN"]
    signals: list[Literal["connector_status_auth_expired", "error_code_invalid_grant"]] = Field(
        default_factory=list
    )
    evidence_ids: list[str] = Field(default_factory=list)


class RateLimitStateView(_Frozen):
    """Rate-limit state derived from event metadata (``retry_after_seconds``, ``http_429``).

    ``UNKNOWN`` when no events exist, or when a 429 was recorded but no ``Retry-After`` states a
    cooldown
    (the end of the cooldown then cannot be determined).
    """

    state: Literal["COOLDOWN_ACTIVE", "COOLDOWN_ENDED", "NO_RATE_LIMIT_SIGNALS", "UNKNOWN"]
    rate_limited_events: int = 0
    max_retry_after_seconds: int | None = None
    cooldown_ends_at: datetime | None = None
    evidence_ids: list[str] = Field(default_factory=list)
