"""Argument and result contracts of the six Evidence Agent tools.

Arguments: ``extra="forbid"`` so an unknown field (above all ``tenant_id``, ``customer_id``,
``role``) is rejected, strict integer/boolean types so ``"10"`` or ``true`` is not coerced into a
limit, and a tight pattern for error codes so no free text (SQL, regex, prompt text) can ride in an
argument. Numeric ranges are *clamped* by the executor rather than rejected; wrong types, unknown
enum values and malformed codes are blocked.

Results: compact, typed views of what the existing service methods return. They carry no identifiers
beyond what is useful to the model; the evidence IDs the registry needs travel separately in
:class:`ToolPayload`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StringConstraints

from app.schemas.context import (
    ApplicationLogView,
    ConnectorStatus,
    RelatedTicketView,
    SyncEventView,
)

ERROR_CODE_PATTERN = r"^[a-z0-9_.-]{1,60}$"
ErrorCodeArg = Annotated[str, StringConstraints(pattern=ERROR_CODE_PATTERN)]
SeverityArg = Literal["debug", "info", "warn", "error"]

#: Argument names that try to set the trusted scope. Used (case-insensitively) to count
# scope-override
#: attempts; they are rejected like any other unknown argument.
FORBIDDEN_ARGUMENT_NAMES = frozenset(
    {
        "tenant_id", "tenant", "tenant_slug", "organization_id", "org_id", "account_id",
        "customer_id", "customer", "customer_ref", "ticket_id", "ticket", "ticket_ref",
        "integration_id", "integration_key", "integration", "user_id", "user", "email",
        "role", "roles", "permissions", "scope", "session",
    }
)  # fmt: skip

MAX_LIST = 10


class _ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GetIntegrationStatusArgs(_ToolArgs):
    """No model-selectable fields: the integration is fixed by the system."""


class GetSyncEventsArgs(_ToolArgs):
    error_code: ErrorCodeArg | None = None
    window_hours: StrictInt | None = None
    limit: StrictInt = MAX_LIST


class GetCredentialStateArgs(_ToolArgs):
    """No model-selectable fields."""


class GetRateLimitStateArgs(_ToolArgs):
    window_hours: StrictInt | None = None


class SearchApplicationLogsArgs(_ToolArgs):
    error_code: ErrorCodeArg | None = None
    severity: SeverityArg | None = None
    window_hours: StrictInt | None = None
    limit: StrictInt = MAX_LIST


class FindRelatedTicketsArgs(_ToolArgs):
    same_integration: StrictBool = True
    limit: StrictInt = 3


# --------------------------------------------------------------------------------------------
# results (what the model sees)
# --------------------------------------------------------------------------------------------
class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IntegrationStatusResult(_Out):
    found: bool
    integration_key: str | None = None
    status: str | None = None
    last_success_at: str | None = None
    last_attempt_at: str | None = None
    sync_interval_minutes: int | None = None
    batch_size: int | None = None


class SyncEventSummary(_Out):
    type: str
    outcome: str
    at: str
    error_code: str | None = None
    message: str | None = None
    http_status: int | None = None
    retry_after_seconds: int | None = None
    attempt: int | None = None
    rejected_count: int | None = None
    total_count: int | None = None
    field: str | None = None


class SyncEventsResult(_Out):
    returned: int
    events: list[SyncEventSummary]


class CredentialStateResult(_Out):
    state: str
    signals: list[str]


class RateLimitStateResult(_Out):
    state: str
    rate_limited_events: int
    max_retry_after_seconds: int | None = None
    cooldown_ends_at: str | None = None


class LogSummary(_Out):
    severity: str
    at: str
    message: str
    error_code: str | None = None
    component: str | None = None


class ApplicationLogsResult(_Out):
    returned: int
    logs: list[LogSummary]


class TicketSummary(_Out):
    ref: str
    subject: str
    status: str
    priority: str
    created_at: str


class RelatedTicketsResult(_Out):
    returned: int
    tickets: list[TicketSummary]


@dataclass(slots=True)
class ToolPayload:
    """What one successful call hands back: the model-visible result and the ledger records."""

    domain: str  # the ledger domain this call speaks for
    count: int  # number of records/signals found (0 = a real, empty answer)
    filtered: bool  # a narrowing filter was used: an empty answer does not prove the domain empty
    result: BaseModel
    evidence_ids: list[str] = field(default_factory=list)
    connector: ConnectorStatus | None = None
    events: list[SyncEventView] = field(default_factory=list)
    logs: list[ApplicationLogView] = field(default_factory=list)
    related: list[RelatedTicketView] = field(default_factory=list)
