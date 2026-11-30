"""Deterministic, tenant-scoped customer-context tools (docs/02 section 4.5).

These are the six tools of the architecture document. They are plain service methods - not LLM
tools: the model cannot call them, choose their arguments or see their SQL. Rules:

* **Explicit tenant.** Every tenant-owned method takes ``tenant_id`` (a server-resolved ``UUID``)
  as its first argument and builds Day 1 tenant-scoped repositories from it. A customer or
  integration of another tenant is simply "not found" here.
* **Typed and bounded.** Return values are the frozen models in :mod:`app.schemas.context`;
  record counts and text lengths are capped; only allowlisted scalar metadata is exposed.
* **Safe text.** Messages are masked (:func:`~app.core.sanitize.safe_excerpt`) and truncated;
  credential values never leave this layer.
* **Honest gaps.** Missing records are reported (``missing_data``), never guessed.
* **No inference.** This layer reports what the records say; diagnosis happens elsewhere.

``release_events`` are global product facts (no tenant column) and are read through the one
deliberately unscoped repository, filtered to ``visibility = 'global'``.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from app.core.sanitize import bounded, safe_excerpt
from app.db.repositories import (
    ApplicationLogRepository,
    CustomerRepository,
    IntegrationRepository,
    ReleaseEventRepository,
    SyncEventRepository,
    TicketRepository,
)
from app.schemas.context import (
    ApplicationLogView,
    ConnectorConfig,
    ConnectorStatus,
    CredentialStateView,
    CustomerContext,
    CustomerProfile,
    EventDetails,
    RateLimitStateView,
    RelatedTicketView,
    ReleaseEventView,
    SyncEventView,
    TicketSnapshot,
)
from app.services.evidence_rules import (
    cooldown_end,
    derive_credential_state,
    derive_rate_limit_state,
)

MAX_EVENTS = 10
MAX_LOGS = 10
MAX_RELATED_TICKETS = 3
MAX_RELEASES = 3
RELEASE_LOOKBACK_DAYS = 120
_INTEGRATION_KEY = re.compile(r"^[a-z0-9_]{1,80}$")
_SCALAR_INT = (
    "http_status",
    "retry_after_seconds",
    "seconds_since_previous_attempt",
    "attempt",
    "consecutive_failures",
    "rejected_count",
    "total_count",
    "contacts_synced",
)
_SCALAR_STR = ("provider_error", "field", "initiated_by", "method")


def _clamp(limit: int, ceiling: int) -> int:
    return max(1, min(int(limit), ceiling))


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _event_details(raw: dict[str, Any] | None) -> EventDetails:
    """Allowlisted, typed projection of an event's JSON metadata."""
    raw = raw or {}
    data: dict[str, Any] = {k: _as_int(raw.get(k)) for k in _SCALAR_INT}
    for key in _SCALAR_STR:
        value = raw.get(key)
        data[key] = bounded(value, 80) if isinstance(value, str) else None
    samples = raw.get("sample_values")
    data["sample_values"] = (
        [safe_excerpt(str(v), 40) for v in samples[:3]] if isinstance(samples, list) else []
    )
    data["from_status"] = bounded(raw["from"], 40) if isinstance(raw.get("from"), str) else None
    data["to_status"] = bounded(raw["to"], 40) if isinstance(raw.get("to"), str) else None
    consent = raw.get("new_consent_granted")
    data["new_consent_granted"] = consent if isinstance(consent, bool) else None
    return EventDetails(**data)


@dataclass(frozen=True, slots=True)
class CredentialEvidence:
    """A derived credential state plus the records it was derived from (for the evidence ledger)."""

    view: CredentialStateView
    connector: ConnectorStatus | None
    events: list[SyncEventView]
    logs: list[ApplicationLogView]


@dataclass(frozen=True, slots=True)
class RateLimitEvidence:
    view: RateLimitStateView
    events: list[SyncEventView]


class CustomerContextService:
    def __init__(self, session: Session) -> None:
        self._session = session

    # ------------------------------------------------------------------ the six tools
    def get_customer_profile(
        self, tenant_id: uuid.UUID, customer_id: uuid.UUID
    ) -> CustomerProfile | None:
        row = CustomerRepository(self._session, tenant_id).get(customer_id)
        if row is None:
            return None
        return CustomerProfile(
            customer_id=row.id,
            external_ref=row.external_ref,
            name=bounded(row.name, 120),
            plan=row.plan,
            product_version=row.product_version,
            status=row.status,
        )

    def get_connector_status(
        self, tenant_id: uuid.UUID, customer_id: uuid.UUID, integration_key: str
    ) -> ConnectorStatus | None:
        self._check_key(integration_key)
        row = IntegrationRepository(self._session, tenant_id).get_for_customer(
            customer_id, integration_key
        )
        if row is None:
            return None
        cfg = row.config_summary or {}
        return ConnectorStatus(
            integration_id=row.id,
            integration_key=row.integration_key,
            display_name=row.display_name,
            status=row.status,
            last_success_at=row.last_success_at,
            last_attempt_at=row.last_attempt_at,
            config=ConnectorConfig(
                crm_vendor=bounded(cfg.get("crm_vendor"), 60) or None,
                auth_method=bounded(cfg.get("auth_method"), 40) or None,
                sync_direction=bounded(cfg.get("sync_direction"), 40) or None,
                sync_interval_minutes=_as_int(cfg.get("sync_interval_minutes")),
                batch_size=_as_int(cfg.get("batch_size")),
            ),
        )

    def get_recent_sync_events(
        self,
        tenant_id: uuid.UUID,
        customer_id: uuid.UUID,
        integration_key: str,
        limit: int = MAX_EVENTS,
        *,
        error_code: str | None = None,
        since: datetime | None = None,
    ) -> list[SyncEventView]:
        self._check_key(integration_key)
        rows = SyncEventRepository(self._session, tenant_id).recent_for_integration(
            customer_id=customer_id,
            integration_key=integration_key,
            limit=_clamp(limit, MAX_EVENTS),
            error_code=error_code,
            since=since,
        )
        return [
            SyncEventView(
                event_id=r.id,
                event_type=r.event_type,
                outcome=r.outcome,
                error_code=r.error_code,
                message=safe_excerpt(r.message, 300) or None,
                occurred_at=r.occurred_at,
                details=_event_details(r.metadata_),
            )
            for r in rows
        ]

    def get_recent_application_logs(
        self,
        tenant_id: uuid.UUID,
        customer_id: uuid.UUID,
        integration_key: str,
        limit: int = MAX_LOGS,
        *,
        error_code: str | None = None,
        severity: str | None = None,
        since: datetime | None = None,
    ) -> list[ApplicationLogView]:
        self._check_key(integration_key)
        rows = ApplicationLogRepository(self._session, tenant_id).recent(
            customer_id=customer_id,
            integration_key=integration_key,
            limit=_clamp(limit, MAX_LOGS),
            error_code=error_code,
            severity=severity,
            since=since,
        )
        out: list[ApplicationLogView] = []
        for r in rows:
            component = (r.metadata_ or {}).get("component")
            out.append(
                ApplicationLogView(
                    log_id=r.id,
                    severity=r.severity,
                    error_code=r.error_code,
                    message=safe_excerpt(r.message, 400),
                    occurred_at=r.occurred_at,
                    component=bounded(component, 60) if isinstance(component, str) else None,
                )
            )
        return out

    def get_related_tickets(
        self,
        tenant_id: uuid.UUID,
        customer_id: uuid.UUID,
        integration_key: str | None,
        limit: int = MAX_RELATED_TICKETS,
        exclude_ticket_id: uuid.UUID | None = None,
    ) -> list[RelatedTicketView]:
        if integration_key is not None:
            self._check_key(integration_key)
        rows = TicketRepository(self._session, tenant_id).list_related(
            customer_id=customer_id,
            integration_key=integration_key,
            exclude_ticket_id=exclude_ticket_id,
            limit=_clamp(limit, MAX_RELATED_TICKETS),
        )
        return [
            RelatedTicketView(
                ticket_id=r.id,
                ticket_ref=r.ticket_ref,
                subject=safe_excerpt(r.subject, 200),
                status=r.status,
                priority=r.priority,
                created_at=r.created_at,
            )
            for r in rows
        ]

    def get_recent_release_events(
        self, integration_key: str, since: datetime, limit: int = MAX_RELEASES
    ) -> list[ReleaseEventView]:
        """Global product releases (no tenant): read through the explicit global repository."""
        self._check_key(integration_key)
        rows = ReleaseEventRepository(self._session).recent(
            integration_key=integration_key, since=since, limit=_clamp(limit, MAX_RELEASES)
        )
        return [
            ReleaseEventView(
                release_event_id=r.id,
                release_name=r.release_name,
                product_version=r.product_version,
                summary=safe_excerpt(r.summary, 400),
                occurred_at=r.occurred_at,
            )
            for r in rows
        ]

    # ------------------------------------------------------------------ derived states
    def get_credential_state(
        self, tenant_id: uuid.UUID, customer_id: uuid.UUID, integration_key: str
    ) -> CredentialEvidence:
        """Credential state derived from safe status/error-code metadata; no secret is ever read."""
        connector = self.get_connector_status(tenant_id, customer_id, integration_key)
        events = self.get_recent_sync_events(tenant_id, customer_id, integration_key)
        logs = self.get_recent_application_logs(tenant_id, customer_id, integration_key)
        return CredentialEvidence(
            view=derive_credential_state(connector, events, logs),
            connector=connector,
            events=events,
            logs=logs,
        )

    def get_rate_limit_state(
        self,
        tenant_id: uuid.UUID,
        customer_id: uuid.UUID,
        integration_key: str,
        now: datetime,
        *,
        since: datetime | None = None,
    ) -> RateLimitEvidence:
        """Rate-limit state derived from event metadata; ``UNKNOWN`` when the evidence is absent."""
        events = self.get_recent_sync_events(tenant_id, customer_id, integration_key, since=since)
        return RateLimitEvidence(view=derive_rate_limit_state(events, now), events=events)

    # ------------------------------------------------------------------ helpers
    def known_integration_keys(self, tenant_id: uuid.UUID, customer_id: uuid.UUID) -> list[str]:
        """Integration keys this customer actually has (used to validate model suggestions)."""
        rows = IntegrationRepository(self._session, tenant_id).list_for_customer(customer_id)
        return [r.integration_key for r in rows]

    def ticket_snapshot(self, tenant_id: uuid.UUID, ticket_id: uuid.UUID) -> TicketSnapshot | None:
        """Safe, bounded snapshot of a ticket of *this tenant* (``None`` for anyone else's)."""
        ticket = TicketRepository(self._session, tenant_id).get_with_customer(ticket_id)
        if ticket is None:
            return None
        return TicketSnapshot(
            ticket_id=ticket.id,
            ticket_ref=ticket.ticket_ref,
            subject=safe_excerpt(ticket.subject, 250),
            message=safe_excerpt(ticket.message, 2000),
            integration_key=ticket.integration_key,
            priority=ticket.priority,
            status=ticket.status,
            created_at=ticket.created_at,
            customer_id=ticket.customer_id,
            customer_ref=ticket.customer.external_ref,
        )

    def assemble(
        self,
        tenant_id: uuid.UUID,
        ticket: TicketSnapshot,
        integration_key: str | None,
        as_of: datetime,
    ) -> CustomerContext:
        """Run the tools for one ticket and report what exists and what is missing."""
        missing: list[str] = []
        profile = self.get_customer_profile(tenant_id, ticket.customer_id)
        if profile is None:
            missing.append("customer_profile")

        related = self.get_related_tickets(
            tenant_id, ticket.customer_id, integration_key, exclude_ticket_id=ticket.ticket_id
        )
        if integration_key is None:
            missing += ["integration_key", "connector_status", "sync_events", "application_logs"]
            return CustomerContext(profile=profile, related_tickets=related, missing_data=missing)

        connector = self.get_connector_status(tenant_id, ticket.customer_id, integration_key)
        if connector is None:
            missing.append("connector_status")
        events = self.get_recent_sync_events(tenant_id, ticket.customer_id, integration_key)
        if not events:
            missing.append("sync_events")
        logs = self.get_recent_application_logs(tenant_id, ticket.customer_id, integration_key)
        if not logs:
            missing.append("application_logs")
        releases = self.get_recent_release_events(
            integration_key, as_of - timedelta(days=RELEASE_LOOKBACK_DAYS)
        )
        return CustomerContext(
            profile=profile,
            integration_key=integration_key,
            connector=connector,
            # chronological order reads naturally for diagnosis
            sync_events=sorted(events, key=lambda e: e.occurred_at),
            application_logs=sorted(logs, key=lambda e: e.occurred_at),
            related_tickets=related,
            release_events=releases,
            missing_data=missing,
            cooldown_ends_at=_cooldown_end(events),
        )

    @staticmethod
    def _check_key(integration_key: str) -> None:
        if not _INTEGRATION_KEY.match(integration_key):
            raise ValueError("invalid integration_key")


def _cooldown_end(events: list[SyncEventView]) -> datetime | None:
    """End of the latest rate-limit cooldown the *records* state (retry-after + event time)."""
    return cooldown_end(events)
