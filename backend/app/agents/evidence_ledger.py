"""The evidence ledger: what was queried, what it returned, and the context built from it.

The Evidence Agent never writes evidence directly. Every record in the final context arrives here
from a **validated tool result** (or from the deterministic always-on / floor / fallback
collection), and the ledger turns the union into the same frozen :class:`CustomerContext` the rest
of the workflow already consumes, so retrieval, diagnosis, resolution policy, verification and
finalisation are unchanged.

Four states per domain (docs/09 section 4.5):

``NOT_QUERIED`` / ``QUERIED_NO_RESULTS`` / ``QUERY_FAILED`` / ``QUERIED_WITH_RESULTS``.

A query that used a *narrowing filter* and found nothing says nothing about the domain as a whole,
so it
leaves the domain ``NOT_QUERIED``: only an unfiltered query can establish "no results". That is
also why
the deterministic floor (below) is satisfied only by an unfiltered query.

The **evidence floor** is the minimum a diagnosis may rest on. The proposal-time safety rules read
the sync events (``credential_is_expired``, ``cooldown_end``), so those must never depend on what a
model chose to ask for. The floor is keyed on the *integration scope*, not only on the model's
category, because the category is model output (a model that answered ``UNKNOWN`` must not thereby
lower the floor).
"""

from __future__ import annotations

from collections.abc import Iterable

from app.agents.tools.contracts import ToolPayload
from app.schemas.agentic import DomainState
from app.schemas.context import (
    ApplicationLogView,
    ConnectorStatus,
    CustomerContext,
    CustomerProfile,
    RelatedTicketView,
    ReleaseEventView,
    SyncEventView,
)
from app.services.customer_context_service import MAX_EVENTS, MAX_LOGS, MAX_RELATED_TICKETS
from app.services.evidence_rules import cooldown_end

BASE_DOMAINS = (
    "customer_profile",
    "connector_status",
    "sync_events",
    "application_logs",
    "related_tickets",
    "release_events",
)
DERIVED_DOMAINS = ("credential_state", "rate_limit_state")
ALL_DOMAINS = BASE_DOMAINS + DERIVED_DOMAINS

#: Domains whose "no results" is reported under today's names in ``missing_data`` (unchanged
# strings).
_MISSING_NAMES = ("connector_status", "sync_events", "application_logs")

_RANK = {
    DomainState.NOT_QUERIED: 0,
    DomainState.QUERY_FAILED: 1,
    DomainState.QUERIED_NO_RESULTS: 2,
    DomainState.QUERIED_WITH_RESULTS: 3,
}


def floor_domains(category: str, integration_key: str | None) -> tuple[str, ...]:
    """Minimum evidence domains for this ticket. Empty when no integration is in scope."""
    if integration_key is None:
        return ()
    if category in ("FIELD_MAPPING", "SYNC_FAILURE"):
        return ("connector_status", "sync_events", "application_logs")
    # AUTHENTICATION, RATE_LIMIT and UNKNOWN: the connector and the events are what the policy reads
    return ("connector_status", "sync_events")


class EvidenceLedger:
    def __init__(self) -> None:
        self._state: dict[str, DomainState] = dict.fromkeys(ALL_DOMAINS, DomainState.NOT_QUERIED)
        self._unfiltered: set[str] = set()
        self._profile: CustomerProfile | None = None
        self._connector: ConnectorStatus | None = None
        self._events: dict[str, SyncEventView] = {}
        self._logs: dict[str, ApplicationLogView] = {}
        self._related: dict[str, RelatedTicketView] = {}
        self._releases: list[ReleaseEventView] = []

    # -- states --------------------------------------------------------------------------------
    def state(self, domain: str) -> DomainState:
        return self._state[domain]

    def states(self) -> dict[str, DomainState]:
        return dict(self._state)

    def is_unfiltered(self, domain: str) -> bool:
        return domain in self._unfiltered

    def mark(self, domain: str, *, count: int, filtered: bool, failed: bool = False) -> None:
        """Record one query's outcome. A better state is never overwritten by a worse one."""
        if failed:
            new = DomainState.QUERY_FAILED
        elif count > 0:
            new = DomainState.QUERIED_WITH_RESULTS
        elif filtered:
            return  # an empty *filtered* answer proves nothing about the domain
        else:
            new = DomainState.QUERIED_NO_RESULTS
        if not failed and not filtered:
            self._unfiltered.add(domain)
        if _RANK[new] > _RANK[self._state[domain]]:
            self._state[domain] = new

    # -- absorbing validated results -----------------------------------------------------------
    def absorb(self, payload: ToolPayload) -> None:
        if payload.connector is not None:
            self._connector = payload.connector
        for e in payload.events:
            self._events[str(e.event_id)] = e
        for entry in payload.logs:
            self._logs[str(entry.log_id)] = entry
        for t in payload.related:
            self._related[str(t.ticket_id)] = t
        self.mark(payload.domain, count=payload.count, filtered=payload.filtered)

    def absorb_failure(self, domain: str) -> None:
        self.mark(domain, count=0, filtered=False, failed=True)

    # -- always-on context ---------------------------------------------------------------------
    def set_profile(self, profile: CustomerProfile | None) -> None:
        self._profile = profile
        self.mark("customer_profile", count=1 if profile else 0, filtered=False)

    def set_releases(self, releases: Iterable[ReleaseEventView]) -> None:
        self._releases = list(releases)
        self.mark("release_events", count=len(self._releases), filtered=False)

    def ingest_context(self, ctx: CustomerContext) -> None:
        """Record the outcome of the deterministic ``assemble()`` collection (the fallback path)."""
        self._profile = ctx.profile
        self._connector = ctx.connector
        self._events = {str(e.event_id): e for e in ctx.sync_events}
        self._logs = {str(entry.log_id): entry for entry in ctx.application_logs}
        self._related = {str(t.ticket_id): t for t in ctx.related_tickets}
        self._releases = list(ctx.release_events)
        self.mark("customer_profile", count=1 if ctx.profile else 0, filtered=False)
        self.mark("related_tickets", count=len(ctx.related_tickets), filtered=False)
        if ctx.integration_key is not None:
            self.mark("connector_status", count=1 if ctx.connector else 0, filtered=False)
            self.mark("sync_events", count=len(ctx.sync_events), filtered=False)
            self.mark("application_logs", count=len(ctx.application_logs), filtered=False)
            self.mark("release_events", count=len(ctx.release_events), filtered=False)

    # -- the floor -----------------------------------------------------------------------------
    def pending_floor(self, category: str, integration_key: str | None) -> list[str]:
        """Floor domains not yet established by an unfiltered query."""
        return [d for d in floor_domains(category, integration_key) if d not in self._unfiltered]

    def sufficiency(self, category: str, integration_key: str | None) -> str:
        floor = floor_domains(category, integration_key)
        if not (self._connector or self._events or self._logs):
            return "NONE"
        if floor and all(self._state[d] is DomainState.QUERIED_WITH_RESULTS for d in floor):
            return "SUFFICIENT"
        return "THIN"

    # -- the context ---------------------------------------------------------------------------
    def missing_data(self, integration_key: str | None) -> list[str]:
        missing: list[str] = []
        if self._profile is None:
            missing.append("customer_profile")
        if integration_key is None:
            # identical to ``assemble()`` for a ticket without an integration scope
            missing += ["integration_key", "connector_status", "sync_events", "application_logs"]
        else:
            for domain in _MISSING_NAMES:
                state = self._state[domain]
                if state is DomainState.QUERIED_NO_RESULTS:
                    missing.append(domain)
                elif state is DomainState.NOT_QUERIED:
                    missing.append(f"{domain}_not_queried")
                elif state is DomainState.QUERY_FAILED:
                    missing.append(f"{domain}_query_failed")
        for domain in ("related_tickets", "release_events"):
            if integration_key is None and domain == "release_events":
                continue
            if self._state[domain] is DomainState.NOT_QUERIED:
                missing.append(f"{domain}_not_queried")
            elif self._state[domain] is DomainState.QUERY_FAILED:
                missing.append(f"{domain}_query_failed")
        return missing

    def build_context(self, integration_key: str | None) -> CustomerContext:
        # Same caps as ``assemble()``: the newest records win, so the prompt size does not grow.
        events = sorted(
            sorted(self._events.values(), key=lambda e: e.occurred_at, reverse=True)[:MAX_EVENTS],
            key=lambda e: e.occurred_at,
        )
        logs = sorted(
            sorted(self._logs.values(), key=lambda entry: entry.occurred_at, reverse=True)[
                :MAX_LOGS
            ],
            key=lambda entry: entry.occurred_at,
        )
        return CustomerContext(
            profile=self._profile,
            integration_key=integration_key,
            connector=self._connector,
            sync_events=events,
            application_logs=logs,
            related_tickets=list(self._related.values())[:MAX_RELATED_TICKETS],
            release_events=list(self._releases),
            missing_data=self.missing_data(integration_key),
            cooldown_ends_at=cooldown_end(events),
        )
