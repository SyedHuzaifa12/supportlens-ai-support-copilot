"""The per-run evidence registry: the only set of IDs a diagnosis or resolution may cite.

IDs are ``<kind>:<uuid>`` and the kind prefix makes the source obvious:

========================  ===============  =====================================
prefix                    type             source
========================  ===============  =====================================
``ticket:``               TICKET           the analysed ticket / earlier tickets
``customer:``             CUSTOMER_RECORD  customer profile
``connector:``            CUSTOMER_RECORD  integration (connector) state
``sync_event:``           SYNC_EVENT       ``sync_events`` row
``app_log:``              APP_LOG          ``application_logs`` row
``release:``              RELEASE_EVENT    global ``release_events`` row
``kb:``                   KNOWLEDGE_CHUNK  Day 2 chunk citation (``kb:<chunk uuid>``)
========================  ===============  =====================================

The registry is rebuilt for every run from records the run actually fetched. Customer evidence
excerpts are produced by deterministic formatting (never by the model) from masked, bounded
fields. Documentation chunks are registered as ``KNOWLEDGE_CHUNK``: they can support a hypothesis
about product behaviour but never prove what happened to *this* customer.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import datetime

from app.core.sanitize import bounded
from app.schemas.analysis import (
    CONFIRMABLE_TYPES,
    CUSTOMER_FACT_TYPES,
    EvidenceReference,
    KnowledgeCitation,
)
from app.schemas.context import (
    CustomerContext,
    EventDetails,
    TicketSnapshot,
)

EXCERPT_LIMIT = 600
#: Alias prefix per canonical ID kind (two letters + two digits keeps every alias >= 4 chars).
ALIAS_PREFIX = {
    "ticket": "TK",
    "customer": "CU",
    "connector": "CN",
    "sync_event": "SE",
    "app_log": "LG",
    "release": "RL",
    "kb": "KB",
}


def _fmt_time(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC") if value else "never"


def _details_text(d: EventDetails) -> str:
    parts: list[str] = []
    for label, value in (
        ("http_status", d.http_status),
        ("retry_after_seconds", d.retry_after_seconds),
        ("seconds_since_previous_attempt", d.seconds_since_previous_attempt),
        ("attempt", d.attempt),
        ("consecutive_failures", d.consecutive_failures),
        ("provider_error", d.provider_error),
        ("field", d.field),
        ("rejected_count", d.rejected_count),
        ("total_count", d.total_count),
        ("from", d.from_status),
        ("to", d.to_status),
        ("new_consent_granted", d.new_consent_granted),
        ("initiated_by", d.initiated_by),
        ("method", d.method),
        ("contacts_synced", d.contacts_synced),
    ):
        if value is not None:
            parts.append(f"{label}={value}")
    if d.sample_values:
        parts.append("sample_values=" + ", ".join(d.sample_values))
    return "; ".join(parts)


class EvidenceRegistry:
    """Ordered, de-duplicated collection of :class:`EvidenceReference`."""

    def __init__(self) -> None:
        self._items: dict[str, EvidenceReference] = {}

    # -- collection protocol -----------------------------------------------------------------
    def add(self, ref: EvidenceReference) -> None:
        self._items.setdefault(ref.evidence_id, ref)

    def __contains__(self, evidence_id: object) -> bool:
        return evidence_id in self._items

    def __iter__(self) -> Iterator[EvidenceReference]:
        return iter(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def get(self, evidence_id: str) -> EvidenceReference | None:
        return self._items.get(evidence_id)

    def ids(self) -> list[str]:
        return list(self._items)

    # -- short aliases shown to the model ---------------------------------------------------------
    def alias_map(self) -> dict[str, str]:
        """alias -> canonical ID. Aliases are short (``SE01``, ``KB02``...), unique and stable for a
        given registry; they keep prompts and provider schemas small. Canonical IDs are used
        everywhere else (validation, verification, persistence)."""
        counters: dict[str, int] = {}
        mapping: dict[str, str] = {}
        for evidence_id in self._items:
            prefix = ALIAS_PREFIX.get(evidence_id.split(":", 1)[0], "EV")
            counters[prefix] = counters.get(prefix, 0) + 1
            mapping[f"{prefix}{counters[prefix]:02d}"] = evidence_id
        return mapping

    def canonical_to_alias(self) -> dict[str, str]:
        return {canonical: alias for alias, canonical in self.alias_map().items()}

    def customer_fact_ids(self) -> set[str]:
        """IDs of records that can establish facts about the customer's account."""
        return {i for i, r in self._items.items() if r.evidence_type in CUSTOMER_FACT_TYPES}

    def confirmable_ids(self) -> set[str]:
        """IDs that can back a confirmed fact: customer records plus global release records."""
        return {i for i, r in self._items.items() if r.evidence_type in CONFIRMABLE_TYPES}

    def knowledge_ids(self) -> set[str]:
        return {i for i, r in self._items.items() if r.evidence_type == "KNOWLEDGE_CHUNK"}

    def customer_evidence(self) -> list[EvidenceReference]:
        return [r for r in self if r.evidence_type != "KNOWLEDGE_CHUNK"]

    def of_type(self, evidence_type: str) -> list[EvidenceReference]:
        return [r for r in self if r.evidence_type == evidence_type]

    # -- builders ---------------------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        ticket: TicketSnapshot,
        context: CustomerContext,
        knowledge: Iterable[KnowledgeCitation] = (),
    ) -> EvidenceRegistry:
        registry = cls()
        registry.add_ticket(ticket)
        registry.add_customer_context(context)
        registry.add_knowledge(knowledge)
        return registry

    def add_ticket(self, ticket: TicketSnapshot) -> None:
        self.add(
            EvidenceReference(
                evidence_id=f"ticket:{ticket.ticket_id}",
                evidence_type="TICKET",
                source_label=f"Support ticket {ticket.ticket_ref}",
                excerpt=bounded(f"{ticket.subject} - {ticket.message}", EXCERPT_LIMIT),
                occurred_at=ticket.created_at,
                relevance_note="The customer's own report. These are claims, not verified facts.",
            )
        )

    def add_customer_context(self, ctx: CustomerContext) -> None:
        if ctx.profile:
            p = ctx.profile
            self.add(
                EvidenceReference(
                    evidence_id=f"customer:{p.customer_id}",
                    evidence_type="CUSTOMER_RECORD",
                    source_label=f"Customer {p.external_ref}",
                    excerpt=bounded(
                        f"plan={p.plan}; product_version={p.product_version or 'unknown'}; "
                        f"account_status={p.status}",
                        EXCERPT_LIMIT,
                    ),
                    relevance_note="Customer account profile (plan and installed product version).",
                )
            )
        if ctx.connector:
            c = ctx.connector
            self.add(
                EvidenceReference(
                    evidence_id=f"connector:{c.integration_id}",
                    evidence_type="CUSTOMER_RECORD",
                    source_label=f"{c.display_name} connector ({c.integration_key})",
                    excerpt=bounded(
                        f"connector_status={c.status}; "
                        f"last_success={_fmt_time(c.last_success_at)}; "
                        f"last_attempt={_fmt_time(c.last_attempt_at)}; "
                        f"sync_interval_minutes={c.config.sync_interval_minutes}; "
                        f"batch_size={c.config.batch_size}",
                        EXCERPT_LIMIT,
                    ),
                    occurred_at=c.last_attempt_at,
                    relevance_note="Current state of this customer's connector.",
                )
            )
        for e in ctx.sync_events:
            detail = _details_text(e.details)
            text = f"{e.event_type} [{e.outcome}]"
            if e.error_code:
                text += f" error_code={e.error_code}"
            if e.message:
                text += f": {e.message}"
            if detail:
                text += f" ({detail})"
            self.add(
                EvidenceReference(
                    evidence_id=f"sync_event:{e.event_id}",
                    evidence_type="SYNC_EVENT",
                    source_label=f"Sync event {e.event_type}",
                    excerpt=bounded(text, EXCERPT_LIMIT),
                    occurred_at=e.occurred_at,
                    relevance_note="Recorded sync event for this customer's connector.",
                )
            )
        for log in ctx.application_logs:
            text = f"[{log.severity}]"
            if log.error_code:
                text += f" error_code={log.error_code}"
            text += f" {log.message}"
            self.add(
                EvidenceReference(
                    evidence_id=f"app_log:{log.log_id}",
                    evidence_type="APP_LOG",
                    source_label=f"Application log ({log.component or 'unknown component'})",
                    excerpt=bounded(text, EXCERPT_LIMIT),
                    occurred_at=log.occurred_at,
                    relevance_note="Application log line for this customer's connector.",
                )
            )
        for t in ctx.related_tickets:
            self.add(
                EvidenceReference(
                    evidence_id=f"ticket:{t.ticket_id}",
                    evidence_type="TICKET",
                    source_label=f"Earlier ticket {t.ticket_ref}",
                    excerpt=bounded(
                        f"{t.subject} (status={t.status}, priority={t.priority})", EXCERPT_LIMIT
                    ),
                    occurred_at=t.created_at,
                    relevance_note="Earlier ticket from the same customer; context only.",
                )
            )
        version = ctx.profile.product_version if ctx.profile else None
        for r in ctx.release_events:
            applies = (
                "matches the customer's installed version"
                if version and r.product_version == version
                else "other product version"
            )
            self.add(
                EvidenceReference(
                    evidence_id=f"release:{r.release_event_id}",
                    evidence_type="RELEASE_EVENT",
                    source_label=r.release_name or "Release event",
                    excerpt=bounded(f"version={r.product_version}: {r.summary}", EXCERPT_LIMIT),
                    occurred_at=r.occurred_at,
                    relevance_note=f"Global product release information ({applies}).",
                )
            )

    def add_knowledge(self, citations: Iterable[KnowledgeCitation]) -> None:
        for c in citations:
            label = c.document_title + (f" > {c.section_path}" if c.section_path else "")
            version = c.product_version or "all versions"
            self.add(
                EvidenceReference(
                    evidence_id=c.evidence_id,
                    evidence_type="KNOWLEDGE_CHUNK",
                    source_label=bounded(f"{c.source_id}: {label}", 200),
                    excerpt=bounded(c.excerpt, EXCERPT_LIMIT),
                    relevance_note=(
                        f"Product documentation ({c.document_type}, {version}). Describes "
                        "product behaviour; it does not prove what happened to this customer."
                    ),
                )
            )
