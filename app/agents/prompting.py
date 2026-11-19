"""Build the *user* side of each LLM call.

Everything that came from the database, a ticket or a document is placed inside clearly labelled
tags and HTML-escaped, so the text cannot close a tag, open a new section or pretend to be
system policy. Customer evidence, product documentation and the ticket stay in separate
sections: facts about the customer are never mixed with documentation.
"""

from __future__ import annotations

import html
import json

from app.agents.evidence import EvidenceRegistry
from app.agents.json_schema import translate_evidence_ids
from app.schemas.analysis import (
    DiagnosisResult,
    EvidenceReference,
    KnowledgeCitation,
    TicketClassification,
)
from app.schemas.context import CustomerContext, TicketSnapshot


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def render_ticket(ticket: TicketSnapshot) -> str:
    return (
        "<ticket>\n"
        f"ticket_ref: {esc(ticket.ticket_ref)}\n"
        f"priority: {esc(ticket.priority)}\n"
        f"created_at: {ticket.created_at.isoformat()}\n"
        f"integration_named_on_ticket: {esc(ticket.integration_key) or 'none'}\n"
        f"subject: {esc(ticket.subject)}\n"
        f"message: {esc(ticket.message)}\n"
        "</ticket>"
    )


def render_known_integrations(keys: list[str]) -> str:
    listed = "\n".join(f"- {esc(k)}" for k in keys) or "(none)"
    return f"<known_integrations>\n{listed}\n</known_integrations>"


def render_account_signals(connector_status: str | None, error_codes: list[str]) -> str:
    """Deterministic, server-fetched hints for categorisation only (never a diagnosis)."""
    lines = [
        f"connector_status: {esc(connector_status) if connector_status else 'unknown'}",
        f"recent_error_codes: {', '.join(esc(c) for c in error_codes) if error_codes else 'none'}",
    ]
    return "<account_signals>\n" + "\n".join(lines) + "\n</account_signals>"


def render_classification_user(
    ticket: TicketSnapshot,
    known_keys: list[str],
    connector_status: str | None = None,
    error_codes: list[str] | None = None,
) -> str:
    return (
        f"{render_ticket(ticket)}\n\n{render_known_integrations(known_keys)}\n\n"
        f"{render_account_signals(connector_status, error_codes or [])}"
    )


def _evidence_tag(ref: EvidenceReference, alias: str) -> str:
    when = f' time="{ref.occurred_at.isoformat()}"' if ref.occurred_at else ""
    return (
        f'<evidence id="{esc(alias)}" type="{ref.evidence_type}"{when}>\n'
        f"label: {esc(ref.source_label)}\n"
        f"{esc(ref.excerpt)}\n"
        "</evidence>"
    )


def render_customer_evidence(registry: EvidenceRegistry, only_ids: set[str] | None = None) -> str:
    """Customer records as labelled, aliased tags (``only_ids`` limits which are shown)."""
    alias = registry.canonical_to_alias()
    items = [
        r for r in registry.customer_evidence() if only_ids is None or r.evidence_id in only_ids
    ]
    body = "\n".join(_evidence_tag(r, alias[r.evidence_id]) for r in items) or (
        "(no customer records)"
    )
    return f"<customer_evidence>\n{body}\n</customer_evidence>"


def render_knowledge_evidence(
    citations: list[KnowledgeCitation], aliases: dict[str, str] | None = None
) -> str:
    """``aliases`` maps canonical ID -> short alias; without it the canonical ID is shown."""
    aliases = aliases or {}
    if not citations:
        return "<knowledge_evidence>\n(no documentation was retrieved)\n</knowledge_evidence>"
    parts = []
    for c in citations:
        parts.append(
            f'<evidence id="{esc(aliases.get(c.evidence_id, c.evidence_id))}" '
            'type="KNOWLEDGE_CHUNK">\n'
            f"source: {esc(c.source_id)} | {esc(c.document_title)}"
            f"{' > ' + esc(c.section_path) if c.section_path else ''}\n"
            f"document_type: {esc(c.document_type)}"
            f" | integration: {esc(c.integration_key) or 'any'}"
            f" | product_version: {esc(c.product_version) or 'all'}\n"
            f"{esc(c.excerpt)}\n"
            "</evidence>"
        )
    return "<knowledge_evidence>\n" + "\n".join(parts) + "\n</knowledge_evidence>"


def render_context_gaps(ctx: CustomerContext, retrieval_note: str | None = None) -> str:
    lines = [
        f"records_found: connector={'yes' if ctx.connector else 'no'}, "
        f"sync_events={len(ctx.sync_events)}, application_logs={len(ctx.application_logs)}, "
        f"related_tickets={len(ctx.related_tickets)}, release_events={len(ctx.release_events)}",
        f"missing_data: {', '.join(ctx.missing_data) if ctx.missing_data else 'none'}",
    ]
    if ctx.integration_key:
        lines.append(f"integration: {esc(ctx.integration_key)}")
    if ctx.connector:
        lines.append(f"connector_status: {esc(ctx.connector.status)}")
    if ctx.cooldown_ends_at:
        lines.append(f"rate_limit_cooldown_ends_at: {ctx.cooldown_ends_at.isoformat()}")
    if retrieval_note:
        lines.append(f"documentation_retrieval: {esc(retrieval_note)}")
    return "<context_gaps>\n" + "\n".join(lines) + "\n</context_gaps>"


def render_allowed_ids(ids: list[str]) -> str:
    listed = "\n".join(esc(i) for i in ids)
    return f"<allowed_evidence_ids>\n{listed}\n</allowed_evidence_ids>"


def render_diagnosis_user(
    ticket: TicketSnapshot,
    classification: TicketClassification,
    ctx: CustomerContext,
    registry: EvidenceRegistry,
    citations: list[KnowledgeCitation],
    retrieval_note: str | None,
) -> str:
    return "\n\n".join(
        [
            render_ticket(ticket),
            f"<classification>\ncategory: {classification.issue_category}\n"
            f"ambiguity: {esc('; '.join(classification.ambiguity_flags)) or 'none'}\n"
            "</classification>",
            render_customer_evidence(registry),
            render_knowledge_evidence(citations, registry.canonical_to_alias()),
            render_context_gaps(ctx, retrieval_note),
            render_allowed_ids(list(registry.alias_map())),
            "Produce the diagnosis JSON now.",
        ]
    )


def resolution_scope(
    ticket: TicketSnapshot, diagnosis: DiagnosisResult, registry: EvidenceRegistry
) -> list[str]:
    """Canonical IDs the drafter is shown and may cite.

    The drafter does not need every record again (re-sending them doubled the prompt and ran into
    provider token quotas): it gets the records the diagnosis cited, the ticket, the customer
    profile and the connector state, plus all retrieved documentation.
    """
    keep = {
        *diagnosis.cited_ids(),
        f"ticket:{ticket.ticket_id}",
        *(i for i in registry.ids() if i.startswith(("customer:", "connector:"))),
        *registry.knowledge_ids(),
    }
    return [i for i in registry.ids() if i in keep]


def render_resolution_user(
    ticket: TicketSnapshot,
    ctx: CustomerContext,
    diagnosis: DiagnosisResult,
    registry: EvidenceRegistry,
    citations: list[KnowledgeCitation],
    retrieval_note: str | None,
    *,
    clarification: bool,
) -> str:
    # the diagnosis is shown with the same short aliases the model sees for the evidence
    aliased = translate_evidence_ids(
        diagnosis.model_dump(mode="json"), registry.canonical_to_alias()
    )
    diagnosis_json = json.dumps(aliased, ensure_ascii=False)
    scope = resolution_scope(ticket, diagnosis, registry)
    shown = set(scope)
    to_alias = registry.canonical_to_alias()
    allowed = [to_alias[i] for i in scope]
    sections = [
        render_ticket(ticket),
        f"<validated_diagnosis>\n{esc(diagnosis_json)}\n</validated_diagnosis>",
        render_customer_evidence(registry, shown),
        render_knowledge_evidence(citations, to_alias),
        render_context_gaps(ctx, retrieval_note),
        render_allowed_ids(allowed),
        "Produce the clarification JSON now."
        if clarification
        else "Produce the resolution JSON now.",
    ]
    return "\n\n".join(sections)
