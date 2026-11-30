"""Build the *user* side of each LLM call.

Everything that came from the database, a ticket or a document is placed inside clearly labelled
tags and HTML-escaped, so the text cannot close a tag, open a new section or pretend to be
system policy. Customer evidence, product documentation and the ticket stay in separate
sections: facts about the customer are never mixed with documentation.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

from app.agents.evidence import EvidenceRegistry
from app.agents.json_schema import translate_evidence_ids
from app.core.sanitize import bounded, mask_secrets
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


def render_evidence_user(
    ticket: TicketSnapshot,
    classification: TicketClassification,
    profile_plan: str | None,
    profile_version: str | None,
    integration_key: str | None,
) -> str:
    """The Evidence Agent's user message.

    Escaped ticket, the validated category and integration (set by the server, not chosen by the
    model), the classifier's ``required_context`` hint and the plan/version.
    """
    hints = ", ".join(esc(c) for c in classification.required_context) or "none"
    return "\n\n".join(
        [
            render_ticket(ticket),
            "<classification>\n"
            f"category: {classification.issue_category}\n"
            f"integration: {esc(integration_key) or 'none'}\n"
            f"ambiguity: {esc('; '.join(classification.ambiguity_flags)) or 'none'}\n"
            "</classification>",
            f"<required_context>\n{hints}\n</required_context>",
            "<customer>\n"
            f"plan: {esc(profile_plan) or 'unknown'}\n"
            f"product_version: {esc(profile_version) or 'unknown'}\n"
            "</customer>",
            "Gather the evidence now using the tools.",
        ]
    )


def esc_within(value: object, limit: int) -> str:
    """HTML-escape ``value`` and stop at ``limit`` characters of *escaped* text, on a whole entity.

    ``esc`` can expand one character up to six-fold (a quote becomes ``&quot;``), so bounding the
    raw text does not bound the prompt. This does, which is what lets a size bound be proven.
    """
    out: list[str] = []
    size = 0
    for ch in "" if value is None else str(value):
        piece = html.escape(ch, quote=True)
        if size + len(piece) > limit:
            break
        out.append(piece)
        size += len(piece)
    return "".join(out)


def render_knowledge_rewrite_user(
    ticket: TicketSnapshot,
    classification: TicketClassification,
    tried_queries: Sequence[str],
    sources: Sequence[tuple[str, str]],
    criteria: Sequence[str],
) -> str:
    """The Knowledge Agent's rewrite request: bounded, masked and escaped ticket text, the category
    and integration the *server* validated, the queries already tried, what they found and why the
    first pass counted as weak. Nothing about tenants, customers, filters or other tickets."""
    subject = esc_within(bounded(mask_secrets(ticket.subject), 200), 240)
    message = esc_within(bounded(mask_secrets(ticket.message), 600), 720)
    tried = (
        "\n".join(f"- {esc_within(bounded(mask_secrets(q), 300), 360)}" for q in tried_queries[:5])
        or "(none)"
    )
    found = (
        "\n".join(
            f"- {esc_within(s, 90)}: {esc_within(bounded(t, 120), 150)}" for s, t in sources[:5]
        )
        or "(nothing)"
    )
    return "\n\n".join(
        [
            f"<ticket>\nsubject: {subject}\nmessage: {message}\n</ticket>",
            "<classification>\n"
            f"category: {classification.issue_category}\n"
            f"integration: {esc(classification.integration_key) or 'none'}\n"
            "</classification>",
            f"<first_pass>\nweak_because: {', '.join(esc(c) for c in criteria)}\n"
            f"queries_tried:\n{tried}\nfound:\n{found}\n</first_pass>",
            "Write the replacement search query now.",
        ]
    )


def _join(values: Sequence[object] | None) -> str:
    return ", ".join(esc(v) for v in values or []) or "none"


def render_supervisor_user(summary: Mapping[str, Any]) -> str:
    """The supervisor's user message: a compact summary built by code from enums, counts, codes.

    It carries no ticket text, log message or document excerpt (docs/09 section 8.4), so there is
    nothing in it for an attacker to write into. Every value is still escaped.
    """
    retrieval = summary.get("retrieval") or {}
    diagnosis = summary.get("diagnosis") or {}
    domains = summary.get("domains") or {}
    lines = [
        f"category: {esc(summary.get('category')) or 'unknown'}",
        "evidence_domains: "
        + (", ".join(f"{esc(k)}={esc(v)}" for k, v in sorted(domains.items())) or "not tracked"),
        f"evidence_sufficiency: {esc(summary.get('sufficiency')) or 'not tracked'}",
        f"retrieval_chunks: {esc(retrieval.get('final_chunks'))}",
        f"retrieval_reranker: {_join(retrieval.get('reranker_modes'))}",
        f"retrieval_weak: {esc(retrieval.get('weak'))}",
        f"retrieval_weak_criteria: {_join(retrieval.get('weak_criteria'))}",
        f"diagnosis_status: {esc(diagnosis.get('status')) or 'not yet'}",
        f"diagnosis_confidence: {esc(diagnosis.get('confidence')) or 'not yet'}",
        f"critique_verdict: {esc(summary.get('critique_verdict')) or 'none'}",
        f"steps: {esc(summary.get('steps_taken'))} of {esc(summary.get('max_steps'))}",
        f"tokens: {esc(summary.get('tokens_used'))} of {esc(summary.get('token_budget'))}",
        f"seconds_remaining: {esc(summary.get('seconds_remaining'))}",
        f"workers_done: {_join(summary.get('workers_done'))}",
    ]
    eligible = "\n".join(f"- {esc(w)}" for w in summary.get("eligible") or [])
    return (
        "<run_state>\n" + "\n".join(lines) + "\n</run_state>\n\n"
        f"<eligible_workers>\n{eligible}\n</eligible_workers>\n\n"
        "Choose the next worker from <eligible_workers> now."
    )


# --------------------------------------------------------------------------------------------
# Critic and revision (optional). The baseline renderers above are untouched.
# --------------------------------------------------------------------------------------------
def _aliased(ids: Sequence[str], to_alias: Mapping[str, str]) -> str:
    return ", ".join(esc(to_alias.get(i, i)) for i in ids) or "none"


def render_diagnosis_review(diagnosis: DiagnosisResult, to_alias: Mapping[str, str]) -> str:
    """The diagnosis as the Critic and the reviser see it: escaped, with evidence ids as the short
    aliases the rest of the prompt uses (H1.. for hypotheses, F1.. for confirmed facts)."""
    lines = [
        f"status: {esc(diagnosis.status)}",
        f"overall_confidence: {esc(diagnosis.overall_confidence)}",
        f"summary: {esc_within(diagnosis.summary, 1800)}",
    ]
    for n, h in enumerate(diagnosis.hypotheses, start=1):
        lines += [
            f"H{n}: {esc_within(h.title, 200)} (confidence {esc(h.confidence)})",
            f"  explanation: {esc_within(h.explanation, 1400)}",
            f"  evidence: {_aliased(h.evidence_ids, to_alias)}",
            f"  contrary_evidence: {_aliased(h.contrary_evidence_ids, to_alias)}",
        ]
    for n, f in enumerate(diagnosis.confirmed_facts, start=1):
        lines.append(
            f"F{n}: {esc_within(f.statement, 360)} [evidence: {_aliased(f.evidence_ids, to_alias)}]"
        )
    for m in diagnosis.missing_evidence:
        lines.append(f"missing: {esc_within(m, 360)}")
    return "<diagnosis_under_review>\n" + "\n".join(lines) + "\n</diagnosis_under_review>"


def render_critic_user(
    ctx: CustomerContext,
    registry: EvidenceRegistry,
    citations: list[KnowledgeCitation],
    retrieval_note: str | None,
    diagnosis: DiagnosisResult,
) -> str:
    """The Critic's whole input: the evidence the run already has, the diagnosis, the allowed ids.
    No tools, no retrieval, nothing it could use to add evidence."""
    to_alias = registry.canonical_to_alias()
    return "\n\n".join(
        [
            render_customer_evidence(registry),
            render_knowledge_evidence(citations, to_alias),
            render_context_gaps(ctx, retrieval_note),
            render_diagnosis_review(diagnosis, to_alias),
            render_allowed_ids(list(registry.alias_map())),
            "Produce the critique JSON now.",
        ]
    )


def render_critic_feedback(critique: Any, to_alias: Mapping[str, str]) -> str:
    """The critique, escaped and size-capped, as untrusted data for the one revision."""
    lines = [f"verdict: {esc(critique.verdict)}"]
    for c in critique.challenged_claims:
        lines.append(
            f"challenged: {esc_within(c.claim_ref, 140)} ({esc(c.issue)}) "
            f"[evidence: {_aliased(c.evidence_ids, to_alias)}]"
        )
    for m in critique.missing_evidence:
        lines.append(f"missing: {esc_within(m, 360)}")
    if critique.rationale:
        lines.append(f"rationale: {esc_within(critique.rationale, 480)}")
    return "<critic_feedback>\n" + "\n".join(lines) + "\n</critic_feedback>"


def render_revision_user(
    ticket: TicketSnapshot,
    classification: TicketClassification,
    ctx: CustomerContext,
    registry: EvidenceRegistry,
    citations: list[KnowledgeCitation],
    retrieval_note: str | None,
    previous: DiagnosisResult,
    critique: Any,
) -> str:
    """The diagnosis request again, plus the previous diagnosis and the critique as data."""
    to_alias = registry.canonical_to_alias()
    return "\n\n".join(
        [
            render_ticket(ticket),
            f"<classification>\ncategory: {classification.issue_category}\n"
            f"ambiguity: {esc('; '.join(classification.ambiguity_flags)) or 'none'}\n"
            "</classification>",
            render_customer_evidence(registry),
            render_knowledge_evidence(citations, to_alias),
            render_context_gaps(ctx, retrieval_note),
            render_diagnosis_review(previous, to_alias).replace(
                "diagnosis_under_review", "previous_diagnosis"
            ),
            render_critic_feedback(critique, to_alias),
            render_allowed_ids(list(registry.alias_map())),
            "Produce the revised diagnosis JSON now.",
        ]
    )
