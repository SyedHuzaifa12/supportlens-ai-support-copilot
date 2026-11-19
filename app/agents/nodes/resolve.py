"""Node F - ``draft_resolution`` (and its safe sibling ``draft_clarification``).

The model drafts a :class:`LLMResolutionDraft`; the *server* then turns it into the persisted
:class:`ResolutionDraft`:

* a proposed action is rebuilt with **server-supplied** record IDs (the model only gives a reason),
  so the model can never point an action at another customer, integration or ticket;
* deterministic policy removes actions that must not be proposed, and **says so** in
  ``policy_adjustments`` (nothing is dropped silently):
    - ``schedule_sync_retry`` while the connector is ``auth_expired`` or the records show
      ``invalid_grant`` (a retry cannot repair a credential);
    - ``schedule_sync_retry`` for a ``rate_limited`` connector before the recorded cooldown ended;
    - ``schedule_sync_retry`` in the clarification path (nothing is diagnosed there);
* nothing is executed or sent: the result is a draft that requires human approval.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from app.agents.evidence import EvidenceRegistry
from app.agents.llm import LLMError
from app.agents.nodes.common import WorkflowDeps, fatal_update, llm_failure_update, tenant_of
from app.agents.nodes.retrieve import retrieval_note
from app.agents.prompting import render_resolution_user, resolution_scope
from app.agents.prompts import load_prompt
from app.agents.state import SupportLensState
from app.core.exceptions import ErrorCode
from app.schemas.analysis import (
    CreateEscalationParams,
    DiagnosisResult,
    KnowledgeCitation,
    LLMResolutionDraft,
    ProposedActionDraft,
    ResolutionDraft,
    RetrievalSummary,
    ScheduleSyncRetryParams,
)
from app.schemas.context import (
    ApplicationLogView,
    CustomerContext,
    SyncEventView,
    TicketSnapshot,
)

NODE_RESOLUTION = "draft_resolution"
NODE_CLARIFICATION = "draft_clarification"
OWNS = frozenset({"resolution"})
MAX_OUTPUT_TOKENS = 2500  # see the note in diagnose.py


def credential_is_expired(ctx: CustomerContext) -> bool:
    """Structured evidence says the OAuth credential is expired or was rejected."""
    if ctx.connector and ctx.connector.status == "auth_expired":
        return True
    records: list[SyncEventView | ApplicationLogView] = [
        *ctx.sync_events,
        *ctx.application_logs,
    ]
    return any(r.error_code == "invalid_grant" for r in records)


def retry_block_reason(ctx: CustomerContext, now: datetime) -> str | None:
    """Why ``schedule_sync_retry`` must not be proposed right now (``None`` = allowed)."""
    if ctx.connector is None:
        return "no connector record exists for this customer"
    if credential_is_expired(ctx):
        return "the OAuth credential is expired (auth_expired / invalid_grant): reauthorise first"
    if (
        ctx.connector.status == "rate_limited"
        and ctx.cooldown_ends_at
        and now < ctx.cooldown_ends_at
    ):
        return f"the rate-limit cooldown has not ended (ends {ctx.cooldown_ends_at.isoformat()})"
    return None


def to_domain_resolution(
    draft: LLMResolutionDraft,
    *,
    ticket: TicketSnapshot,
    ctx: CustomerContext,
    run_id: uuid.UUID,
    now: datetime,
    allow_retry: bool,
) -> tuple[ResolutionDraft, list[str]]:
    """Server-side conversion of the model's draft; returns the draft and visible adjustments."""
    adjustments: list[str] = []
    action: ProposedActionDraft | None = None
    proposal = draft.proposed_action
    if proposal is not None:
        if proposal.action_type == "schedule_sync_retry":
            reason = None if allow_retry else "no root cause is established on this path"
            reason = reason or retry_block_reason(ctx, now)
            if reason is not None or ctx.connector is None:
                adjustments.append(f"removed proposed schedule_sync_retry: {reason}")
            else:
                action = ProposedActionDraft(
                    action_type="schedule_sync_retry",
                    parameters=ScheduleSyncRetryParams(
                        customer_id=ticket.customer_id,
                        integration_id=ctx.connector.integration_id,
                        reason=proposal.reason,
                    ),
                    rationale=proposal.rationale,
                    risk_level=proposal.risk_level,
                )
        else:
            action = ProposedActionDraft(
                action_type="create_escalation",
                parameters=CreateEscalationParams(
                    ticket_id=ticket.ticket_id, analysis_run_id=run_id, reason=proposal.reason
                ),
                rationale=proposal.rationale,
                risk_level=proposal.risk_level,
            )
    resolution = ResolutionDraft(
        resolution_summary=draft.resolution_summary,
        troubleshooting_steps=draft.troubleshooting_steps,
        customer_reply_draft=draft.customer_reply_draft,
        escalation_required=draft.escalation_required,
        escalation_reason=draft.escalation_reason,
        cited_evidence_ids=draft.cited_evidence_ids,
        proposed_action=action,
    )
    return resolution, adjustments


def _make_node(deps: WorkflowDeps, *, clarification: bool) -> Any:
    node_name = NODE_CLARIFICATION if clarification else NODE_RESOLUTION

    def node(state: SupportLensState) -> dict[str, Any]:
        tenant_of(state, deps)
        ticket = TicketSnapshot.model_validate(state["ticket"])
        ctx = CustomerContext.model_validate(state["customer_context"])
        diagnosis = DiagnosisResult.model_validate(state["diagnosis"])
        citations = [KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])]
        summary = RetrievalSummary.model_validate(state.get("retrieval_diagnostics", {}))
        registry = EvidenceRegistry.build(ticket, ctx, citations)
        aliases = registry.alias_map()  # short IDs shown to the model; mapped back on parse
        scope = resolution_scope(ticket, diagnosis, registry)
        offered = [alias for alias, canonical in aliases.items() if canonical in scope]

        def problems(d: LLMResolutionDraft) -> list[str]:
            found: list[str] = []
            unknown = [i for i in d.cited_evidence_ids if i not in registry or i not in scope]
            if unknown:
                found.append(
                    f"cited_evidence_ids not in <allowed_evidence_ids>: {', '.join(unknown[:4])}"
                )
            if not clarification and not d.cited_evidence_ids:
                found.append("cited_evidence_ids must list the evidence behind the resolution")
            if diagnosis.status == "NEEDS_HUMAN_REVIEW" and not d.escalation_required:
                found.append(
                    "the diagnosis needs human review, so escalation_required must be true"
                )
            return found

        prompt = load_prompt("clarification" if clarification else "resolution")
        user = render_resolution_user(
            ticket,
            ctx,
            diagnosis,
            registry,
            citations,
            retrieval_note(summary),
            clarification=clarification,
        )
        try:
            result = deps.llm.generate_structured(
                task=prompt.task,
                system=prompt.system,
                user=user,
                schema=LLMResolutionDraft,
                validator=problems,
                evidence_ids=offered,
                id_aliases=aliases,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                deadline=deps.deadline,
            )
        except LLMError as exc:
            return llm_failure_update(exc, node_name)

        try:
            resolution, adjustments = to_domain_resolution(
                result.parsed,
                ticket=ticket,
                ctx=ctx,
                run_id=deps.run_id,
                now=deps.clock(),
                allow_retry=not clarification,
            )
        except ValidationError as exc:  # server-built parameters failed their own schema
            return fatal_update(
                ErrorCode.INVALID_AGENT_OUTPUT,
                node_name,
                f"The drafted action was invalid ({exc.error_count()} error(s)).",
            )
        update: dict[str, Any] = {
            "resolution": resolution.model_dump(mode="json"),
            "llm_usage": [result.usage.model_dump()],
        }
        if adjustments:
            update["policy_adjustments"] = adjustments
        return update

    return node


def make_resolution_node(deps: WorkflowDeps) -> Any:
    return _make_node(deps, clarification=False)


def make_clarification_node(deps: WorkflowDeps) -> Any:
    return _make_node(deps, clarification=True)
