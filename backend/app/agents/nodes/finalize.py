"""Node H - ``finalize_analysis``: assemble the result, decide the run status, persist it.

Runs for successful *and* failed workflows, so a failure is always stored as a complete,
safe, structured result (what was found, what failed, the typed error), never as a stack trace.

Status rules:
* a failed node (``FAILED_RETRYABLE`` / ``FAILED_FINAL``) keeps its status and error code;
* otherwise ``COMPLETED_NEEDS_ESCALATION`` when the resolution requires escalation, the diagnosis
  is ``INSUFFICIENT_EVIDENCE`` / ``NEEDS_HUMAN_REVIEW`` or verification failed;
* otherwise ``COMPLETED_AWAITING_REVIEW`` (a human must still review; nothing is executed).
"""

from __future__ import annotations

from typing import Any

from app.agents.evidence import EvidenceRegistry
from app.agents.nodes.common import RunOutcome, WorkflowDeps
from app.agents.orchestration import orchestration_key
from app.agents.prompts import all_prompt_versions
from app.agents.state import STATUS_FAILED_FINAL, SupportLensState, is_failed
from app.core.enums import RunStatus
from app.core.exceptions import ErrorCode
from app.schemas.agentic import (
    AgenticTrace,
    CriticSummary,
    EvidenceAgentSummary,
    FallbackEvent,
    KnowledgeAgentSummary,
    SupervisorDecisionTrace,
    ToolCallTrace,
)
from app.schemas.analysis import (
    AnalysisRunResult,
    ContextSummary,
    DiagnosisResult,
    EscalationStatus,
    KnowledgeCitation,
    LLMUsage,
    NodeTiming,
    ResolutionDraft,
    RetrievalSummary,
    RunDiagnostics,
    TicketClassification,
    VerificationResult,
    WorkflowError,
)
from app.schemas.context import CustomerContext, TicketSnapshot

NODE = "finalize_analysis"
#: The message of the INTERNAL_ERROR that marks a run which reached finalisation unverified.
VERIFICATION_SKIPPED = (
    "VERIFICATION_SKIPPED: the analysis reached finalisation without verification."
)
OWNS = frozenset({"final_result"})


def sum_usage(entries: list[dict[str, Any]]) -> LLMUsage:
    total = LLMUsage()
    for e in entries:
        u = LLMUsage.model_validate(e)
        total.calls += u.calls
        total.input_tokens += u.input_tokens
        total.output_tokens += u.output_tokens
        total.total_latency_ms += u.total_latency_ms
        total.repairs += u.repairs
        total.retries += u.retries
        total.fallback_calls += u.fallback_calls
        total.fallback_reasons.extend(u.fallback_reasons)
        for provider in u.providers_used:
            if provider not in total.providers_used:
                total.providers_used.append(provider)
    total.total_latency_ms = round(total.total_latency_ms, 2)
    return total


def context_summary(ticket: TicketSnapshot | None, ctx: CustomerContext | None) -> ContextSummary:
    if ctx is None:
        return ContextSummary(
            customer_ref=ticket.customer_ref if ticket else None,
            missing_data=["customer_context_not_loaded"],
        )
    return ContextSummary(
        customer_ref=ctx.profile.external_ref
        if ctx.profile
        else (ticket.customer_ref if ticket else None),
        plan=ctx.profile.plan if ctx.profile else None,
        product_version=ctx.profile.product_version if ctx.profile else None,
        integration_key=ctx.integration_key,
        connector_status=ctx.connector.status if ctx.connector else None,
        sync_events_found=len(ctx.sync_events),
        application_logs_found=len(ctx.application_logs),
        related_tickets_found=len(ctx.related_tickets),
        release_events_found=len(ctx.release_events),
        missing_data=list(ctx.missing_data),
        cooldown_ends_at=ctx.cooldown_ends_at,
    )


def build_result(
    state: SupportLensState, deps: WorkflowDeps, total_ms: float
) -> tuple[AnalysisRunResult, str, str | None]:
    """Pure assembly (unit-testable): returns the result, the run status and the error code."""
    ticket = TicketSnapshot.model_validate(state["ticket"]) if state.get("ticket") else None
    ctx = (
        CustomerContext.model_validate(state["customer_context"])
        if state.get("customer_context")
        else None
    )
    classification = (
        TicketClassification.model_validate(state["classification"])
        if state.get("classification")
        else TicketClassification(
            issue_category="UNKNOWN", ambiguity_flags=["classification_not_available"]
        )
    )
    citations = [KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])]
    diagnosis = (
        DiagnosisResult.model_validate(state["diagnosis"]) if state.get("diagnosis") else None
    )
    resolution = (
        ResolutionDraft.model_validate(state["resolution"]) if state.get("resolution") else None
    )
    verification = (
        VerificationResult.model_validate(state["verification"])
        if state.get("verification")
        else None
    )
    errors = [WorkflowError.model_validate(e) for e in state.get("errors", [])]
    usage = sum_usage(state.get("llm_usage", []))

    registry = (
        EvidenceRegistry.build(ticket, ctx, citations) if ticket and ctx else EvidenceRegistry()
    )
    failed = is_failed(state)
    # Finalisation invariant (docs/09 section 8.5): nothing is reported as a success, or handed to a
    # reviewer, unless the final verification ran. This holds for every route, whoever chose it.
    verification_skipped = not failed and verification is None
    if verification_skipped:
        failed = True
        errors.append(
            WorkflowError(
                code=str(ErrorCode.INTERNAL_ERROR),
                node=NODE,
                message=VERIFICATION_SKIPPED,
                retryable=False,
            )
        )
    needs_escalation = (
        failed
        or (resolution is not None and resolution.escalation_required)
        or (
            diagnosis is not None
            and diagnosis.status in ("INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW")
        )
        or (verification is not None and not verification.passed)
    )
    if resolution is not None and resolution.escalation_required:
        reason = resolution.escalation_reason
    elif verification is not None and not verification.passed:
        reason = "Evidence verification failed; the automated answer was withheld."
    elif diagnosis is not None and diagnosis.status in (
        "INSUFFICIENT_EVIDENCE",
        "NEEDS_HUMAN_REVIEW",
    ):
        reason = diagnosis.summary[:500]
    elif failed:
        reason = "The automated analysis did not complete."
    else:
        reason = None

    if failed:
        status = STATUS_FAILED_FINAL if verification_skipped else str(state["workflow_status"])
        fatal = next((e for e in reversed(errors)), None)
        error_code = fatal.code if fatal else None
    else:
        status = (
            RunStatus.COMPLETED_NEEDS_ESCALATION.value
            if needs_escalation
            else RunStatus.COMPLETED_AWAITING_REVIEW.value
        )
        error_code = None

    agentic: AgenticTrace | None = None
    evidence_summary = state.get("evidence_agent")
    knowledge_summary = state.get("knowledge_agent")
    critic_summary = state.get("critique")
    supervised = deps.settings.orchestration_mode == "supervisor"
    if evidence_summary or knowledge_summary or critic_summary or supervised:
        fallback_events = [
            FallbackEvent.model_validate(e) for e in state.get("fallback_events", [])
        ]
        agentic = AgenticTrace(
            orchestration_key=orchestration_key(deps.settings),
            tool_calls=[ToolCallTrace.model_validate(t) for t in state.get("tool_calls", [])],
            evidence_agent=(
                EvidenceAgentSummary.model_validate(evidence_summary) if evidence_summary else None
            ),
            knowledge=(
                KnowledgeAgentSummary.model_validate(knowledge_summary)
                if knowledge_summary
                else None
            ),
            fallback_used=bool(fallback_events),
            fallback_events=fallback_events,
            run_tokens_used=usage.input_tokens + usage.output_tokens,
            orchestration_mode=deps.settings.orchestration_mode,
            critic=CriticSummary.model_validate(critic_summary) if critic_summary else None,
            supervisor_decisions=[
                SupervisorDecisionTrace.model_validate(d)
                for d in state.get("supervisor_decisions", [])
            ],
            steps_taken=int(state.get("steps_taken", 0)),
            run_token_budget=deps.settings.run_token_budget if supervised else 0,
        )

    result = AnalysisRunResult(
        classification=classification,
        context_summary=context_summary(ticket, ctx),
        customer_evidence=registry.customer_evidence(),
        knowledge_citations=citations,
        diagnosis=diagnosis,
        resolution=resolution,
        verification=verification,
        escalation=EscalationStatus(required=bool(needs_escalation), reason=reason),
        retrieval=RetrievalSummary.model_validate(state.get("retrieval_diagnostics", {})),
        diagnostics=RunDiagnostics(
            prompt_versions=all_prompt_versions(),
            model_name=deps.llm.model,
            structured_output_mode=deps.llm.structured_mode,
            fallback_provider=getattr(deps.llm, "fallback_provider", None),
            fallback_model=getattr(deps.llm, "fallback_model", None),
            nodes=[NodeTiming.model_validate(t) for t in state.get("node_timings", [])],
            llm=usage,
            total_duration_ms=round(total_ms, 2),
        ),
        errors=errors,
        agentic=agentic,
    )
    return result, status, error_code


def make_node(deps: WorkflowDeps, started_monotonic: float) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        total_ms = (deps.monotonic() - started_monotonic) * 1000
        result, status, error_code = build_result(state, deps, total_ms)
        deps.finish_run(
            RunOutcome(
                status=status,
                issue_category=result.classification.issue_category,
                result=result.model_dump(mode="json"),
                error_code=error_code,
            )
        )
        return {"final_result": result.model_dump(mode="json"), "workflow_status": status}

    return node
