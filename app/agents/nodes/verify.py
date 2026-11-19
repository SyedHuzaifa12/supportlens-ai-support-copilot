"""Node G - ``verify_evidence_references``: the minimal Day 3 reference-integrity gate.

Deterministic, no LLM. Checks, for this run only:

1. every evidence ID cited by the diagnosis (hypotheses, contrary evidence, confirmed facts) and by
   the resolution exists in the run's evidence registry;
2. every cited ``kb:`` citation was retrieved for this run **and** still resolves, through Day 2's
   :func:`~app.rag.citations.resolve_citations`, to a stored chunk of a document that is eligible
   for this tenant, integration, version and date (an inaccessible chunk looks like a missing one);
3. confirmed facts and a ``DIAGNOSED`` verdict rest on customer records, not only on documents;
4. a proposed action respects the policy rules (no retry on expired auth or during a cooldown) and
   carries parameters that equal the server's own context (customer, integration, ticket, run);
5. both typed objects re-validate.

If anything fails, the unsupported answer is **withheld, not shown as verified**: the diagnosis is
replaced by a ``NEEDS_HUMAN_REVIEW`` notice listing the problems, the resolution is removed and
escalation is required. This is not the Day 4 grounding/safety verifier; it is the floor that
guarantees no citation in a result points at something the run did not actually have.
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import ValidationError

from app.agents.evidence import EvidenceRegistry
from app.agents.nodes.common import WorkflowDeps, tenant_of
from app.agents.nodes.diagnose import structure_problems
from app.agents.nodes.resolve import retry_block_reason
from app.agents.state import SupportLensState
from app.rag.citations import resolve_citations
from app.rag.query import RetrievalFilters, normalise_version
from app.rag.types import InvalidRetrievalFilter
from app.schemas.analysis import (
    DiagnosisResult,
    KnowledgeCitation,
    ResolutionDraft,
    TicketClassification,
    VerificationIssue,
    VerificationResult,
)
from app.schemas.context import CustomerContext, TicketSnapshot

NODE = "verify_evidence_references"
OWNS = frozenset({"verification", "diagnosis", "resolution"})
KB_PREFIX = "kb:"


def check_references(
    *,
    diagnosis: DiagnosisResult,
    resolution: ResolutionDraft | None,
    registry: EvidenceRegistry,
    ctx: CustomerContext,
    ticket: TicketSnapshot,
    run_id: uuid.UUID,
    now: Any,
) -> tuple[list[VerificationIssue], int]:
    """Pure checks (no database). Returns the issues and how many ids were checked."""
    issues: list[VerificationIssue] = []
    cited = list(diagnosis.cited_ids())
    if resolution is not None:
        cited += [i for i in resolution.cited_evidence_ids if i not in cited]
    for evidence_id in cited:
        if evidence_id not in registry:
            issues.append(
                VerificationIssue(
                    code="UNKNOWN_EVIDENCE_ID",
                    message="Cited evidence is not part of this run's evidence.",
                    evidence_id=evidence_id[:120],
                )
            )
    # rules about the kind of evidence behind each claim
    for message in structure_problems(diagnosis, registry, ctx):
        issues.append(VerificationIssue(code="DIAGNOSIS_EVIDENCE_RULE", message=message[:400]))
    if resolution is not None:
        action = resolution.proposed_action
        if action is not None:
            params = action.parameters
            if action.action_type == "schedule_sync_retry":
                reason = retry_block_reason(ctx, now)
                if reason:
                    issues.append(
                        VerificationIssue(
                            code="ACTION_POLICY", message=f"Retry not allowed: {reason}"[:400]
                        )
                    )
                if diagnosis.status in ("INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW"):
                    issues.append(
                        VerificationIssue(
                            code="ACTION_POLICY",
                            message="A retry cannot be proposed without an established diagnosis.",
                        )
                    )
                if (
                    getattr(params, "customer_id", None) != ticket.customer_id
                    or ctx.connector is None
                    or getattr(params, "integration_id", None) != ctx.connector.integration_id
                ):
                    issues.append(
                        VerificationIssue(
                            code="ACTION_PARAMETERS",
                            message="Action parameters do not match the ticket's own records.",
                        )
                    )
            elif (
                getattr(params, "ticket_id", None) != ticket.ticket_id
                or getattr(params, "analysis_run_id", None) != run_id
            ):
                issues.append(
                    VerificationIssue(
                        code="ACTION_PARAMETERS",
                        message="Escalation parameters do not match this ticket and run.",
                    )
                )
    # typed objects must still validate
    try:
        DiagnosisResult.model_validate(diagnosis.model_dump())
        if resolution is not None:
            ResolutionDraft.model_validate(resolution.model_dump())
    except ValidationError:
        issues.append(
            VerificationIssue(code="SCHEMA", message="A typed object failed re-validation.")
        )
    return issues, len(cited)


def withheld_diagnosis(issues: list[VerificationIssue]) -> DiagnosisResult:
    return DiagnosisResult(
        status="NEEDS_HUMAN_REVIEW",
        summary=(
            "The automated diagnosis was withheld because it failed evidence-reference "
            "verification. A support engineer must review this ticket."
        ),
        missing_evidence=[f"Verification: {i.message}"[:300] for i in issues[:5]],
        overall_confidence="LOW",
        confidence_rationale="Evidence verification failed, so no conclusion is presented.",
    )


def make_node(deps: WorkflowDeps) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        tenant = tenant_of(state, deps)
        ticket = TicketSnapshot.model_validate(state["ticket"])
        classification = TicketClassification.model_validate(state["classification"])
        ctx = CustomerContext.model_validate(state["customer_context"])
        citations = [KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])]
        diagnosis = DiagnosisResult.model_validate(state["diagnosis"])
        resolution = (
            ResolutionDraft.model_validate(state["resolution"]) if state.get("resolution") else None
        )
        registry = EvidenceRegistry.build(ticket, ctx, citations)

        issues, checked = check_references(
            diagnosis=diagnosis,
            resolution=resolution,
            registry=registry,
            ctx=ctx,
            ticket=ticket,
            run_id=deps.run_id,
            now=deps.clock(),
        )

        # Cited documentation must still resolve for this tenant (stored chunk + eligible parent).
        kb_cited = [
            i
            for i in dict.fromkeys(
                [*diagnosis.cited_ids(), *(resolution.cited_evidence_ids if resolution else [])]
            )
            if i.startswith(KB_PREFIX)
        ]
        if kb_cited:
            version = ctx.profile.product_version if ctx.profile else None
            try:
                normalised = normalise_version(version) if version else None
            except InvalidRetrievalFilter:
                normalised = None
            filters = RetrievalFilters(
                as_of=deps.clock(),
                integration_key=classification.integration_key,
                product_version=normalised,
            )
            with deps.session_factory() as session:
                resolution_result = resolve_citations(
                    session, tenant, kb_cited, require_eligible=filters
                )
            by_id = {c.evidence_id: c for c in citations}
            for evidence_id in resolution_result.unresolved:
                issues.append(
                    VerificationIssue(
                        code="CITATION_NOT_RESOLVABLE",
                        message="Cited documentation does not resolve to an eligible stored chunk.",
                        evidence_id=evidence_id[:120],
                    )
                )
            for evidence_id, record in resolution_result.resolved.items():
                cited = by_id.get(evidence_id)
                if cited is None or record.source_id != cited.source_id:
                    issues.append(
                        VerificationIssue(
                            code="CITATION_SOURCE_MISMATCH",
                            message="Cited documentation was not in this run's retrieved sources.",
                            evidence_id=evidence_id[:120],
                        )
                    )

        passed = not issues
        verification = VerificationResult(
            passed=passed,
            checked_evidence_ids=checked,
            issues=issues,
            policy_adjustments=list(state.get("policy_adjustments", [])),
        )
        update: dict[str, Any] = {"verification": verification.model_dump(mode="json")}
        if not passed:
            update["diagnosis"] = withheld_diagnosis(issues).model_dump(mode="json")
            update["resolution"] = {}  # withheld: never present an unverified draft
        return update

    return node
