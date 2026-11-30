"""Persisting a run's proposed action and auditing its verification (Day 4).

Runs inside the transaction that finishes the analysis run (see ``AnalysisService._finish``), so the
run result, the proposed action and the audit events commit together. Kept apart from
:mod:`app.services.action_service` (approval/execution) so the analysis service can use it without
importing the approval service.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import ApprovalStatus
from app.core.exceptions import ActionNotAllowedError
from app.core.logging import get_logger
from app.core.sanitize import safe_excerpt
from app.db.models import ProposedAction
from app.db.repositories import ProposedActionRepository
from app.safety.actions import (
    canonical_parameters,
    proposal_idempotency_key,
    required_approval_role,
    validate_action,
)
from app.schemas.actions import ProposedActionView
from app.schemas.analysis import AnalysisRunResult
from app.services.audit_service import AuditEventType, AuditService

log = get_logger(__name__)

VERIFIED_DISPOSITIONS = frozenset({"VERIFIED", "DOWNGRADED"})


def action_view(action: ProposedAction) -> ProposedActionView:
    return ProposedActionView(
        action_id=action.id,
        run_id=action.analysis_run_id,
        action_type=action.action_type,
        parameters=dict(action.parameters),
        rationale=action.rationale,
        risk_level=action.risk_level,
        approval_status=action.approval_status,
        verification=action.verification,
        created_at=action.created_at,
        decision=action.decision,
        decided_by=action.decided_by,
        decided_at=action.decided_at,
        decision_reason=action.decision_reason,
        executed_at=action.executed_at,
        execution_result=action.execution_result,
    )


def audit_tool_call_blocked(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    run_id: uuid.UUID,
    actor_id: uuid.UUID | None,
    result: AnalysisRunResult,
) -> None:
    """Audit an attempt by the model to set a trusted scope field in a tool call.

    Tenant, customer, role and the like are never tool arguments, so any such attempt is a scope
    override. One event per run, in the run's own transaction. It carries counts, tool names,
    reason codes and the rejected argument *names* only - never an argument value, a tool result or
    any record content.
    """
    agentic = result.agentic
    if agentic is None or agentic.evidence_agent is None:
        return
    attempts = agentic.evidence_agent.scope_override_attempts
    if attempts <= 0:
        return
    blocked = [t for t in agentic.tool_calls if t.status.value == "BLOCKED"]
    names = sorted({n for t in blocked for n in t.rejected_argument_names})[:10]
    AuditService(session, tenant_id).append(
        AuditEventType.TOOL_CALL_BLOCKED,
        actor_user_id=actor_id,
        run_id=run_id,
        payload={
            "scope_override_attempts": attempts,
            "blocked_total": agentic.evidence_agent.blocked_total,
            "reason_codes": sorted({t.reason_code for t in blocked if t.reason_code}),
            "tools": sorted({t.tool_name for t in blocked}),
            "rejected_argument_names": names,
        },
    )


def persist_run_outcome(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    run_id: uuid.UUID,
    actor_id: uuid.UUID | None,
    result: AnalysisRunResult,
) -> ProposedAction | None:
    """Audit the verification outcome and persist the run's proposed action (if it has one and
    the verification passed). Idempotent: the deterministic proposal key plus the table's unique
    index mean the same logical proposal is stored once."""
    audit = AuditService(session, tenant_id)
    verification = result.verification
    if verification is not None:
        audit.append(
            AuditEventType.VERIFICATION_COMPLETED
            if verification.passed
            else AuditEventType.VERIFICATION_FAILED,
            actor_user_id=actor_id,
            run_id=run_id,
            payload={
                "disposition": verification.disposition,
                "checks_version": verification.checks_version,
                "passed_checks": verification.passed_checks,
                "failed_issue_codes": sorted({i.code for i in verification.issues}),
                "warnings": len(verification.warnings),
                "adjustments": len(verification.policy_adjustments),
                "checked_evidence_ids": verification.checked_evidence_ids,
            },
        )
    resolution = result.resolution
    if (
        verification is None
        or not verification.passed
        or verification.disposition not in VERIFIED_DISPOSITIONS
        or resolution is None
        or resolution.proposed_action is None
    ):
        return None

    draft = resolution.proposed_action
    try:
        params = validate_action(draft.action_type, draft.parameters.model_dump(mode="json"))
    except ActionNotAllowedError:
        log.warning("proposed_action_rejected_at_persistence", run_id=str(run_id))
        audit.append(
            AuditEventType.VERIFICATION_FAILED,
            actor_user_id=actor_id,
            run_id=run_id,
            payload={"failed_issue_codes": ["ACTION_NOT_ALLOWED"]},
        )
        return None

    key = proposal_idempotency_key(tenant_id, run_id, draft.action_type, params)
    repo = ProposedActionRepository(session, tenant_id)
    existing = repo.get_by_idempotency_key(key)
    if existing is not None:
        return existing
    action = ProposedAction(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        analysis_run_id=run_id,
        action_type=draft.action_type,
        parameters=canonical_parameters(params),
        rationale=safe_excerpt(draft.rationale, 600),
        risk_level=draft.risk_level.lower(),
        approval_status=ApprovalStatus.PENDING.value,
        idempotency_key=key,
        verification={
            "disposition": verification.disposition,
            "checks_version": verification.checks_version,
            "passed_checks": verification.passed_checks,
            "checked_evidence_ids": verification.checked_evidence_ids,
            "cited_evidence_ids": list(resolution.cited_evidence_ids),
        },
    )
    repo.add(action)
    session.flush()
    audit.append(
        AuditEventType.ACTION_PROPOSED,
        actor_user_id=actor_id,
        run_id=run_id,
        action_id=action.id,
        payload={
            "action_type": action.action_type,
            "risk_level": action.risk_level,
            "parameters": _parameter_summary(action),
            "verification_disposition": verification.disposition,
        },
    )
    audit.append(
        AuditEventType.APPROVAL_REQUESTED,
        actor_user_id=actor_id,
        run_id=run_id,
        action_id=action.id,
        payload={"required_role": required_approval_role(action.risk_level).value},
    )
    return action


def _parameter_summary(action: ProposedAction) -> dict[str, Any]:
    """Ids and a bounded reason only; enough to audit, nothing sensitive."""
    p = action.parameters
    summary: dict[str, Any] = {
        k: p[k] for k in ("customer_id", "integration_id", "ticket_id") if k in p
    }
    summary["reason"] = safe_excerpt(str(p.get("reason", "")), 200)
    return summary
