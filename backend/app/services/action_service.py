"""Proposed actions: persistence, human approval/rejection, simulated execution.

Rules enforced here, on the server, whatever the client or the model claims:

* The LLM only *suggests*. A suggestion is persisted ``pending`` only when the grounding verifier
  passed; nothing executes until a support user explicitly approves it.
* Actor, tenant and role come from :class:`~app.core.security.RequestContext`. The request body
  carries a decision, a reason and an idempotency key - nothing else is accepted.
* Cross-tenant runs and actions look like missing ones (404). An action belongs to exactly one run.
* A decision is taken under a row lock (``SELECT ... FOR UPDATE``) inside one transaction, so two
  reviewers (or a retrying client) cannot both execute the action. Approval, the audit events and
  the simulated effect commit together or not at all; if an audit event cannot be written nothing
  is executed.
* Every decision re-checks the action against *current* customer/integration state (an OAuth
  credential that expired since the proposal blocks a retry), not only the state at proposal time.
* Idempotency: the same key and decision replays the stored result (no side effect); a different key
  or decision on a decided action is a ``409 ACTION_ALREADY_PROCESSED`` conflict. Both are audited.
* Execution failure is a durable ``failed`` state. It is never retried automatically, because a
  non-idempotent effect must not be re-run blindly; a reviewer starts a new analysis instead.

All effects are local database simulations (see :mod:`app.services.simulators`).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.agents.nodes.resolve import retry_block_reason
from app.core.enums import ActionType, ApprovalStatus, Role, RunStatus
from app.core.exceptions import (
    ActionAlreadyProcessedError,
    ActionNotAllowedError,
    ActionNotFoundError,
    ActionPreconditionError,
    AppError,
    AuditWriteError,
    ForbiddenError,
    IdempotencyConflictError,
    RunNotFoundError,
    RunNotReviewableError,
    VerificationRequiredError,
)
from app.core.logging import get_logger
from app.core.permissions import Permission
from app.core.sanitize import safe_excerpt
from app.core.security import RequestContext
from app.db.models import AnalysisRun, ProposedAction
from app.db.repositories import (
    AnalysisRunRepository,
    AuditEventRepository,
    ProposedActionRepository,
)
from app.safety.actions import (
    key_fingerprint,
    required_approval_role,
    validate_action,
)
from app.schemas.actions import (
    ActionDecisionRequest,
    ActionDecisionResponse,
    AuditEventView,
    AuditTrailResponse,
    ProposedActionsResponse,
    ProposedActionView,
)
from app.schemas.analysis import (
    CreateEscalationParams,
    ScheduleSyncRetryParams,
)
from app.services.action_proposals import VERIFIED_DISPOSITIONS, action_view
from app.services.analysis_service import AnalysisDeps
from app.services.audit_service import AuditEventType, AuditService
from app.services.customer_context_service import CustomerContextService
from app.services.simulators import SimulationError, simulate

log = get_logger(__name__)

REVIEWABLE_RUN_STATUSES = frozenset(
    {RunStatus.COMPLETED_AWAITING_REVIEW.value, RunStatus.COMPLETED_NEEDS_ESCALATION.value}
)


# --------------------------------------------------------------------------------------------
# approval / rejection
# --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Outcome:
    """What a decision transaction decided, computed *inside* the transaction and acted on after
    it commits (so blocked/duplicate attempts are audited durably before an error is raised)."""

    error: AppError | None = None
    view: ProposedActionView | None = None
    replay: bool = False


class ActionService:
    def __init__(self, session: Session, ctx: RequestContext, deps: AnalysisDeps) -> None:
        self._session = session
        self._ctx = ctx
        self._deps = deps

    # -- reads ----------------------------------------
    def _run(self, run_id: uuid.UUID) -> AnalysisRun:
        self._ctx.require_role(Role.SUPPORT_AGENT)
        run = AnalysisRunRepository(self._session, self._ctx.tenant_id).get(run_id)
        if run is None:
            raise RunNotFoundError()  # another tenant's run is indistinguishable from none
        return run

    def list_actions(self, run_id: uuid.UUID) -> ProposedActionsResponse:
        run = self._run(run_id)
        rows = ProposedActionRepository(self._session, self._ctx.tenant_id).list_for_run(run.id)
        return ProposedActionsResponse(run_id=run.id, actions=[action_view(a) for a in rows])

    def audit_trail(self, run_id: uuid.UUID) -> AuditTrailResponse:
        run = self._run(run_id)
        events = AuditEventRepository(self._session, self._ctx.tenant_id).list_for_run(run.id)
        return AuditTrailResponse(
            run_id=run.id,
            events=[
                AuditEventView(
                    event_id=e.id,
                    event_type=e.event_type,
                    actor_user_id=e.actor_user_id,
                    run_id=e.analysis_run_id,
                    action_id=e.action_id,
                    created_at=e.created_at,
                    payload=dict(e.event_payload),
                )
                for e in events
            ],
        )

    # -- the decision ----------------------------------------
    def decide(
        self,
        run_id: uuid.UUID,
        action_id: uuid.UUID,
        body: ActionDecisionRequest,
        idempotency_key: str,
    ) -> ActionDecisionResponse:
        self._ctx.require_role(Role.SUPPORT_AGENT)
        self._ctx.require_write()  # public demo visitors are read-only: refused before any lookup
        # Phase 5: workspace viewers map to the legacy agent role for reads, so the decision
        # itself is gated by the permission matrix (high risk also by the role check in _gate).
        self._ctx.require(Permission.ACTION_DECIDE)
        self._run(run_id)  # role + tenant-scoped existence, before any write
        outcome = self._decide_in_transaction(run_id, action_id, body, idempotency_key)
        if outcome.error is not None:
            raise outcome.error
        assert outcome.view is not None  # noqa: S101 - set whenever there is no error
        return ActionDecisionResponse(action=outcome.view, idempotent_replay=outcome.replay)

    def _decide_in_transaction(
        self,
        run_id: uuid.UUID,
        action_id: uuid.UUID,
        body: ActionDecisionRequest,
        key: str,
    ) -> _Outcome:
        tenant = self._ctx.tenant_id
        # A separate session/transaction: the request session has already begun one (identity
        # resolution) and must stay read-only.
        with self._deps.session_factory() as session, session.begin():
            run = AnalysisRunRepository(session, tenant).get(run_id)
            repo = ProposedActionRepository(session, tenant)
            action = repo.get_in_run(run_id, action_id, for_update=True)
            if run is None or action is None:
                return _Outcome(error=ActionNotFoundError())
            audit = AuditService(session, tenant)
            fingerprint = key_fingerprint(key)
            base = {"decision": body.decision, "key_fingerprint": fingerprint}

            def event(kind: AuditEventType, **extra: Any) -> None:
                audit.append(
                    kind,
                    actor_user_id=self._ctx.user_id,
                    run_id=run_id,
                    action_id=action_id,
                    payload={**base, **extra},
                )

            # 1. already decided: replay, conflict or duplicate (never a second side effect)
            if action.approval_status != ApprovalStatus.PENDING.value:
                same_key = action.decision_idempotency_key == key
                if same_key and action.decision == body.decision:
                    event(AuditEventType.DUPLICATE_REQUEST, status=action.approval_status)
                    return _Outcome(view=action_view(action), replay=True)
                if same_key:
                    event(AuditEventType.DECISION_CONFLICT, status=action.approval_status)
                    return _Outcome(error=IdempotencyConflictError())
                event(
                    AuditEventType.DUPLICATE_REQUEST,
                    status=action.approval_status,
                    reason="already_processed",
                )
                return _Outcome(
                    error=ActionAlreadyProcessedError(
                        f"This action was already {action.approval_status}."
                    )
                )

            # 2. server-side gates for a pending action
            blocked = self._gate(run, action, body)
            if blocked is not None:
                reason_code, error = blocked
                event(AuditEventType.APPROVAL_BLOCKED, reason_code=reason_code)
                return _Outcome(error=error)

            now = self._deps.clock()
            params = None
            if body.decision == "approve":
                # preflight against *current* state before anything is staged
                params = validate_action(action.action_type, action.parameters)
                block_reason = self._preflight(session, run, action, params, now)
                if block_reason is not None:
                    event(
                        AuditEventType.APPROVAL_BLOCKED,
                        reason_code="precondition",
                        reason=block_reason,
                    )
                    return _Outcome(error=ActionPreconditionError(block_reason))

            action.decision = body.decision
            action.decided_by = self._ctx.user_id
            action.decided_at = now
            action.decision_reason = safe_excerpt(body.reason, 500)
            action.decision_idempotency_key = key

            if body.decision == "reject":
                action.approval_status = ApprovalStatus.REJECTED.value
                event(AuditEventType.ACTION_REJECTED, reason=safe_excerpt(body.reason, 200))
                session.flush()
                return _Outcome(view=action_view(action))

            action.approval_status = ApprovalStatus.APPROVED.value
            event(AuditEventType.ACTION_APPROVED, reason=safe_excerpt(body.reason, 200))
            event(AuditEventType.EXECUTION_STARTED, action_type=action.action_type, simulated=True)
            session.flush()
            assert params is not None  # noqa: S101 - set on the approve path
            self._execute(session, action, params, now, event)
            session.flush()
            return _Outcome(view=action_view(action))

    # -- gates ----------------------------------------
    def _gate(
        self, run: AnalysisRun, action: ProposedAction, body: ActionDecisionRequest
    ) -> tuple[str, AppError] | None:
        if run.status not in REVIEWABLE_RUN_STATUSES:
            return "run_not_reviewable", RunNotReviewableError()
        if body.decision == "approve":
            try:
                self._ctx.require_role(required_approval_role(action.risk_level))
            except ForbiddenError as exc:
                return "role", exc
        try:
            validate_action(action.action_type, action.parameters)
        except ActionNotAllowedError as exc:
            return "action_not_allowed", exc
        disposition = (action.verification or {}).get("disposition")
        if disposition not in VERIFIED_DISPOSITIONS:
            return "verification", VerificationRequiredError()
        return None

    def _preflight(
        self,
        session: Session,
        run: AnalysisRun,
        action: ProposedAction,
        params: Any,
        now: datetime,
    ) -> str | None:
        """Why the action is no longer safe to execute against *current* state (``None`` = ok)."""
        tenant = self._ctx.tenant_id
        context = CustomerContextService(session)
        snapshot = context.ticket_snapshot(tenant, run.ticket_id)
        if snapshot is None:
            return "The ticket no longer exists."
        if action.action_type == ActionType.SCHEDULE_SYNC_RETRY.value:
            assert isinstance(params, ScheduleSyncRetryParams)  # noqa: S101 - validated above
            classification = (run.result or {}).get("classification") or {}
            integration_key = classification.get("integration_key") or snapshot.integration_key
            ctx = context.assemble(tenant, snapshot, integration_key, now)
            if params.customer_id != snapshot.customer_id:
                return "The action's customer does not match the ticket's customer."
            if ctx.connector is None or params.integration_id != ctx.connector.integration_id:
                return "The action's integration is not this customer's connector."
            if classification.get("issue_category") == "AUTHENTICATION":
                return "An authentication problem is repaired by reauthorisation, not a retry."
            reason = retry_block_reason(ctx, now)
            return f"A retry is not allowed now: {reason}." if reason else None
        assert isinstance(params, CreateEscalationParams)  # noqa: S101 - validated above
        if params.ticket_id != run.ticket_id or params.analysis_run_id != run.id:
            return "The escalation does not match this run's ticket."
        return None

    # -- execution ----------------------------------------
    def _execute(
        self,
        session: Session,
        action: ProposedAction,
        params: Any,
        now: datetime,
        event: Any,
    ) -> None:
        try:
            with session.begin_nested():  # an unexpected failure undoes the partial effect only
                result = simulate(
                    session,
                    tenant_id=self._ctx.tenant_id,
                    action=action,
                    params=params,
                    actor_id=self._ctx.user_id,
                    now=now,
                )
        except AuditWriteError:
            raise
        except SimulationError as exc:
            self._mark_failed(action, now, event, str(exc))
            return
        except Exception as exc:
            log.error("simulation_crashed", action_id=str(action.id), error=type(exc).__name__)
            self._mark_failed(action, now, event, "The simulation failed unexpectedly.")
            return
        action.approval_status = ApprovalStatus.EXECUTED.value
        action.executed_at = now
        action.execution_result = result
        event(AuditEventType.EXECUTION_SUCCEEDED, result=result)

    @staticmethod
    def _mark_failed(action: ProposedAction, now: datetime, event: Any, message: str) -> None:
        action.approval_status = ApprovalStatus.FAILED.value
        action.executed_at = now
        action.execution_result = {"simulated": True, "error": message, "external_calls": 0}
        event(AuditEventType.EXECUTION_FAILED, error=message)
