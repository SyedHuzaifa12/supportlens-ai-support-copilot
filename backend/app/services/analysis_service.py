"""Ticket analysis: run lifecycle, ``force_refresh`` semantics and the failure safety net.

Execution model (MVP, documented): **synchronous**. ``POST /analyse`` creates the run row
(``RUNNING``; ``QUEUED`` is transient and never observable), executes the LangGraph workflow in
the request, and returns the run resource in its *final* status. The run is committed before the
graph starts and updated by the graph's last node, so it is persisted whatever happens; if the
graph itself raises, :meth:`AnalysisService.analyse` stores a ``FAILED_*`` outcome instead.

``force_refresh`` semantics
---------------------------
* A run for the ticket is already ``RUNNING`` (and not stale):
  - ``force_refresh=false`` -> that run is returned (``reused=true``); no duplicate is started;
  - ``force_refresh=true``  -> ``409 ANALYSIS_IN_PROGRESS``.
  Creation is serialised per ticket with a PostgreSQL advisory lock, so two simultaneous
  requests cannot both start a run. A run still ``RUNNING`` after ``ANALYSIS_MAX_SECONDS + 30 s``
  is treated as abandoned (its process died) and marked ``FAILED_RETRYABLE / RUN_ABANDONED``.
* ``force_refresh=false`` and the ticket's last *completed* run was made from identical ticket
  content (content hash) -> that run is returned (``reused=true``).
* Otherwise (or with ``force_refresh=true``) a new run is created. Failed runs are never reused.

Tenant and actor come only from the server-resolved :class:`RequestContext`.

Phase 5 - customer organizations (docs/18 E-1)
---------------------------------------------
For a customer organization ``POST /analyse`` never runs the graph in the web process. It checks
permission, rate limits and quotas, then creates the run (``QUEUED``) and a ``background_jobs`` row
in one transaction and answers ``202`` with both ids. A separate worker (``python -m app.worker``)
claims the job and calls :meth:`AnalysisService.execute_queued`. The same reuse rules apply (an
active run is returned, a completed run of identical content is reused) and an ``Idempotency-Key``
maps duplicate submissions onto the same job. The synchronous path above is unchanged for the demo
tenant and development identities.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from sqlalchemy.orm import Session, sessionmaker

from app.agents.graph import run_workflow
from app.agents.llm import LLMService
from app.agents.nodes.common import (
    RunCancelled,
    RunOutcome,
    TenantInvariantViolation,
    WorkflowDeps,
)
from app.agents.orchestration import BASELINE_ORCHESTRATION_KEY, orchestration_key
from app.agents.prompts import all_prompt_versions
from app.core.config import Settings
from app.core.enums import JobKind, JobStatus, Role, RunStatus
from app.core.exceptions import (
    AnalysisDisabledError,
    AnalysisInProgressError,
    ErrorCode,
    IdempotencyConflictError,
    RateLimitedError,
    RunNotFoundError,
    TicketNotFoundError,
)
from app.core.hashing import sha256_text
from app.core.logging import get_logger
from app.core.permissions import Permission
from app.core.rate_limit import RateLimiter
from app.core.security import RequestContext
from app.db.models import AnalysisRun, BackgroundJob, RunEvent
from app.db.repositories import (
    AnalysisRunRepository,
    ProposedActionRepository,
    TicketRepository,
)
from app.db.repositories.saas import BackgroundJobRepository, RunEventRepository
from app.observability.tracing import trace_run
from app.rag.pipeline import RetrievalService
from app.schemas.analysis import (
    AnalyseResponse,
    AnalysisRunResponse,
    AnalysisRunResult,
    AnalysisRunSummary,
    RunError,
    TicketRunsResponse,
)
from app.schemas.context import TicketSnapshot
from app.services.action_proposals import (
    action_view,
    audit_tool_call_blocked,
    persist_run_outcome,
)
from app.services.audit_service import AuditEventType, AuditService
from app.services.customer_context_service import CustomerContextService
from app.services.usage_service import QuotaGuardedLLM, QuotaService, record_run_usage

log = get_logger(__name__)

STALE_GRACE_SECONDS = 30
_ACTIVE = {RunStatus.QUEUED.value, RunStatus.RUNNING.value}
COMPLETED_STATUSES = frozenset(
    {RunStatus.COMPLETED_AWAITING_REVIEW.value, RunStatus.COMPLETED_NEEDS_ESCALATION.value}
)

_SAFE_MESSAGES: dict[str, str] = {
    ErrorCode.LLM_PROVIDER_TIMEOUT.value: (
        "The language model provider timed out. You can retry the analysis."
    ),
    ErrorCode.LLM_PROVIDER_RATE_LIMITED.value: (
        "The language model provider is rate-limiting requests. Retry shortly."
    ),
    ErrorCode.LLM_PROVIDER_ERROR.value: (
        "The language model provider could not complete the request."
    ),
    ErrorCode.INVALID_AGENT_OUTPUT.value: "The model did not return a valid structured answer.",
    ErrorCode.KNOWLEDGE_RETRIEVAL_FAILED.value: "Documentation retrieval failed.",
    ErrorCode.CUSTOMER_CONTEXT_UNAVAILABLE.value: (
        "Customer records could not be read. You can retry."
    ),
    ErrorCode.WORKFLOW_TIMEOUT.value: "The analysis exceeded its time budget. You can retry.",
    ErrorCode.TENANT_INVARIANT_VIOLATION.value: "The analysis was stopped by a safety check.",
    ErrorCode.RUN_ABANDONED.value: (
        "The analysis was interrupted before it finished. You can retry."
    ),
    ErrorCode.RUN_CANCELLED.value: "The analysis was cancelled.",
    ErrorCode.QUOTA_EXCEEDED.value: (
        "The analysis stopped because a usage budget was reached before the next model call."
    ),
    ErrorCode.AUTHORIZATION_REVOKED.value: (
        "The analysis was not run because the requesting member no longer has permission."
    ),
}
_GENERIC_FAILURE = "The analysis failed because of an internal error."


@dataclass(slots=True)
class AnalysisDeps:
    """Process-wide dependencies, held on ``app.state`` and shared by every request."""

    settings: Settings
    session_factory: sessionmaker[Session]
    llm_provider: Callable[[], LLMService]
    retrieval_provider: Callable[[], RetrievalService]
    #: ``as_of`` for documentation eligibility and cooldown checks (overridable for tests).
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    monotonic: Callable[[], float] = time.monotonic
    #: Phase 5: per-organization and per-user limits on *starting* customer analyses.
    org_limiter: RateLimiter | None = None
    user_limiter: RateLimiter | None = None


def ticket_hash(ticket: TicketSnapshot) -> str:
    return sha256_text(f"{ticket.subject}\n{ticket.message}\n{ticket.integration_key}")


class AnalysisService:
    def __init__(self, session: Session, ctx: RequestContext, deps: AnalysisDeps) -> None:
        self._session = session
        self._ctx = ctx
        self._deps = deps

    # ------------------------------------------------------------------ analyse
    def analyse(
        self,
        ticket_id: uuid.UUID,
        *,
        force_refresh: bool = False,
        idempotency_key: str | None = None,
    ) -> AnalyseResponse:
        # Public demo visitors are read-only: refused before any ticket lookup, LLM/retrieval build,
        # run row or provider call (so no quota is spent and no shared state changes).
        self._ctx.require_write()
        self._ctx.require(Permission.ANALYSIS_RUN)
        self._ctx.require_role(Role.SUPPORT_AGENT)
        tenant = self._ctx.tenant_id
        ticket = CustomerContextService(self._session).ticket_snapshot(tenant, ticket_id)
        if ticket is None:
            raise TicketNotFoundError()  # also what a ticket of another tenant looks like
        if self._ctx.is_customer_org:
            return self._enqueue(ticket, force_refresh, idempotency_key)

        # Refuse before creating anything if live analysis cannot run (never a mock fallback).
        llm = self._deps.llm_provider()
        retrieval = self._deps.retrieval_provider()
        if self._deps.settings.llm_global_daily_token_budget:
            with self._deps.session_factory() as session:
                QuotaService(session, self._deps.settings, tenant).check_global_budget()
            llm = QuotaGuardedLLM(
                llm,
                session_factory=self._deps.session_factory,
                settings=self._deps.settings,
                tenant_id=tenant,
                enforce_tenant_budget=False,
            )

        run_id, reused = self._start_run(ticket, force_refresh, llm.model)
        if reused:
            return self._response(run_id, reused=True)
        self._execute_graph(run_id, ticket, llm, retrieval, attempt=1)
        return self._response(run_id, reused=False)

    def _execute_graph(
        self,
        run_id: uuid.UUID,
        ticket: TicketSnapshot,
        llm: LLMService,
        retrieval: RetrievalService,
        *,
        attempt: int,
        cancel_requested: Callable[[], bool] | None = None,
        job_id: uuid.UUID | None = None,
    ) -> None:
        """Run the workflow for an existing ``RUNNING`` run; the outcome is always persisted."""
        tenant = self._ctx.tenant_id
        structlog.contextvars.bind_contextvars(
            run_id=str(run_id), ticket_id=str(ticket.ticket_id), tenant_id=str(tenant)
        )
        started = self._deps.monotonic()
        workflow_deps = WorkflowDeps(
            settings=self._deps.settings,
            tenant_id=tenant,
            run_id=run_id,
            ticket_id=ticket.ticket_id,
            session_factory=self._deps.session_factory,
            llm=llm,
            retrieval=retrieval,
            finish_run=lambda outcome: self._finish(run_id, outcome, job_id=job_id),
            clock=self._deps.clock,
            monotonic=self._deps.monotonic,
            deadline=started + self._deps.settings.analysis_max_seconds,
            on_node_finished=self._progress_recorder(run_id, attempt, cancel_requested),
        )
        with trace_run(run_id=run_id, ticket_id=ticket.ticket_id, tenant_id=tenant) as trace:
            try:
                run_workflow(workflow_deps, ticket)
            except RunCancelled:
                log.info("analysis_cancelled", run_id=str(run_id))
                self._fail_if_active(
                    run_id, ErrorCode.RUN_CANCELLED, retryable=False, job_id=job_id
                )
            except TenantInvariantViolation:
                log.error("tenant_invariant_violation", run_id=str(run_id))
                self._fail_if_active(
                    run_id, ErrorCode.TENANT_INVARIANT_VIOLATION, retryable=False, job_id=job_id
                )
            except Exception as exc:  # last line of defence: the graph itself blew up
                log.error("workflow_crashed", run_id=str(run_id), error_class=type(exc).__name__)
                self._fail_if_active(
                    run_id, ErrorCode.INTERNAL_ERROR, retryable=False, job_id=job_id
                )
            else:
                self._fail_if_active(
                    run_id, ErrorCode.INTERNAL_ERROR, retryable=False, job_id=job_id
                )  # not persisted?
            finally:
                structlog.contextvars.unbind_contextvars("run_id", "ticket_id", "tenant_id")
            response = self._response(run_id, reused=False)
            trace.set_outcome(
                status=response.status,
                error_code=response.error.code if response.error else None,
                model_name=llm.model,
            )

    def _progress_recorder(
        self,
        run_id: uuid.UUID,
        attempt: int,
        cancel_requested: Callable[[], bool] | None,
    ) -> Callable[[str, str, float, bool], None]:
        """Persist one ``run_events`` row per node that actually finished (E-3); between nodes, stop
        a run whose cancellation was requested (never in the middle of a provider call)."""
        tenant = self._ctx.tenant_id
        seq = {"next": -1}

        def record(node: str, status: str, duration_ms: float, terminal: bool) -> None:
            with self._deps.session_factory() as session, session.begin():
                repo = RunEventRepository(session, tenant)
                if seq["next"] < 0:
                    seq["next"] = repo.next_seq(run_id, attempt)
                repo.add(
                    RunEvent(
                        id=uuid.uuid4(),
                        tenant_id=tenant,
                        run_id=run_id,
                        attempt=attempt,
                        seq=seq["next"],
                        node=node,
                        status=status,
                        duration_ms=duration_ms,
                    )
                )
                seq["next"] += 1
            if not terminal and cancel_requested is not None and cancel_requested():
                raise RunCancelled()

        return record

    # ------------------------------------------------------------------ customer (async) path
    def _enqueue(
        self, ticket: TicketSnapshot, force_refresh: bool, idempotency_key: str | None
    ) -> AnalyseResponse:
        settings = self._deps.settings
        if not settings.saas_analysis_enabled:
            raise AnalysisDisabledError("Analyses are temporarily disabled for workspaces.")
        tenant = self._ctx.tenant_id
        # cheap per-org and per-user limits first (shared store when RATE_LIMIT_BACKEND=postgres)
        for limiter, key in (
            (self._deps.org_limiter, f"analysis-org:{tenant}"),
            (self._deps.user_limiter, f"analysis-user:{self._ctx.user_id}"),
        ):
            retry = limiter.hit(key) if limiter is not None else None
            if retry is not None:
                raise RateLimitedError(
                    "Too many analyses were started recently. Retry shortly.",
                    retry_after_seconds=retry,
                )
        llm = self._deps.llm_provider()  # refuse before creating anything if not configured
        content_hash = ticket_hash(ticket)
        with self._deps.session_factory() as session, session.begin():
            jobs = BackgroundJobRepository(session, tenant)
            if idempotency_key:
                existing = jobs.by_idempotency_key(idempotency_key)
                if existing is not None:
                    if existing.ticket_id != ticket.ticket_id or existing.kind != JobKind.ANALYSIS:
                        raise IdempotencyConflictError()
                    return self._queued_response(session, existing.run_id, existing, reused=True)
            repo = AnalysisRunRepository(session, tenant)
            repo.lock_ticket(ticket.ticket_id)
            key = orchestration_key(settings)
            active = repo.list_active_for_ticket(ticket.ticket_id)
            if active:
                if force_refresh:
                    raise AnalysisInProgressError()
                job = jobs.active_analysis_for_ticket(ticket.ticket_id)
                return self._queued_response(session, active[0].id, job, reused=True)
            if not force_refresh:
                latest = repo.latest_completed_for_ticket(
                    ticket.ticket_id,
                    orchestration_key=key,
                    baseline_key=BASELINE_ORCHESTRATION_KEY,
                )
                if (
                    latest is not None
                    and latest.input_snapshot.get("ticket_hash") == content_hash
                    and self._run_key(latest) == key
                ):
                    return self._queued_response(session, latest.id, None, reused=True)
            quota = QuotaService(session, settings, tenant)
            quota.lock()
            quota.check_analysis()
            run = AnalysisRun(
                id=uuid.uuid4(),
                tenant_id=tenant,
                ticket_id=ticket.ticket_id,
                requested_by=self._ctx.user_id,
                status=RunStatus.QUEUED.value,
                input_snapshot=self._snapshot(ticket, content_hash, force_refresh, llm.model),
            )
            repo.add(run)
            session.flush()
            job = BackgroundJob(
                id=uuid.uuid4(),
                tenant_id=tenant,
                kind=JobKind.ANALYSIS.value,
                status=JobStatus.QUEUED.value,
                ticket_id=ticket.ticket_id,
                run_id=run.id,
                requested_by=self._ctx.user_id,
                idempotency_key=idempotency_key,
                max_attempts=settings.analysis_job_attempt_limit,
                payload={},
            )
            jobs.add(job)
            session.flush()
            AuditService(session, tenant).append(
                AuditEventType.ANALYSIS_QUEUED,
                actor_user_id=self._ctx.user_id,
                run_id=run.id,
                payload={"job_id": str(job.id), "force_refresh": force_refresh},
            )
            return self._queued_response(session, run.id, job, reused=False)

    def _queued_response(
        self,
        session: Session,
        run_id: uuid.UUID | None,
        job: BackgroundJob | None,
        *,
        reused: bool,
    ) -> AnalyseResponse:
        run = AnalysisRunRepository(session, self._ctx.tenant_id).get(run_id) if run_id else None
        if run is None:
            raise RunNotFoundError()
        return AnalyseResponse(
            run_id=run.id,
            ticket_id=run.ticket_id,
            status=run.status,
            reused=reused,
            error=self._run_error(run),
            job_id=job.id if job else None,
            queued=run.status in _ACTIVE,
        )

    def execute_queued(
        self,
        run_id: uuid.UUID,
        *,
        job_id: uuid.UUID,
        attempt: int,
        cancel_requested: Callable[[], bool],
    ) -> str:
        """Worker entry point: execute a ``QUEUED`` run created by :meth:`_enqueue`.

        Idempotent: a run that is no longer queued (already finished, or being run by another
        attempt that still holds it) is not executed again. Returns the run's status afterwards.
        """
        tenant = self._ctx.tenant_id
        with self._deps.session_factory() as session, session.begin():
            run = AnalysisRunRepository(session, tenant).get(run_id)
            if run is None:
                raise RunNotFoundError()
            if run.status != RunStatus.QUEUED.value:
                return run.status
            run.status = RunStatus.RUNNING.value
            run.started_at = datetime.now(UTC)
            ticket = TicketSnapshot.model_validate(run.input_snapshot["ticket"])
        llm: LLMService = QuotaGuardedLLM(
            self._deps.llm_provider(),
            session_factory=self._deps.session_factory,
            settings=self._deps.settings,
            tenant_id=tenant,
            enforce_tenant_budget=True,
        )
        self._execute_graph(
            run_id,
            ticket,
            llm,
            self._deps.retrieval_provider(),
            attempt=attempt,
            cancel_requested=cancel_requested,
            job_id=job_id,
        )
        with self._deps.session_factory() as session:
            final = AnalysisRunRepository(session, tenant).get(run_id)
            return final.status if final else RunStatus.FAILED_FINAL.value

    def run_events(self, run_id: uuid.UUID) -> list[RunEvent]:
        self._ctx.require(Permission.READ)
        if AnalysisRunRepository(self._session, self._ctx.tenant_id).get(run_id) is None:
            raise RunNotFoundError()
        return list(RunEventRepository(self._session, self._ctx.tenant_id).list_for_run(run_id))

    # ------------------------------------------------------------------ get run
    def get_run(self, run_id: uuid.UUID) -> AnalysisRunResponse:
        self._ctx.require(Permission.READ)
        run = AnalysisRunRepository(self._session, self._ctx.tenant_id).get(run_id)
        if run is None:
            raise RunNotFoundError()  # another tenant's run is indistinguishable from none
        ticket = TicketRepository(self._session, self._ctx.tenant_id).get(run.ticket_id)
        response = self._build_run_response(run, ticket.ticket_ref if ticket else None)
        actions = ProposedActionRepository(self._session, self._ctx.tenant_id).list_for_run(run.id)
        response.proposed_actions = [action_view(a) for a in actions]
        return response

    # ------------------------------------------------------------------ run history
    def list_runs(self, ticket_id: uuid.UUID, *, limit: int = 20) -> TicketRunsResponse:
        """The ticket's runs, newest first. Read-only: never starts, reuses or abandons a run.

        A ticket of another tenant is a 404, exactly like a missing one.
        """
        self._ctx.require(Permission.READ)
        if TicketRepository(self._session, self._ctx.tenant_id).get(ticket_id) is None:
            raise TicketNotFoundError()
        runs = AnalysisRunRepository(self._session, self._ctx.tenant_id).list_for_ticket(
            ticket_id, limit=limit
        )
        return TicketRunsResponse(
            ticket_id=ticket_id,
            limit=limit,
            runs=[
                AnalysisRunSummary(
                    run_id=r.id,
                    ticket_id=r.ticket_id,
                    status=r.status,
                    issue_category=r.issue_category,
                    created_at=r.created_at,
                    started_at=r.started_at,
                    completed_at=r.completed_at,
                    error=self._run_error(r),
                )
                for r in runs
            ],
        )

    # ------------------------------------------------------------------ internals
    def _start_run(
        self, ticket: TicketSnapshot, force_refresh: bool, model: str
    ) -> tuple[uuid.UUID, bool]:
        settings = self._deps.settings
        content_hash = ticket_hash(ticket)
        with self._deps.session_factory() as session, session.begin():
            repo = AnalysisRunRepository(session, self._ctx.tenant_id)
            repo.lock_ticket(ticket.ticket_id)
            cutoff = datetime.now(UTC) - timedelta(
                seconds=settings.analysis_max_seconds + STALE_GRACE_SECONDS
            )
            repo.abandon_stale(ticket.ticket_id, cutoff)
            key = orchestration_key(settings)
            active = repo.list_active_for_ticket(ticket.ticket_id)
            if active:
                # a run of a different configuration is not this configuration's result: refuse it
                # rather than hand it back as if it were
                if force_refresh or self._run_key(active[0]) != key:
                    raise AnalysisInProgressError()
                return active[0].id, True
            if not force_refresh:
                latest = repo.latest_completed_for_ticket(
                    ticket.ticket_id,
                    orchestration_key=key,
                    baseline_key=BASELINE_ORCHESTRATION_KEY,
                )
                if (
                    latest is not None
                    and latest.input_snapshot.get("ticket_hash") == content_hash
                    and self._run_key(latest) == key
                ):
                    return latest.id, True

            run = AnalysisRun(
                id=uuid.uuid4(),
                tenant_id=self._ctx.tenant_id,
                ticket_id=ticket.ticket_id,
                requested_by=self._ctx.user_id,
                status=RunStatus.RUNNING.value,  # QUEUED -> RUNNING is instantaneous here
                input_snapshot=self._snapshot(ticket, content_hash, force_refresh, model),
                started_at=datetime.now(UTC),
            )
            repo.add(run)
            session.flush()
            return run.id, False

    @staticmethod
    def _run_key(run: AnalysisRun) -> str:
        """The orchestration key a stored run was produced with (none means a baseline run)."""
        stored = (run.input_snapshot or {}).get("orchestration") or {}
        return str(stored.get("key") or BASELINE_ORCHESTRATION_KEY)

    def _snapshot(
        self, ticket: TicketSnapshot, content_hash: str, force_refresh: bool, model: str
    ) -> dict[str, Any]:
        s = self._deps.settings
        return {
            "ticket": ticket.model_dump(mode="json"),
            "ticket_hash": content_hash,
            "force_refresh": force_refresh,
            "model": {"provider": "groq", "name": model},
            "fallback_model": (
                {"provider": s.llm_fallback_provider, "name": s.llm_fallback_model}
                if s.llm_fallback_provider
                else None
            ),
            "prompt_versions": all_prompt_versions(),
            "orchestration": self._orchestration_block(),
            "limits": {
                "analysis_max_seconds": s.analysis_max_seconds,
                "llm_max_retries": s.llm_max_retries,
                "llm_max_repair_attempts": s.llm_max_repair_attempts,
                "retrieval_final_top_k": s.retrieval_final_top_k,
            },
        }

    def _orchestration_block(self) -> dict[str, Any]:
        """Which configuration produces this run. Supervisor mode also records its limits; the block
        of a deterministic run is exactly what it was before the supervisor existed."""
        s = self._deps.settings
        block: dict[str, Any] = {
            "key": orchestration_key(s),
            "evidence_agent": bool(s.evidence_agent_enabled),
        }
        if s.orchestration_mode == "supervisor":
            block.update(
                mode=s.orchestration_mode,
                run_token_budget=s.run_token_budget,
                max_worker_steps=s.max_worker_steps,
                supervisor_max_decisions=s.supervisor_max_decisions,
            )
        if s.critic_enabled:
            block.update(
                critic_enabled=True, critic_high_risk_categories=list(s.critic_high_risk_categories)
            )
        return block

    def _finish(
        self, run_id: uuid.UUID, outcome: RunOutcome, *, job_id: uuid.UUID | None = None
    ) -> None:
        """Persist the final outcome (called by the graph's last node), with its usage records."""
        with self._deps.session_factory() as session, session.begin():
            run = AnalysisRunRepository(session, self._ctx.tenant_id).get(run_id)
            if run is None or run.status not in _ACTIVE:
                return  # unknown or already finished: never overwrite a finished run
            run.status = outcome.status
            run.issue_category = outcome.issue_category
            run.result = outcome.result
            run.error_code = outcome.error_code
            run.completed_at = datetime.now(UTC)
            record_run_usage(
                session,
                tenant_id=self._ctx.tenant_id,
                run_id=run_id,
                user_account_id=run.requested_by,
                result=outcome.result,
                job_id=job_id,
            )
            if "agentic" in outcome.result:  # only runs that used the upgrade carry the key
                audit_tool_call_blocked(
                    session,
                    tenant_id=self._ctx.tenant_id,
                    run_id=run_id,
                    actor_id=run.requested_by,
                    result=AnalysisRunResult.model_validate(outcome.result),
                )
            if outcome.status in COMPLETED_STATUSES:
                # same transaction: the result, the proposed action and its audit events
                # become visible together (or not at all)
                persist_run_outcome(
                    session,
                    tenant_id=self._ctx.tenant_id,
                    run_id=run_id,
                    actor_id=run.requested_by,
                    result=AnalysisRunResult.model_validate(outcome.result),
                )

    def _fail_if_active(
        self,
        run_id: uuid.UUID,
        code: ErrorCode,
        *,
        retryable: bool,
        job_id: uuid.UUID | None = None,
    ) -> None:
        """Safety net: a run still active after the workflow returned is stored as failed."""
        try:
            with self._deps.session_factory() as session, session.begin():
                run = AnalysisRunRepository(session, self._ctx.tenant_id).get(run_id)
                if run is None or run.status not in _ACTIVE:
                    return
                run.status = (
                    RunStatus.FAILED_RETRYABLE.value if retryable else RunStatus.FAILED_FINAL.value
                )
                run.error_code = code.value
                run.completed_at = datetime.now(UTC)
                run.result = None
                # tokens of a run without a persisted result are unknown: recorded as unavailable
                record_run_usage(
                    session,
                    tenant_id=self._ctx.tenant_id,
                    run_id=run_id,
                    user_account_id=run.requested_by,
                    result=None,
                    job_id=job_id,
                )
        except Exception as exc:
            log.error("failure_not_recorded", run_id=str(run_id), error_class=type(exc).__name__)

    def _response(self, run_id: uuid.UUID, *, reused: bool) -> AnalyseResponse:
        with self._deps.session_factory() as session:
            run = AnalysisRunRepository(session, self._ctx.tenant_id).get(run_id)
            if run is None:  # cannot happen for a run created in this request
                raise RunNotFoundError()
            return AnalyseResponse(
                run_id=run.id,
                ticket_id=run.ticket_id,
                status=run.status,
                reused=reused,
                error=self._run_error(run),
            )

    @staticmethod
    def _run_error(run: AnalysisRun) -> RunError | None:
        if not run.status.startswith("FAILED"):
            return None
        code = run.error_code or ErrorCode.INTERNAL_ERROR.value
        message = _GENERIC_FAILURE
        if run.result:
            errors = run.result.get("errors") or []
            if errors and isinstance(errors[-1].get("message"), str):
                message = errors[-1]["message"]
        message = _SAFE_MESSAGES.get(code, message)
        return RunError(code=code, message=message, retryable=run.status == "FAILED_RETRYABLE")

    @staticmethod
    def _build_run_response(run: AnalysisRun, ticket_ref: str | None) -> AnalysisRunResponse:
        base: dict[str, Any] = {
            "run_id": run.id,
            "ticket_id": run.ticket_id,
            "ticket_ref": ticket_ref,
            "status": run.status,
            "issue_category": run.issue_category,
            "created_at": run.created_at,
            "started_at": run.started_at,
            "completed_at": run.completed_at,
            "error": AnalysisService._run_error(run),
        }
        if run.result:
            result = AnalysisRunResult.model_validate(run.result)
            base.update(
                classification=result.classification,
                context_summary=result.context_summary,
                diagnosis=result.diagnosis,
                customer_evidence=result.customer_evidence,
                knowledge_citations=result.knowledge_citations,
                resolution=result.resolution,
                escalation=result.escalation,
                verification=result.verification,
                retrieval=result.retrieval,
                diagnostics=result.diagnostics,
                errors=result.errors,
                agentic=result.agentic,
                tool_calls=result.agentic.tool_calls if result.agentic else [],
                fallback_used=result.agentic.fallback_used if result.agentic else False,
            )
        return AnalysisRunResponse(**base)
