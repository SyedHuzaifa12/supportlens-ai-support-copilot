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
from app.agents.llm import GroqLLMService
from app.agents.nodes.common import RunOutcome, TenantInvariantViolation, WorkflowDeps
from app.agents.prompts import all_prompt_versions
from app.core.config import Settings
from app.core.enums import Role, RunStatus
from app.core.exceptions import (
    AnalysisInProgressError,
    ErrorCode,
    RunNotFoundError,
    TicketNotFoundError,
)
from app.core.hashing import sha256_text
from app.core.logging import get_logger
from app.core.security import RequestContext
from app.db.models import AnalysisRun
from app.db.repositories import AnalysisRunRepository, TicketRepository
from app.rag.pipeline import RetrievalService
from app.schemas.analysis import (
    AnalyseResponse,
    AnalysisRunResponse,
    AnalysisRunResult,
    RunError,
)
from app.schemas.context import TicketSnapshot
from app.services.customer_context_service import CustomerContextService

log = get_logger(__name__)

STALE_GRACE_SECONDS = 30
_ACTIVE = {RunStatus.QUEUED.value, RunStatus.RUNNING.value}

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
}
_GENERIC_FAILURE = "The analysis failed because of an internal error."


@dataclass(slots=True)
class AnalysisDeps:
    """Process-wide dependencies, held on ``app.state`` and shared by every request."""

    settings: Settings
    session_factory: sessionmaker[Session]
    llm_provider: Callable[[], GroqLLMService]
    retrieval_provider: Callable[[], RetrievalService]
    #: ``as_of`` for documentation eligibility and cooldown checks (overridable for tests).
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    monotonic: Callable[[], float] = time.monotonic


def ticket_hash(ticket: TicketSnapshot) -> str:
    return sha256_text(f"{ticket.subject}\n{ticket.message}\n{ticket.integration_key}")


class AnalysisService:
    def __init__(self, session: Session, ctx: RequestContext, deps: AnalysisDeps) -> None:
        self._session = session
        self._ctx = ctx
        self._deps = deps

    # ------------------------------------------------------------------ analyse
    def analyse(self, ticket_id: uuid.UUID, *, force_refresh: bool = False) -> AnalyseResponse:
        self._ctx.require_role(Role.SUPPORT_AGENT)
        tenant = self._ctx.tenant_id
        ticket = CustomerContextService(self._session).ticket_snapshot(tenant, ticket_id)
        if ticket is None:
            raise TicketNotFoundError()  # also what a ticket of another tenant looks like

        # Refuse before creating anything if live analysis cannot run (never a mock fallback).
        llm = self._deps.llm_provider()
        retrieval = self._deps.retrieval_provider()

        run_id, reused = self._start_run(ticket, force_refresh, llm.model)
        if reused:
            return self._response(run_id, reused=True)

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
            finish_run=lambda outcome: self._finish(run_id, outcome),
            clock=self._deps.clock,
            monotonic=self._deps.monotonic,
            deadline=started + self._deps.settings.analysis_max_seconds,
        )
        try:
            run_workflow(workflow_deps, ticket)
        except TenantInvariantViolation:
            log.error("tenant_invariant_violation", run_id=str(run_id))
            self._fail_if_active(run_id, ErrorCode.TENANT_INVARIANT_VIOLATION, retryable=False)
        except Exception as exc:  # last line of defence: the graph itself blew up
            log.error("workflow_crashed", run_id=str(run_id), error_class=type(exc).__name__)
            self._fail_if_active(run_id, ErrorCode.INTERNAL_ERROR, retryable=False)
        else:
            self._fail_if_active(
                run_id, ErrorCode.INTERNAL_ERROR, retryable=False
            )  # not persisted?
        finally:
            structlog.contextvars.unbind_contextvars("run_id", "ticket_id", "tenant_id")
        return self._response(run_id, reused=False)

    # ------------------------------------------------------------------ get run
    def get_run(self, run_id: uuid.UUID) -> AnalysisRunResponse:
        self._ctx.require_role(Role.SUPPORT_AGENT)
        run = AnalysisRunRepository(self._session, self._ctx.tenant_id).get(run_id)
        if run is None:
            raise RunNotFoundError()  # another tenant's run is indistinguishable from none
        ticket = TicketRepository(self._session, self._ctx.tenant_id).get(run.ticket_id)
        return self._build_run_response(run, ticket.ticket_ref if ticket else None)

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
            active = repo.list_active_for_ticket(ticket.ticket_id)
            if active:
                if force_refresh:
                    raise AnalysisInProgressError()
                return active[0].id, True
            if not force_refresh:
                latest = repo.latest_completed_for_ticket(ticket.ticket_id)
                if latest is not None and latest.input_snapshot.get("ticket_hash") == content_hash:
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

    def _snapshot(
        self, ticket: TicketSnapshot, content_hash: str, force_refresh: bool, model: str
    ) -> dict[str, Any]:
        s = self._deps.settings
        return {
            "ticket": ticket.model_dump(mode="json"),
            "ticket_hash": content_hash,
            "force_refresh": force_refresh,
            "model": {"provider": "groq", "name": model},
            "prompt_versions": all_prompt_versions(),
            "limits": {
                "analysis_max_seconds": s.analysis_max_seconds,
                "llm_max_retries": s.llm_max_retries,
                "llm_max_repair_attempts": s.llm_max_repair_attempts,
                "retrieval_final_top_k": s.retrieval_final_top_k,
            },
        }

    def _finish(self, run_id: uuid.UUID, outcome: RunOutcome) -> None:
        """Persist the final outcome (called by the graph's last node)."""
        with self._deps.session_factory() as session, session.begin():
            run = AnalysisRunRepository(session, self._ctx.tenant_id).get(run_id)
            if run is None or run.status not in _ACTIVE:
                return  # unknown or already finished: never overwrite a finished run
            run.status = outcome.status
            run.issue_category = outcome.issue_category
            run.result = outcome.result
            run.error_code = outcome.error_code
            run.completed_at = datetime.now(UTC)

    def _fail_if_active(self, run_id: uuid.UUID, code: ErrorCode, *, retryable: bool) -> None:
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
            )
        return AnalysisRunResponse(**base)
