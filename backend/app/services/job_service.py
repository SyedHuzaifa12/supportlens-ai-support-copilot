"""Tenant-facing view of background jobs: status, history and cancellation (docs/18 E-1).

Cancellation semantics (stated plainly, as the UI states them):

* a ``queued`` job is cancelled immediately and atomically (its run becomes
  ``FAILED_FINAL / RUN_CANCELLED``); it will never be claimed;
* a ``running`` job gets ``cancel_requested_at``; the worker stops the run at the next node
  boundary. A model call already in flight is *not* interrupted, so a cancelled run may still spend
  the tokens of that one call (they are metered);
* finished jobs cannot be cancelled (409).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app.core.enums import JobStatus, RunStatus
from app.core.exceptions import ConflictError, ErrorCode, JobNotFoundError
from app.core.permissions import Permission
from app.core.security import RequestContext
from app.db.models import AnalysisRun, BackgroundJob
from app.db.repositories.saas import BackgroundJobRepository
from app.schemas.saas import JobErrorView, JobListResponse, JobView
from app.services.audit_service import AuditEventType, AuditService

_JOB_MESSAGES: dict[str, str] = {
    "WORKER_LOST": "The worker stopped responding; the job was recovered.",
    ErrorCode.RUN_CANCELLED.value: "The job was cancelled.",
    ErrorCode.QUOTA_EXCEEDED.value: "A usage budget was reached.",
    ErrorCode.AUTHORIZATION_REVOKED.value: "The requesting member no longer has permission.",
}


def job_view(job: BackgroundJob) -> JobView:
    error = None
    if job.last_error_code:
        error = JobErrorView(
            code=job.last_error_code,
            message=_JOB_MESSAGES.get(
                job.last_error_code, job.last_error_message or "The job failed."
            )[:300],
        )
    return JobView(
        job_id=job.id,
        kind=job.kind,
        status=job.status,
        ticket_id=job.ticket_id,
        run_id=job.run_id,
        document_id=job.document_id,
        connection_id=job.connection_id,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        cancel_requested=job.cancel_requested_at is not None,
        created_at=job.created_at,
        updated_at=job.updated_at,
        finished_at=job.finished_at,
        run_after=job.run_after if job.status == JobStatus.QUEUED.value else None,
        error=error,
    )


class JobService:
    def __init__(self, session_factory: sessionmaker[Session], ctx: RequestContext) -> None:
        self._factory = session_factory
        self._ctx = ctx

    def get(self, job_id: uuid.UUID) -> JobView:
        self._ctx.require(Permission.READ)
        with self._factory() as session:
            job = BackgroundJobRepository(session, self._ctx.tenant_id).get(job_id)
            if job is None:
                raise JobNotFoundError()  # another tenant's job looks exactly like a missing one
            return job_view(job)

    def list(self, *, kind: str | None = None, limit: int = 50) -> JobListResponse:
        self._ctx.require(Permission.READ)
        with self._factory() as session:
            rows = BackgroundJobRepository(session, self._ctx.tenant_id).list_recent(
                kind=kind, limit=limit
            )
            return JobListResponse(items=[job_view(j) for j in rows])

    def cancel(self, job_id: uuid.UUID) -> JobView:
        self._ctx.require_write()
        self._ctx.require(Permission.ANALYSIS_RUN)
        tenant = self._ctx.tenant_id
        now = datetime.now(UTC)
        with self._factory() as session, session.begin():
            repo = BackgroundJobRepository(session, tenant)
            job = repo.get_for_update(job_id)
            if job is None:
                raise JobNotFoundError()
            if job.status == JobStatus.QUEUED.value:
                job.status = JobStatus.CANCELLED.value
                job.cancel_requested_at = now
                job.finished_at = now
                job.updated_at = now
                job.last_error_code = ErrorCode.RUN_CANCELLED.value
                if job.run_id is not None:
                    session.execute(
                        update(AnalysisRun)
                        .where(
                            AnalysisRun.tenant_id == tenant,
                            AnalysisRun.id == job.run_id,
                            AnalysisRun.status == RunStatus.QUEUED.value,
                        )
                        .values(
                            status=RunStatus.FAILED_FINAL.value,
                            error_code=ErrorCode.RUN_CANCELLED.value,
                            completed_at=now,
                        )
                    )
            elif job.status == JobStatus.RUNNING.value:
                job.cancel_requested_at = job.cancel_requested_at or now
                job.updated_at = now
            else:
                raise ConflictError(f"This job already finished ({job.status}).")
            AuditService(session, tenant).append(
                AuditEventType.ANALYSIS_CANCEL_REQUESTED,
                actor_user_id=self._ctx.user_id,
                run_id=job.run_id,
                payload={"job_id": str(job.id), "status": job.status},
            )
            session.flush()
            return job_view(job)
