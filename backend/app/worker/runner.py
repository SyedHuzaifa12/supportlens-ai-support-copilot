"""The background worker (docs/18 E-1): a separate process from the API.

Loop: recover stale jobs -> claim one job (``FOR UPDATE SKIP LOCKED``, so parallel workers never get
the same job) -> heartbeat it from a side thread while the handler runs -> finish it with a *fenced*
update (only while this worker still holds that attempt). Outcomes:

* success -> ``succeeded``;
* retryable failure (provider 429/timeout/5xx, transient DB/network) -> back to ``queued`` with
  exponential backoff (or the provider's ``Retry-After``) while attempts remain, else ``dead``;
* permanent failure (bad credentials, revoked authorization, budget exhausted, cancelled) ->
  ``failed`` / ``cancelled`` without retry.

A worker that crashes stops heart-beating; after ``JOB_STALE_SECONDS`` any worker recovers its job
(requeue, or ``dead`` when attempts are spent) and repairs the job's run/document state. Because the
analysis handler only executes a run that is still ``QUEUED`` and every completion is fenced, a
recovered job is executed at most once per attempt and never completed twice.
"""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.enums import (
    IngestionStatus,
    JobKind,
    JobStatus,
    MembershipStatus,
    OrganizationKind,
    OrgRole,
    RunStatus,
    UsageKind,
)
from app.core.exceptions import ErrorCode, LLMNotConfiguredError
from app.core.logging import get_logger
from app.core.permissions import Permission, legacy_role_for, permissions_for
from app.core.security import RequestContext
from app.db.models import AnalysisRun, KnowledgeDocument
from app.db.repositories import AnalysisRunRepository, TenantRepository
from app.db.repositories.identity import MembershipDirectory
from app.db.repositories.platform import ClaimedJob, JobQueue, RecoveredJob, WorkerRegistry
from app.db.repositories.saas import BackgroundJobRepository
from app.integrations.zendesk import ZendeskAuthError
from app.rag.chunking import ChunkingConfig
from app.rag.ingestion.uploads import UploadIngestionService
from app.services.analysis_service import AnalysisDeps, AnalysisService
from app.services.integration_service import (
    IntegrationDeps,
    SyncFailed,
    SyncRetryLater,
    ZendeskSyncService,
)
from app.services.storage import ObjectStore
from app.services.usage_service import record_usage

log = get_logger(__name__)

MAX_BACKOFF_SECONDS = 900


class PermanentJobError(Exception):
    def __init__(self, code: str, message: str, *, status: str = JobStatus.FAILED.value) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class RetryableJobError(Exception):
    def __init__(self, code: str, message: str, delay_seconds: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.delay_seconds = delay_seconds


@dataclass(slots=True)
class WorkerDeps:
    settings: Settings
    session_factory: sessionmaker[Session]
    analysis: AnalysisDeps
    integrations: IntegrationDeps
    store: ObjectStore
    worker_id: str = field(
        default_factory=lambda: f"{socket.gethostname()[:40]}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    )


def backoff_seconds(settings: Settings, attempts: int) -> int:
    return int(
        min(MAX_BACKOFF_SECONDS, settings.job_retry_base_seconds * 2 ** max(0, attempts - 1))
    )


class Worker:
    def __init__(self, deps: WorkerDeps) -> None:
        self.d = deps
        self.processed = 0
        self.started_at = datetime.now(UTC)
        self._stop = threading.Event()
        self._handlers: dict[str, Callable[[ClaimedJob], None]] = {
            JobKind.ANALYSIS.value: self._analysis,
            JobKind.DOCUMENT_INGEST.value: self._ingest,
            JobKind.ZENDESK_SYNC.value: self._sync,
        }

    # ------------------------------------------------------------------ loop
    def stop(self, *_args: Any) -> None:
        self._stop.set()

    def run_forever(self) -> None:
        log.info("worker_started", worker_id=self.d.worker_id)
        last_maintenance = 0.0
        while not self._stop.is_set():
            if time.monotonic() - last_maintenance > 60:
                self.maintenance()
                last_maintenance = time.monotonic()
            if not self.run_once():
                self._stop.wait(self.d.settings.worker_poll_seconds)
        log.info("worker_stopped", worker_id=self.d.worker_id, processed=self.processed)

    def run_once(self) -> bool:
        """Recover stale jobs, then claim and process at most one job. True if one was processed."""
        self.recover()
        with self.d.session_factory() as session, session.begin():
            job = JobQueue(session).claim(self.d.worker_id)
        if job is None:
            self._beat()
            return False
        self.process(job)
        self.processed += 1
        self._beat()
        return True

    def _beat(self) -> None:
        try:
            with self.d.session_factory() as session, session.begin():
                WorkerRegistry(session).beat(self.d.worker_id, self.started_at, self.processed)
        except Exception as exc:  # heartbeats are best effort
            log.warning("worker_beat_failed", error_class=type(exc).__name__)

    # ------------------------------------------------------------------ one job
    def process(self, job: ClaimedJob) -> None:
        log.info("job_started", job_id=str(job.id), kind=job.kind, attempt=job.attempts)
        stop_beat = threading.Event()
        beat = threading.Thread(target=self._heartbeat, args=(job, stop_beat), daemon=True)
        beat.start()
        try:
            handler = self._handlers.get(job.kind)
            if handler is None:
                raise PermanentJobError("UNKNOWN_JOB_KIND", "This job kind is not supported.")
            handler(job)
            outcome: tuple[str, str | None, str | None, int | None] = (
                JobStatus.SUCCEEDED.value,
                None,
                None,
                None,
            )
        except PermanentJobError as exc:
            outcome = (exc.status, exc.code, exc.message[:500], None)
        except RetryableJobError as exc:
            outcome = ("retry", exc.code, exc.message[:500], exc.delay_seconds)
        except Exception as exc:  # unexpected: retry (bounded); never leak the message
            log.error("job_crashed", job_id=str(job.id), error_class=type(exc).__name__)
            outcome = (
                "retry",
                ErrorCode.INTERNAL_ERROR.value,
                f"Unexpected {type(exc).__name__}.",
                None,
            )
        finally:
            stop_beat.set()
            beat.join(timeout=5)
        self._finish(job, *outcome)

    def _finish(
        self, job: ClaimedJob, status: str, code: str | None, message: str | None, delay: int | None
    ) -> None:
        with self.d.session_factory() as session, session.begin():
            queue = JobQueue(session)
            if status == "retry":
                if job.attempts < job.max_attempts:
                    wait = (
                        delay
                        if delay is not None
                        else backoff_seconds(self.d.settings, job.attempts)
                    )
                    held = queue.retry_later(
                        job,
                        self.d.worker_id,
                        wait,
                        error_code=code or "RETRY",
                        error_message=message or "Retrying.",
                    )
                    final = "queued"
                else:
                    held = queue.finish(
                        job,
                        self.d.worker_id,
                        JobStatus.DEAD.value,
                        error_code=code,
                        error_message=message,
                    )
                    final = JobStatus.DEAD.value
            else:
                held = queue.finish(
                    job, self.d.worker_id, status, error_code=code, error_message=message
                )
                final = status
            if not held:
                log.warning("job_lease_lost", job_id=str(job.id))
                return
            self._after_transition(session, job, final)
        log.info("job_finished", job_id=str(job.id), kind=job.kind, status=final, error_code=code)

    def _after_transition(self, session: Session, job: ClaimedJob, final: str) -> None:
        """Keep the job's run/document consistent with the job's new state."""
        row = BackgroundJobRepository(session, job.tenant_id).get(job.id)
        if row is None:
            return
        if job.kind == JobKind.ANALYSIS.value and row.run_id is not None:
            if final == "queued":  # retry: the same run goes back to the queue
                session.execute(
                    update(AnalysisRun)
                    .where(
                        AnalysisRun.tenant_id == job.tenant_id,
                        AnalysisRun.id == row.run_id,
                        AnalysisRun.status.in_(
                            [RunStatus.FAILED_RETRYABLE.value, RunStatus.RUNNING.value]
                        ),
                    )
                    .values(
                        status=RunStatus.QUEUED.value,
                        error_code=None,
                        result=None,
                        completed_at=None,
                        started_at=None,
                    )
                )
            else:
                self._fail_active_run(session, job.tenant_id, row.run_id, row.last_error_code)
        if (
            job.kind == JobKind.DOCUMENT_INGEST.value
            and row.document_id is not None
            and final in (JobStatus.DEAD.value, JobStatus.FAILED.value)
        ):
            session.execute(
                update(KnowledgeDocument)
                .where(
                    KnowledgeDocument.tenant_id == job.tenant_id,
                    KnowledgeDocument.id == row.document_id,
                    KnowledgeDocument.ingestion_status.in_(
                        [IngestionStatus.PENDING.value, IngestionStatus.PROCESSING.value]
                    ),
                )
                .values(
                    ingestion_status=IngestionStatus.FAILED.value,
                    ingestion_error="Ingestion did not complete after its retries.",
                )
            )

    @staticmethod
    def _fail_active_run(
        session: Session, tenant: uuid.UUID, run_id: uuid.UUID, code: str | None
    ) -> None:
        session.execute(
            update(AnalysisRun)
            .where(
                AnalysisRun.tenant_id == tenant,
                AnalysisRun.id == run_id,
                AnalysisRun.status.in_([RunStatus.QUEUED.value, RunStatus.RUNNING.value]),
            )
            .values(
                status=RunStatus.FAILED_FINAL.value
                if code in (ErrorCode.AUTHORIZATION_REVOKED.value, ErrorCode.RUN_CANCELLED.value)
                else RunStatus.FAILED_RETRYABLE.value,
                error_code=code
                if code and code != "WORKER_LOST"
                else ErrorCode.RUN_ABANDONED.value,
                completed_at=datetime.now(UTC),
            )
        )

    def _heartbeat(self, job: ClaimedJob, stop: threading.Event) -> None:
        interval = self.d.settings.worker_heartbeat_seconds
        while not stop.wait(interval):
            try:
                with self.d.session_factory() as session, session.begin():
                    if not JobQueue(session).heartbeat(job.id, self.d.worker_id):
                        return
            except Exception as exc:
                log.warning(
                    "job_heartbeat_failed", job_id=str(job.id), error_class=type(exc).__name__
                )

    # ------------------------------------------------------------------ recovery / maintenance
    def recover(self) -> list[RecoveredJob]:
        s = self.d.settings
        with self.d.session_factory() as session, session.begin():
            recovered = JobQueue(session).recover_stale(
                s.job_stale_seconds, s.job_retry_base_seconds
            )
            for r in recovered:
                log.warning("job_recovered", job_id=str(r.id), kind=r.kind, status=r.status)
                if r.kind == JobKind.ANALYSIS.value and r.run_id is not None:
                    if r.status == JobStatus.QUEUED.value:
                        session.execute(
                            update(AnalysisRun)
                            .where(
                                AnalysisRun.tenant_id == r.tenant_id,
                                AnalysisRun.id == r.run_id,
                                AnalysisRun.status == RunStatus.RUNNING.value,
                            )
                            .values(status=RunStatus.QUEUED.value, started_at=None)
                        )
                    else:
                        self._fail_active_run(session, r.tenant_id, r.run_id, "WORKER_LOST")
                if r.kind == JobKind.DOCUMENT_INGEST.value and r.document_id is not None:
                    session.execute(
                        update(KnowledgeDocument)
                        .where(
                            KnowledgeDocument.tenant_id == r.tenant_id,
                            KnowledgeDocument.id == r.document_id,
                            KnowledgeDocument.ingestion_status == IngestionStatus.PROCESSING.value,
                        )
                        .values(
                            ingestion_status=IngestionStatus.PENDING.value
                            if r.status == JobStatus.QUEUED.value
                            else IngestionStatus.FAILED.value
                        )
                    )
        return recovered

    def maintenance(self) -> None:
        cutoff = datetime.now(UTC) - timedelta(days=self.d.settings.job_retention_days)
        try:
            with self.d.session_factory() as session, session.begin():
                counts = JobQueue(session).prune(cutoff)
            log.info("worker_maintenance", **counts)
        except Exception as exc:
            log.warning("worker_maintenance_failed", error_class=type(exc).__name__)

    # ------------------------------------------------------------------ handlers
    def _job_context(self, session: Session, job: ClaimedJob) -> tuple[RequestContext, uuid.UUID]:
        """Re-check, at execution time, that the requester may still run analyses here."""
        row = BackgroundJobRepository(session, job.tenant_id).get(job.id)
        if row is None or row.run_id is None:
            raise PermanentJobError("JOB_INVALID", "The job no longer exists.")
        tenant = TenantRepository(session).get(job.tenant_id)
        found = (
            MembershipDirectory(session).active(row.requested_by, job.tenant_id)
            if row.requested_by
            else None
        )
        if tenant is None or found is None:
            raise PermanentJobError(
                ErrorCode.AUTHORIZATION_REVOKED.value,
                "The requesting member no longer has access to this workspace.",
            )
        membership = found[0]
        role = OrgRole(membership.role)
        perms = permissions_for(role)
        if (
            membership.status != MembershipStatus.ACTIVE.value
            or Permission.ANALYSIS_RUN not in perms
        ):
            raise PermanentJobError(
                ErrorCode.AUTHORIZATION_REVOKED.value,
                "The requesting member may no longer run analyses.",
            )
        ctx = RequestContext(
            user_id=membership.user_account_id,
            tenant_id=tenant.id,
            tenant_slug=tenant.slug,
            role=legacy_role_for(role),
            email="",
            principal="saas_member",
            org_role=role,
            organization_kind=OrganizationKind.CUSTOMER,
            membership_id=membership.id,
            account_id=membership.user_account_id,
            permissions=perms,
        )
        return ctx, row.run_id

    def _analysis(self, job: ClaimedJob) -> None:
        with self.d.session_factory() as session:
            ctx, run_id = self._job_context(session, job)
        # a fresh session: the lookup transaction above must not stay open for the whole run
        with self.d.session_factory() as session:
            service = AnalysisService(session, ctx, self.d.analysis)

            def cancelled() -> bool:
                with self.d.session_factory() as s:
                    return JobQueue(s).is_cancel_requested(job.id)

            if cancelled():
                with self.d.session_factory() as s, s.begin():
                    self._fail_active_run(s, job.tenant_id, run_id, ErrorCode.RUN_CANCELLED.value)
                raise PermanentJobError(
                    ErrorCode.RUN_CANCELLED.value, "Cancelled.", status=JobStatus.CANCELLED.value
                )
            try:
                status = service.execute_queued(
                    run_id, job_id=job.id, attempt=job.attempts, cancel_requested=cancelled
                )
            except LLMNotConfiguredError as exc:
                raise PermanentJobError(ErrorCode.LLM_NOT_CONFIGURED.value, exc.message) from None
        with self.d.session_factory() as session:
            run = AnalysisRunRepository(session, job.tenant_id).get(run_id)
            code = run.error_code if run else None
        if status in (
            RunStatus.COMPLETED_AWAITING_REVIEW.value,
            RunStatus.COMPLETED_NEEDS_ESCALATION.value,
        ):
            return
        if code == ErrorCode.RUN_CANCELLED.value:
            raise PermanentJobError(code, "Cancelled.", status=JobStatus.CANCELLED.value)
        if status == RunStatus.FAILED_RETRYABLE.value:
            raise RetryableJobError(
                code or "RETRYABLE", "The analysis failed with a retryable error."
            )
        raise PermanentJobError(code or ErrorCode.INTERNAL_ERROR.value, "The analysis failed.")

    def _ingest(self, job: ClaimedJob) -> None:
        with self.d.session_factory() as session:
            row = BackgroundJobRepository(session, job.tenant_id).get(job.id)
            document_id = row.document_id if row else None
        if document_id is None:
            raise PermanentJobError("JOB_INVALID", "The job names no document.")
        retrieval = self.d.analysis.retrieval_provider()
        s = self.d.settings
        result = UploadIngestionService(
            self.d.session_factory,
            retrieval.embedder,
            ChunkingConfig(s.chunk_size_tokens, s.chunk_overlap_tokens),
            self.d.store,
        ).ingest(job.tenant_id, document_id)
        if result.outcome == "failed":
            raise RetryableJobError("INGESTION_FAILED", result.error or "Ingestion failed.")
        if result.chunks:
            with self.d.session_factory() as session, session.begin():
                record_usage(
                    session,
                    tenant_id=job.tenant_id,
                    kind=UsageKind.EMBEDDING,
                    quantity=result.chunks,
                    job_id=job.id,
                    details={"document_id": str(document_id)},
                )

    def _sync(self, job: ClaimedJob) -> None:
        with self.d.session_factory() as session:
            row = BackgroundJobRepository(session, job.tenant_id).get(job.id)
            connection_id = row.connection_id if row else None
        if connection_id is None:
            raise PermanentJobError("JOB_INVALID", "The job names no connection.")
        service = ZendeskSyncService(self.d.integrations)
        try:
            service.run(job.tenant_id, connection_id, job.id)
        except SyncRetryLater as exc:
            raise RetryableJobError(exc.code, exc.message, exc.delay_seconds) from None
        except SyncFailed as exc:
            auth = exc.code == ZendeskAuthError.code
            service.mark_failed(job.tenant_id, connection_id, exc.code, exc.message, auth=auth)
            if exc.retryable:
                raise RetryableJobError(exc.code, exc.message) from None
            raise PermanentJobError(exc.code, exc.message) from None


def install_signal_handlers(worker: Worker) -> None:
    for sig in (signal.SIGINT, signal.SIGTERM):
        # ValueError/OSError: not the main thread, or unsupported on this platform
        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, worker.stop)
