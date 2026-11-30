"""Platform-level queries that are cross-tenant *by design* and never serve a tenant's request data.

* the job queue: claiming the next job of any tenant (``FOR UPDATE SKIP LOCKED``), fenced
  completion, crash recovery and pruning;
* worker heartbeats;
* the global emergency budget (a single number summed over every tenant; no rows are returned).

Allowed importers are the worker, the job/usage services and readiness - never an API route
(``tests/security/test_platform_repository_boundary.py``). Every statement that touches a job row is
keyed by the job id it claimed, so a worker cannot act on a job it does not hold.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.orm import Session


@dataclass(frozen=True, slots=True)
class ClaimedJob:
    id: uuid.UUID
    tenant_id: uuid.UUID
    kind: str
    attempts: int
    max_attempts: int


@dataclass(frozen=True, slots=True)
class RecoveredJob:
    id: uuid.UUID
    tenant_id: uuid.UUID
    kind: str
    status: str  # 'queued' (will be retried) or 'dead'
    run_id: uuid.UUID | None
    document_id: uuid.UUID | None


class JobQueue:
    def __init__(self, session: Session) -> None:
        self.session = session

    def claim(self, worker_id: str) -> ClaimedJob | None:
        row = self.session.execute(
            text(
                """
                UPDATE background_jobs
                   SET status = 'running', attempts = attempts + 1, locked_by = :w,
                       locked_at = now(), heartbeat_at = now(), updated_at = now()
                 WHERE id = ( SELECT id FROM background_jobs
                        WHERE status = 'queued' AND run_after <= now()
                        ORDER BY run_after, created_at
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1)
             RETURNING id, tenant_id, kind, attempts, max_attempts
                """
            ),
            {"w": worker_id},
        ).one_or_none()
        if row is None:
            return None
        return ClaimedJob(row[0], row[1], row[2], int(row[3]), int(row[4]))

    def heartbeat(self, job_id: uuid.UUID, worker_id: str) -> bool:
        result = self.session.execute(
            text(
                "UPDATE background_jobs SET heartbeat_at = now() "
                "WHERE id = :id AND locked_by = :w AND status = 'running'"
            ),
            {"id": job_id, "w": worker_id},
        )
        return bool(result.rowcount)  # type: ignore[attr-defined]

    def finish(
        self,
        job: ClaimedJob,
        worker_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> bool:
        """Terminal transition, fenced on (status, owner, attempt). False = this worker lost the
        lease (the job was recovered and possibly re-claimed); the caller must not act further."""
        result = self.session.execute(
            text(
                """
                UPDATE background_jobs
                   SET status = :s, finished_at = now(), updated_at = now(),
                       last_error_code = :c, last_error_message = :m,
                       locked_by = NULL, heartbeat_at = NULL
                 WHERE id = :id AND status = 'running' AND locked_by = :w AND attempts = :a
                """
            ),
            {
                "s": status,
                "c": error_code,
                "m": error_message,
                "id": job.id,
                "w": worker_id,
                "a": job.attempts,
            },
        )
        return bool(result.rowcount)  # type: ignore[attr-defined]

    def retry_later(
        self,
        job: ClaimedJob,
        worker_id: str,
        delay_seconds: int,
        *,
        error_code: str,
        error_message: str,
    ) -> bool:
        result = self.session.execute(
            text(
                """
                UPDATE background_jobs
                   SET status = 'queued', run_after = now() + make_interval(secs => :d),
                       updated_at = now(), last_error_code = :c, last_error_message = :m,
                       locked_by = NULL, heartbeat_at = NULL
                 WHERE id = :id AND status = 'running' AND locked_by = :w AND attempts = :a
                """
            ),
            {
                "d": delay_seconds,
                "c": error_code,
                "m": error_message,
                "id": job.id,
                "w": worker_id,
                "a": job.attempts,
            },
        )
        return bool(result.rowcount)  # type: ignore[attr-defined]

    def is_cancel_requested(self, job_id: uuid.UUID) -> bool:
        value = self.session.execute(
            text("SELECT cancel_requested_at IS NOT NULL FROM background_jobs WHERE id = :id"),
            {"id": job_id},
        ).scalar_one_or_none()
        return bool(value)

    def recover_stale(self, stale_seconds: int, retry_delay_seconds: int) -> list[RecoveredJob]:
        """Jobs whose worker stopped heart-beating: requeued while attempts remain, else dead."""
        rows = self.session.execute(
            text(
                """
                UPDATE background_jobs
                   SET status = CASE WHEN attempts >= max_attempts THEN 'dead' ELSE 'queued' END,
                       run_after = now() + make_interval(secs => :d),
                       finished_at = CASE WHEN attempts >= max_attempts THEN now() END,
                       locked_by = NULL, heartbeat_at = NULL, updated_at = now(),
                       last_error_code = 'WORKER_LOST',
                       last_error_message = 'The worker stopped responding; the job was recovered.'
                 WHERE status = 'running'
                   AND heartbeat_at < now() - make_interval(secs => :stale)
             RETURNING id, tenant_id, kind, status, run_id, document_id
                """
            ),
            {"d": retry_delay_seconds, "stale": stale_seconds},
        ).all()
        return [RecoveredJob(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows]

    def prune(self, older_than: datetime) -> dict[str, int]:
        """Retention for operational rows (never usage or audit records)."""
        counts: dict[str, int] = {}
        for name, sql in (
            (
                "background_jobs",
                "DELETE FROM background_jobs WHERE finished_at < :t "
                "AND status IN ('succeeded', 'failed', 'dead', 'cancelled') "
                "AND kind <> 'analysis'",
            ),
            ("rate_limit_counters", "DELETE FROM rate_limit_counters WHERE window_start < :t"),
            (
                "oauth_states",
                "DELETE FROM oauth_states WHERE expires_at < :t",
            ),
            ("webhook_deliveries", "DELETE FROM webhook_deliveries WHERE received_at < :t"),
        ):
            result = self.session.execute(text(sql), {"t": older_than})
            counts[name] = int(result.rowcount or 0)  # type: ignore[attr-defined]
        return counts

    def stats(self) -> dict[str, float | int | None]:
        row = self.session.execute(
            text(
                """
                SELECT count(*) FILTER (WHERE status = 'queued'),
                       count(*) FILTER (WHERE status = 'running'),
                       count(*) FILTER (WHERE status = 'dead' AND finished_at > now() - interval '1
                       day'),
                       EXTRACT(EPOCH FROM now() - min(created_at) FILTER (WHERE status = 'queued'))
                  FROM background_jobs
                """
            )
        ).one()
        return {
            "queued": int(row[0]),
            "running": int(row[1]),
            "dead_last_24h": int(row[2]),
            "oldest_queued_seconds": None if row[3] is None else round(float(row[3]), 1),
        }


class WorkerRegistry:
    def __init__(self, session: Session) -> None:
        self.session = session

    def beat(self, worker_id: str, started_at: datetime, processed: int) -> None:
        self.session.execute(
            text(
                """
                INSERT INTO worker_heartbeats (worker_id, started_at, last_seen_at, jobs_processed)
                VALUES (:w, :s, now(), :p)
                ON CONFLICT (worker_id) DO UPDATE
                   SET last_seen_at = now(), jobs_processed = EXCLUDED.jobs_processed
                """
            ),
            {"w": worker_id, "s": started_at, "p": processed},
        )

    def alive(self, within_seconds: int) -> int:
        return int(
            self.session.execute(
                text(
                    "SELECT count(*) FROM worker_heartbeats "
                    "WHERE last_seen_at > now() - make_interval(secs => :s)"
                ),
                {"s": within_seconds},
            ).scalar_one()
        )


def global_tokens_since(session: Session, since: datetime) -> int:
    """Provider tokens of every tenant since ``since`` (one number; the emergency budget)."""
    return int(
        session.execute(
            text(
                "SELECT COALESCE(SUM(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)), 0) "
                "FROM usage_records WHERE kind = 'llm_tokens' AND created_at >= :t"
            ),
            {"t": since},
        ).scalar_one()
    )
