"""Readiness checks: is the database reachable and is the schema what the code expects?

Readiness (unlike liveness) answers "can this instance serve traffic correctly?". It verifies
connectivity, the pgvector extension, that migrations are at head, and that the embedding
column width matches configuration - the failure modes that otherwise only show up deep inside
a RAG request. Details are deliberately free of connection strings and secrets.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.repositories.platform import JobQueue, WorkerRegistry
from app.schemas.health import QueueStatus, ReadinessCheck, ReadinessResponse

log = get_logger(__name__)

_MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "db" / "migrations"


@lru_cache(maxsize=1)
def migration_head_revision() -> str:
    """The single Alembic head revision shipped with this code."""
    config = Config()
    config.set_main_option("script_location", str(_MIGRATIONS_DIR))
    head = ScriptDirectory.from_config(config).get_current_head()
    if head is None:  # pragma: no cover - the repo always ships migrations
        raise RuntimeError("no Alembic migrations found")
    return head


class ReadinessService:
    def __init__(self, engine: Engine, settings: Settings) -> None:
        self._engine = engine
        self._settings = settings

    def check(self) -> ReadinessResponse:
        checks: list[ReadinessCheck] = []
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                checks.append(ReadinessCheck(name="database", status="ok"))
                checks.append(self._check_extension(conn))
                checks.append(self._check_migrations(conn))
                checks.append(self._check_embedding_dimension(conn))
        except SQLAlchemyError as exc:
            # Log the real cause server-side; return only a generic category to the client.
            log.warning("readiness_database_check_failed", error_type=type(exc).__name__)
            checks.append(
                ReadinessCheck(name="database", status="failed", detail="database unreachable")
            )
            for name in ("pgvector_extension", "migrations", "embedding_dimension"):
                checks.append(ReadinessCheck(name=name, status="skipped"))

        ready = all(c.status == "ok" for c in checks)
        return ReadinessResponse(
            status="ready" if ready else "not_ready",
            checks=checks,
            queue=self._queue() if ready else None,
        )

    def _queue(self) -> QueueStatus | None:
        try:
            with Session(bind=self._engine) as session:
                stats = JobQueue(session).stats()
                alive = WorkerRegistry(session).alive(
                    max(60, self._settings.worker_heartbeat_seconds * 4)
                )
            return QueueStatus(workers_alive=alive, **stats)
        except SQLAlchemyError as exc:
            log.warning("readiness_queue_check_failed", error_type=type(exc).__name__)
            return None

    # -- individual checks ---------------------------------------------------------------
    @staticmethod
    def _check_extension(conn) -> ReadinessCheck:  # type: ignore[no-untyped-def]
        version = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        if version is None:
            return ReadinessCheck(
                name="pgvector_extension", status="failed", detail="vector extension not installed"
            )
        return ReadinessCheck(name="pgvector_extension", status="ok", detail=f"vector {version}")

    @staticmethod
    def _check_migrations(conn) -> ReadinessCheck:  # type: ignore[no-untyped-def]
        head = migration_head_revision()
        exists = conn.execute(text("SELECT to_regclass('public.alembic_version')")).scalar_one()
        if exists is None:
            return ReadinessCheck(
                name="migrations", status="failed", detail="migrations have not been applied"
            )
        current = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
        if current != head:
            return ReadinessCheck(
                name="migrations",
                status="failed",
                detail=f"schema at {current!r}, code expects {head!r}; run 'alembic upgrade head'",
            )
        return ReadinessCheck(name="migrations", status="ok", detail=f"at head {head}")

    def _check_embedding_dimension(self, conn) -> ReadinessCheck:  # type: ignore[no-untyped-def]
        # For pgvector, pg_attribute.atttypmod holds the declared dimension.
        dim = conn.execute(
            text(
                "SELECT a.atttypmod FROM pg_attribute a "
                "WHERE a.attrelid = to_regclass('public.document_chunks') "
                "AND a.attname = 'embedding' AND NOT a.attisdropped"
            )
        ).scalar_one_or_none()
        if dim is None:
            return ReadinessCheck(
                name="embedding_dimension",
                status="failed",
                detail="document_chunks.embedding missing",
            )
        configured = self._settings.embedding_dimensions
        if dim != configured:
            return ReadinessCheck(
                name="embedding_dimension",
                status="failed",
                detail=f"database vector({dim}) != EMBEDDING_DIMENSIONS={configured}",
            )
        return ReadinessCheck(name="embedding_dimension", status="ok", detail=f"vector({dim})")
