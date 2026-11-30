"""Engine and session factory construction.

Sync SQLAlchemy is used deliberately: LangGraph nodes, the embedding model and the
cross-encoder are CPU-bound sync code, FastAPI runs ``def`` routes in a thread pool, and Alembic
is sync. A single concurrency model is simpler to reason about and test than a mixed one.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings


def create_db_engine(settings: Settings) -> Engine:
    engine = create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        pool_pre_ping=True,
        # Bounded statements: a runaway query must not hold a worker thread forever.
        connect_args={
            "connect_timeout": settings.db_connect_timeout_seconds,
            "options": f"-c statement_timeout={settings.db_statement_timeout_ms}",
        },
    )
    return engine


def limit_statement_time(session: Session, milliseconds: int) -> None:
    """Bound every statement of the session's *current transaction* to ``milliseconds``.

    ``SET LOCAL`` ends with the transaction, so the limit never leaks to another use of the pooled
    connection. This is the one raw statement the Evidence Agent's tools need, and it lives here
    so that agent code itself never builds SQL. The value is coerced to ``int``: nothing else is
    ever interpolated.
    """
    session.execute(text(f"SET LOCAL statement_timeout = {int(milliseconds)}"))


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    # expire_on_commit=False: services return detached, already-loaded objects to schemas.
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
