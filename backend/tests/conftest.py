"""Shared fixtures.

Database tests run against a real PostgreSQL+pgvector (the same image as docker compose) -
SQLite cannot exercise composite FKs, triggers, jsonb or pgvector. Each pytest session creates a
*throwaway* database, migrates it with Alembic and seeds it, and drops it afterwards, so tests
never touch the development database.

Start the database first:  docker compose up -d postgres
Override the admin URL with TEST_DATABASE_ADMIN_URL if needed. Set REQUIRE_DB_TESTS=1 (as CI
should) to turn "database unreachable" from a skip into a failure.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.core.config import Settings
from app.seed.loader import seed_all

ADMIN_URL = os.environ.get(
    "TEST_DATABASE_ADMIN_URL",
    # 127.0.0.1, not localhost: on some hosts localhost resolves to IPv6 first and stalls.
    "postgresql+psycopg://supportlens:supportlens@127.0.0.1:5433/postgres",
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Auto-mark DB tests (deselect with ``-m 'not db'``); gate real-model tests behind opt-in."""
    skip_real = pytest.mark.skip(
        reason="real-model test: set RUN_REAL_MODEL_TESTS=1 (needs a prefetched HF cache)"
    )
    skip_live = pytest.mark.skip(
        reason="live Groq test (spends quota): set RUN_LIVE_GROQ_TESTS=1 and LIVE_LLM_MODEL"
    )
    for item in items:
        if "real_models" in item.keywords and os.environ.get("RUN_REAL_MODEL_TESTS") != "1":
            item.add_marker(skip_real)
        if "live_groq" in item.keywords and os.environ.get("RUN_LIVE_GROQ_TESTS") != "1":
            item.add_marker(skip_live)
        if {
            "migrated_db_url",
            "seeded_db_url",
            "empty_db_url",
            "db_session",
            "ingested_db_url",
            "rag_db_url",
            "rag_session",
            "workflow_db_url",
            "saas_db_url",
        } & set(getattr(item, "fixturenames", [])):
            item.add_marker(pytest.mark.db)


# --------------------------------------------------------------------------------------------
# Database lifecycle helpers
# --------------------------------------------------------------------------------------------
def _psycopg_dsn(sqlalchemy_url: str) -> dict[str, object]:
    u = make_url(sqlalchemy_url)
    return {
        "host": u.host,
        "port": u.port,
        "user": u.username,
        "password": u.password,
        "dbname": u.database,
        "connect_timeout": 5,
        "autocommit": True,
    }


@pytest.fixture(scope="session")
def admin_available() -> bool:
    try:
        with psycopg.connect(**_psycopg_dsn(ADMIN_URL)) as conn:  # type: ignore[arg-type]
            conn.execute("SELECT 1")
        return True
    except psycopg.Error as exc:
        message = (
            f"PostgreSQL not reachable for DB tests ({type(exc).__name__}). "
            "Start it with 'docker compose up -d postgres' or set TEST_DATABASE_ADMIN_URL."
        )
        if os.environ.get("REQUIRE_DB_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
        return False


@contextmanager
def temporary_database(admin_url: str) -> Iterator[str]:
    """Create an empty database, yield its SQLAlchemy URL, drop it on exit."""
    name = f"supportlens_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(**_psycopg_dsn(admin_url)) as conn:  # type: ignore[arg-type]
        conn.execute(f'CREATE DATABASE "{name}"')
    url = make_url(admin_url).set(database=name).render_as_string(hide_password=False)
    try:
        yield url
    finally:
        with psycopg.connect(**_psycopg_dsn(admin_url)) as conn:  # type: ignore[arg-type]
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def run_alembic(url: str, command_name: str, revision: str) -> None:
    cfg = Config("alembic.ini")
    cfg.attributes["sqlalchemy_url"] = url
    cfg.attributes["configure_logging"] = False
    getattr(command, command_name)(cfg, revision)


@pytest.fixture
def empty_db_factory(admin_available: bool) -> Iterator[Callable[[], str]]:
    """Factory for empty throwaway databases; all are dropped at teardown."""
    managers: list[AbstractContextManager[str]] = []

    def make() -> str:
        cm = temporary_database(ADMIN_URL)
        url = cm.__enter__()
        managers.append(cm)
        return url

    yield make
    for cm in reversed(managers):
        cm.__exit__(None, None, None)


@pytest.fixture
def empty_db_url(empty_db_factory: Callable[[], str]) -> str:
    return empty_db_factory()


@pytest.fixture(scope="session")
def migrated_db_url(admin_available: bool) -> Iterator[str]:
    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        yield url


@pytest.fixture(scope="session")
def seeded_db_url(migrated_db_url: str) -> str:
    engine = create_engine(migrated_db_url)
    try:
        with Session(engine) as session, session.begin():
            seed_all(session)
    finally:
        engine.dispose()
    return migrated_db_url


@pytest.fixture(scope="session")
def db_engine(seeded_db_url: str) -> Iterator[Engine]:
    engine = create_engine(seeded_db_url, pool_pre_ping=True)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    """A session whose work is rolled back after the test (seeded rows stay untouched)."""
    connection = db_engine.connect()
    outer = connection.begin()
    session = Session(
        bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False
    )
    try:
        yield session
    finally:
        session.close()
        outer.rollback()
        connection.close()


# --------------------------------------------------------------------------------------------
# API fixtures
# --------------------------------------------------------------------------------------------
def make_settings(database_url: str, **overrides: object) -> Settings:
    base: dict[str, object] = {"database_url": database_url, "app_env": "test"}
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[arg-type,call-arg]


@pytest.fixture
def client(seeded_db_url: str) -> Iterator[TestClient]:
    app = create_app(make_settings(seeded_db_url))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def make_client(seeded_db_url: str) -> Iterator[Callable[..., TestClient]]:
    """Build clients with custom settings; all are closed at teardown."""
    opened: list[TestClient] = []

    def factory(url: str | None = None, **overrides: object) -> TestClient:
        c = TestClient(create_app(make_settings(url or seeded_db_url, **overrides)))
        c.__enter__()
        opened.append(c)
        return c

    yield factory
    for c in opened:
        c.__exit__(None, None, None)


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's real environment/.env out of unit tests."""
    from app.safety.redaction import reset_redaction

    reset_redaction()  # a test that configured extra patterns must not leak them into the next
    from app.observability.tracing import reset_tracing

    reset_tracing()  # a test that installed a tracer must not leak it into the next
    for key in list(os.environ):
        if key.upper() in {
            "DATABASE_URL",
            "DEMO_AUTH_MODE",
            "APP_ENV",
            "AUTH_MODE",
            "SUPABASE_URL",
            "SUPABASE_JWT_AUDIENCE",
            "PUBLIC_DEMO_RATE_LIMIT_PER_MINUTE",
            "CORS_ALLOW_ORIGINS",
            "EMBEDDING_DIMENSIONS",
            "LANGFUSE_ENABLED",
            "LLM_PROVIDER",
            "LLM_FALLBACK_PROVIDER",
            "LLM_FALLBACK_MODEL",
            "GEMINI_API_KEY",
            "LLM_MODEL",
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "LLM_STRUCTURED_OUTPUT_MODE",
            "ANALYSIS_MAX_SECONDS",
            "CHUNK_SIZE_TOKENS",
            "CHUNK_OVERLAP_TOKENS",
            "DEFAULT_DEMO_TENANT_ID",
        }:
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(scope="session")
def tenant_ids() -> dict[str, uuid.UUID]:
    from app.seed import ids

    return {"northstar": ids.tenant_id("tenant_northstar"), "orbit": ids.tenant_id("tenant_orbit")}


# --------------------------------------------------------------------------------------------
# RAG fixtures (fake adapters only - see tests/support/fakes.py)
# --------------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def ingested_db_url(admin_available: bool) -> Iterator[str]:
    """A throwaway database: migrated, seeded and ingested with the FAKE embedder.

    Shared and READ-ONLY. Tests that change documents use ``empty_db_factory`` instead.
    """
    from tests.support.rag_helpers import seed_and_ingest

    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        report = seed_and_ingest(url)
        assert not report.failed, report.failed
        yield url


@pytest.fixture(scope="session")
def rag_db_url(ingested_db_url: str) -> str:
    return ingested_db_url


@pytest.fixture
def rag_session(ingested_db_url: str) -> Iterator[Session]:
    engine = create_engine(ingested_db_url)
    with Session(engine, expire_on_commit=False) as session:
        yield session
    engine.dispose()


@pytest.fixture(scope="session")
def workflow_db_url(admin_available: bool) -> Iterator[str]:
    """A throwaway database for Day 3 workflow tests: migrated, seeded and ingested (fake
    embedder). Unlike ``ingested_db_url`` it is WRITTEN to (analysis runs accumulate), so
    workflow tests never share state with the read-only RAG fixtures."""
    from tests.support.rag_helpers import seed_and_ingest

    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        report = seed_and_ingest(url)
        assert not report.failed, report.failed
        yield url


@pytest.fixture(scope="session")
def saas_db_url(admin_available: bool) -> Iterator[str]:
    """Phase 5: migrated + seeded + ingested (fake embedder) database shared by the SaaS suites.
    Tests isolate themselves by creating their own organizations and accounts."""
    from tests.support.rag_helpers import seed_and_ingest

    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        report = seed_and_ingest(url)
        assert not report.failed, report.failed
        yield url
