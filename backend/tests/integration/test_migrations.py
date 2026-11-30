"""Alembic migrations: clean-database upgrade, model/schema drift, and full round trip."""

from __future__ import annotations

from collections.abc import Callable

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, inspect, text

import app.db.models  # noqa: F401
from app.db.base import Base
from app.services.health_service import migration_head_revision
from tests.conftest import run_alembic

EXPECTED_TABLES = {
    "tenants",
    "demo_users",
    "customers",
    "integrations",
    "sync_events",
    "application_logs",
    "release_events",
    "tickets",
    "knowledge_documents",
    "document_chunks",
    "analysis_runs",
    "proposed_actions",
    "audit_events",
    # Phase 5 (migration 0004)
    "user_accounts",
    "organizations",
    "memberships",
    "invitations",
    "organization_deletions",
    "integration_connections",
    "oauth_states",
    "webhook_deliveries",
    "integration_writes",
    "ticket_messages",
    "document_objects",
    "background_jobs",
    "run_events",
    "worker_heartbeats",
    "usage_records",
    "rate_limit_counters",
}
EXPECTED_TRIGGERS = {
    "audit_events_no_update_delete",
    "audit_events_no_truncate",
    "usage_records_no_update_delete",
    "usage_records_no_truncate",
    "demo_users_mirror_account",
    "document_chunks_tenant_matches_document",
    "knowledge_documents_tenant_immutable",
}


def _tables(url: str) -> set[str]:
    engine = create_engine(url)
    try:
        return set(inspect(engine).get_table_names()) - {"alembic_version"}
    finally:
        engine.dispose()


def test_upgrade_from_clean_database_creates_every_table(empty_db_url: str) -> None:
    assert _tables(empty_db_url) == set()
    run_alembic(empty_db_url, "upgrade", "head")
    assert _tables(empty_db_url) == EXPECTED_TABLES

    engine = create_engine(empty_db_url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == (
                migration_head_revision()
            )
            assert (
                conn.execute(
                    text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
                ).scalar_one()
                == 1
            )
            triggers = {
                r[0]
                for r in conn.execute(text("SELECT tgname FROM pg_trigger WHERE NOT tgisinternal"))
            }
            assert triggers >= EXPECTED_TRIGGERS
    finally:
        engine.dispose()


def test_models_and_migrated_schema_have_no_drift(migrated_db_url: str) -> None:
    """If a model changes without a migration, this fails."""
    engine = create_engine(migrated_db_url)
    try:
        with engine.connect() as conn:
            conn.dialect.ischema_names.setdefault("vector", Vector)
            ctx = MigrationContext.configure(conn, opts={"compare_type": True})
            diff = compare_metadata(ctx, Base.metadata)
    finally:
        engine.dispose()
    assert diff == [], f"models and migrations disagree: {diff}"


def test_downgrade_to_base_then_upgrade_again(empty_db_url: str) -> None:
    run_alembic(empty_db_url, "upgrade", "head")
    run_alembic(empty_db_url, "downgrade", "base")
    assert _tables(empty_db_url) == set()
    engine = create_engine(empty_db_url)
    try:
        with engine.connect() as conn:
            leftover = conn.execute(
                text(
                    "SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
                    "WHERE n.nspname = 'public' AND p.proname IN "
                    "('audit_events_reject_mutation', 'document_chunks_enforce_tenant', "
                    "'knowledge_documents_tenant_immutable')"
                )
            ).scalar_one()
            assert leftover == 0, "downgrade must remove its trigger functions"
    finally:
        engine.dispose()
    run_alembic(empty_db_url, "upgrade", "head")
    assert _tables(empty_db_url) == EXPECTED_TABLES


def test_upgrade_is_idempotent_when_already_at_head(empty_db_factory: Callable[[], str]) -> None:
    url = empty_db_factory()
    run_alembic(url, "upgrade", "head")
    run_alembic(url, "upgrade", "head")  # no-op, must not raise
    assert _tables(url) == EXPECTED_TABLES


def test_embedding_column_is_vector_384(migrated_db_url: str) -> None:
    engine = create_engine(migrated_db_url)
    try:
        with engine.connect() as conn:
            dim = conn.execute(
                text(
                    "SELECT atttypmod FROM pg_attribute "
                    "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
                )
            ).scalar_one()
        assert dim == 384
    finally:
        engine.dispose()


def test_there_is_a_single_migration_head() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config("alembic.ini")
    heads = ScriptDirectory.from_config(cfg).get_heads()
    assert len(heads) == 1
