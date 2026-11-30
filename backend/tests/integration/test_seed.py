"""Seeding against a real database: counts, scenarios, idempotency, in-place updates."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.seed import ids
from app.seed.documents import SeedDataError
from app.seed.loader import DEFAULT_SEED_DIR, seed_all
from tests.conftest import run_alembic

SEEDED_TABLES = [
    "tenants",
    "demo_users",
    "customers",
    "integrations",
    "sync_events",
    "application_logs",
    "release_events",
    "tickets",
    "knowledge_documents",
]
RUNTIME_TABLES = ["analysis_runs", "proposed_actions", "audit_events", "document_chunks"]


@pytest.fixture
def migrated_empty_url(empty_db_factory: Callable[[], str]) -> str:
    url = empty_db_factory()
    run_alembic(url, "upgrade", "head")
    return url


def snapshot(url: str) -> dict[str, list[tuple]]:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return {
                t: [tuple(r) for r in conn.execute(text(f"SELECT * FROM {t} ORDER BY id"))]
                for t in SEEDED_TABLES
            }
    finally:
        engine.dispose()


def seed(url: str, data_dir: Path = DEFAULT_SEED_DIR) -> dict[str, int]:
    engine = create_engine(url)
    try:
        with Session(engine) as session, session.begin():
            return seed_all(session, data_dir)
    finally:
        engine.dispose()


def count(url: str, table: str) -> int:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return int(conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one())
    finally:
        engine.dispose()


def test_seed_populates_expected_volumes(migrated_empty_url: str) -> None:
    counts = seed(migrated_empty_url)
    assert counts == {
        "tenants": 2,
        "demo_users": 4,
        "customers": 6,
        "integrations": 5,
        "sync_events": 25,
        "application_logs": 15,
        "release_events": 3,
        "tickets": 9,
        "knowledge_documents": 15,
    }
    for table, expected in counts.items():
        assert count(migrated_empty_url, table) == expected


def test_seed_is_idempotent_rows_and_content_identical(migrated_empty_url: str) -> None:
    seed(migrated_empty_url)
    first = snapshot(migrated_empty_url)
    seed(migrated_empty_url)
    seed(migrated_empty_url)
    second = snapshot(migrated_empty_url)
    assert first == second  # same rows, same primary keys, same column values - no duplicates
    assert sum(len(v) for v in second.values()) == 2 + 4 + 6 + 5 + 25 + 15 + 3 + 9 + 15


def test_seed_does_not_touch_runtime_tables(migrated_empty_url: str) -> None:
    seed(migrated_empty_url)
    for table in RUNTIME_TABLES:
        assert count(migrated_empty_url, table) == 0


def test_seed_edits_are_applied_in_place_without_duplicates(
    migrated_empty_url: str, tmp_path: Path
) -> None:
    work = tmp_path / "seed"
    shutil.copytree(DEFAULT_SEED_DIR, work)
    seed(migrated_empty_url, work)

    tickets = json.loads((work / "tickets.json").read_text(encoding="utf-8"))
    tickets[0]["subject"] = "EDITED SUBJECT"
    (work / "tickets.json").write_text(json.dumps(tickets), encoding="utf-8")
    seed(migrated_empty_url, work)

    engine = create_engine(migrated_empty_url)
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT subject FROM tickets WHERE ticket_ref = 'NS-1001'")
            ).fetchall()
    finally:
        engine.dispose()
    assert rows == [("EDITED SUBJECT",)]
    assert count(migrated_empty_url, "tickets") == 9


def test_invalid_seed_data_aborts_without_partial_writes(
    migrated_empty_url: str, tmp_path: Path
) -> None:
    work = tmp_path / "seed"
    shutil.copytree(DEFAULT_SEED_DIR, work)
    events = json.loads((work / "events.json").read_text(encoding="utf-8"))
    events[0]["integration_key"] = "no_such_integration"
    (work / "events.json").write_text(json.dumps(events), encoding="utf-8")

    with pytest.raises(SeedDataError, match="unknown integration"):
        seed(migrated_empty_url, work)
    for table in SEEDED_TABLES:
        assert count(migrated_empty_url, table) == 0


def test_seeded_ids_are_the_deterministic_ones(db_session: Session) -> None:
    got = db_session.execute(
        text("SELECT id FROM tickets WHERE ticket_ref = 'NS-1001' AND tenant_id = :t"),
        {"t": ids.tenant_id("tenant_northstar")},
    ).scalar_one()
    assert got == ids.ticket_id("tenant_northstar", "NS-1001")


def test_four_scenarios_are_present_in_the_database(db_session: Session) -> None:
    rows = db_session.execute(
        text(
            "SELECT c.external_ref, i.status FROM customers c "
            "LEFT JOIN integrations i ON i.customer_id = c.id AND i.tenant_id = c.tenant_id "
            "WHERE c.tenant_id = :t ORDER BY c.external_ref"
        ),
        {"t": ids.tenant_id("tenant_northstar")},
    ).fetchall()
    assert rows == [
        ("CUST-1001", "auth_expired"),
        ("CUST-1002", "rate_limited"),
        ("CUST-1003", "error"),
        ("CUST-1004", None),
    ]


def test_same_ticket_ref_numbering_is_scoped_per_tenant(db_session: Session) -> None:
    n = db_session.execute(
        text("SELECT count(DISTINCT tenant_id) FROM tickets WHERE ticket_ref LIKE 'NS-%'")
    ).scalar_one()
    assert n == 1
