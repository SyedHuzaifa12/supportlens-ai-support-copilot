"""Cached-run reuse is mode-aware: a result is never handed back as the result of a different configuration.

Reuse needs both the same ticket content AND the same orchestration key. A stored run with no key predates
the upgrade and is a baseline run. An in-progress run of a different configuration is refused (409), not
returned. Mocked-provider tests on an isolated database.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import create_engine, text

from tests.conftest import run_alembic
from tests.support.groq_mock import RoutedTransport
from tests.support.rag_helpers import seed_and_ingest
from tests.support.tool_mock import scenario_evidence_script
from tests.support.workflow_helpers import make_client, routes_for, ticket_id

REF = "NS-1001"
BASE_KEY = "deterministic|ev0|kn0|cr0|v1"
AGENT_KEY = "deterministic|ev1|kn0|cr0|v1"


@pytest.fixture
def fresh_db(empty_db_factory: Callable[[], str]) -> str:
    url = empty_db_factory()
    run_alembic(url, "upgrade", "head")
    seed_and_ingest(url)
    return url


def sql(url: str, statement: str, **params: object) -> list[tuple[Any, ...]]:
    engine = create_engine(url)
    try:
        with engine.begin() as c:
            result = c.execute(text(statement), params)
            return [tuple(r) for r in result] if result.returns_rows else []
    finally:
        engine.dispose()


def baseline_client(url: str) -> Any:
    return make_client(url, RoutedTransport(routes_for(REF)))


def agent_client(url: str) -> Any:
    transport = RoutedTransport(routes_for(REF, evidence=scenario_evidence_script(REF)))
    return make_client(url, transport, evidence_agent_enabled=True)


def analyse(client: Any, *, force: bool) -> Any:
    return client.post(f"/api/v1/tickets/{ticket_id(REF)}/analyse", json={"force_refresh": force})


def keys(url: str) -> list[str]:
    rows = sql(
        url,
        "SELECT input_snapshot -> 'orchestration' ->> 'key' FROM analysis_runs ORDER BY created_at",
    )
    return [r[0] for r in rows]


def test_the_same_configuration_reuses_its_completed_run(fresh_db: str) -> None:
    with baseline_client(fresh_db) as client:
        first = analyse(client, force=True).json()
        again = analyse(client, force=False).json()
    assert again["reused"] is True and again["run_id"] == first["run_id"]
    assert keys(fresh_db) == [BASE_KEY]


def test_a_baseline_run_is_not_reused_by_the_agent_configuration(fresh_db: str) -> None:
    with baseline_client(fresh_db) as base:
        first = analyse(base, force=True).json()
    with agent_client(fresh_db) as agent:
        second = analyse(agent, force=False).json()
    assert second["reused"] is False and second["run_id"] != first["run_id"]
    assert keys(fresh_db) == [BASE_KEY, AGENT_KEY]


def test_an_agent_run_is_not_reused_by_the_baseline_configuration(fresh_db: str) -> None:
    with agent_client(fresh_db) as agent:
        first = analyse(agent, force=True).json()
    with baseline_client(fresh_db) as base:
        second = analyse(base, force=False).json()
    assert second["reused"] is False and second["run_id"] != first["run_id"]
    assert keys(fresh_db) == [AGENT_KEY, BASE_KEY]


def test_each_configuration_still_reuses_its_own_run_afterwards(fresh_db: str) -> None:
    with baseline_client(fresh_db) as base, agent_client(fresh_db) as agent:
        a = analyse(base, force=True).json()
        b = analyse(agent, force=False).json()
        assert analyse(base, force=False).json()["run_id"] == a["run_id"]
        assert analyse(agent, force=False).json()["run_id"] == b["run_id"]
    assert len(keys(fresh_db)) == 2


def test_a_run_stored_before_the_upgrade_is_treated_as_a_baseline_run(fresh_db: str) -> None:
    """Simulate an old row: strip the key from the snapshot. Baseline reuses it; the agent does not."""
    with baseline_client(fresh_db) as base:
        first = analyse(base, force=True).json()
    sql(
        fresh_db,
        "UPDATE analysis_runs SET input_snapshot = input_snapshot - 'orchestration' WHERE id = :i",
        i=first["run_id"],
    )
    with baseline_client(fresh_db) as base:
        assert analyse(base, force=False).json()["run_id"] == first["run_id"]
    with agent_client(fresh_db) as agent:
        other = analyse(agent, force=False).json()
    assert other["run_id"] != first["run_id"] and other["reused"] is False


def insert_active_run(url: str, key: str | None) -> str:
    run_id = str(uuid.uuid4())
    snapshot: dict[str, Any] = {"ticket_hash": "irrelevant", "force_refresh": False}
    if key is not None:
        snapshot["orchestration"] = {"key": key}
    sql(
        url,
        """INSERT INTO analysis_runs (id, tenant_id, ticket_id, status, input_snapshot, started_at, created_at)
           SELECT :i, t.tenant_id, t.id, 'RUNNING', CAST(:s AS jsonb), now(), now()
           FROM tickets t WHERE t.id = :t""",
        i=run_id,
        s=json.dumps(snapshot),
        t=str(ticket_id(REF)),
    )
    return run_id


def test_an_in_progress_run_of_another_configuration_is_refused_not_returned(fresh_db: str) -> None:
    insert_active_run(fresh_db, BASE_KEY)
    with agent_client(fresh_db) as agent:
        resp = analyse(agent, force=False)
    assert resp.status_code == 409 and resp.json()["error"]["code"] == "ANALYSIS_IN_PROGRESS"


def test_an_in_progress_run_of_the_same_configuration_is_still_returned(fresh_db: str) -> None:
    active = insert_active_run(fresh_db, BASE_KEY)
    with baseline_client(fresh_db) as base:
        resp = analyse(base, force=False)
    assert (
        resp.status_code == 200
        and resp.json()["run_id"] == active
        and resp.json()["reused"] is True
    )


def test_an_in_progress_run_without_a_key_counts_as_baseline(fresh_db: str) -> None:
    active = insert_active_run(fresh_db, None)
    with baseline_client(fresh_db) as base:
        assert analyse(base, force=False).json()["run_id"] == active
    with agent_client(fresh_db) as agent:
        assert analyse(agent, force=False).status_code == 409


def test_the_snapshot_records_the_configuration_that_produced_the_run(fresh_db: str) -> None:
    with agent_client(fresh_db) as agent:
        analyse(agent, force=True)
    (row,) = sql(fresh_db, "SELECT input_snapshot -> 'orchestration' FROM analysis_runs")
    assert row[0] == {"key": AGENT_KEY, "evidence_agent": True}


# -- the Knowledge Agent is part of the key too ----------------------------------------------------------------------
KNOWLEDGE_KEY = "deterministic|ev0|kn1|cr0|v1"


def knowledge_client(url: str) -> Any:
    return make_client(url, RoutedTransport(routes_for(REF)), knowledge_agent_enabled=True)


def test_a_baseline_run_is_not_reused_with_the_knowledge_agent_on_and_vice_versa(
    fresh_db: str,
) -> None:
    with baseline_client(fresh_db) as base:
        first = analyse(base, force=True).json()
    with knowledge_client(fresh_db) as knowledge:
        second = analyse(knowledge, force=False).json()
        assert analyse(knowledge, force=False).json()["run_id"] == second["run_id"]  # its own
    assert second["reused"] is False and second["run_id"] != first["run_id"]
    with baseline_client(fresh_db) as base:
        assert analyse(base, force=False).json()["run_id"] == first["run_id"]
    assert keys(fresh_db) == [BASE_KEY, KNOWLEDGE_KEY]


# -- the orchestration mode is part of the key too -------------------------------------------------------------------
SUPERVISOR_KEY = "supervisor|ev0|kn0|cr0|v1"


def supervisor_client(url: str) -> Any:
    return make_client(url, RoutedTransport(routes_for(REF)), orchestration_mode="supervisor")


def test_a_deterministic_run_is_not_reused_in_supervisor_mode_and_vice_versa(fresh_db: str) -> None:
    with baseline_client(fresh_db) as base:
        first = analyse(base, force=True).json()
    with supervisor_client(fresh_db) as sup:
        second = analyse(sup, force=False).json()
        assert (
            analyse(sup, force=False).json()["run_id"] == second["run_id"]
        )  # its own run is reused
    assert second["reused"] is False and second["run_id"] != first["run_id"]
    with baseline_client(fresh_db) as base:
        assert analyse(base, force=False).json()["run_id"] == first["run_id"]
    assert keys(fresh_db) == [BASE_KEY, SUPERVISOR_KEY]


def test_an_in_progress_run_of_the_other_mode_is_refused_not_returned(fresh_db: str) -> None:
    run_id = insert_active_run(fresh_db, BASE_KEY)
    with supervisor_client(fresh_db) as sup:
        response = analyse(sup, force=False)
    assert response.status_code == 409 and run_id not in response.text


def test_the_supervisor_snapshot_records_its_limits_and_the_baseline_snapshot_does_not(
    fresh_db: str,
) -> None:
    with baseline_client(fresh_db) as base:
        analyse(base, force=True)
    with supervisor_client(fresh_db) as sup:
        analyse(sup, force=True)
    rows = sql(
        fresh_db, "SELECT input_snapshot -> 'orchestration' FROM analysis_runs ORDER BY created_at"
    )
    baseline, supervised = rows[0][0], rows[1][0]
    assert set(baseline) == {"key", "evidence_agent"}  # exactly what it was before the supervisor
    assert supervised["mode"] == "supervisor" and supervised["key"] == SUPERVISOR_KEY
    assert (supervised["run_token_budget"], supervised["max_worker_steps"]) == (45_000, 12)
    assert supervised["supervisor_max_decisions"] == 4


# -- the Critic is part of the key too ----------------------------------------------------------------------------
CRITIC_KEY = "deterministic|ev0|kn0|cr1|v1"


def critic_client(url: str) -> Any:
    return make_client(url, RoutedTransport(routes_for(REF)), critic_enabled=True)


def test_a_critic_run_and_a_baseline_run_are_never_reused_for_each_other(fresh_db: str) -> None:
    with baseline_client(fresh_db) as base:
        first = analyse(base, force=True).json()
    with critic_client(fresh_db) as critic_on:
        second = analyse(
            critic_on, force=False
        ).json()  # the high-confidence seed: criteria not met
        assert analyse(critic_on, force=False).json()["run_id"] == second["run_id"]  # its own run
    assert second["reused"] is False and second["run_id"] != first["run_id"]
    with baseline_client(fresh_db) as base:
        assert analyse(base, force=False).json()["run_id"] == first["run_id"]
    assert keys(fresh_db) == [BASE_KEY, CRITIC_KEY]


def test_the_critic_snapshot_records_its_configuration_and_the_baseline_one_does_not(
    fresh_db: str,
) -> None:
    with baseline_client(fresh_db) as base:
        analyse(base, force=True)
    with make_client(
        fresh_db,
        RoutedTransport(routes_for(REF)),
        critic_enabled=True,
        critic_high_risk_categories=["AUTHENTICATION"],
    ) as critic_on:
        analyse(critic_on, force=True)
    rows = sql(
        fresh_db, "SELECT input_snapshot -> 'orchestration' FROM analysis_runs ORDER BY created_at"
    )
    baseline, critic_block = rows[0][0], rows[1][0]
    assert set(baseline) == {"key", "evidence_agent"}  # exactly what it was before any agentic flag
    assert critic_block["critic_enabled"] is True
    assert critic_block["critic_high_risk_categories"] == ["AUTHENTICATION"]
