"""GET /api/v1/tickets/{ticket_id}/runs: the read-only run history the frontend needs.

Added for the React frontend (docs/14_FRONTEND_INTEGRATION_CONTRACT.md): without it, a client could only
find a ticket's existing runs by POSTing /analyse, which may start a new (live, quota-spending) run.
The route reuses the tenant-scoped ``AnalysisRunRepository.list_for_ticket`` and must never write.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable

import httpx
import pytest

from app.seed import ids
from tests.conftest import run_alembic
from tests.support.groq_mock import RoutedTransport, error_response
from tests.support.rag_helpers import seed_and_ingest
from tests.support.workflow_helpers import (
    NS_AGENT,
    ORBIT_AGENT,
    analyse,
    db_scalar,
    make_client,
    routes_for,
    scenario_client,
    ticket_id,
)

NS_ADMIN = {"X-Demo-User": "noah.admin@northstar.example"}


@pytest.fixture
def fresh_db(empty_db_factory: Callable[[], str]) -> str:
    url = empty_db_factory()
    run_alembic(url, "upgrade", "head")
    seed_and_ingest(url)
    return url


def _runs(client: object, ref: str, **kw: object) -> httpx.Response:
    return client.get(f"/api/v1/tickets/{ticket_id(ref)}/runs", **kw)  # type: ignore[attr-defined, no-any-return]


def test_a_ticket_without_runs_returns_an_empty_list(fresh_db: str) -> None:
    client, transport = scenario_client(fresh_db, "NS-1001")
    with client:
        resp = _runs(client, "NS-1001")
    assert resp.status_code == 200 and "X-Request-ID" in resp.headers
    body = resp.json()
    assert body == {"ticket_id": ticket_id("NS-1001"), "limit": 20, "runs": []}
    assert transport.requests == []  # listing never calls the model


def test_runs_are_listed_newest_first_with_lifecycle_fields_only(fresh_db: str) -> None:
    client, transport = scenario_client(fresh_db, "NS-1001")
    with client:
        first = analyse(client, "NS-1001")
        second = analyse(client, "NS-1001")  # force_refresh=True by default in the helper
        calls_before = len(transport.requests)
        runs_before = db_scalar(fresh_db, "SELECT count(*) FROM analysis_runs")
        body = _runs(client, "NS-1001").json()
    assert [r["run_id"] for r in body["runs"]] == [second["run_id"], first["run_id"]]
    row = body["runs"][0]
    assert set(row) == {
        "run_id",
        "ticket_id",
        "status",
        "issue_category",
        "created_at",
        "started_at",
        "completed_at",
        "error",
    }
    assert row["ticket_id"] == ticket_id("NS-1001")
    assert row["status"].startswith("COMPLETED") and row["error"] is None
    assert row["completed_at"] is not None
    # read-only: no model call, no new or changed run
    assert len(transport.requests) == calls_before
    assert db_scalar(fresh_db, "SELECT count(*) FROM analysis_runs") == runs_before


def test_a_failed_run_carries_its_safe_error(fresh_db: str) -> None:
    transport = RoutedTransport(
        routes_for("NS-1001", classification=error_response(429, "slow down"))
    )
    client = make_client(fresh_db, transport)
    with client:
        failed = analyse(client, "NS-1001")
        body = _runs(client, "NS-1001").json()
    (row,) = body["runs"]
    assert row["run_id"] == failed["run_id"] and row["status"] == "FAILED_RETRYABLE"
    assert row["error"] == {
        "code": "LLM_PROVIDER_RATE_LIMITED",
        "message": "The language model provider is rate-limiting requests. Retry shortly.",
        "retryable": True,
    }


def test_limit_is_applied_and_bounded(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1004")
    with client:
        for _ in range(3):
            analyse(client, "NS-1004")
        limited = _runs(client, "NS-1004", params={"limit": 2}).json()
        assert limited["limit"] == 2 and len(limited["runs"]) == 2
        for bad in (0, 51, -1):
            resp = _runs(client, "NS-1004", params={"limit": bad})
            assert resp.status_code == 422 and resp.json()["error"]["code"] == "VALIDATION_ERROR"


def test_both_support_roles_may_list_runs(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1004")
    with client:
        analyse(client, "NS-1004")
        for headers in (NS_AGENT, NS_ADMIN):
            resp = _runs(client, "NS-1004", headers=headers)
            assert resp.status_code == 200 and len(resp.json()["runs"]) == 1


def test_another_tenants_ticket_is_indistinguishable_from_a_missing_one(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1001")
    with client:
        analyse(client, "NS-1001")
        foreign = _runs(client, "NS-1001", headers=ORBIT_AGENT)
        missing = client.get(f"/api/v1/tickets/{uuid.uuid4()}/runs", headers=ORBIT_AGENT)
    assert foreign.status_code == 404 and missing.status_code == 404
    assert foreign.json()["error"]["code"] == missing.json()["error"]["code"] == "TICKET_NOT_FOUND"
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_an_orbit_user_sees_only_orbit_runs(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1001")
    orbit_ticket = str(ids.ticket_id("tenant_orbit", "OR-2001"))
    with client:
        analyse(client, "NS-1001")
        resp = client.get(f"/api/v1/tickets/{orbit_ticket}/runs", headers=ORBIT_AGENT)
    # the Orbit ticket exists for Orbit and has no runs; Northstar's run never appears there
    assert resp.status_code == 200 and resp.json()["runs"] == []


def test_identity_and_input_validation(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1001")
    with client:
        unknown = _runs(client, "NS-1001", headers={"X-Demo-User": "nobody@example.test"})
        malformed = client.get("/api/v1/tickets/not-a-uuid/runs")
    assert unknown.status_code == 401 and unknown.json()["error"]["code"] == "UNAUTHENTICATED"
    assert malformed.status_code == 422


def test_the_route_is_read_only_for_unsupported_methods(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1001")
    with client:
        resp = client.post(f"/api/v1/tickets/{ticket_id('NS-1001')}/runs", json={})
    assert resp.status_code == 405
