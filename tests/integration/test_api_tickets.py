"""Ticket list/detail and health/readiness endpoints against the seeded database."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.seed import ids
from tests.conftest import run_alembic

ORBIT_AGENT = {"X-Demo-User": "omar.agent@orbit.example"}


def ticket_ref_to_id(ref: str, tenant: str = "tenant_northstar") -> str:
    return str(ids.ticket_id(tenant, ref))


# -- health / readiness ------------------------------------------------------------------------
def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "service": "supportlens"}


def test_ready_reports_every_check_ok(client: TestClient) -> None:
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    checks = {c["name"]: c for c in body["checks"]}
    assert set(checks) == {"database", "pgvector_extension", "migrations", "embedding_dimension"}
    assert all(c["status"] == "ok" for c in checks.values())
    assert checks["embedding_dimension"]["detail"] == "vector(384)"
    assert "supportlens:" not in r.text  # no connection string / credentials


def test_ready_fails_on_unmigrated_database(
    make_client: Callable[..., TestClient], empty_db_url: str
) -> None:
    client = make_client(empty_db_url)
    r = client.get("/ready")
    assert r.status_code == 503
    checks = {c["name"]: c for c in r.json()["checks"]}
    assert checks["database"]["status"] == "ok"
    assert checks["pgvector_extension"]["status"] == "failed"
    assert checks["migrations"]["status"] == "failed"
    assert "have not been applied" in checks["migrations"]["detail"]


def test_ready_fails_when_schema_is_behind_the_code(
    make_client: Callable[..., TestClient], empty_db_url: str
) -> None:
    run_alembic(empty_db_url, "upgrade", "head")
    engine = create_engine(empty_db_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("UPDATE alembic_version SET version_num = '0000'"))
    finally:
        engine.dispose()
    r = make_client(empty_db_url).get("/ready")
    assert r.status_code == 503
    migrations = next(c for c in r.json()["checks"] if c["name"] == "migrations")
    assert migrations["status"] == "failed" and "alembic upgrade head" in migrations["detail"]


# -- ticket list -------------------------------------------------------------------------------
def test_list_returns_only_the_default_tenants_tickets_newest_first(client: TestClient) -> None:
    r = client.get("/api/v1/tickets")
    assert r.status_code == 200
    body = r.json()
    refs = [t["ticket_ref"] for t in body["items"]]
    assert refs == ["NS-1002", "NS-1003", "NS-1004", "NS-1001", "NS-0978", "NS-0955", "NS-0911"]
    assert body["limit"] == 50 and body["offset"] == 0
    first = body["items"][0]
    assert set(first) == {
        "id",
        "ticket_ref",
        "subject",
        "customer_name",
        "customer_ref",
        "integration_key",
        "priority",
        "status",
        "created_at",
    }
    assert first["customer_name"] == "Bluebird Retail" and first["customer_ref"] == "CUST-1002"


def test_list_status_filter(client: TestClient) -> None:
    open_refs = {t["ticket_ref"] for t in client.get("/api/v1/tickets?status=open").json()["items"]}
    resolved = {
        t["ticket_ref"] for t in client.get("/api/v1/tickets?status=resolved").json()["items"]
    }
    assert open_refs == {"NS-1001", "NS-1002", "NS-1003", "NS-1004"}
    assert resolved == {"NS-0911", "NS-0955", "NS-0978"}
    assert client.get("/api/v1/tickets?status=escalated").json()["items"] == []


def test_list_pagination_is_deterministic_and_non_overlapping(client: TestClient) -> None:
    full = [t["ticket_ref"] for t in client.get("/api/v1/tickets").json()["items"]]
    page1 = [
        t["ticket_ref"] for t in client.get("/api/v1/tickets?limit=3&offset=0").json()["items"]
    ]
    page2 = [
        t["ticket_ref"] for t in client.get("/api/v1/tickets?limit=3&offset=3").json()["items"]
    ]
    page3 = [
        t["ticket_ref"] for t in client.get("/api/v1/tickets?limit=3&offset=6").json()["items"]
    ]
    assert page1 + page2 + page3 == full
    assert client.get("/api/v1/tickets?limit=3&offset=100").json()["items"] == []


def test_list_parameter_validation(client: TestClient) -> None:
    for query in ("limit=0", "limit=201", "offset=-1", "status=nonsense", "limit=abc"):
        r = client.get(f"/api/v1/tickets?{query}")
        assert r.status_code == 422, query
        assert r.json()["error"]["code"] == "VALIDATION_ERROR"


# -- ticket detail -----------------------------------------------------------------------------
def test_detail_auth_expired_ticket_includes_customer_connector_and_events(
    client: TestClient,
) -> None:
    r = client.get(f"/api/v1/tickets/{ticket_ref_to_id('NS-1001')}")
    assert r.status_code == 200
    d = r.json()
    assert d["ticket_ref"] == "NS-1001" and d["priority"] == "urgent"
    assert d["message"].startswith("Our CRM contact sync stopped yesterday.")
    assert d["customer"]["name"] == "Acme Logistics" and d["customer"]["plan"] == "Growth"
    assert d["customer"]["product_version"] == "4.2"
    assert len(d["connectors"]) == 1
    conn = d["connectors"][0]
    assert conn["integration_key"] == "crm_sync" and conn["status"] == "auth_expired"
    assert conn["last_success_at"].startswith("2026-11-16T08:20:00")
    events = d["recent_sync_events"]
    assert len(events) == 5  # capped
    times = [e["occurred_at"] for e in events]
    assert times == sorted(times, reverse=True)  # newest first
    assert (
        events[0]["event_type"] == "reconnect_attempt"
        and events[0]["error_code"] == "invalid_grant"
    )


def test_detail_rate_limit_and_mapping_tickets_expose_their_evidence(client: TestClient) -> None:
    rl = client.get(f"/api/v1/tickets/{ticket_ref_to_id('NS-1002')}").json()
    assert rl["connectors"][0]["status"] == "rate_limited"
    assert {e["error_code"] for e in rl["recent_sync_events"]} == {"http_429"}
    mp = client.get(f"/api/v1/tickets/{ticket_ref_to_id('NS-1003')}").json()
    assert mp["connectors"][0]["status"] == "error"
    assert mp["customer"]["product_version"] == "4.1"
    assert {e["error_code"] for e in mp["recent_sync_events"] if e["error_code"]} == {
        "field_validation_failed"
    }
    # the customer's own mapping change is part of the evidence the investigation needs
    assert "mapping_updated" in {e["event_type"] for e in mp["recent_sync_events"]}


def test_detail_insufficient_evidence_ticket_has_no_connector_or_events(client: TestClient) -> None:
    d = client.get(f"/api/v1/tickets/{ticket_ref_to_id('NS-1004')}").json()
    assert d["integration_key"] is None
    assert d["connectors"] == []
    assert d["recent_sync_events"] == []


def test_detail_never_exposes_tenant_identifiers(client: TestClient) -> None:
    r = client.get(f"/api/v1/tickets/{ticket_ref_to_id('NS-1001')}")
    assert "tenant" not in r.text.lower()


def test_detail_unknown_ticket_is_a_clean_404(client: TestClient) -> None:
    r = client.get(f"/api/v1/tickets/{uuid.uuid4()}")
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "TICKET_NOT_FOUND" and err["request_id"]


def test_detail_rejects_malformed_id(client: TestClient) -> None:
    r = client.get("/api/v1/tickets/not-a-uuid")
    assert r.status_code == 422
    body = r.json()["error"]
    assert body["code"] == "VALIDATION_ERROR"
    assert "not-a-uuid" not in r.text  # submitted values are not echoed back


def test_orbit_tenant_sees_its_own_tickets(client: TestClient) -> None:
    r = client.get("/api/v1/tickets", headers=ORBIT_AGENT)
    assert [t["ticket_ref"] for t in r.json()["items"]] == ["OR-2002", "OR-2001"]
