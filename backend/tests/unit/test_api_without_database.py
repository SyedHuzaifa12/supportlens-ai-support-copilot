"""Liveness must not depend on the database; readiness must fail safely without leaking secrets."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import create_app
from tests.conftest import make_settings

# Nothing listens on port 1 (refused on Linux, silently dropped on some Windows setups).
UNREACHABLE = "postgresql+psycopg://supportlens:hunter2-secret@127.0.0.1:1/supportlens"


def settings_for_dead_db():  # type: ignore[no-untyped-def]
    # 1s connect timeout keeps these tests fast even where the OS drops (not refuses) packets.
    return make_settings(UNREACHABLE, db_connect_timeout_seconds=1)


def test_health_is_up_even_when_database_is_down() -> None:
    with TestClient(create_app(settings_for_dead_db())) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "supportlens"}


def test_ready_returns_503_with_generic_detail_and_no_secrets() -> None:
    with TestClient(create_app(settings_for_dead_db())) as client:
        response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    by_name = {c["name"]: c for c in body["checks"]}
    assert by_name["database"]["status"] == "failed"
    assert by_name["database"]["detail"] == "database unreachable"
    assert {
        by_name[n]["status"] for n in ("pgvector_extension", "migrations", "embedding_dimension")
    } == {"skipped"}
    text = response.text
    assert "hunter2-secret" not in text
    assert "127.0.0.1" not in text


def test_data_endpoints_fail_closed_when_database_is_down() -> None:
    with TestClient(create_app(settings_for_dead_db()), raise_server_exceptions=False) as client:
        response = client.get("/api/v1/tickets")
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "INTERNAL_ERROR"
    assert "hunter2-secret" not in response.text
    assert "psycopg" not in response.text.lower()
    assert response.headers["X-Request-ID"] == body["error"]["request_id"]


def test_request_id_is_echoed_when_safe_and_replaced_when_not() -> None:
    with TestClient(create_app(settings_for_dead_db())) as client:
        ok = client.get("/health", headers={"X-Request-ID": "trace-abc-12345"})
        assert ok.headers["X-Request-ID"] == "trace-abc-12345"
        # attempts at log injection / oversized ids are discarded, not echoed
        bad = client.get("/health", headers={"X-Request-ID": "x y\tz"})
        assert bad.headers["X-Request-ID"] != "x y\tz"
        assert len(bad.headers["X-Request-ID"]) == 32
        too_long = client.get("/health", headers={"X-Request-ID": "a" * 200})
        assert too_long.headers["X-Request-ID"] != "a" * 200


def test_openapi_schema_documents_ticket_endpoints() -> None:
    with TestClient(create_app(settings_for_dead_db())) as client:
        paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/tickets" in paths
    assert "/api/v1/tickets/{ticket_id}" in paths
    assert "/health" in paths and "/ready" in paths
    # tenant is never a client-controlled parameter
    params = {p["name"] for p in paths["/api/v1/tickets"]["get"]["parameters"]}
    # X-Organization is a workspace *selector* checked against the caller's memberships (Phase 5)
    assert params - {"authorization"} == {
        "status",
        "limit",
        "offset",
        "X-Demo-User",
        "X-Organization",
    }
    assert not any("tenant" in p.lower() or "role" in p.lower() for p in params)
