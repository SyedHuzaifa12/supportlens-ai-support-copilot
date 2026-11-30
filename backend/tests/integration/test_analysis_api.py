"""POST /analyse and GET /runs: persistence, force_refresh, concurrency and failure handling.

Real PostgreSQL / repositories / Day 2 retrieval / LangGraph / Groq SDK; only the Groq HTTP
responses are mocked. Provider failures are simulated at the HTTP boundary.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.api.main import create_app
from app.schemas.analysis import AnalysisRunResult
from app.seed import ids
from tests.conftest import make_settings, run_alembic
from tests.support.groq_mock import TEST_KEY, TEST_MODEL, RoutedTransport, error_response
from tests.support.rag_helpers import seed_and_ingest
from tests.support.scenario_llm import SCENARIOS
from tests.support.workflow_helpers import (
    MAX_ATTEMPTS,
    NS_AGENT,
    analyse,
    db_scalar,
    get_run,
    make_client,
    routes_for,
    scenario_client,
    ticket_id,
)

NS = ids.tenant_id("tenant_northstar")


def rows(url: str, sql: str, **params: object) -> list[tuple[Any, ...]]:
    engine = create_engine(url)
    try:
        with engine.connect() as c:
            return [tuple(r) for r in c.execute(text(sql), params)]
    finally:
        engine.dispose()


def execute(url: str, sql: str, **params: object) -> None:
    engine = create_engine(url)
    try:
        with engine.begin() as c:
            c.execute(text(sql), params)
    finally:
        engine.dispose()


@pytest.fixture
def fresh_db(empty_db_factory: Callable[[], str]) -> str:
    """A private migrated+seeded+ingested database for tests that edit tickets/runs."""
    url = empty_db_factory()
    run_alembic(url, "upgrade", "head")
    seed_and_ingest(url)
    return url


# -- happy path and persistence ------------------------------------------------------------------------
def test_post_then_get_happy_path(workflow_db_url: str) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        resp = client.post(
            f"/api/v1/tickets/{ticket_id('NS-1001')}/analyse", json={"force_refresh": True}
        )
        assert resp.status_code == 200 and "X-Request-ID" in resp.headers
        body = resp.json()
        # Phase 5 added job_id/queued (customer workspaces run asynchronously); the synchronous
        # demo path never queues
        assert set(body) == {"run_id", "ticket_id", "status", "reused", "error", "job_id", "queued"}
        assert body["job_id"] is None and body["queued"] is False
        assert (
            body["ticket_id"] == ticket_id("NS-1001")
            and body["status"] == "COMPLETED_AWAITING_REVIEW"
        )
        assert body["reused"] is False and body["error"] is None

        run = client.get(f"/api/v1/runs/{body['run_id']}").json()
    assert run["run_id"] == body["run_id"] and run["ticket_ref"] == "NS-1001"
    for key in (
        "status",
        "issue_category",
        "classification",
        "context_summary",
        "diagnosis",
        "customer_evidence",
        "knowledge_citations",
        "resolution",
        "escalation",
        "verification",
        "retrieval",
        "diagnostics",
        "created_at",
        "started_at",
        "completed_at",
        "errors",
    ):
        assert key in run, key
    assert "tenant_id" not in run and "prompt" not in str(run).lower().replace(
        "prompt_versions", ""
    )


def test_request_body_is_optional(workflow_db_url: str) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1004")
    with client:
        resp = client.post(f"/api/v1/tickets/{ticket_id('NS-1004')}/analyse")
        assert resp.status_code == 200 and resp.json()["status"].startswith("COMPLETED")


def test_the_run_is_persisted_with_snapshot_status_and_result(workflow_db_url: str) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        started = analyse(client, "NS-1001")
    (row,) = rows(
        workflow_db_url,
        "SELECT status, issue_category, error_code, requested_by, tenant_id, ticket_id, started_at, "
        "completed_at, input_snapshot, result FROM analysis_runs WHERE id = :i",
        i=started["run_id"],
    )
    status, category, error, requested_by, tenant_id, tid, s_at, c_at, snapshot, result = row
    assert status == "COMPLETED_AWAITING_REVIEW" and category == "AUTHENTICATION" and error is None
    assert requested_by == ids.user_id("ava.agent@northstar.example")
    assert tenant_id == NS and str(tid) == ticket_id("NS-1001")
    assert s_at is not None and c_at is not None and c_at >= s_at
    # safe input snapshot: ticket, content hash, model and prompt versions - no tenant id, no key
    assert snapshot["ticket"]["ticket_ref"] == "NS-1001" and len(snapshot["ticket_hash"]) == 64
    assert snapshot["model"] == {"provider": "groq", "name": TEST_MODEL}
    assert "diagnosis" in snapshot["prompt_versions"] and "tenant_id" not in snapshot
    assert TEST_KEY not in str(snapshot) + str(result)
    parsed = AnalysisRunResult.model_validate(result)  # the stored JSON is a valid contract
    assert (
        parsed.diagnosis is not None
        and parsed.verification is not None
        and parsed.verification.passed
    )


def test_both_support_roles_may_analyse(workflow_db_url: str) -> None:
    for email in ("ava.agent@northstar.example", "noah.admin@northstar.example"):
        client, _ = scenario_client(workflow_db_url, "NS-1004")
        with client:
            body = analyse(client, "NS-1004", headers={"X-Demo-User": email})
        assert body["status"].startswith("COMPLETED")


# -- request validation ------------------------------------------------------------------------------------
@pytest.mark.parametrize("field", ["tenant_id", "role", "approved", "actor"])
def test_tenant_role_or_approval_in_the_request_body_is_rejected(
    workflow_db_url: str, field: str
) -> None:
    client, transport = scenario_client(workflow_db_url, "NS-1001")
    before = db_scalar(workflow_db_url, "SELECT count(*) FROM analysis_runs")
    with client:
        resp = client.post(
            f"/api/v1/tickets/{ticket_id('NS-1001')}/analyse",
            json={"force_refresh": True, field: "tenant_orbit"},
        )
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "tenant_orbit" not in resp.text  # submitted values are not echoed
    assert (
        transport.requests == []
        and db_scalar(workflow_db_url, "SELECT count(*) FROM analysis_runs") == before
    )


def test_unknown_or_malformed_ids(workflow_db_url: str) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        missing = client.post(f"/api/v1/tickets/{uuid.uuid4()}/analyse", json={})
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "TICKET_NOT_FOUND"
        assert client.post("/api/v1/tickets/not-a-uuid/analyse", json={}).status_code == 422
        run = client.get(f"/api/v1/runs/{uuid.uuid4()}")
        assert run.status_code == 404 and run.json()["error"]["code"] == "RUN_NOT_FOUND"
        assert client.get("/api/v1/runs/not-a-uuid").status_code == 422


# -- force_refresh -------------------------------------------------------------------------------------------
def test_force_refresh_semantics(fresh_db: str) -> None:
    client, transport = scenario_client(fresh_db, "NS-1001")
    with client:
        first = analyse(client, "NS-1001", force=False)
        calls_after_first = len(transport.requests)
        assert first["reused"] is False and calls_after_first == 3

        again = analyse(client, "NS-1001", force=False)  # identical ticket, completed run exists
        assert again["run_id"] == first["run_id"] and again["reused"] is True
        assert len(transport.requests) == calls_after_first  # no model call, no new run

        forced = analyse(client, "NS-1001", force=True)
        assert forced["run_id"] != first["run_id"] and forced["reused"] is False
        assert len(transport.requests) == 2 * calls_after_first
    assert (
        db_scalar(
            fresh_db,
            "SELECT count(*) FROM analysis_runs WHERE ticket_id = :t",
            t=ticket_id("NS-1001"),
        )
        == 2
    )


def test_a_changed_ticket_is_re_analysed_without_force(fresh_db: str) -> None:
    client, _ = scenario_client(fresh_db, "NS-1001")
    with client:
        first = analyse(client, "NS-1001", force=False)
        execute(
            fresh_db,
            "UPDATE tickets SET message = message || ' Update: still broken.' WHERE id = :t",
            t=ticket_id("NS-1001"),
        )
        second = analyse(client, "NS-1001", force=False)
    assert second["run_id"] != first["run_id"] and second["reused"] is False


def test_failed_runs_are_never_reused(fresh_db: str) -> None:
    transport = RoutedTransport(routes_for("NS-1001", classification=httpx.ReadTimeout("slow")))
    client = make_client(fresh_db, transport)
    with client:
        failed = analyse(client, "NS-1001", force=False)
        assert failed["status"] == "FAILED_RETRYABLE"
        transport.routes["classification"] = SCENARIOS["NS-1001"][
            "classification"
        ]  # provider recovers
        retried = analyse(client, "NS-1001", force=False)
    assert retried["run_id"] != failed["run_id"] and retried["status"].startswith("COMPLETED")


def test_a_running_analysis_is_returned_or_conflicts(fresh_db: str) -> None:
    run_id = uuid.uuid4()
    execute(
        fresh_db,
        "INSERT INTO analysis_runs (id, tenant_id, ticket_id, status, input_snapshot, started_at) "
        "VALUES (:i, :tenant, :t, 'RUNNING', '{}'::jsonb, now())",
        i=run_id,
        tenant=NS,
        t=ticket_id("NS-1001"),
    )
    client, transport = scenario_client(fresh_db, "NS-1001")
    with client:
        reused = analyse(client, "NS-1001", force=False)
        assert (
            reused["run_id"] == str(run_id)
            and reused["reused"] is True
            and reused["status"] == "RUNNING"
        )
        conflict = client.post(
            f"/api/v1/tickets/{ticket_id('NS-1001')}/analyse", json={"force_refresh": True}
        )
        assert (
            conflict.status_code == 409
            and conflict.json()["error"]["code"] == "ANALYSIS_IN_PROGRESS"
        )
    assert transport.requests == []  # neither request started a duplicate run


def test_a_stale_running_run_is_abandoned_and_replaced(fresh_db: str) -> None:
    stale = uuid.uuid4()
    execute(
        fresh_db,
        "INSERT INTO analysis_runs (id, tenant_id, ticket_id, status, input_snapshot, started_at, created_at) "
        "VALUES (:i, :tenant, :t, 'RUNNING', '{}'::jsonb, now() - interval '2 hours', now() - interval '2 hours')",
        i=stale,
        tenant=NS,
        t=ticket_id("NS-1001"),
    )
    client, _ = scenario_client(fresh_db, "NS-1001")
    with client:
        fresh = analyse(client, "NS-1001", force=True)
        old = get_run(client, str(stale))
    assert fresh["run_id"] != str(stale) and fresh["status"].startswith("COMPLETED")
    assert old["status"] == "FAILED_RETRYABLE" and old["error"]["code"] == "RUN_ABANDONED"
    assert old["error"]["retryable"] is True


def test_simultaneous_requests_never_start_two_runs(fresh_db: str) -> None:
    started, release = threading.Event(), threading.Event()
    classify = SCENARIOS["NS-1001"]["classification"]

    def slow_classification(body: dict[str, Any]) -> httpx.Response:
        started.set()
        assert release.wait(20), "test never released the first request"
        return classify(body)

    client, _ = scenario_client(fresh_db, "NS-1001", classification=slow_classification)
    results: dict[str, Any] = {}

    def first_request() -> None:
        results["first"] = analyse(client, "NS-1001", force=False)

    with client:
        worker = threading.Thread(target=first_request)
        worker.start()
        assert started.wait(20)  # the first run is now RUNNING and blocked inside the model call
        second = analyse(client, "NS-1001", force=False)
        third = client.post(
            f"/api/v1/tickets/{ticket_id('NS-1001')}/analyse", json={"force_refresh": True}
        )
        release.set()
        worker.join(30)
    assert second["reused"] is True and second["status"] == "RUNNING"
    assert third.status_code == 409
    assert results["first"]["run_id"] == second["run_id"] and results["first"]["status"].startswith(
        "COMPLETED"
    )
    assert (
        db_scalar(
            fresh_db,
            "SELECT count(*) FROM analysis_runs WHERE ticket_id = :t",
            t=ticket_id("NS-1001"),
        )
        == 1
    )


# -- provider failures are bounded, safe and persisted -----------------------------------------------------------
FAIL_CASES = [
    ("timeout", httpx.ReadTimeout("slow"), "FAILED_RETRYABLE", "LLM_PROVIDER_TIMEOUT", True, 3),
    (
        "rate_limit",
        error_response(429, "slow down"),
        "FAILED_RETRYABLE",
        "LLM_PROVIDER_RATE_LIMITED",
        True,
        3,
    ),
    (
        "server_error",
        error_response(503, "down"),
        "FAILED_RETRYABLE",
        "LLM_PROVIDER_ERROR",
        True,
        3,
    ),
    (
        "connection",
        httpx.ConnectError("refused"),
        "FAILED_RETRYABLE",
        "LLM_PROVIDER_ERROR",
        True,
        3,
    ),
    ("bad_key", error_response(401, "invalid key"), "FAILED_FINAL", "LLM_PROVIDER_ERROR", False, 1),
]


@pytest.mark.parametrize(
    ("name", "step", "status", "code", "retryable", "calls"),
    FAIL_CASES,
    ids=[c[0] for c in FAIL_CASES],
)
def test_provider_failure_is_bounded_safe_and_persisted(
    workflow_db_url: str, name: str, step: Any, status: str, code: str, retryable: bool, calls: int
) -> None:
    transport = RoutedTransport(routes_for("NS-1001", classification=step))
    client = make_client(workflow_db_url, transport)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert (
        body["status"] == status
        and body["error"]["code"] == code
        and body["error"]["retryable"] is retryable
    )
    assert transport.calls == {"classification": calls}  # bounded retries; later nodes never ran
    assert (
        run["status"] == status and run["error"]["code"] == code and run["completed_at"] is not None
    )
    assert run["diagnosis"] is None and run["resolution"] is None
    assert run["escalation"]["required"] is True  # a failed analysis never reads as "all clear"
    assert (
        run["errors"][-1]["code"] == code and run["errors"][-1]["node"] == "validate_and_classify"
    )
    text_ = str(run) + str(body)
    assert TEST_KEY not in text_ and "Traceback" not in text_ and "httpx" not in text_
    (row,) = rows(
        workflow_db_url,
        "SELECT status, error_code FROM analysis_runs WHERE id = :i",
        i=body["run_id"],
    )
    assert row == (status, code)


def test_malformed_output_in_diagnosis_fails_the_run_after_the_bounded_repairs(
    workflow_db_url: str,
) -> None:
    from tests.support.groq_mock import chat_completion

    transport = RoutedTransport(
        routes_for("NS-1001", diagnosis=chat_completion("this is not json"))
    )
    client = make_client(workflow_db_url, transport)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"] == "FAILED_FINAL" and body["error"]["code"] == "INVALID_AGENT_OUTPUT"
    assert transport.calls["diagnosis"] == MAX_ATTEMPTS  # the first try + the configured repairs
    assert "resolution" not in transport.calls
    # what *was* established is preserved; the invalid answer is not shown as a diagnosis
    assert run["diagnosis"] is None and run["classification"]["issue_category"] == "AUTHENTICATION"
    assert run["customer_evidence"] and run["knowledge_citations"]


def test_malformed_classification_degrades_to_unknown_and_the_run_continues(
    workflow_db_url: str,
) -> None:
    from tests.support.groq_mock import chat_completion

    transport = RoutedTransport(
        routes_for("NS-1001", classification=chat_completion('{"issue_category": "NOPE"}'))
    )
    client = make_client(workflow_db_url, transport)
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert run["status"].startswith("COMPLETED")
    assert run["classification"]["issue_category"] == "UNKNOWN"  # deterministic, not invented
    assert "classification_output_invalid" in run["classification"]["ambiguity_flags"]
    assert (
        run["classification"]["integration_key"] == "crm_sync"
    )  # still taken from the ticket record
    assert run["errors"][0]["code"] == "INVALID_AGENT_OUTPUT" and run["diagnosis"] is not None


def test_a_timeout_after_diagnosis_keeps_the_diagnosis_and_fails_retryably(
    workflow_db_url: str,
) -> None:
    transport = RoutedTransport(routes_for("NS-1001", resolution=httpx.ReadTimeout("slow")))
    client = make_client(workflow_db_url, transport)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"] == "FAILED_RETRYABLE" and run["error"]["code"] == "LLM_PROVIDER_TIMEOUT"
    assert run["diagnosis"]["status"] == "DIAGNOSED" and run["resolution"] is None
    assert run["errors"][-1]["node"] == "draft_resolution"


def test_the_total_time_budget_is_enforced_and_the_failure_is_still_persisted(
    workflow_db_url: str,
) -> None:
    now = [1000.0]

    def clock() -> float:
        now[0] += 6.0  # every look at the clock "costs" six seconds
        return now[0]

    transport = RoutedTransport(routes_for("NS-1001"))
    client = make_client(workflow_db_url, transport, analysis_max_seconds=10)
    llm = client.app.state.analysis_deps.llm_provider()  # type: ignore[attr-defined]
    llm._clock = clock
    client.app.state.analysis_deps.monotonic = clock  # type: ignore[attr-defined]
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"] == "FAILED_RETRYABLE" and body["error"]["code"] in {
        "WORKFLOW_TIMEOUT",
        "LLM_PROVIDER_TIMEOUT",
    }
    assert run["completed_at"] is not None and run["escalation"]["required"] is True
    assert len(transport.requests) < 3  # the budget stopped the workflow before all nodes ran


# -- LLM not configured ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "overrides",
    [{}, {"groq_api_key": TEST_KEY}, {"llm_model": TEST_MODEL}],
    ids=["neither", "key_only", "model_only"],
)
def test_missing_llm_configuration_is_a_clear_503_and_creates_no_run(
    workflow_db_url: str, overrides: dict[str, str]
) -> None:
    before = db_scalar(workflow_db_url, "SELECT count(*) FROM analysis_runs")
    from tests.support.rag_helpers import make_service

    app = create_app(
        make_settings(workflow_db_url, **overrides), retrieval_service=make_service(workflow_db_url)
    )
    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/tickets/{ticket_id('NS-1001')}/analyse", json={"force_refresh": True}
        )
    assert resp.status_code == 503
    error = resp.json()["error"]
    assert error["code"] == "LLM_NOT_CONFIGURED" and "unavailable" in error["message"].lower()
    assert TEST_KEY not in resp.text
    assert db_scalar(workflow_db_url, "SELECT count(*) FROM analysis_runs") == before


def test_the_app_starts_and_non_llm_endpoints_work_without_credentials(
    workflow_db_url: str,
) -> None:
    app = create_app(make_settings(workflow_db_url))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        tickets = client.get("/api/v1/tickets")
        assert tickets.status_code == 200 and len(tickets.json()["items"]) >= 4
        assert client.get(f"/api/v1/tickets/{ticket_id('NS-1001')}").status_code == 200


def test_a_missing_ticket_is_404_even_when_the_llm_is_not_configured(workflow_db_url: str) -> None:
    app = create_app(make_settings(workflow_db_url))
    with TestClient(app) as client:
        assert client.post(f"/api/v1/tickets/{uuid.uuid4()}/analyse", json={}).status_code == 404


# -- logging -------------------------------------------------------------------------------------------------------------
def test_logs_carry_correlation_fields_but_no_ticket_text_or_secrets(
    workflow_db_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        body = analyse(client, "NS-1001")
    out = capsys.readouterr()
    logs = out.out + out.err
    assert (
        body["run_id"] in logs
        and "workflow_node" in logs
        and "node_name" in logs
        and "duration_ms" in logs
    )
    assert "validate_and_classify" in logs and "finalize_analysis" in logs
    assert "We tried reconnecting the integration" not in logs  # ticket text
    assert "invalid_grant for stored refresh token" not in logs  # log/record text
    assert TEST_KEY not in logs and "Bearer" not in logs


def test_header_identity_selects_the_tenant_not_the_body(workflow_db_url: str) -> None:
    """Sanity: the same endpoint resolves tenant from the demo identity header only."""
    client, _ = scenario_client(workflow_db_url, "NS-1004")
    with client:
        ok = client.post(
            f"/api/v1/tickets/{ticket_id('NS-1004')}/analyse", json={}, headers=NS_AGENT
        )
    assert ok.status_code == 200
    _ = Session  # keep import used for type checkers
