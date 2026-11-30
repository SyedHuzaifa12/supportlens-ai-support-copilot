"""Phase 5.3/5.5/5.6: customer tickets, the persistent job queue + worker, metering and quotas.

Model replies are MOCKED at the Groq HTTP boundary (scenario fixtures) - this is not live-model
verification. Everything else (API, PostgreSQL, LangGraph, retrieval, worker) is real.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from typing import Any

import httpx  # noqa: F401
import pytest

from app.db.repositories.platform import JobQueue
from tests.support.groq_mock import error_response
from tests.support.saas import CLARIFY_ROUTES, SaasApp, new_user, scalar, sql

TRIAL = {
    "daily_analyses": 50,
    "daily_tokens": 1_000_000,
    "max_concurrent_jobs": 10,
    "max_documents": 10,
    "max_storage_bytes": 1_000_000,
    "max_members": 10,
}


def limits(**overrides: int) -> dict[str, dict[str, int]]:
    return {"trial": {**TRIAL, **overrides}}


@pytest.fixture
def make(saas_db_url: str) -> Iterator[Any]:
    apps: list[SaasApp] = []

    # the database is shared by the SaaS suites: park other tests' unfinished jobs so this test's
    # worker only sees its own
    sql(
        saas_db_url,
        "UPDATE background_jobs SET status = 'cancelled', finished_at = now() "
        "WHERE status IN ('queued', 'running')",
    )

    def factory(**kwargs: Any) -> SaasApp:
        kwargs.setdefault("plan_limits", limits())
        kwargs.setdefault("job_retry_base_seconds", 1)
        kwargs.setdefault("analysis_rate_limit_per_user_per_minute", 1000)
        kwargs.setdefault("analysis_rate_limit_per_org_per_minute", 1000)
        app = SaasApp(saas_db_url, **kwargs)
        apps.append(app)
        return app

    yield factory
    for a in apps:
        a.close()


def org_with_agent(s: SaasApp) -> tuple[str, Any, Any]:
    owner = new_user("owner")
    org = s.create_org(owner)
    agent = s.add_member(owner, org, "agent", "agent")
    return org, owner, agent


def analyse(s: SaasApp, user: Any, org: str, ticket: str, **headers: str) -> Any:
    return s.client.post(
        f"/api/v1/tickets/{ticket}/analyse",
        json={"force_refresh": False},
        headers=user.h(org, **headers),
    )


def make_runnable(url: str) -> None:
    sql(url, "UPDATE background_jobs SET run_after = now() WHERE status = 'queued'")


# ------------------------------------------------------------------ tickets (C-1)
def test_two_orgs_with_colliding_refs_are_isolated(make: Any) -> None:
    s = make()
    a, b = new_user("a"), new_user("b")
    org_a, org_b = s.create_org(a, "Org A"), s.create_org(b, "Org B")
    ta = s.create_ticket(a, org_a, ref="T-1", customer="C-1")
    tb = s.create_ticket(b, org_b, ref="T-1", customer="C-1")
    assert ta != tb
    la = s.client.get("/api/v1/tickets", headers=a.h(org_a)).json()["items"]
    customers_a = s.client.get("/api/v1/customers", headers=a.h(org_a)).json()["items"]
    assert [c["external_ref"] for c in customers_a] == ["C-1"]
    assert (
        scalar(
            s.url,
            "SELECT count(*) FROM customers WHERE external_ref = 'C-1' AND tenant_id IN (:a, :b)",
            a=org_a,
            b=org_b,
        )
        == 2
    )
    assert [t["id"] for t in la] == [ta]
    for path in (
        f"/api/v1/tickets/{tb}",
        f"/api/v1/tickets/{tb}/messages",
        f"/api/v1/tickets/{tb}/runs",
    ):
        assert s.client.get(path, headers=a.h(org_a)).status_code == 404
    assert (
        s.client.patch(
            f"/api/v1/tickets/{tb}", json={"status": "resolved"}, headers=a.h(org_a)
        ).status_code
        == 404
    )
    assert s.client.delete(f"/api/v1/tickets/{tb}", headers=a.h(org_a)).status_code == 404
    assert (
        s.client.post(
            f"/api/v1/tickets/{tb}/messages", json={"body": "x"}, headers=a.h(org_a)
        ).status_code
        == 404
    )
    cust_b = scalar(s.url, "SELECT customer_id FROM tickets WHERE id = :t", t=tb)
    stolen = s.client.post(
        "/api/v1/tickets",
        json={"customer_id": str(cust_b), "subject": "steal", "message": "steal body"},
        headers=a.h(org_a),
    )
    assert stolen.status_code == 404
    assert scalar(s.url, "SELECT status FROM tickets WHERE id = :t", t=tb) == "open"


def test_ticket_crud_and_conversation(make: Any) -> None:
    s = make()
    org, owner, agent = org_with_agent(s)
    tid = s.create_ticket(agent, org, ref="T-7")
    assert (
        s.client.post(
            "/api/v1/tickets",
            json={
                "ticket_ref": "T-7",
                "customer_external_ref": "C-1",
                "subject": "dup",
                "message": "dup body",
            },
            headers=agent.h(org),
        ).status_code
        == 409
    )
    msg = s.client.post(
        f"/api/v1/tickets/{tid}/messages",
        json={"author_type": "customer", "body": "More info"},
        headers=agent.h(org),
    )
    assert msg.status_code == 201
    msgs = s.client.get(f"/api/v1/tickets/{tid}/messages", headers=agent.h(org)).json()["messages"]
    assert [m["body"] for m in msgs] == ["More info"]
    upd = s.client.patch(
        f"/api/v1/tickets/{tid}",
        json={"status": "resolved", "priority": "high"},
        headers=agent.h(org),
    )
    assert upd.status_code == 200
    assert (
        s.client.patch(
            f"/api/v1/tickets/{tid}", json={"tenant_id": str(uuid.uuid4())}, headers=agent.h(org)
        ).status_code
        == 422
    )
    assert s.client.delete(f"/api/v1/tickets/{tid}", headers=agent.h(org)).status_code == 204
    assert scalar(s.url, "SELECT count(*) FROM ticket_messages WHERE ticket_id = :t", t=tid) == 0


def test_csv_import_is_all_or_nothing_and_bounded(make: Any) -> None:
    s = make()
    org, _owner, agent = org_with_agent(s)
    good = (
        "ticket_ref,customer_ref,customer_name,subject,message,priority\n"
        "CSV-1,ACME,Acme Ltd,Login broken,Cannot log in since Monday,high\n"
        "CSV-2,ACME,Acme Ltd,Export slow,Exports take an hour now,normal\n"
    )
    h = {**agent.h(org), "Content-Type": "text/csv"}
    ok = s.client.post("/api/v1/tickets/import", content=good.encode(), headers=h)
    assert ok.status_code == 200 and ok.json() == {
        "imported": 2,
        "customers_created": 1,
        "errors": [],
    }
    bad = (
        "ticket_ref,customer_ref,subject,message,priority\n"
        "CSV-3,ACME,Fine subject,Fine message,normal\n"
        "CSV-4,,x,y,urgent-ish\n"
    )
    res = s.client.post("/api/v1/tickets/import", content=bad.encode(), headers=h)
    assert (
        res.status_code == 200
        and res.json()["imported"] == 0
        and res.json()["errors"][0]["row"] == 3
    )
    assert (
        scalar(
            s.url,
            "SELECT count(*) FROM tickets WHERE tenant_id = :t AND ticket_ref = 'CSV-3'",
            t=org,
        )
        == 0
    )
    wrong_cols = s.client.post("/api/v1/tickets/import", content=b"foo,bar\n1,2\n", headers=h)
    assert wrong_cols.status_code == 422
    huge = s.client.post("/api/v1/tickets/import", content=b"x" * 1_000_001, headers=h)
    assert huge.status_code == 413
    viewer = s.add_member(_owner, org, "viewer", "viewer")
    assert (
        s.client.post(
            "/api/v1/tickets/import",
            content=good.encode(),
            headers={**viewer.h(org), "Content-Type": "text/csv"},
        ).status_code
        == 403
    )


# ------------------------------------------------------------------ async analysis (E-1, E-3, F-1)
def test_customer_analysis_is_queued_then_executed_by_the_worker(make: Any) -> None:
    s = make()
    org, _owner, agent = org_with_agent(s)
    tid = s.create_ticket(agent, org)
    resp = analyse(s, agent, org, tid)
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["queued"] is True and body["status"] == "QUEUED" and body["job_id"]
    assert s.transport.calls == {}  # no model call in the web request
    run = s.client.get(f"/api/v1/runs/{body['run_id']}", headers=agent.h(org)).json()
    assert run["status"] == "QUEUED"
    assert s.drain() == 1
    run = s.client.get(f"/api/v1/runs/{body['run_id']}", headers=agent.h(org)).json()
    assert run["status"].startswith("COMPLETED"), run
    job = s.client.get(f"/api/v1/jobs/{body['job_id']}", headers=agent.h(org)).json()
    assert job["status"] == "succeeded" and job["attempts"] == 1
    # E-3: persisted progress events are exactly the nodes that ran, in order
    events = s.client.get(f"/api/v1/runs/{body['run_id']}/events", headers=agent.h(org)).json()[
        "events"
    ]
    assert [e["node"] for e in events] == [n["node"] for n in run["diagnostics"]["nodes"]] + [
        "finalize_analysis"
    ]
    # F-1: usage equals what the (mocked) provider reported
    llm = run["diagnostics"]["llm"]
    rows = sql(
        s.url,
        "SELECT kind, quantity, input_tokens, output_tokens, token_source FROM usage_records "
        "WHERE run_id = :r ORDER BY kind",
        r=body["run_id"],
    )
    assert rows == [
        ("analysis", 1, None, None, "not_applicable"),
        (
            "llm_tokens",
            llm["calls"],
            llm["input_tokens"],
            llm["output_tokens"],
            "provider_reported",
        ),
    ]
    usage = s.client.get("/api/v1/organization/usage", headers=agent.h(org)).json()
    assert usage["used"]["daily_analyses"] == 1
    assert usage["used"]["daily_tokens"] == llm["input_tokens"] + llm["output_tokens"]


def test_duplicate_submissions_create_one_job(make: Any) -> None:
    s = make()
    org, _owner, agent = org_with_agent(s)
    tid = s.create_ticket(agent, org)
    first = analyse(s, agent, org, tid, **{"Idempotency-Key": "click-abc-123"})
    again = analyse(s, agent, org, tid, **{"Idempotency-Key": "click-abc-123"})
    other_click = analyse(s, agent, org, tid)
    assert first.status_code == 202
    assert again.status_code == other_click.status_code == 200
    assert {first.json()["job_id"], again.json()["job_id"], other_click.json()["job_id"]} == {
        first.json()["job_id"]
    }
    assert again.json()["reused"] is True
    results: list[Any] = []
    t2 = s.create_ticket(agent, org, ref="T-2")
    threads = [
        threading.Thread(target=lambda: results.append(analyse(s, agent, org, t2)))
        for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r.status_code for r in results) == [200, 200, 200, 200, 202]
    assert scalar(s.url, "SELECT count(*) FROM background_jobs WHERE ticket_id = :t", t=t2) == 1
    assert scalar(s.url, "SELECT count(*) FROM analysis_runs WHERE ticket_id = :t", t=t2) == 1


def test_parallel_workers_process_each_job_exactly_once(make: Any) -> None:
    s = make()
    org, _owner, agent = org_with_agent(s)
    tickets = [s.create_ticket(agent, org, ref=f"P-{i}", customer=f"PC-{i}") for i in range(4)]
    for t in tickets:
        assert analyse(s, agent, org, t).status_code == 202
    w1, w2 = s.worker("w-one"), s.worker("w-two")

    def loop(w: Any) -> None:
        while w.run_once():
            pass

    threads = [threading.Thread(target=loop, args=(w,)) for w in (w1, w2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = sql(
        s.url,
        "SELECT status, attempts FROM background_jobs WHERE tenant_id = :t AND kind = 'analysis'",
        t=org,
    )
    assert rows == [("succeeded", 1)] * 4
    # each run was executed exactly once: one attempt, one classification step
    per_run = sql(
        s.url,
        "SELECT e.run_id, count(*) FROM run_events e JOIN analysis_runs r ON r.id = e.run_id "
        "WHERE r.tenant_id = :t AND e.node = 'validate_and_classify' GROUP BY e.run_id",
        t=org,
    )
    assert sorted(n for _r, n in per_run) == [1, 1, 1, 1]
    assert s.transport.calls["classification"] == 4


def test_crashed_worker_job_is_recovered_and_completed_once(make: Any) -> None:
    s = make()
    org, _owner, agent = org_with_agent(s)
    run_id = analyse(s, agent, org, s.create_ticket(agent, org)).json()["run_id"]
    with s.app.state.session_factory() as session, session.begin():
        crashed = JobQueue(session).claim("crashed-worker")
    assert crashed is not None
    sql(s.url, "UPDATE analysis_runs SET status = 'RUNNING' WHERE id = :r", r=run_id)
    sql(
        s.url,
        "UPDATE background_jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = :j",
        j=crashed.id,
    )
    worker = s.worker()
    recovered = worker.recover()
    assert [r.status for r in recovered] == ["queued"]
    assert scalar(s.url, "SELECT status FROM analysis_runs WHERE id = :r", r=run_id) == "QUEUED"
    make_runnable(s.url)
    assert worker.run_once()
    assert sql(
        s.url, "SELECT status, attempts FROM background_jobs WHERE id = :j", j=crashed.id
    ) == [("succeeded", 2)]
    # the zombie worker can no longer complete the job it lost
    with s.app.state.session_factory() as session, session.begin():
        assert JobQueue(session).finish(crashed, "crashed-worker", "failed") is False
    assert scalar(s.url, "SELECT status FROM analysis_runs WHERE id = :r", r=run_id).startswith(
        "COMPLETED"
    )


def test_crash_after_last_attempt_marks_job_dead_and_run_abandoned(make: Any) -> None:
    s = make(analysis_job_attempt_limit=1)
    org, _owner, agent = org_with_agent(s)
    run_id = analyse(s, agent, org, s.create_ticket(agent, org)).json()["run_id"]
    with s.app.state.session_factory() as session, session.begin():
        job = JobQueue(session).claim("crashed")
    sql(s.url, "UPDATE analysis_runs SET status = 'RUNNING' WHERE id = :r", r=run_id)
    sql(
        s.url,
        "UPDATE background_jobs SET heartbeat_at = now() - interval '1 hour' WHERE id = :j",
        j=job.id,
    )
    s.worker().recover()
    assert scalar(s.url, "SELECT status FROM background_jobs WHERE id = :j", j=job.id) == "dead"
    assert sql(s.url, "SELECT status, error_code FROM analysis_runs WHERE id = :r", r=run_id) == [
        ("FAILED_RETRYABLE", "RUN_ABANDONED")
    ]


def test_provider_429_is_retried_with_backoff_then_dead(make: Any) -> None:
    routes = {**CLARIFY_ROUTES, "classification": error_response(429, headers={"retry-after": "1"})}
    s = make(
        routes=routes, analysis_job_attempt_limit=2, llm_max_retries=0, job_retry_base_seconds=60
    )
    org, _owner, agent = org_with_agent(s)
    body = analyse(s, agent, org, s.create_ticket(agent, org)).json()
    worker = s.worker()
    assert worker.run_once()
    job = sql(
        s.url,
        "SELECT status, attempts, last_error_code FROM background_jobs WHERE id = :j",
        j=body["job_id"],
    )
    assert job == [("queued", 1, "LLM_PROVIDER_RATE_LIMITED")]
    assert (
        scalar(s.url, "SELECT status FROM analysis_runs WHERE id = :r", r=body["run_id"])
        == "QUEUED"
    )
    assert (
        scalar(
            s.url, "SELECT run_after > now() FROM background_jobs WHERE id = :j", j=body["job_id"]
        )
        is True
    )
    make_runnable(s.url)
    assert worker.run_once()
    assert (
        scalar(s.url, "SELECT status FROM background_jobs WHERE id = :j", j=body["job_id"])
        == "dead"
    )
    assert sql(
        s.url, "SELECT status, error_code FROM analysis_runs WHERE id = :r", r=body["run_id"]
    ) == [("FAILED_RETRYABLE", "LLM_PROVIDER_RATE_LIMITED")]


def test_permanent_failure_is_not_retried(make: Any) -> None:
    # 401 from the provider = bad credentials: never retried, never handed to a fallback
    s = make(routes={**CLARIFY_ROUTES, "classification": error_response(401)})
    org, _owner, agent = org_with_agent(s)
    body = analyse(s, agent, org, s.create_ticket(agent, org)).json()
    assert s.worker().run_once()
    assert sql(
        s.url, "SELECT status, attempts FROM background_jobs WHERE id = :j", j=body["job_id"]
    ) == [("failed", 1)]
    assert (
        scalar(s.url, "SELECT status FROM analysis_runs WHERE id = :r", r=body["run_id"])
        == "FAILED_FINAL"
    )


def test_cancelling_a_queued_job_and_a_running_one(make: Any) -> None:
    holder: dict[str, str] = {}

    def classify_then_cancel(req: dict[str, Any]) -> httpx.Response:
        sql(
            holder["url"],
            "UPDATE background_jobs SET cancel_requested_at = now() WHERE id = :j",
            j=holder["job"],
        )
        return CLARIFY_ROUTES["classification"](req)  # type: ignore[operator]

    s = make(routes={**CLARIFY_ROUTES, "classification": classify_then_cancel})
    holder["url"] = s.url
    org, _owner, agent = org_with_agent(s)
    queued = analyse(s, agent, org, s.create_ticket(agent, org, ref="Q-1")).json()
    cancelled = s.client.post(f"/api/v1/jobs/{queued['job_id']}/cancel", headers=agent.h(org))
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    assert sql(
        s.url, "SELECT status, error_code FROM analysis_runs WHERE id = :r", r=queued["run_id"]
    ) == [("FAILED_FINAL", "RUN_CANCELLED")]
    assert (
        s.client.post(f"/api/v1/jobs/{queued['job_id']}/cancel", headers=agent.h(org)).status_code
        == 409
    )
    running = analyse(s, agent, org, s.create_ticket(agent, org, ref="Q-2")).json()
    holder["job"] = running["job_id"]
    assert s.worker().run_once()
    assert s.transport.calls == {"classification": 1}  # stopped at the next node boundary
    assert (
        scalar(s.url, "SELECT status FROM background_jobs WHERE id = :j", j=running["job_id"])
        == "cancelled"
    )
    assert (
        scalar(s.url, "SELECT error_code FROM analysis_runs WHERE id = :r", r=running["run_id"])
        == "RUN_CANCELLED"
    )


def test_revoked_membership_stops_a_queued_job_before_any_model_call(make: Any) -> None:
    s = make()
    org, owner, agent = org_with_agent(s)
    body = analyse(s, agent, org, s.create_ticket(agent, org)).json()
    mid = next(
        m["membership_id"]
        for m in s.client.get("/api/v1/organization/members", headers=owner.h(org)).json()[
            "members"
        ]
        if m["email"] == agent.email
    )
    s.client.delete(f"/api/v1/organization/members/{mid}", headers=owner.h(org))
    assert s.worker().run_once()
    assert s.transport.calls == {}
    assert sql(
        s.url, "SELECT status, last_error_code FROM background_jobs WHERE id = :j", j=body["job_id"]
    ) == [("failed", "AUTHORIZATION_REVOKED")]
    assert (
        scalar(s.url, "SELECT status FROM analysis_runs WHERE id = :r", r=body["run_id"])
        == "FAILED_FINAL"
    )


def test_jobs_runs_and_events_are_invisible_to_other_orgs_and_viewers_cannot_start(
    make: Any,
) -> None:
    s = make()
    org, owner, agent = org_with_agent(s)
    body = analyse(s, agent, org, s.create_ticket(agent, org)).json()
    intruder = new_user("intruder")
    other = s.create_org(intruder)
    for path in (
        f"/api/v1/jobs/{body['job_id']}",
        f"/api/v1/runs/{body['run_id']}",
        f"/api/v1/runs/{body['run_id']}/events",
        f"/api/v1/runs/{body['run_id']}/audit",
    ):
        assert s.client.get(path, headers=intruder.h(other)).status_code == 404, path
    assert (
        s.client.post(
            f"/api/v1/jobs/{body['job_id']}/cancel", headers=intruder.h(other)
        ).status_code
        == 404
    )
    assert s.client.get("/api/v1/jobs", headers=intruder.h(other)).json()["items"] == []
    viewer = s.add_member(owner, org, "viewer", "viewer")
    assert analyse(s, viewer, org, s.create_ticket(agent, org, ref="V-1")).status_code == 403
    assert (
        s.client.post(f"/api/v1/jobs/{body['job_id']}/cancel", headers=viewer.h(org)).status_code
        == 403
    )


# ------------------------------------------------------------------ quotas (E-2)
def test_daily_analysis_quota_is_enforced_server_side(make: Any) -> None:
    s = make(plan_limits=limits(daily_analyses=1))
    org, _owner, agent = org_with_agent(s)
    assert analyse(s, agent, org, s.create_ticket(agent, org, ref="A")).status_code == 202
    resp = analyse(s, agent, org, s.create_ticket(agent, org, ref="B"))
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "QUOTA_EXCEEDED"
    assert int(resp.headers["Retry-After"]) > 0
    assert scalar(s.url, "SELECT count(*) FROM analysis_runs WHERE tenant_id = :t", t=org) == 1


def test_quota_boundary_race_admits_exactly_one(make: Any) -> None:
    s = make(plan_limits=limits(daily_analyses=1))
    org, _owner, agent = org_with_agent(s)
    tickets = [s.create_ticket(agent, org, ref=f"R-{i}", customer=f"RC-{i}") for i in range(4)]
    results: list[int] = []
    threads = [
        threading.Thread(target=lambda t=t: results.append(analyse(s, agent, org, t).status_code))
        for t in tickets
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == [202, 429, 429, 429]


def test_token_budget_refuses_enqueue_and_stops_before_the_next_call(make: Any) -> None:
    s = make(plan_limits=limits(daily_tokens=200))
    org, _owner, agent = org_with_agent(s)
    body = analyse(s, agent, org, s.create_ticket(agent, org)).json()
    assert s.worker().run_once()
    # each mocked call reports 120 + 60 tokens: after two calls (360) the third is refused unsent
    assert sum(s.transport.calls.values()) == 2
    assert sql(
        s.url, "SELECT status, error_code FROM analysis_runs WHERE id = :r", r=body["run_id"]
    ) == [("FAILED_FINAL", "QUOTA_EXCEEDED")]
    again = analyse(s, agent, org, s.create_ticket(agent, org, ref="T-2"))
    assert again.status_code == 429 and again.json()["error"]["code"] == "QUOTA_EXCEEDED"


def test_global_emergency_budget_blocks_new_analyses(make: Any) -> None:
    s = make(llm_global_daily_token_budget=1)
    org, _owner, agent = org_with_agent(s)
    sql(
        s.url,
        "INSERT INTO usage_records (id, tenant_id, kind, quantity, input_tokens, output_tokens, "
        "token_source) VALUES (gen_random_uuid(), :t, 'llm_tokens', 1, 5, 5, 'provider_reported')",
        t=org,
    )
    resp = analyse(s, agent, org, s.create_ticket(agent, org))
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "PROVIDER_BUDGET_EXHAUSTED"


def test_usage_records_are_append_only(make: Any) -> None:
    s = make()
    org, _owner, _agent = org_with_agent(s)
    sql(
        s.url,
        "INSERT INTO usage_records (id, tenant_id, kind, quantity, token_source) "
        "VALUES (gen_random_uuid(), :t, 'analysis', 1, 'not_applicable')",
        t=org,
    )
    for stmt in (
        "UPDATE usage_records SET quantity = 0 WHERE tenant_id = :t",
        "DELETE FROM usage_records WHERE tenant_id = :t",
    ):
        with pytest.raises(Exception, match="append-only"):
            sql(s.url, stmt, t=org)


def test_kill_switch_disables_customer_analyses(make: Any) -> None:
    s = make(saas_analysis_enabled=False)
    org, _owner, agent = org_with_agent(s)
    resp = analyse(s, agent, org, s.create_ticket(agent, org))
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "ANALYSIS_DISABLED"


# ------------------------------------------------------------------ approval in a workspace (E-4)
def test_customer_members_review_proposed_actions_with_role_and_tenant_checks(make: Any) -> None:
    s = make()
    org, owner, agent = org_with_agent(s)
    viewer = s.add_member(owner, org, "viewer", "viewer")
    tid = s.create_ticket(agent, org)
    run_id = analyse(s, agent, org, tid).json()["run_id"]
    assert s.drain() == 1
    actions = s.client.get(f"/api/v1/runs/{run_id}/actions", headers=agent.h(org)).json()["actions"]
    assert len(actions) == 1 and actions[0]["action_type"] == "create_escalation"
    action_id = actions[0]["action_id"]
    path = f"/api/v1/runs/{run_id}/actions/{action_id}/decision"
    body = {
        "decision": "approve",
        "reason": "Escalating for follow-up",
        "idempotency_key": "approve-ws-0001",
    }
    assert s.client.post(path, json=body, headers=viewer.h(org)).status_code == 403
    intruder = new_user("intruder")
    assert (
        s.client.post(path, json=body, headers=intruder.h(s.create_org(intruder))).status_code
        == 404
    )
    decided = s.client.post(path, json=body, headers=agent.h(org))
    assert decided.status_code == 200, decided.text
    assert decided.json()["action"]["approval_status"] == "executed"
    assert scalar(s.url, "SELECT status FROM tickets WHERE id = :t", t=tid) == "escalated"
    actor = scalar(s.url, "SELECT id FROM user_accounts WHERE auth_subject = :s", s=agent.sub)
    approved_by = scalar(
        s.url,
        "SELECT actor_user_id FROM audit_events WHERE analysis_run_id = :r "
        "AND event_type = 'action.approved'",
        r=run_id,
    )
    assert approved_by == actor


def test_per_user_analysis_rate_limit_with_the_shared_postgres_limiter(make: Any) -> None:
    """RATE_LIMIT_BACKEND=postgres: counters live in rate_limit_counters (shared by instances)."""
    s = make(rate_limit_backend="postgres", analysis_rate_limit_per_user_per_minute=1)
    org, _owner, agent = org_with_agent(s)
    first = analyse(s, agent, org, s.create_ticket(agent, org, ref="RL-1", customer="RL-C1"))
    second = analyse(s, agent, org, s.create_ticket(agent, org, ref="RL-2", customer="RL-C2"))
    assert first.status_code == 202
    assert second.status_code == 429 and second.json()["error"]["code"] == "RATE_LIMITED"
    assert int(second.headers["Retry-After"]) >= 1
    assert (
        scalar(s.url, "SELECT count(*) FROM rate_limit_counters WHERE bucket_key LIKE 'an-user:%'")
        >= 1
    )
    assert scalar(s.url, "SELECT count(*) FROM analysis_runs WHERE tenant_id = :t", t=org) == 1
