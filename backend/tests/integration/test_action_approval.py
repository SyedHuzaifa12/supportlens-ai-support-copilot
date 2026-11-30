"""Proposed actions, human approval, simulated execution, idempotency and audit.

Real PostgreSQL / repositories / Day 2 retrieval / LangGraph / Groq SDK; only the Groq HTTP replies
are mocked (mocked-provider tests). One private database per module, because approving an action
changes (synthetic) customer state.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.core.exceptions import AuditWriteError
from app.services.audit_service import AuditEventType, AuditService
from tests.conftest import ADMIN_URL, run_alembic, temporary_database
from tests.support.action_helpers import (  # noqa: E402 - grouped with the shared helpers
    APPROVE,
    NS_ADMIN,
    ORBIT_ADMIN,
    REJECT,
    audit_types,
    decide,
    key,
    propose,
    retry_events,
    scalar,
    sql,
    status_of,
)
from tests.support.groq_mock import RoutedTransport
from tests.support.rag_helpers import seed_and_ingest
from tests.support.workflow_helpers import (
    NOW,
    NS_AGENT,
    ORBIT_AGENT,
    analyse,
    make_client,
    scenario_client,
)


# -- fixtures and helpers ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def adb(admin_available: bool) -> Iterator[str]:
    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        report = seed_and_ingest(url)
        assert not report.failed
        yield url


@pytest.fixture(scope="module")
def client(adb: str) -> Iterator[TestClient]:
    c = make_client(adb, RoutedTransport({}))  # decisions never call the model
    yield c
    c.__exit__(None, None, None)


@pytest.fixture(autouse=True)
def _reset_simulated_effects(adb: str) -> Iterator[None]:
    """Approved simulations append ``retry_scheduled`` events to the connector's history, which
    (correctly) show up as recent events in the next analysis and would crowd the original 429
    records out of its 10-event context window. Every test starts from the seeded state."""
    yield
    sql(adb, "DELETE FROM sync_events WHERE event_type = 'retry_scheduled'")
    sql(adb, "UPDATE tickets SET status = 'open' WHERE ticket_ref = 'NS-1004'")


# -- persistence of proposals ---------------------------------------------------------------------------
def test_analysis_persists_a_pending_verified_proposal_with_audit(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    assert action["action_type"] == "schedule_sync_retry" and action["risk_level"] == "low"
    assert action["approval_status"] == "pending" and action["requires_human_approval"] is True
    assert action["decision"] is None and action["executed_at"] is None
    assert action["verification"]["disposition"] in {"VERIFIED", "DOWNGRADED"}
    assert set(action["parameters"]) == {"customer_id", "integration_id", "reason"}
    assert audit_types(adb, action["action_id"]) == [
        "action.proposed",
        "action.approval_requested",
    ]
    run_events = [
        r[0]
        for r in sql(
            adb,
            "SELECT event_type FROM audit_events WHERE analysis_run_id = :r AND action_id IS NULL",
            r=run_id,
        )
    ]
    assert run_events == ["analysis.verification_completed"]
    # nothing executed at proposal time
    assert retry_events(adb, action["action_id"]) == 0
    run = client.get(f"/api/v1/runs/{run_id}", headers=NS_AGENT).json()
    assert [a["action_id"] for a in run["proposed_actions"]] == [action["action_id"]]
    trail = client.get(f"/api/v1/runs/{run_id}/audit", headers=NS_AGENT).json()
    assert trail["run_id"] == run_id and len(trail["events"]) == 3


def test_a_run_without_a_proposal_has_no_action_row(adb: str) -> None:
    c, _ = scenario_client(adb, "NS-1003")
    with c:
        body = analyse(c, "NS-1003")
        assert c.get(f"/api/v1/runs/{body['run_id']}/actions").json()["actions"] == []


def test_proposal_persistence_is_idempotent_for_the_same_run(adb: str) -> None:
    from app.schemas.analysis import AnalysisRunResult
    from app.services.action_proposals import persist_run_outcome

    run_id, _ = propose(adb, "NS-1002")
    engine = create_engine(adb)
    try:
        row = sql(
            adb, "SELECT result, tenant_id, requested_by FROM analysis_runs WHERE id = :r", r=run_id
        )[0]
        from sqlalchemy.orm import Session

        with Session(engine) as session, session.begin():
            again = persist_run_outcome(
                session,
                tenant_id=row[1],
                run_id=uuid.UUID(run_id),
                actor_id=row[2],
                result=AnalysisRunResult.model_validate(row[0]),
            )
            assert again is not None
    finally:
        engine.dispose()
    assert (
        scalar(adb, "SELECT count(*) FROM proposed_actions WHERE analysis_run_id = :r", r=run_id)
        == 1
    )


# -- approval executes exactly once --------------------------------------------------------------------
def test_approval_executes_the_simulator_once_and_audits_every_step(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    before = scalar(adb, "SELECT count(*) FROM sync_events")
    resp = decide(client, run_id, aid, APPROVE)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["idempotent_replay"] is False
    view = body["action"]
    assert view["approval_status"] == "executed" and view["decision"] == "approve"
    assert view["decided_by"] and view["decided_at"] and view["executed_at"]
    result = view["execution_result"]
    assert result["simulated"] is True and result["external_calls"] == 0
    assert result["effect"] == "retry_scheduled" and result["sync_event_id"]
    assert (
        retry_events(adb, aid) == 1
        and scalar(adb, "SELECT count(*) FROM sync_events") == before + 1
    )
    assert audit_types(adb, aid) == [
        "action.proposed",
        "action.approval_requested",
        "action.approved",
        "action.execution_started",
        "action.execution_succeeded",
    ]
    # the audit payload carries a key fingerprint, never the key itself
    payloads = sql(adb, "SELECT event_payload::text FROM audit_events WHERE action_id = :a", a=aid)
    assert all("key-" not in p[0] for p in payloads)


def test_the_simulated_event_is_a_pending_local_record(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    decide(client, run_id, action["action_id"], APPROVE)
    row = sql(
        adb,
        "SELECT outcome, message, metadata ->> 'simulated', metadata ->> 'approved_by' "
        "FROM sync_events WHERE metadata ->> 'action_id' = :a",
        a=action["action_id"],
    )[0]
    assert row[0] == "pending" and "no external system" in row[1] and row[2] == "true" and row[3]


def test_header_idempotency_key_is_accepted(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    resp = decide(client, run_id, action["action_id"], APPROVE, key_in_header=True)
    assert resp.status_code == 200 and resp.json()["action"]["approval_status"] == "executed"


# -- rejection --------------------------------------------------------------------------------------------
def test_rejection_records_the_decision_and_never_executes(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    resp = decide(client, run_id, aid, REJECT, reason="Customer fixed it themselves.")
    assert resp.status_code == 200
    view = resp.json()["action"]
    assert view["approval_status"] == "rejected" and view["decision"] == "reject"
    assert view["executed_at"] is None and view["execution_result"] is None
    assert view["decision_reason"] == "Customer fixed it themselves."
    assert retry_events(adb, aid) == 0
    assert audit_types(adb, aid)[-1] == "action.rejected"
    # a rejected action can never be approved afterwards
    again = decide(client, run_id, aid, APPROVE)
    assert again.status_code == 409 and again.json()["error"]["code"] == "ACTION_ALREADY_PROCESSED"
    assert retry_events(adb, aid) == 0 and status_of(adb, aid) == "rejected"


def test_a_reviewer_reason_is_masked_before_it_is_stored(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    reason = "Rejected: customer pasted Bearer abcdef0123456789abcdef and mail jane@example.com"
    resp = decide(client, run_id, action["action_id"], REJECT, reason=reason)
    stored = resp.json()["action"]["decision_reason"]
    assert "abcdef0123456789abcdef" not in stored and "jane@example.com" not in stored
    audit = sql(
        adb,
        "SELECT event_payload::text FROM audit_events WHERE action_id = :a",
        a=action["action_id"],
    )
    assert all(
        "abcdef0123456789abcdef" not in p[0] and "jane@example.com" not in p[0] for p in audit
    )


# -- idempotency ------------------------------------------------------------------------------------------
def test_repeating_the_same_request_replays_the_result_without_a_second_effect(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid, k = action["action_id"], key()
    first = decide(client, run_id, aid, APPROVE, idempotency_key=k)
    second = decide(client, run_id, aid, APPROVE, idempotency_key=k)
    assert first.status_code == second.status_code == 200
    assert first.json()["idempotent_replay"] is False and second.json()["idempotent_replay"] is True
    assert first.json()["action"] == second.json()["action"]
    assert retry_events(adb, aid) == 1
    assert "action.duplicate_request" in audit_types(adb, aid)
    assert audit_types(adb, aid).count("action.execution_succeeded") == 1


def test_a_different_key_for_an_already_executed_action_is_a_safe_conflict(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    assert decide(client, run_id, aid, APPROVE).status_code == 200
    second = decide(client, run_id, aid, APPROVE)  # fresh key
    assert (
        second.status_code == 409 and second.json()["error"]["code"] == "ACTION_ALREADY_PROCESSED"
    )
    assert retry_events(adb, aid) == 1 and status_of(adb, aid) == "executed"


def test_conflicting_decisions_never_flip_an_outcome(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid, k = action["action_id"], key()
    assert decide(client, run_id, aid, APPROVE, idempotency_key=k).status_code == 200
    same_key = decide(client, run_id, aid, REJECT, idempotency_key=k)
    assert (
        same_key.status_code == 409
        and same_key.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"
    )
    other_key = decide(client, run_id, aid, REJECT)
    assert (
        other_key.status_code == 409
        and other_key.json()["error"]["code"] == "ACTION_ALREADY_PROCESSED"
    )
    assert status_of(adb, aid) == "executed" and retry_events(adb, aid) == 1
    assert "action.decision_conflict" in audit_types(adb, aid)


def test_concurrent_approvals_with_different_keys_execute_exactly_once(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    barrier = threading.Barrier(6)

    def attempt(_: int) -> Any:
        barrier.wait(10)
        return decide(client, run_id, aid, APPROVE)

    with ThreadPoolExecutor(6) as pool:
        responses = list(pool.map(attempt, range(6)))
    codes = sorted(r.status_code for r in responses)
    assert codes == [200, 409, 409, 409, 409, 409], codes
    assert {r.json()["error"]["code"] for r in responses if r.status_code == 409} == {
        "ACTION_ALREADY_PROCESSED"
    }
    assert retry_events(adb, aid) == 1 and status_of(adb, aid) == "executed"
    assert audit_types(adb, aid).count("action.execution_succeeded") == 1


def test_concurrent_requests_with_the_same_key_yield_one_effect_and_replays(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid, k = action["action_id"], key()
    barrier = threading.Barrier(5)

    def attempt(_: int) -> Any:
        barrier.wait(10)
        return decide(client, run_id, aid, APPROVE, idempotency_key=k)

    with ThreadPoolExecutor(5) as pool:
        responses = list(pool.map(attempt, range(5)))
    assert all(r.status_code == 200 for r in responses)
    assert sorted(r.json()["idempotent_replay"] for r in responses) == [
        False,
        True,
        True,
        True,
        True,
    ]
    assert retry_events(adb, aid) == 1


def test_simultaneous_approve_and_reject_have_exactly_one_winner(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    barrier = threading.Barrier(2)

    def attempt(decision: str) -> Any:
        barrier.wait(10)
        return decide(client, run_id, aid, decision)

    with ThreadPoolExecutor(2) as pool:
        approve, reject = list(pool.map(attempt, [APPROVE, REJECT]))
    assert sorted([approve.status_code, reject.status_code]) == [200, 409]
    final = status_of(adb, aid)
    assert final in {"executed", "rejected"}
    assert retry_events(adb, aid) == (1 if final == "executed" else 0)


# -- request validation: nothing trusted from the body ------------------------------------------------------
@pytest.mark.parametrize(
    "extra",
    [
        {"tenant_id": str(uuid.uuid4())},
        {"role": "support_admin"},
        {"approved": True},
        {"executed": True},
        {"actor_user_id": str(uuid.uuid4())},
        {"action_type": "delete_everything"},
    ],
)
def test_forbidden_body_fields_are_rejected_without_a_state_change(
    adb: str, client: TestClient, extra: dict[str, Any]
) -> None:
    run_id, action = propose(adb, "NS-1002")
    resp = decide(client, run_id, action["action_id"], APPROVE, extra=extra)
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "VALIDATION_ERROR"
    assert status_of(adb, action["action_id"]) == "pending"


@pytest.mark.parametrize(
    "bad_key", ["short", "has spaces in it", "semi;colon-key-1234", "x" * 101, "drop'table--123"]
)
def test_malformed_idempotency_keys_are_rejected(
    adb: str, client: TestClient, bad_key: str
) -> None:
    run_id, action = propose(adb, "NS-1002")
    resp = decide(client, run_id, action["action_id"], APPROVE, idempotency_key=bad_key)
    assert resp.status_code == 422 and status_of(adb, action["action_id"]) == "pending"


def test_a_missing_or_mismatched_key_is_rejected(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    url = f"/api/v1/runs/{run_id}/actions/{action['action_id']}/decision"
    missing = client.post(
        url, json={"decision": "approve", "reason": "Looks right to me"}, headers=NS_AGENT
    )
    assert missing.status_code == 422
    mismatch = client.post(
        url,
        json={
            "decision": "approve",
            "reason": "Looks right to me",
            "idempotency_key": "key-aaaaaaaa",
        },
        headers={**NS_AGENT, "Idempotency-Key": "key-bbbbbbbb"},
    )
    assert mismatch.status_code == 422 and status_of(adb, action["action_id"]) == "pending"


@pytest.mark.parametrize(
    "body", [{"decision": "maybe"}, {"decision": "approve", "reason": "no"}, {}]
)
def test_invalid_decisions_or_reasons_are_rejected(
    adb: str, client: TestClient, body: dict[str, Any]
) -> None:
    run_id, action = propose(adb, "NS-1002")
    resp = client.post(
        f"/api/v1/runs/{run_id}/actions/{action['action_id']}/decision",
        json={**body, "idempotency_key": key()},
        headers=NS_AGENT,
    )
    assert resp.status_code == 422


# -- tenant isolation and roles -----------------------------------------------------------------------------
def test_other_tenants_cannot_see_or_decide_an_action(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    for headers in (ORBIT_AGENT, ORBIT_ADMIN):
        resp = decide(client, run_id, aid, APPROVE, headers=headers)
        assert resp.status_code == 404 and resp.json()["error"]["code"] == "RUN_NOT_FOUND"
        assert client.get(f"/api/v1/runs/{run_id}/actions", headers=headers).status_code == 404
        assert client.get(f"/api/v1/runs/{run_id}/audit", headers=headers).status_code == 404
    assert status_of(adb, aid) == "pending" and retry_events(adb, aid) == 0


def test_unknown_action_or_an_action_of_another_run_is_404(adb: str, client: TestClient) -> None:
    run_a, action_a = propose(adb, "NS-1002")
    run_b, _ = propose(adb, "NS-1002")
    wrong_run = decide(client, run_b, action_a["action_id"], APPROVE)
    assert wrong_run.status_code == 404 and wrong_run.json()["error"]["code"] == "ACTION_NOT_FOUND"
    unknown = decide(client, run_a, str(uuid.uuid4()), APPROVE)
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "ACTION_NOT_FOUND"
    assert status_of(adb, action_a["action_id"]) == "pending"


def test_high_risk_actions_need_an_admin_but_anyone_may_reject(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    sql(adb, "UPDATE proposed_actions SET risk_level = 'high' WHERE id = :a", a=aid)
    denied = decide(client, run_id, aid, APPROVE, headers=NS_AGENT)
    assert denied.status_code == 403 and denied.json()["error"]["code"] == "FORBIDDEN"
    assert status_of(adb, aid) == "pending" and retry_events(adb, aid) == 0
    assert "action.approval_blocked" in audit_types(adb, aid)
    approved = decide(client, run_id, aid, APPROVE, headers=NS_ADMIN)
    assert (
        approved.status_code == 200 and approved.json()["action"]["approval_status"] == "executed"
    )
    # rejection of a high-risk action is open to an agent
    run2, action2 = propose(adb, "NS-1002")
    sql(
        adb, "UPDATE proposed_actions SET risk_level = 'high' WHERE id = :a", a=action2["action_id"]
    )
    rejected = decide(client, run2, action2["action_id"], REJECT, headers=NS_AGENT)
    assert (
        rejected.status_code == 200 and rejected.json()["action"]["approval_status"] == "rejected"
    )


def test_an_inactive_user_cannot_decide(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    sql(adb, "UPDATE demo_users SET is_active = false WHERE email = 'ava.agent@northstar.example'")
    try:
        resp = decide(client, run_id, action["action_id"], APPROVE, headers=NS_AGENT)
        assert resp.status_code == 401
    finally:
        sql(
            adb,
            "UPDATE demo_users SET is_active = true WHERE email = 'ava.agent@northstar.example'",
        )
    assert status_of(adb, action["action_id"]) == "pending"


# -- server-side gates -----------------------------------------------------------------------------------
def test_an_action_that_did_not_pass_verification_cannot_be_approved(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    sql(
        adb,
        'UPDATE proposed_actions SET verification = \'{"disposition": "WITHHELD"}\' WHERE id = :a',
        a=aid,
    )
    resp = decide(client, run_id, aid, APPROVE)
    assert (
        resp.status_code == 409 and resp.json()["error"]["code"] == "EVIDENCE_VERIFICATION_FAILED"
    )
    sql(adb, "UPDATE proposed_actions SET verification = NULL WHERE id = :a", a=aid)
    assert decide(client, run_id, aid, APPROVE).status_code == 409
    assert status_of(adb, aid) == "pending" and retry_events(adb, aid) == 0


def test_a_run_that_is_not_in_a_reviewable_state_blocks_decisions(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    sql(adb, "UPDATE analysis_runs SET status = 'FAILED_RETRYABLE' WHERE id = :r", r=run_id)
    resp = decide(client, run_id, action["action_id"], APPROVE)
    assert resp.status_code == 409 and resp.json()["error"]["code"] == "RUN_NOT_REVIEWABLE"
    assert status_of(adb, action["action_id"]) == "pending"


def test_an_action_type_off_the_allowlist_cannot_be_stored_or_approved(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    with pytest.raises(IntegrityError):  # the database allowlist (defence in depth)
        sql(
            adb,
            "UPDATE proposed_actions SET action_type = 'issue_refund' WHERE id = :a",
            a=action["action_id"],
        )
    sql(
        adb,
        'UPDATE proposed_actions SET parameters = parameters || \'{"tenant_id": "x"}\'::jsonb WHERE id = :a',
        a=action["action_id"],
    )
    resp = decide(client, run_id, action["action_id"], APPROVE)  # tampered parameters
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "ACTION_NOT_ALLOWED"
    assert (
        status_of(adb, action["action_id"]) == "pending"
        and retry_events(adb, action["action_id"]) == 0
    )


# -- preconditions are re-checked against *current* state -------------------------------------------------
def _integration_id(action: dict[str, Any]) -> str:
    return str(action["parameters"]["integration_id"])


def test_expired_authentication_blocks_a_retry_even_after_it_was_proposed(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    iid = _integration_id(action)
    original = scalar(adb, "SELECT status FROM integrations WHERE id = :i", i=iid)
    sql(adb, "UPDATE integrations SET status = 'auth_expired' WHERE id = :i", i=iid)
    try:
        resp = decide(client, run_id, action["action_id"], APPROVE)
    finally:
        sql(adb, "UPDATE integrations SET status = :s WHERE id = :i", s=original, i=iid)
    assert resp.status_code == 409 and resp.json()["error"]["code"] == "ACTION_PRECONDITION_FAILED"
    assert "reauthorise" in resp.json()["error"]["message"]
    aid = action["action_id"]
    assert status_of(adb, aid) == "pending" and retry_events(adb, aid) == 0
    assert audit_types(adb, aid)[-1] == "action.approval_blocked"
    assert scalar(adb, "SELECT decision FROM proposed_actions WHERE id = :a", a=aid) is None
    # once the credential is healthy again the same action can be approved
    assert decide(client, run_id, aid, APPROVE).status_code == 200


def test_an_open_rate_limit_cooldown_blocks_a_retry(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid, iid = action["action_id"], _integration_id(action)
    cust = action["parameters"]["customer_id"]
    tenant = scalar(adb, "SELECT tenant_id FROM integrations WHERE id = :i", i=iid)
    event_id = uuid.uuid4()
    sql(
        adb,
        "INSERT INTO sync_events (id, tenant_id, customer_id, integration_id, event_type, outcome, "
        "error_code, message, occurred_at, metadata) VALUES (:e, :t, :c, :i, 'sync_attempt', 'failure', "
        "'http_429', 'rate limited', :now, '{\"retry_after_seconds\": 100000}'::jsonb)",
        e=event_id,
        t=tenant,
        c=cust,
        i=iid,
        now=NOW,
    )
    try:
        resp = decide(client, run_id, aid, APPROVE)
    finally:
        sql(adb, "DELETE FROM sync_events WHERE id = :e", e=event_id)
    assert resp.status_code == 409 and resp.json()["error"]["code"] == "ACTION_PRECONDITION_FAILED"
    assert "cooldown" in resp.json()["error"]["message"]
    assert status_of(adb, aid) == "pending" and retry_events(adb, aid) == 0


# -- escalation simulator ---------------------------------------------------------------------------------
def test_escalation_marks_the_ticket_escalated_once(adb: str, client: TestClient) -> None:
    ticket = scalar(adb, "SELECT id FROM tickets WHERE ticket_ref = 'NS-1004'")
    sql(adb, "UPDATE tickets SET status = 'open' WHERE id = :t", t=ticket)
    run_id, action = propose(adb, "NS-1004")
    assert action["action_type"] == "create_escalation"
    aid = action["action_id"]
    first = decide(client, run_id, aid, APPROVE)
    result = first.json()["action"]["execution_result"]
    assert result["effect"] == "escalated" and result["escalation_reference"].startswith("ESC-")
    assert scalar(adb, "SELECT status FROM tickets WHERE id = :t", t=ticket) == "escalated"
    # a second logical action for the same ticket is a no-op, not a second escalation
    run2, action2 = propose(adb, "NS-1004")
    second = decide(client, run2, action2["action_id"], APPROVE)
    assert second.json()["action"]["execution_result"]["effect"] == "already_escalated"
    assert scalar(adb, "SELECT status FROM tickets WHERE id = :t", t=ticket) == "escalated"
    sql(adb, "UPDATE tickets SET status = 'open' WHERE id = :t", t=ticket)


def test_a_failed_simulation_is_a_durable_failed_state_and_is_not_rerun(
    adb: str, client: TestClient
) -> None:
    ticket = scalar(adb, "SELECT id FROM tickets WHERE ticket_ref = 'NS-1004'")
    run_id, action = propose(adb, "NS-1004")
    aid, k = action["action_id"], key()
    sql(
        adb, "UPDATE tickets SET status = 'resolved' WHERE id = :t", t=ticket
    )  # cannot be escalated
    try:
        resp = decide(client, run_id, aid, APPROVE, idempotency_key=k)
        assert resp.status_code == 200
        view = resp.json()["action"]
        assert view["approval_status"] == "failed" and view["executed_at"]
        assert (
            view["execution_result"]["external_calls"] == 0
            and "resolved" in view["execution_result"]["error"]
        )
        assert audit_types(adb, aid)[-1] == "action.execution_failed"
        # the ticket becomes escalatable again; the failed action still must not be re-run
        sql(adb, "UPDATE tickets SET status = 'open' WHERE id = :t", t=ticket)
        replay = decide(client, run_id, aid, APPROVE, idempotency_key=k)
        assert replay.status_code == 200 and replay.json()["idempotent_replay"] is True
        other = decide(client, run_id, aid, APPROVE)
        assert other.status_code == 409
        assert scalar(adb, "SELECT status FROM tickets WHERE id = :t", t=ticket) == "open"
    finally:
        sql(adb, "UPDATE tickets SET status = 'open' WHERE id = :t", t=ticket)


def test_an_unexpected_simulator_crash_undoes_its_partial_effect(
    adb: str, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.services.action_service as module

    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    real = module.simulate

    def crashing(session: Any, **kwargs: Any) -> Any:
        real(session, **kwargs)  # the effect is written...
        raise RuntimeError("boom with secret=hunter2")  # ...then the simulator crashes

    monkeypatch.setattr(module, "simulate", crashing)
    resp = decide(client, run_id, aid, APPROVE)
    assert resp.status_code == 200
    view = resp.json()["action"]
    assert view["approval_status"] == "failed"
    assert "hunter2" not in str(view) and "boom" not in str(view)  # internals are not exposed
    assert retry_events(adb, aid) == 0  # the savepoint undid the partial effect
    assert audit_types(adb, aid)[-1] == "action.execution_failed"


# -- audit ---------------------------------------------------------------------------------------------------
def test_when_the_audit_cannot_be_written_nothing_is_executed(
    adb: str, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    real = AuditService.append

    def failing(self: AuditService, event_type: AuditEventType, **kwargs: Any) -> Any:
        if event_type is AuditEventType.EXECUTION_STARTED:
            raise AuditWriteError()
        return real(self, event_type, **kwargs)

    monkeypatch.setattr(AuditService, "append", failing)
    resp = decide(client, run_id, aid, APPROVE)
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "AUDIT_WRITE_FAILED"
    monkeypatch.undo()
    assert status_of(adb, aid) == "pending" and retry_events(adb, aid) == 0
    assert scalar(adb, "SELECT decision FROM proposed_actions WHERE id = :a", a=aid) is None
    assert audit_types(adb, aid) == ["action.proposed", "action.approval_requested"]  # rolled back
    assert decide(client, run_id, aid, APPROVE).status_code == 200  # and it still works afterwards


def test_audit_events_are_append_only_in_the_database(adb: str, client: TestClient) -> None:
    run_id, action = propose(adb, "NS-1002")
    decide(client, run_id, action["action_id"], APPROVE)
    for statement in (
        "UPDATE audit_events SET event_type = 'tampered'",
        "UPDATE audit_events SET event_payload = '{}'::jsonb WHERE action_id IS NOT NULL",
        "DELETE FROM audit_events",
        "TRUNCATE audit_events",
    ):
        with pytest.raises(DBAPIError, match="append-only"):
            sql(adb, statement)
    assert (
        scalar(adb, "SELECT count(*) FROM audit_events WHERE action_id = :a", a=action["action_id"])
        >= 5
    )


def test_the_application_has_no_audit_update_or_delete_path() -> None:
    from app.db.repositories import AuditEventRepository

    public = {n for n in dir(AuditEventRepository) if not n.startswith("_")}
    assert not {
        n for n in public if any(w in n for w in ("update", "delete", "remove", "truncate"))
    }


def test_audit_trail_endpoint_is_tenant_scoped_and_chronological(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    decide(client, run_id, action["action_id"], APPROVE)
    events = client.get(f"/api/v1/runs/{run_id}/audit", headers=NS_AGENT).json()["events"]
    types = [e["event_type"] for e in events]
    assert (
        types[0] == "analysis.verification_completed" and types[-1] == "action.execution_succeeded"
    )
    stamps = [e["created_at"] for e in events]
    assert stamps == sorted(stamps)
    actor = next(e for e in events if e["event_type"] == "action.approved")["actor_user_id"]
    assert (
        actor
        == scalar(
            adb, "SELECT id FROM demo_users WHERE email = 'ava.agent@northstar.example'"
        ).__str__()
    )


# -- database-level protection of the state machine and the one-effect rule ---------------------------------
def test_the_database_refuses_an_inconsistent_decision_state(adb: str) -> None:
    _, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    for statement in (
        "UPDATE proposed_actions SET approval_status = 'executed' WHERE id = :a",  # no decision
        "UPDATE proposed_actions SET approval_status = 'rejected' WHERE id = :a",
        "UPDATE proposed_actions SET decision = 'approve' WHERE id = :a",  # no actor/time
        "UPDATE proposed_actions SET decision = 'delete' WHERE id = :a",
        "UPDATE proposed_actions SET executed_at = now() WHERE id = :a",  # still pending
    ):
        with pytest.raises(IntegrityError):
            sql(adb, statement, a=aid)
    assert status_of(adb, aid) == "pending"


def test_the_database_allows_only_one_simulated_retry_event_per_action(
    adb: str, client: TestClient
) -> None:
    run_id, action = propose(adb, "NS-1002")
    aid = action["action_id"]
    decide(client, run_id, aid, APPROVE)
    assert retry_events(adb, aid) == 1
    event = sql(
        adb,
        "SELECT tenant_id, customer_id, integration_id FROM sync_events WHERE metadata ->> 'action_id' = :a",
        a=aid,
    )[0]
    with pytest.raises(IntegrityError):
        sql(
            adb,
            "INSERT INTO sync_events (id, tenant_id, customer_id, integration_id, event_type, outcome, "
            "occurred_at, metadata) VALUES (:e, :t, :c, :i, 'retry_scheduled', 'pending', now(), "
            "jsonb_build_object('action_id', CAST(:a AS text)))",
            e=uuid.uuid4(),
            t=event[0],
            c=event[1],
            i=event[2],
            a=aid,
        )
    assert retry_events(adb, aid) == 1


def test_the_same_logical_proposal_cannot_be_stored_twice(adb: str) -> None:
    _, action = propose(adb, "NS-1002")
    row = sql(
        adb,
        "SELECT tenant_id, analysis_run_id, idempotency_key FROM proposed_actions WHERE id = :a",
        a=action["action_id"],
    )[0]
    with pytest.raises(IntegrityError):
        sql(
            adb,
            "INSERT INTO proposed_actions (id, tenant_id, analysis_run_id, action_type, parameters, "
            "rationale, risk_level, approval_status, idempotency_key) VALUES (:i, :t, :r, "
            "'schedule_sync_retry', '{}'::jsonb, 'dup', 'low', 'pending', :k)",
            i=uuid.uuid4(),
            t=row[0],
            r=row[1],
            k=row[2],
        )


# -- no side effects outside the local database -------------------------------------------------------------
def test_decisions_never_call_the_model_or_any_external_endpoint(adb: str) -> None:
    transport = RoutedTransport({})
    run_id, action = propose(adb, "NS-1002")
    c = make_client(adb, transport)
    with c:
        assert decide(c, run_id, action["action_id"], APPROVE).status_code == 200
    assert transport.requests == []  # the LLM transport was never touched by approval/execution


def test_simulators_expose_no_network_or_shell_primitives() -> None:
    import ast
    import pathlib

    source = pathlib.Path(__import__("app.services.simulators", fromlist=["x"]).__file__).read_text(
        encoding="utf-8"
    )
    imported = {
        a.name.split(".")[0]
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Import)
        for a in n.names
    } | {
        (n.module or "").split(".")[0]
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.ImportFrom)
    }
    assert not imported & {
        "httpx",
        "requests",
        "urllib",
        "socket",
        "subprocess",
        "os",
        "smtplib",
        "http",
    }


_unused: Callable[..., Any] | None = None  # keep Callable import used for type-checkers
