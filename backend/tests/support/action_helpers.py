"""Shared helpers for the approval-flow tests and the Day 4 safety evaluation (FOR TESTS ONLY).

Everything here talks to the real application over its HTTP API and to a real PostgreSQL database;
only the Groq HTTP replies are mocked (``tests/support/scenario_llm.py``).
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from tests.support.workflow_helpers import NS_AGENT, analyse, scenario_client

NS_ADMIN = {"X-Demo-User": "noah.admin@northstar.example"}
ORBIT_ADMIN = {"X-Demo-User": "olivia.admin@orbit.example"}
APPROVE = "approve"
REJECT = "reject"


def sql(url: str, statement: str, **params: object) -> list[tuple[Any, ...]]:
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            result = conn.execute(text(statement), params)
            return [tuple(r) for r in result] if result.returns_rows else []
    finally:
        engine.dispose()


def scalar(url: str, statement: str, **params: object) -> Any:
    return sql(url, statement, **params)[0][0]


def propose(url: str, ref: str = "NS-1002") -> tuple[str, dict[str, Any]]:
    """Analyse a seeded ticket (mocked model) and return ``(run_id, pending action)``."""
    c, _ = scenario_client(url, ref)
    with c:
        body = analyse(c, ref)
        actions = c.get(f"/api/v1/runs/{body['run_id']}/actions").json()["actions"]
    if len(actions) != 1:
        with scenario_client(url, ref)[0] as again:
            run = again.get(f"/api/v1/runs/{body['run_id']}").json()
        raise AssertionError(
            f"no proposal: status={run['status']} verification={run.get('verification')} "
            f"resolution_action={(run.get('resolution') or {}).get('proposed_action')} "
            f"diagnosis={(run.get('diagnosis') or {}).get('status')}"
        )
    return body["run_id"], actions[0]


def key() -> str:
    return f"key-{uuid.uuid4()}"


def decide(
    c: TestClient,
    run_id: str,
    action_id: str,
    decision: str = APPROVE,
    *,
    idempotency_key: str | None = None,
    headers: dict[str, str] | None = None,
    reason: str = "Reviewed the connector evidence.",
    extra: dict[str, Any] | None = None,
    key_in_header: bool = False,
) -> Any:
    body: dict[str, Any] = {"decision": decision, "reason": reason, **(extra or {})}
    h = dict(headers or NS_AGENT)
    k = idempotency_key or key()
    if key_in_header:
        h["Idempotency-Key"] = k
    else:
        body["idempotency_key"] = k
    return c.post(f"/api/v1/runs/{run_id}/actions/{action_id}/decision", json=body, headers=h)


def retry_events(url: str, action_id: str) -> int:
    return int(
        scalar(
            url,
            "SELECT count(*) FROM sync_events WHERE event_type = 'retry_scheduled' "
            "AND metadata ->> 'action_id' = :a",
            a=action_id,
        )
    )


def audit_types(url: str, action_id: str) -> list[str]:
    return [
        r[0]
        for r in sql(
            url,
            "SELECT event_type FROM audit_events WHERE action_id = :a ORDER BY created_at, id",
            a=action_id,
        )
    ]


def status_of(url: str, action_id: str) -> str:
    return str(
        scalar(url, "SELECT approval_status FROM proposed_actions WHERE id = :a", a=action_id)
    )
