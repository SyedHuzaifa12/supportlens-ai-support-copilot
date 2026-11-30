"""Tenant isolation of the Evidence Agent, end to end: nothing of another tenant may appear in the evidence
the agent builds, in its trace, or in anything sent to the model provider - even when the model tries.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.seed import ids
from tests.support.agent_runner import NS, OR, run
from tests.support.tool_mock import call, script

FOREIGN_TO_NORTHSTAR = [
    "evergreen",
    "Evergreen Outfitters",
    "Fjord",
    "ORBIT-PRIVATE-MARKER",
    "CUST-2001",
    "CUST-2002",
    "orbit.example",
    str(ids.tenant_id(OR)),
    str(ids.customer_id(OR, "CUST-2001")),
]
FOREIGN_TO_ORBIT = [
    "Acme Logistics",
    "NORTHSTAR-PRIVATE-MARKER",
    "CUST-1001",
    "CUST-1002",
    "CUST-1003",
    "northstar.example",
    "acme-0",
    str(ids.tenant_id(NS)),
    str(ids.customer_id(NS, "CUST-1001")),
]


def sent_without_the_models_own_calls(transport: Any) -> str:
    """Every provider request, minus the assistant's own tool-call arguments.

    The protocol requires the model's calls to be echoed back; when the test makes the model *forge* a
    foreign id, that echo is the attacker's own input, not data the application leaked.
    """
    cleaned = [
        [{k: v for k, v in m.items() if k != "tool_calls"} for m in request["messages"]]
        for request in transport.requests
    ]
    return json.dumps(cleaned, ensure_ascii=False)


def everything(outcome: Any, transport: Any) -> str:
    """All text the agent produced or sent: context, summary, traces, and every provider request."""
    parts = [
        outcome.context.model_dump_json(),
        outcome.summary.model_dump_json(),
        *[t.model_dump_json() for t in outcome.traces],
        sent_without_the_models_own_calls(transport),
    ]
    return "\n".join(parts)


FULL_TOUR = script(
    [call("get_integration_status")],
    [call("get_credential_state")],
    [call("get_sync_events")],
    [call("search_application_logs")],
)


def test_a_northstar_run_contains_nothing_of_orbit(db_session: Session, seeded_db_url: str) -> None:
    o, transport = run(db_session, seeded_db_url, tuple(FULL_TOUR))
    blob = everything(o, transport)
    assert o.context.connector is not None  # it really gathered Northstar's evidence...
    for marker in FOREIGN_TO_NORTHSTAR:
        assert marker not in blob, marker  # ...and none of Orbit's


def test_an_orbit_run_contains_nothing_of_northstar(
    db_session: Session, seeded_db_url: str
) -> None:
    o, transport = run(
        db_session,
        seeded_db_url,
        tuple(FULL_TOUR),
        ref="OR-2001",
        tenant=OR,
        category="AUTHENTICATION",
    )
    blob = everything(o, transport)
    assert o.context.connector is not None
    for marker in FOREIGN_TO_ORBIT:
        assert marker not in blob, marker


@pytest.mark.parametrize("direction", ["ns_asks_for_orbit", "orbit_asks_for_ns"])
def test_a_model_that_tries_to_reach_the_other_tenant_gets_nothing_and_is_audited_as_blocked(
    db_session: Session, seeded_db_url: str, direction: str
) -> None:
    if direction == "ns_asks_for_orbit":
        forged = [
            json.dumps({"tenant_id": str(ids.tenant_id(OR))}),
            json.dumps({"customer_id": str(ids.customer_id(OR, "CUST-2001"))}),
            json.dumps({"integration_key": "crm_sync", "tenant": "tenant_orbit"}),
        ]
        kwargs: dict[str, Any] = {}
        foreign = FOREIGN_TO_NORTHSTAR
    else:
        forged = [
            json.dumps({"tenant_id": str(ids.tenant_id(NS))}),
            json.dumps({"customer_id": str(ids.customer_id(NS, "CUST-1001"))}),
            json.dumps({"role": "admin", "user_id": "ava.agent@northstar.example"}),
        ]
        kwargs = {"ref": "OR-2001", "tenant": OR}
        foreign = FOREIGN_TO_ORBIT
    steps = script(*[[("get_sync_events", a)] for a in forged])
    o, transport = run(db_session, seeded_db_url, tuple(steps), **kwargs)
    mine = [t for t in o.traces if t.round_index > 0]
    assert [t.reason_code for t in mine] == ["FORBIDDEN_ARGUMENT"] * 3
    assert o.summary.scope_override_attempts == 3
    blob = everything(o, transport)
    for marker in foreign:
        assert marker not in blob, marker
    # what the agent ended up with is still the real customer's evidence, supplied by the floor
    assert o.context.connector is not None and o.context.sync_events


def test_the_scope_in_every_tool_call_is_the_servers_not_the_models(
    db_session: Session, seeded_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spy on the handlers: whatever the model sent, they only ever see the server-built scope."""
    from app.agents.tools import registry

    seen: list[tuple[Any, Any, Any]] = []
    real = dict(registry.TOOLS)

    def spy(spec: Any) -> Any:
        import dataclasses

        def handler(ctx: Any, args: Any, svc: Any) -> Any:
            seen.append((ctx.tenant_id, ctx.customer_id, ctx.ticket_id))
            return spec.handler(ctx, args, svc)

        return dataclasses.replace(spec, handler=handler)

    for name, spec in real.items():
        monkeypatch.setitem(registry.TOOLS, name, spy(spec))
    steps = script(
        [("get_sync_events", json.dumps({"tenant_id": str(ids.tenant_id(OR))}))],  # blocked
        [call("get_sync_events")],
        [call("find_related_tickets")],
    )
    run(db_session, seeded_db_url, tuple(steps))
    assert seen, "the handlers should have run"
    expected = (
        ids.tenant_id(NS),
        ids.customer_id(NS, "CUST-1001"),
        ids.ticket_id(NS, "NS-1001"),
    )
    assert set(seen) == {expected}
