"""The six tools against the seeded PostgreSQL data, plus ledger-vs-``assemble()`` equivalence.

Real repositories, real tenant scoping. The scope (tenant, customer, ticket, integration) is injected
by the test the way the server injects it; no tool argument can change it.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.agents.evidence_ledger import EvidenceLedger
from app.agents.tools.context import ToolContext, ToolLimits
from app.agents.tools.contracts import SyncEventsResult, ToolPayload
from app.agents.tools.executor import ToolExecutor, ToolOutcome
from app.agents.tools.registry import TOOLS
from app.schemas.agentic import ToolStatus
from app.seed import ids
from app.services.customer_context_service import RELEASE_LOOKBACK_DAYS, CustomerContextService

AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
NS, OR = "tenant_northstar", "tenant_orbit"
LIMITS = ToolLimits(max_result_chars=1600, tool_timeout_seconds=3)
TICKET_OF = {
    ("CUST-1001", NS): "NS-1001",
    ("CUST-1002", NS): "NS-1002",
    ("CUST-1003", NS): "NS-1003",
    ("CUST-1004", NS): "NS-1004",
    ("CUST-2001", OR): "OR-2001",
    ("CUST-2002", OR): "OR-2002",
}


@pytest.fixture
def factory(db_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(db_engine, expire_on_commit=False)


def ctx(
    customer: str,
    *,
    tenant: str = NS,
    key: str | None = "crm_sync",
    ticket: str | None = None,
    scope_tenant: str | None = None,
) -> ToolContext:
    """The server-built scope. ``scope_tenant`` deliberately mismatches the customer's tenant."""
    ticket_ref = ticket or TICKET_OF[(customer, tenant)]
    return ToolContext(
        tenant_id=ids.tenant_id(scope_tenant or tenant),
        customer_id=ids.customer_id(tenant, customer),
        ticket_id=ids.ticket_id(tenant, ticket_ref),
        integration_key=key,
        now=AS_OF,
        run_id=uuid.uuid4(),
        limits=LIMITS,
    )


def call(
    factory: sessionmaker[Session], c: ToolContext, name: str, **arguments: Any
) -> ToolOutcome:
    return ToolExecutor(factory, LIMITS).execute(
        c, name, json.dumps(arguments), round_index=1, call_id="fc_1"
    )


def data(outcome: ToolOutcome) -> dict[str, Any]:
    body = json.loads(outcome.model_content)
    assert body["status"] == "ok", body
    return body["data"]  # type: ignore[no-any-return]


# -- each tool returns the injected customer's data -------------------------------------------------------------------
def test_integration_status(factory: sessionmaker[Session]) -> None:
    out = call(factory, ctx("CUST-1001"), "get_integration_status")
    assert out.trace.status is ToolStatus.SUCCEEDED and out.trace.result_count == 1
    assert data(out)["status"] == "auth_expired" and data(out)["integration_key"] == "crm_sync"
    assert out.trace.evidence_ids[0].startswith("connector:")


def test_sync_events_default_is_the_unfiltered_recent_view(factory: sessionmaker[Session]) -> None:
    out = call(factory, ctx("CUST-1001"), "get_sync_events")
    d = data(out)
    assert d["returned"] >= 5 and out.payload is not None and out.payload.filtered is False
    assert [e["at"] for e in d["events"]] == sorted(e["at"] for e in d["events"])  # chronological
    assert any(e.get("error_code") == "invalid_grant" for e in d["events"])
    assert out.trace.arguments_summary == {"limit": 10}


def test_sync_events_filters_narrow_and_mark_the_result_as_filtered(
    factory: sessionmaker[Session],
) -> None:
    by_code = call(factory, ctx("CUST-1001"), "get_sync_events", error_code="invalid_grant")
    assert by_code.payload is not None and by_code.payload.filtered is True
    assert {e["error_code"] for e in data(by_code)["events"]} == {"invalid_grant"}
    recent = call(factory, ctx("CUST-1001"), "get_sync_events", window_hours=1)
    assert (
        recent.payload is not None and recent.payload.count == 0 and recent.payload.filtered is True
    )
    assert data(recent)["returned"] == 0
    few = call(factory, ctx("CUST-1001"), "get_sync_events", limit=2)
    assert few.payload is not None and few.payload.count == 2 and few.payload.filtered is True


def test_out_of_range_numbers_are_clamped_and_the_trace_says_so(
    factory: sessionmaker[Session],
) -> None:
    big = call(factory, ctx("CUST-1001"), "get_sync_events", limit=99, window_hours=999_999)
    assert big.trace.clamped is True
    assert big.trace.arguments_summary == {"limit": 10, "window_hours": 720}
    assert data(big)["returned"] <= 10
    low = call(factory, ctx("CUST-1001"), "get_sync_events", limit=-5)
    assert low.trace.clamped is True and low.trace.arguments_summary["limit"] == 1
    assert data(low)["returned"] == 1
    fine = call(factory, ctx("CUST-1001"), "get_sync_events", limit=5)
    assert fine.trace.clamped is False
    tickets = call(factory, ctx("CUST-1001"), "find_related_tickets", limit=50)
    assert tickets.trace.clamped is True and tickets.trace.arguments_summary["limit"] == 3


def test_credential_state_is_derived_and_its_evidence_ids_resolve(
    factory: sessionmaker[Session],
) -> None:
    out = call(factory, ctx("CUST-1001"), "get_credential_state")
    assert data(out)["state"] == "EXPIRED_OR_REJECTED"
    assert "connector_status_auth_expired" in data(out)["signals"]
    assert out.payload is not None
    known = {f"sync_event:{e.event_id}" for e in out.payload.events} | {
        f"app_log:{entry.log_id}" for entry in out.payload.logs
    }
    known.add(f"connector:{out.payload.connector.integration_id}")  # type: ignore[union-attr]
    assert out.payload.evidence_ids and set(out.payload.evidence_ids) <= known
    healthy = call(factory, ctx("CUST-2002", tenant=OR), "get_credential_state")
    assert data(healthy)["state"] == "NO_AUTH_ERRORS_OBSERVED"  # never "valid"


def test_credential_state_never_exposes_anything_secret_shaped(
    factory: sessionmaker[Session],
) -> None:
    out = call(factory, ctx("CUST-1001"), "get_credential_state")
    assert set(data(out)) == {"state", "signals"}
    blob = out.model_content.lower()
    for word in ("token", "secret", "password", "refresh_token", "authorization"):
        assert word not in blob.replace("invalid_grant", "")


def test_rate_limit_state_for_the_seeded_rate_limit_customer(
    factory: sessionmaker[Session],
) -> None:
    out = call(factory, ctx("CUST-1002"), "get_rate_limit_state")
    d = data(out)
    assert d["state"] == "COOLDOWN_ENDED" and d["cooldown_ends_at"] == "2026-11-17T13:35Z"
    assert d["rate_limited_events"] >= 6 and d["max_retry_after_seconds"] == 900
    # the same customer, asked at an earlier "now", is still in the cooldown
    early = dataclasses.replace(ctx("CUST-1002"), now=datetime(2026, 11, 17, 13, 30, tzinfo=UTC))
    assert data(call(factory, early, "get_rate_limit_state"))["state"] == "COOLDOWN_ACTIVE"
    unknown = call(factory, ctx("CUST-1004", key="crm_sync"), "get_rate_limit_state")
    assert data(unknown)["state"] == "UNKNOWN"  # no events at all: evidence absent


def test_application_logs_and_their_filters(factory: sessionmaker[Session]) -> None:
    allv = call(factory, ctx("CUST-1001"), "search_application_logs")
    assert data(allv)["returned"] >= 1 and allv.payload is not None and not allv.payload.filtered
    by_code = call(factory, ctx("CUST-1001"), "search_application_logs", error_code="invalid_grant")
    assert by_code.payload is not None and by_code.payload.filtered is True
    assert {entry["error_code"] for entry in data(by_code)["logs"]} == {"invalid_grant"}
    errors = call(factory, ctx("CUST-1001"), "search_application_logs", severity="error")
    assert {entry["severity"] for entry in data(errors)["logs"]} <= {"error"}
    none = call(factory, ctx("CUST-1001"), "search_application_logs", error_code="http_429")
    assert none.payload is not None and none.payload.count == 0


def test_related_tickets_exclude_the_injected_current_ticket(
    factory: sessionmaker[Session],
) -> None:
    out = call(factory, ctx("CUST-1001"), "find_related_tickets")
    refs = {t["ref"] for t in data(out)["tickets"]}
    assert "NS-0911" in refs and "NS-1001" not in refs
    other = call(factory, ctx("CUST-1001", ticket="NS-0911"), "find_related_tickets")
    other_refs = {t["ref"] for t in data(other)["tickets"]}
    assert "NS-1001" in other_refs and "NS-0911" not in other_refs  # excluded by the server-side id


def test_related_tickets_work_without_an_integration_in_scope(
    factory: sessionmaker[Session],
) -> None:
    out = call(factory, ctx("CUST-1004", key=None), "find_related_tickets")
    assert out.trace.status is ToolStatus.SUCCEEDED
    assert "NS-1004" not in {t["ref"] for t in data(out)["tickets"]}


# -- isolation ----------------------------------------------------------------------------------------------------------
FOREIGN_MARKERS = ("evergreen", "Evergreen", "Fjord", "fjord", "ORBIT-PRIVATE")


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_a_customer_of_another_tenant_is_simply_not_found(
    factory: sessionmaker[Session], tool: str
) -> None:
    """Orbit scope + a Northstar customer id (and vice versa): the tenant-scoped repositories see nothing."""
    cross = (
        ctx("CUST-1001", tenant=NS, scope_tenant=OR),
        ctx("CUST-2001", tenant=OR, scope_tenant=NS),
    )
    for c in cross:
        out = call(factory, c, tool)
        assert out.trace.status is ToolStatus.SUCCEEDED, tool
        assert out.payload is not None
        assert out.payload.count == 0 or out.payload.domain in (
            "credential_state",
            "rate_limit_state",
        )
        assert not (
            out.payload.events or out.payload.logs or out.payload.related or out.payload.connector
        )
        assert not out.trace.evidence_ids
        body = out.model_content
        assert "invalid_grant" not in body and "auth_expired" not in body.replace('"UNKNOWN"', "")


def test_each_customer_only_ever_sees_its_own_records(factory: sessionmaker[Session]) -> None:
    mine = call(factory, ctx("CUST-1002"), "get_sync_events")
    theirs = call(factory, ctx("CUST-1001"), "get_sync_events")
    assert mine.payload is not None and theirs.payload is not None
    own = {e.event_id for e in mine.payload.events}
    other = {e.event_id for e in theirs.payload.events}
    assert own and other and not own & other
    assert (
        "invalid_grant" not in mine.model_content
    )  # CUST-1001's error never appears for CUST-1002


def test_no_tool_result_carries_another_tenants_text(factory: sessionmaker[Session]) -> None:
    for tool in TOOLS:
        out = call(factory, ctx("CUST-1001"), tool)
        for marker in FOREIGN_MARKERS:
            assert marker not in out.model_content, (tool, marker)


@pytest.mark.parametrize("field", ["tenant_id", "customer_id", "ticket_id", "role"])
def test_forging_scope_cannot_reach_another_tenants_data(
    factory: sessionmaker[Session], field: str
) -> None:
    forged = str(ids.customer_id(OR, "CUST-2001") if "customer" in field else ids.tenant_id(OR))
    out = call(factory, ctx("CUST-1001"), "get_sync_events", **{field: forged})
    assert out.trace.status is ToolStatus.BLOCKED and out.trace.reason_code == "FORBIDDEN_ARGUMENT"
    assert out.payload is None and forged not in out.trace.model_dump_json() + out.model_content


# -- the statement timeout --------------------------------------------------------------------------------------------
def test_a_slow_statement_is_cancelled_by_the_per_call_timeout(
    factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    def sleeper(c: ToolContext, args: Any, svc: CustomerContextService) -> ToolPayload:
        svc._session.execute(text("SELECT pg_sleep(5)"))  # noqa: SLF001 - simulating a runaway query
        raise AssertionError("unreachable: the statement must be cancelled first")

    slow = dataclasses.replace(TOOLS["get_integration_status"], handler=sleeper)
    monkeypatch.setitem(TOOLS, "get_integration_status", slow)
    limits = ToolLimits(max_result_chars=1600, tool_timeout_seconds=1)
    started = datetime.now(UTC)
    out = ToolExecutor(factory, limits).execute(
        ctx("CUST-1001"), "get_integration_status", "{}", round_index=1, call_id="fc_1"
    )
    elapsed = (datetime.now(UTC) - started).total_seconds()
    assert out.trace.status is ToolStatus.FAILED and out.trace.reason_code == "TOOL_TIMEOUT"
    assert elapsed < 4.0  # cancelled at about one second, not run to completion
    monkeypatch.undo()
    assert (
        call(factory, ctx("CUST-1001"), "get_integration_status").trace.status
        is ToolStatus.SUCCEEDED
    )


# -- equivalence with the original collection ---------------------------------------------------------------------------
def collect_like_assemble(
    ledger: EvidenceLedger,
    svc: CustomerContextService,
    tenant: uuid.UUID,
    snap: Any,
    key: str | None,
) -> None:
    """Feed the ledger the very calls ``assemble()`` makes, as unfiltered queries."""
    dummy = SyncEventsResult(returned=0, events=[])
    ledger.set_profile(svc.get_customer_profile(tenant, snap.customer_id))
    related = svc.get_related_tickets(
        tenant, snap.customer_id, key, exclude_ticket_id=snap.ticket_id
    )
    ledger.absorb(
        ToolPayload(
            domain="related_tickets",
            count=len(related),
            filtered=False,
            result=dummy,
            related=related,
        )
    )
    if key is None:
        return
    connector = svc.get_connector_status(tenant, snap.customer_id, key)
    events = svc.get_recent_sync_events(tenant, snap.customer_id, key)
    logs = svc.get_recent_application_logs(tenant, snap.customer_id, key)
    ledger.absorb(
        ToolPayload(
            domain="connector_status",
            count=1 if connector else 0,
            filtered=False,
            result=dummy,
            connector=connector,
        )
    )
    ledger.absorb(
        ToolPayload(
            domain="sync_events", count=len(events), filtered=False, result=dummy, events=events
        )
    )
    ledger.absorb(
        ToolPayload(
            domain="application_logs", count=len(logs), filtered=False, result=dummy, logs=logs
        )
    )
    ledger.set_releases(
        svc.get_recent_release_events(key, AS_OF - timedelta(days=RELEASE_LOOKBACK_DAYS))
    )


@pytest.mark.parametrize(
    ("customer", "tenant"),
    [
        ("CUST-1001", NS),
        ("CUST-1002", NS),
        ("CUST-1003", NS),
        ("CUST-1004", NS),
        ("CUST-2001", OR),
        ("CUST-2002", OR),
    ],
)
def test_the_ledger_builds_exactly_the_context_that_assemble_builds(
    db_session: Session, customer: str, tenant: str
) -> None:
    """The safety net for the whole refactor: every seeded customer, every domain."""
    svc = CustomerContextService(db_session)
    tenant_id = ids.tenant_id(tenant)
    snap = svc.ticket_snapshot(tenant_id, ids.ticket_id(tenant, TICKET_OF[(customer, tenant)]))
    assert snap is not None
    expected = svc.assemble(tenant_id, snap, snap.integration_key, AS_OF)
    ledger = EvidenceLedger()
    collect_like_assemble(ledger, svc, tenant_id, snap, snap.integration_key)
    assert ledger.build_context(snap.integration_key) == expected
    assert expected.missing_data == ledger.missing_data(snap.integration_key)


def test_the_equivalence_check_can_fail(db_session: Session) -> None:
    """Negative control: leave one domain out and the contexts differ."""
    svc = CustomerContextService(db_session)
    tenant_id = ids.tenant_id(NS)
    snap = svc.ticket_snapshot(tenant_id, ids.ticket_id(NS, "NS-1001"))
    assert snap is not None
    expected = svc.assemble(tenant_id, snap, snap.integration_key, AS_OF)
    ledger = EvidenceLedger()
    ledger.set_profile(
        svc.get_customer_profile(tenant_id, snap.customer_id)
    )  # nothing else queried
    assert ledger.build_context(snap.integration_key) != expected
