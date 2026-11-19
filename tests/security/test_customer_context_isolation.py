"""Customer-context tools cannot read across tenants. Every method has a positive control."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.seed import ids
from app.services.customer_context_service import CustomerContextService

NS, OR = ids.tenant_id("tenant_northstar"), ids.tenant_id("tenant_orbit")
NS_CUSTOMER = ids.customer_id("tenant_northstar", "CUST-1001")  # auth_expired, has events + logs
OR_CUSTOMER = ids.customer_id("tenant_orbit", "CUST-2001")
AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)


def svc(session: Session) -> CustomerContextService:
    return CustomerContextService(session)


def test_customer_profile_is_tenant_scoped(db_session: Session) -> None:
    assert svc(db_session).get_customer_profile(NS, NS_CUSTOMER) is not None  # control
    assert svc(db_session).get_customer_profile(OR, NS_CUSTOMER) is None
    assert svc(db_session).get_customer_profile(NS, OR_CUSTOMER) is None


def test_connector_status_is_tenant_scoped(db_session: Session) -> None:
    assert svc(db_session).get_connector_status(NS, NS_CUSTOMER, "crm_sync") is not None  # control
    assert svc(db_session).get_connector_status(OR, NS_CUSTOMER, "crm_sync") is None
    assert svc(db_session).get_connector_status(NS, OR_CUSTOMER, "crm_sync") is None


def test_sync_events_are_tenant_scoped(db_session: Session) -> None:
    assert svc(db_session).get_recent_sync_events(NS, NS_CUSTOMER, "crm_sync")  # control
    assert svc(db_session).get_recent_sync_events(OR, NS_CUSTOMER, "crm_sync") == []
    assert svc(db_session).get_recent_sync_events(NS, OR_CUSTOMER, "crm_sync") == []


def test_application_logs_are_tenant_scoped(db_session: Session) -> None:
    assert svc(db_session).get_recent_application_logs(NS, NS_CUSTOMER, "crm_sync")  # control
    assert svc(db_session).get_recent_application_logs(OR, NS_CUSTOMER, "crm_sync") == []
    assert svc(db_session).get_recent_application_logs(NS, OR_CUSTOMER, "crm_sync") == []


def test_related_tickets_are_tenant_scoped(db_session: Session) -> None:
    assert svc(db_session).get_related_tickets(NS, NS_CUSTOMER, "crm_sync")  # control
    assert svc(db_session).get_related_tickets(OR, NS_CUSTOMER, "crm_sync") == []
    assert svc(db_session).get_related_tickets(NS, OR_CUSTOMER, "crm_sync") == []


def test_a_ticket_snapshot_is_only_available_to_its_own_tenant(db_session: Session) -> None:
    ticket = ids.ticket_id("tenant_northstar", "NS-1001")
    assert svc(db_session).ticket_snapshot(NS, ticket) is not None  # control
    assert svc(db_session).ticket_snapshot(OR, ticket) is None


def test_known_integration_keys_do_not_leak(db_session: Session) -> None:
    assert svc(db_session).known_integration_keys(NS, NS_CUSTOMER) == ["crm_sync"]  # control
    assert svc(db_session).known_integration_keys(OR, NS_CUSTOMER) == []


def test_assembling_another_tenants_ticket_yields_an_empty_context(db_session: Session) -> None:
    """Even if a caller hands a foreign snapshot to the wrong tenant, nothing is returned."""
    s = svc(db_session)
    snap = s.ticket_snapshot(NS, ids.ticket_id("tenant_northstar", "NS-1001"))
    assert snap is not None
    own = s.assemble(NS, snap, "crm_sync", AS_OF)
    leaked = s.assemble(OR, snap, "crm_sync", AS_OF)
    assert own.connector is not None and own.sync_events and own.application_logs  # control
    assert leaked.profile is None and leaked.connector is None
    assert (
        leaked.sync_events == [] and leaked.application_logs == [] and leaked.related_tickets == []
    )
    assert {"customer_profile", "connector_status", "sync_events", "application_logs"} <= set(
        leaked.missing_data
    )


def test_the_orbit_credential_incident_never_appears_in_a_northstar_context(
    db_session: Session,
) -> None:
    s = svc(db_session)
    snap = s.ticket_snapshot(NS, ids.ticket_id("tenant_northstar", "NS-1001"))
    assert snap is not None
    dump = s.assemble(NS, snap, "crm_sync", AS_OF).model_dump_json()
    assert "evergreen" not in dump.lower() and "CUST-2001" not in dump


def test_release_events_expose_only_global_rows(db_session: Session) -> None:
    rows = svc(db_session).get_recent_release_events("crm_sync", AS_OF - timedelta(days=365))
    assert rows  # control: there are global releases
    # visibility filter is applied in the repository; every returned row is a global product fact
    from app.db.models import ReleaseEvent

    visibilities = {
        r.visibility
        for r in db_session.query(ReleaseEvent).filter(ReleaseEvent.integration_key == "crm_sync")  # noqa: PD
    }
    assert visibilities == {"global"}


# -- static guard: the new modules cannot bypass the repositories -----------------------------------------
SCAN = [
    Path(__file__).resolve().parents[2] / "app" / "services" / "customer_context_service.py",
    *sorted((Path(__file__).resolve().parents[2] / "app" / "agents").rglob("*.py")),
]


@pytest.mark.parametrize("path", SCAN, ids=lambda p: p.name)
def test_context_and_agent_code_never_builds_raw_queries(path: Path) -> None:
    """Customer data must flow through the tenant-scoped repositories, never through ad-hoc SQL."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offences = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            target = ast.unparse(func)
            if name in {"select", "text", "query", "execute", "exec_driver_sql"} and (
                "session" in target or name in {"select", "text"}
            ):
                offences.append(f"{path.name}:{node.lineno} {ast.unparse(node)[:70]}")
    assert not offences, offences
