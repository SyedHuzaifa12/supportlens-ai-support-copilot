"""CustomerContextService against the seeded PostgreSQL data (real repositories)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from app.agents.evidence import EvidenceRegistry
from app.core.sanitize import contains_secret_pattern
from app.seed import ids
from app.services.customer_context_service import (
    MAX_EVENTS,
    CustomerContextService,
)

NS, OR = ids.tenant_id("tenant_northstar"), ids.tenant_id("tenant_orbit")
AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)


def cust(ref: str, tenant: str = "tenant_northstar"):  # type: ignore[no-untyped-def]
    return ids.customer_id(tenant, ref)


def svc(session: Session) -> CustomerContextService:
    return CustomerContextService(session)


def assemble(session: Session, ref: str, tenant=NS):  # type: ignore[no-untyped-def]
    service = svc(session)
    snap = service.ticket_snapshot(tenant, ids.ticket_id("tenant_northstar", ref))
    assert snap is not None, ref
    return snap, service.assemble(tenant, snap, snap.integration_key, AS_OF)


# -- the four seeded scenarios -----------------------------------------------------------------------
def test_expired_credential_scenario_context(db_session: Session) -> None:
    snap, ctx = assemble(db_session, "NS-1001")
    assert snap.ticket_ref == "NS-1001" and ctx.integration_key == "crm_sync"
    assert ctx.profile is not None and ctx.profile.external_ref == "CUST-1001"
    assert ctx.profile.plan == "Growth" and ctx.profile.product_version == "4.2"
    assert ctx.connector is not None and ctx.connector.status == "auth_expired"
    assert ctx.connector.last_success_at is not None
    codes = [e.error_code for e in ctx.sync_events]
    assert codes.count("invalid_grant") >= 4 and ctx.missing_data == []
    reconnect = next(e for e in ctx.sync_events if e.event_type == "reconnect_attempt")
    assert (
        reconnect.details.new_consent_granted is False
        and reconnect.details.method == "retry_connection"
    )
    assert any(log.error_code == "invalid_grant" for log in ctx.application_logs)
    assert ctx.has_structured_evidence and ctx.cooldown_ends_at is None


def test_rate_limit_scenario_context_has_429_and_retry_after_facts(db_session: Session) -> None:
    _, ctx = assemble(db_session, "NS-1002")
    assert ctx.connector is not None and ctx.connector.status == "rate_limited"
    e429 = [
        e
        for e in ctx.sync_events
        if e.error_code == "http_429" and e.event_type in ("sync_attempt", "retry_attempt")
    ]
    assert len(e429) >= 6 and all(e.details.retry_after_seconds == 900 for e in e429)
    assert all(e.details.http_status == 429 for e in e429)
    # the status-change event carries the code too, but states no retry-after of its own
    changed = next(e for e in ctx.sync_events if e.event_type == "connector_status_changed")
    assert changed.error_code == "http_429" and changed.details.retry_after_seconds is None
    ignored = [e for e in ctx.sync_events if e.details.seconds_since_previous_attempt]
    assert ignored and all(e.details.seconds_since_previous_attempt < 900 for e in ignored)
    assert ctx.cooldown_ends_at == datetime(2026, 11, 17, 13, 35, tzinfo=UTC)  # 13:20 + 900s
    assert any("Retry-After" in log.message for log in ctx.application_logs)
    assert {r.product_version for r in ctx.release_events} >= {"4.2"}


def test_field_mapping_scenario_context_has_validation_evidence(db_session: Session) -> None:
    _, ctx = assemble(db_session, "NS-1003")
    assert ctx.connector is not None and ctx.connector.status == "error"
    val = [e for e in ctx.sync_events if e.error_code == "field_validation_failed"]
    assert val and val[0].details.field == "renewal_date" and val[0].details.rejected_count == 14
    assert "31/12/2026" in val[0].details.sample_values
    assert any("renewal_date" in log.message for log in ctx.application_logs)
    assert any(t.ticket_ref == "NS-0978" for t in ctx.related_tickets)  # earlier mapping ticket


def test_insufficient_evidence_scenario_reports_missing_data_not_guesses(
    db_session: Session,
) -> None:
    snap, ctx = assemble(db_session, "NS-1004")
    assert snap.integration_key is None and ctx.integration_key is None
    assert ctx.profile is not None and ctx.profile.external_ref == "CUST-1004"
    assert ctx.connector is None and ctx.sync_events == [] and ctx.application_logs == []
    assert set(ctx.missing_data) >= {
        "integration_key",
        "connector_status",
        "sync_events",
        "application_logs",
    }
    assert not ctx.has_structured_evidence


def test_context_feeds_the_evidence_registry_with_resolvable_ids(db_session: Session) -> None:
    snap, ctx = assemble(db_session, "NS-1001")
    reg = EvidenceRegistry.build(snap, ctx, [])
    assert f"connector:{ctx.connector.integration_id}" in reg  # type: ignore[union-attr]
    assert all(f"sync_event:{e.event_id}" in reg for e in ctx.sync_events)
    assert len(reg.customer_fact_ids()) == 1 + 1 + len(ctx.sync_events) + len(ctx.application_logs)


# -- limits, order and safe text -----------------------------------------------------------------------
def test_record_counts_are_capped_whatever_the_caller_asks(db_session: Session) -> None:
    s = svc(db_session)
    many = s.get_recent_sync_events(NS, cust("CUST-1002"), "crm_sync", limit=10_000)
    assert 0 < len(many) <= MAX_EVENTS
    assert len(s.get_recent_sync_events(NS, cust("CUST-1002"), "crm_sync", limit=2)) == 2
    assert (
        len(s.get_recent_sync_events(NS, cust("CUST-1002"), "crm_sync", limit=-5)) == 1
    )  # floor of 1


def test_events_are_newest_first_from_the_tool_and_chronological_in_the_assembled_context(
    db_session: Session,
) -> None:
    tool = svc(db_session).get_recent_sync_events(NS, cust("CUST-1001"), "crm_sync")
    assert [e.occurred_at for e in tool] == sorted((e.occurred_at for e in tool), reverse=True)
    _, ctx = assemble(db_session, "NS-1001")
    assert [e.occurred_at for e in ctx.sync_events] == sorted(
        e.occurred_at for e in ctx.sync_events
    )


def test_returned_models_are_frozen_and_typed(db_session: Session) -> None:
    ctx = assemble(db_session, "NS-1001")[1]
    with pytest.raises(Exception):  # noqa: B017,PT011 - pydantic frozen model
        ctx.connector.status = "connected"  # type: ignore[union-attr,misc]
    assert not isinstance(ctx.sync_events[0].details, dict)


def test_no_credential_or_raw_payload_reaches_evidence(db_session: Session) -> None:
    for ref in ("NS-1001", "NS-1002", "NS-1003"):
        snap, ctx = assemble(db_session, ref)
        for item in EvidenceRegistry.build(snap, ctx, []):
            assert not contains_secret_pattern(item.excerpt), item.evidence_id
            assert len(item.excerpt) <= 600
    # raw metadata keys that are not allowlisted never surface
    dump = assemble(db_session, "NS-1001")[1].model_dump_json()
    assert "refresh_token" not in dump.replace(
        "refresh token", ""
    )  # prose is fine; key=value is not


def test_integration_key_is_validated_before_use(db_session: Session) -> None:
    s = svc(db_session)
    for bad in ("crm sync", "crm_sync'; DROP TABLE tickets;--", "", "A" * 100, "crm-sync"):
        with pytest.raises(ValueError):
            s.get_connector_status(NS, cust("CUST-1001"), bad)
        with pytest.raises(ValueError):
            s.get_recent_sync_events(NS, cust("CUST-1001"), bad)
        with pytest.raises(ValueError):
            s.get_recent_application_logs(NS, cust("CUST-1001"), bad)
        with pytest.raises(ValueError):
            s.get_recent_release_events(bad, AS_OF)


def test_tenant_id_must_be_a_uuid(db_session: Session) -> None:
    for bad in ("tenant_northstar", None, 1234):
        with pytest.raises(TypeError):
            svc(db_session).get_customer_profile(bad, cust("CUST-1001"))  # type: ignore[arg-type]


# -- release events are global ---------------------------------------------------------------------------
def test_release_events_are_global_and_respect_since(db_session: Session) -> None:
    s = svc(db_session)
    recent = s.get_recent_release_events("crm_sync", AS_OF - timedelta(days=30))
    assert {r.product_version for r in recent} == {"4.2"} and len(recent) == 2
    older = s.get_recent_release_events("crm_sync", AS_OF - timedelta(days=200))
    assert len(older) == 3 and older[0].occurred_at >= older[-1].occurred_at
    assert s.get_recent_release_events("slack_notify", AS_OF - timedelta(days=200)) == []


def test_release_events_are_identical_for_every_tenant(db_session: Session) -> None:
    a = svc(db_session).get_recent_release_events("crm_sync", AS_OF - timedelta(days=200))
    b = svc(db_session).get_recent_release_events("crm_sync", AS_OF - timedelta(days=200))
    assert a == b  # no tenant argument exists: global by definition


# -- snapshot ------------------------------------------------------------------------------------------------
def test_ticket_snapshot_is_safe_and_bounded(db_session: Session) -> None:
    snap = svc(db_session).ticket_snapshot(NS, ids.ticket_id("tenant_northstar", "NS-1001"))
    assert snap is not None and snap.customer_ref == "CUST-1001" and len(snap.message) <= 2000
    assert not hasattr(snap, "tenant_id")


def test_known_integration_keys(db_session: Session) -> None:
    s = svc(db_session)
    assert s.known_integration_keys(NS, cust("CUST-1001")) == ["crm_sync"]
    assert s.known_integration_keys(NS, cust("CUST-1004")) == []
