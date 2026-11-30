"""The evidence ledger: four-state domain tracking, the filtered-empty rule, the floor and the context."""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.agents.evidence_ledger import EvidenceLedger, floor_domains
from app.agents.tools.contracts import SyncEventsResult, ToolPayload
from app.schemas.agentic import DomainState
from tests.support.tool_mock import NOW, connector, event, log, profile

NO = DomainState.NOT_QUERIED
EMPTY = DomainState.QUERIED_NO_RESULTS
FAILED = DomainState.QUERY_FAILED
FULL = DomainState.QUERIED_WITH_RESULTS


def payload(domain: str, **kw: object) -> ToolPayload:
    count = kw.pop("count", 0)
    filtered = kw.pop("filtered", False)
    return ToolPayload(
        domain=domain,
        count=int(count),  # type: ignore[call-overload]
        filtered=bool(filtered),
        result=SyncEventsResult(returned=0, events=[]),
        **kw,  # type: ignore[arg-type]
    )


# -- the four states ----------------------------------------------------------------------------------------------
def test_every_domain_starts_not_queried() -> None:
    assert set(EvidenceLedger().states().values()) == {NO}


def test_unfiltered_results_and_unfiltered_emptiness_are_distinguished() -> None:
    ledger = EvidenceLedger()
    ledger.mark("sync_events", count=3, filtered=False)
    ledger.mark("application_logs", count=0, filtered=False)
    assert ledger.state("sync_events") is FULL and ledger.state("application_logs") is EMPTY


def test_an_empty_filtered_query_proves_nothing_about_the_domain() -> None:
    ledger = EvidenceLedger()
    ledger.mark("sync_events", count=0, filtered=True)
    assert ledger.state("sync_events") is NO and not ledger.is_unfiltered("sync_events")
    assert ledger.pending_floor("AUTHENTICATION", "crm_sync") == ["connector_status", "sync_events"]


def test_a_filtered_query_with_results_does_not_satisfy_the_floor() -> None:
    ledger = EvidenceLedger()
    ledger.mark("sync_events", count=2, filtered=True)  # e.g. only error_code=invalid_grant events
    assert ledger.state("sync_events") is FULL
    assert "sync_events" in ledger.pending_floor(
        "AUTHENTICATION", "crm_sync"
    )  # a full view is still needed


def test_a_better_state_is_never_overwritten_by_a_worse_one() -> None:
    ledger = EvidenceLedger()
    ledger.mark("sync_events", count=2, filtered=False)
    ledger.mark("sync_events", count=0, filtered=False)
    ledger.mark("sync_events", count=0, filtered=False, failed=True)
    assert ledger.state("sync_events") is FULL
    other = EvidenceLedger()
    other.mark("application_logs", count=0, filtered=False, failed=True)
    assert other.state("application_logs") is FAILED
    other.mark("application_logs", count=0, filtered=False)  # a later success replaces a failure
    assert other.state("application_logs") is EMPTY


def test_a_failed_floor_domain_stays_pending_so_it_is_retried() -> None:
    ledger = EvidenceLedger()
    ledger.absorb_failure("connector_status")
    assert ledger.state("connector_status") is FAILED
    assert "connector_status" in ledger.pending_floor("RATE_LIMIT", "crm_sync")


# -- the floor ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("category", "key", "expected"),
    [
        ("AUTHENTICATION", "crm_sync", ("connector_status", "sync_events")),
        ("RATE_LIMIT", "crm_sync", ("connector_status", "sync_events")),
        ("FIELD_MAPPING", "crm_sync", ("connector_status", "sync_events", "application_logs")),
        ("SYNC_FAILURE", "crm_sync", ("connector_status", "sync_events", "application_logs")),
        # the category is model output: UNKNOWN with an integration in scope must not lower the floor
        ("UNKNOWN", "crm_sync", ("connector_status", "sync_events")),
        ("AUTHENTICATION", None, ()),
        ("UNKNOWN", None, ()),
    ],
)
def test_the_floor_follows_the_integration_scope_and_never_drops_below_connector_and_events(
    category: str, key: str | None, expected: tuple[str, ...]
) -> None:
    assert floor_domains(category, key) == expected


def test_absorbing_an_unfiltered_payload_satisfies_the_floor() -> None:
    ledger = EvidenceLedger()
    ledger.absorb(payload("connector_status", count=1, connector=connector("auth_expired")))
    ledger.absorb(payload("sync_events", count=1, events=[event(code="invalid_grant")]))
    assert ledger.pending_floor("AUTHENTICATION", "crm_sync") == []


def test_derived_tools_add_their_records_but_not_the_base_domains() -> None:
    ledger = EvidenceLedger()
    bad = event(code="invalid_grant")
    ledger.absorb(
        payload("credential_state", count=1, connector=connector("auth_expired"), events=[bad])
    )
    ctx = ledger.build_context("crm_sync")
    assert ctx.connector is not None and ctx.sync_events == [bad]  # the records are evidence...
    assert ledger.state("credential_state") is FULL
    assert (
        ledger.state("sync_events") is NO and ledger.state("connector_status") is NO
    )  # ...not a floor query
    assert ledger.pending_floor("AUTHENTICATION", "crm_sync") == ["connector_status", "sync_events"]


# -- missing_data -------------------------------------------------------------------------------------------------
def test_missing_data_uses_todays_names_for_empty_and_suffixes_for_the_other_states() -> None:
    ledger = EvidenceLedger()
    ledger.set_profile(None)
    ledger.mark("connector_status", count=0, filtered=False)
    ledger.mark("sync_events", count=0, filtered=False, failed=True)
    assert ledger.missing_data("crm_sync") == [
        "customer_profile",
        "connector_status",
        "sync_events_query_failed",
        "application_logs_not_queried",
        "related_tickets_not_queried",
        "release_events_not_queried",
    ]


def test_missing_data_without_an_integration_matches_the_original_collection() -> None:
    ledger = EvidenceLedger()
    ledger.set_profile(profile())
    ledger.mark("related_tickets", count=0, filtered=False)
    assert ledger.missing_data(None) == [
        "integration_key",
        "connector_status",
        "sync_events",
        "application_logs",
    ]


def test_a_fully_queried_integration_ticket_has_no_missing_data() -> None:
    ledger = EvidenceLedger()
    ledger.absorb(payload("connector_status", count=1, connector=connector()))
    ledger.absorb(payload("sync_events", count=1, events=[event()]))
    ledger.absorb(payload("application_logs", count=1, logs=[log()]))
    ledger.absorb(payload("related_tickets", count=0))
    ledger.set_profile(profile())
    ledger.set_releases([])
    assert ledger.missing_data("crm_sync") == []


# -- the built context ---------------------------------------------------------------------------------------------
def test_the_context_keeps_the_newest_ten_events_in_chronological_order() -> None:
    ledger = EvidenceLedger()
    events = [event(code="x", at=NOW - timedelta(minutes=m)) for m in range(14)]
    ledger.absorb(payload("sync_events", count=14, events=events))
    ctx = ledger.build_context("crm_sync")
    assert len(ctx.sync_events) == 10
    times = [e.occurred_at for e in ctx.sync_events]
    assert times == sorted(times) and max(times) == NOW and min(times) == NOW - timedelta(minutes=9)


def test_records_are_unioned_by_id() -> None:
    ledger = EvidenceLedger()
    shared = event(code="invalid_grant")
    ledger.absorb(payload("sync_events", count=1, events=[shared]))
    ledger.absorb(payload("credential_state", count=1, events=[shared, event(code="http_429")]))
    assert len(ledger.build_context("crm_sync").sync_events) == 2


def test_the_cooldown_is_computed_from_the_events_in_the_context() -> None:
    ledger = EvidenceLedger()
    ledger.absorb(
        payload(
            "sync_events",
            count=1,
            events=[event(code="http_429", at=NOW - timedelta(minutes=5), retry_after=900)],
        )
    )
    assert ledger.build_context("crm_sync").cooldown_ends_at == NOW + timedelta(minutes=10)
    assert EvidenceLedger().build_context("crm_sync").cooldown_ends_at is None


# -- sufficiency --------------------------------------------------------------------------------------------------
def test_sufficiency_labels() -> None:
    ledger = EvidenceLedger()
    assert ledger.sufficiency("AUTHENTICATION", "crm_sync") == "NONE"
    ledger.absorb(payload("connector_status", count=1, connector=connector()))
    assert ledger.sufficiency("AUTHENTICATION", "crm_sync") == "THIN"
    ledger.absorb(payload("sync_events", count=1, events=[event()]))
    assert ledger.sufficiency("AUTHENTICATION", "crm_sync") == "SUFFICIENT"
    assert ledger.sufficiency("FIELD_MAPPING", "crm_sync") == "THIN"  # logs are part of that floor
    assert EvidenceLedger().sufficiency("UNKNOWN", None) == "NONE"
