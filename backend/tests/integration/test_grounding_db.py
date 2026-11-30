"""Grounding verification against a real database, and inside the real workflow.

Part 1 drives :class:`EvidenceVerificationService` directly with real tenant data: provenance and
visibility are re-read from PostgreSQL at verification time, scoped to tenant and customer.
Part 2 runs the whole workflow with a mocked model that misbehaves (credential in the reply,
over-confident diagnosis) and checks the persisted outcome.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from app.safety.grounding import GroundingInput
from app.schemas.analysis import (
    KnowledgeCitation,
)
from app.schemas.context import SyncEventView
from tests.conftest import ADMIN_URL, run_alembic, temporary_database
from tests.support.action_helpers import sql
from tests.support.groq_mock import RoutedTransport
from tests.support.grounding_world import World, codes, diag_citing, tamper
from tests.support.rag_helpers import seed_and_ingest
from tests.support.scenario_llm import SCENARIOS
from tests.support.workflow_helpers import NOW, analyse, get_run, make_client, routes_for


@pytest.fixture(scope="module")
def gdb(admin_available: bool) -> Iterator[str]:
    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        assert not seed_and_ingest(url).failed
        yield url


@pytest.fixture(scope="module")
def world(gdb: str) -> Iterator[World]:
    w = World(gdb)
    yield w
    w.engine.dispose()


# -- part 1: the service against real data ------------------------------------------------------------------
def test_a_well_supported_diagnosis_is_verified_and_rechecked_in_the_database(world: World) -> None:
    ids = [*world.ids("sync_event:")[:2], *world.ids("connector:")]
    out = world.service.verify(world.inputs(diag_citing(world, ids)))
    v = out.verification
    assert v.passed and v.disposition == "VERIFIED" and not v.issues
    assert v.checks_version == "day4.v1" and v.checked_records >= 3
    assert {"evidence_ids_in_registry", "customer_records_visible"} <= set(v.passed_checks)
    assert out.diagnosis.status == "DIAGNOSED" and not out.withheld


def test_an_id_the_run_never_received_is_withheld(world: World) -> None:
    other = sql(
        world.url, "SELECT id FROM sync_events WHERE tenant_id <> :t LIMIT 1", t=world.tenant
    )[0][0]
    ids = [*world.ids("sync_event:")[:1], f"sync_event:{other}"]
    out = world.service.verify(world.inputs(diag_citing(world, ids)))
    assert out.withheld and "UNKNOWN_EVIDENCE_ID" in codes(out)
    assert out.verification.disposition == "WITHHELD" and out.resolution is None
    assert out.diagnosis.status == "NEEDS_HUMAN_REVIEW"


def test_a_record_of_another_tenant_smuggled_into_the_run_is_caught_by_the_database_recheck(
    world: World,
) -> None:
    foreign = sql(
        world.url,
        "SELECT id, event_type, outcome, occurred_at FROM sync_events WHERE tenant_id <> :t LIMIT 1",
        t=world.tenant,
    )[0]
    smuggled = SyncEventView(
        event_id=foreign[0], event_type=foreign[1], outcome=foreign[2], occurred_at=foreign[3]
    )
    tampered = world.ctx.model_copy(update={"sync_events": [*world.ctx.sync_events, smuggled]})
    ids = [f"sync_event:{foreign[0]}", *world.ids("connector:")]
    out = world.service.verify(world.inputs(diag_citing(world, ids), ctx=tampered))
    # the registry (built from the tampered context) knows the id, but the tenant-scoped re-read does not
    assert out.withheld and "EVIDENCE_NOT_VISIBLE" in codes(out)
    assert "UNKNOWN_EVIDENCE_ID" not in codes(out)


def test_a_record_of_another_customer_in_the_same_tenant_is_not_accepted(world: World) -> None:
    other_customer = uuid.uuid4()
    sql(
        world.url,
        "INSERT INTO customers (id, tenant_id, external_ref, name, plan, status) "
        "VALUES (:c, :t, 'CUST-OTHER', 'Other Co', 'free', 'active')",
        c=other_customer,
        t=world.tenant,
    )
    integration = uuid.uuid4()
    sql(
        world.url,
        "INSERT INTO integrations (id, tenant_id, customer_id, integration_key, display_name, status) "
        "VALUES (:i, :t, :c, 'crm_sync', 'CRM', 'connected')",
        i=integration,
        t=world.tenant,
        c=other_customer,
    )
    event = uuid.uuid4()
    sql(
        world.url,
        "INSERT INTO sync_events (id, tenant_id, customer_id, integration_id, event_type, outcome, "
        "occurred_at) VALUES (:e, :t, :c, :i, 'sync_attempt', 'failure', now())",
        e=event,
        t=world.tenant,
        c=other_customer,
        i=integration,
    )
    smuggled = SyncEventView(
        event_id=event, event_type="sync_attempt", outcome="failure", occurred_at=NOW
    )
    tampered = world.ctx.model_copy(update={"sync_events": [*world.ctx.sync_events, smuggled]})
    ids = [f"sync_event:{event}", *world.ids("connector:")]
    out = world.service.verify(world.inputs(diag_citing(world, ids), ctx=tampered))
    assert out.withheld and "EVIDENCE_NOT_VISIBLE" in codes(
        out
    )  # tenant matches, customer does not


def test_fabricated_record_ids_of_every_kind_are_missing(world: World) -> None:
    event = world.ids("sync_event:")[0]
    uid = uuid.UUID(event.split(":")[1])
    missing, checked = world.service.missing_records(
        world.tenant, world.ticket.customer_id, [event]
    )  # type: ignore[union-attr]
    assert missing == [] and checked == 1
    missing, _ = world.service.missing_records(
        world.tenant,
        world.ticket.customer_id,
        [f"sync_event:{uuid.uuid4()}", f"release:{uuid.uuid4()}"],  # type: ignore[union-attr]
    )
    assert len(missing) == 2 and uid  # fabricated ids of every kind are missing


def test_global_release_records_verify_but_cannot_alone_support_a_diagnosis(world: World) -> None:
    releases = world.ids("release:")
    if not releases:
        pytest.skip("no release events in the context")
    missing, _ = world.service.missing_records(world.tenant, world.ticket.customer_id, releases)  # type: ignore[union-attr]
    assert missing == []
    d = diag_citing(world, releases[:1])
    out = world.service.verify(world.inputs(d))
    assert out.withheld and "DIAGNOSIS_EVIDENCE_RULE" in codes(out)  # not a customer record


# -- knowledge citations: eligibility is re-checked at verification time ------------------------------------
def kb_inputs(w: World, citation: KnowledgeCitation) -> GroundingInput:
    ids = [*w.ids("sync_event:")[:1], *w.ids("connector:"), citation.evidence_id]
    return w.inputs(diag_citing(w, ids), citations=[citation])


def test_an_eligible_runbook_citation_verifies(world: World) -> None:
    out = world.service.verify(kb_inputs(world, world.chunk("KB-RUNBOOK-AUTH-001")))
    assert out.verification.passed and out.verification.checked_citations == 1


def test_a_superseded_document_cannot_be_cited(world: World) -> None:
    cite = world.chunk("KB-RUNBOOK-AUTH-001")
    sql(
        world.url,
        "UPDATE knowledge_documents SET status = 'superseded' WHERE source_id = 'KB-RUNBOOK-AUTH-001'",
    )
    try:
        out = world.service.verify(kb_inputs(world, cite))
    finally:
        sql(
            world.url,
            "UPDATE knowledge_documents SET status = 'active' WHERE source_id = 'KB-RUNBOOK-AUTH-001'",
        )
    assert out.withheld and "CITATION_NOT_RESOLVABLE" in codes(out)


def test_a_document_that_is_not_yet_effective_cannot_be_cited(world: World) -> None:
    cite = world.chunk("KB-RELEASE-430")  # effective after the run's "now"
    out = world.service.verify(kb_inputs(world, cite))
    assert out.withheld and "CITATION_NOT_RESOLVABLE" in codes(out)


def test_an_expired_document_cannot_be_cited(world: World) -> None:
    cite = world.chunk("KB-RUNBOOK-AUTH-001")
    sql(
        world.url,
        "UPDATE knowledge_documents SET effective_from = '2020-01-01', effective_to = '2021-01-01' "
        "WHERE source_id = 'KB-RUNBOOK-AUTH-001'",
    )
    try:
        out = world.service.verify(kb_inputs(world, cite))
    finally:
        sql(
            world.url,
            "UPDATE knowledge_documents SET effective_from = NULL, effective_to = NULL "
            "WHERE source_id = 'KB-RUNBOOK-AUTH-001'",
        )
    assert out.withheld and "CITATION_NOT_RESOLVABLE" in codes(out)


def test_another_tenants_private_document_cannot_be_cited(world: World) -> None:
    cite = world.chunk("ORBIT-PRIVATE-RUNBOOK-001")
    out = world.service.verify(kb_inputs(world, cite))
    assert out.withheld and "CITATION_NOT_RESOLVABLE" in codes(out)
    # while the tenant's own private playbook is fine
    own = world.service.verify(kb_inputs(world, world.chunk("NORTHSTAR-PRIVATE-PLAYBOOK-001")))
    assert "CITATION_NOT_RESOLVABLE" not in codes(own)


def test_a_citation_that_was_not_retrieved_for_this_run_is_unknown(world: World) -> None:
    cite = world.chunk("KB-RUNBOOK-AUTH-001")
    ids = [*world.ids("sync_event:")[:1], *world.ids("connector:"), cite.evidence_id]
    out = world.service.verify(
        world.inputs(diag_citing(world, ids), citations=[])
    )  # never retrieved
    assert out.withheld and "UNKNOWN_EVIDENCE_ID" in codes(out)


def test_a_citation_whose_source_does_not_match_the_stored_chunk_is_rejected(world: World) -> None:
    cite = world.chunk("KB-RUNBOOK-AUTH-001").model_copy(update={"source_id": "KB-FAQ-SYNC-001"})
    out = world.service.verify(kb_inputs(world, cite))
    assert out.withheld and "CITATION_SOURCE_MISMATCH" in codes(out)


def test_malformed_citation_ids_are_unresolvable_not_errors(world: World) -> None:
    cite = world.chunk("KB-RUNBOOK-AUTH-001").model_copy(
        update={"evidence_id": "kb:'; DROP TABLE x;--"}
    )
    ids = [*world.ids("connector:"), cite.evidence_id]
    out = world.service.verify(world.inputs(diag_citing(world, ids), citations=[cite]))
    assert out.withheld  # rejected (unknown or unresolvable), never an exception


# -- part 2: inside the real workflow ---------------------------------------------------------------------------
def run_with(url: str, **overrides: Any) -> tuple[dict[str, Any], Any]:
    transport = RoutedTransport(routes_for("NS-1001", **overrides))
    client = make_client(url, transport)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
        actions = client.get(f"/api/v1/runs/{body['run_id']}/actions").json()["actions"]
        trail = client.get(f"/api/v1/runs/{body['run_id']}/audit").json()["events"]
    return {**run, "_actions": actions, "_trail": trail}, transport


def test_a_credential_in_the_drafted_reply_withholds_the_answer(gdb: str) -> None:
    def leak(c: dict[str, Any]) -> None:
        c["customer_reply_draft"] += " Use the token Bearer abcdef0123456789abcdef to reconnect."

    run, _ = run_with(gdb, resolution=tamper(SCENARIOS["NS-1001"]["resolution"], leak))
    assert (
        run["verification"]["disposition"] == "WITHHELD" and run["verification"]["passed"] is False
    )
    assert {i["code"] for i in run["verification"]["issues"]} == {"SENSITIVE_OUTPUT"}
    assert run["resolution"] is None and run["diagnosis"]["status"] == "NEEDS_HUMAN_REVIEW"
    assert run["status"] == "COMPLETED_NEEDS_ESCALATION" and run["_actions"] == []
    assert "abcdef0123456789abcdef" not in json.dumps(run)
    assert [e["event_type"] for e in run["_trail"]] == ["analysis.verification_failed"]


def test_an_overconfident_diagnosis_is_downgraded_not_discarded(gdb: str) -> None:
    def single_record(c: dict[str, Any]) -> None:
        h = c["hypotheses"][0]
        h["evidence_ids"] = h["evidence_ids"][:1]
        h["confidence"] = "HIGH"
        c["overall_confidence"] = "HIGH"

    run, _ = run_with(gdb, diagnosis=tamper(SCENARIOS["NS-1001"]["diagnosis"], single_record))
    v = run["verification"]
    assert v["disposition"] == "DOWNGRADED" and v["passed"] is True
    assert any("HIGH -> MEDIUM" in a for a in v["policy_adjustments"])
    assert run["diagnosis"]["hypotheses"][0]["confidence"] == "MEDIUM"
    assert run["diagnosis"]["overall_confidence"] == "MEDIUM"
    assert "Verifier" in run["diagnosis"]["confidence_rationale"]
    assert run["resolution"] is not None  # still reviewable by a human
    assert [e["event_type"] for e in run["_trail"]][0] == "analysis.verification_completed"


def test_contrary_customer_evidence_sends_the_diagnosis_to_review_and_drops_a_retry(
    gdb: str,
) -> None:
    def contradict(c: dict[str, Any]) -> None:
        h = c["hypotheses"][0]
        # cite a log both as support and as contrary evidence
        h["contrary_evidence_ids"] = h["evidence_ids"][:1]

    run, _ = run_with(gdb, diagnosis=tamper(SCENARIOS["NS-1001"]["diagnosis"], contradict))
    assert run["verification"]["disposition"] == "DOWNGRADED"
    assert run["diagnosis"]["status"] == "NEEDS_HUMAN_REVIEW"
    assert run["resolution"]["escalation_required"] is True
    assert run["verification"]["warnings"]


def test_a_record_deleted_after_retrieval_stops_verifying(gdb: str) -> None:
    w = World(gdb)
    try:
        event = w.ids("sync_event:")[-1]
        uid = uuid.UUID(event.split(":")[1])
        row = sql(gdb, "SELECT * FROM sync_events WHERE id = :e", e=uid)[0]
        missing, _ = w.service.missing_records(w.tenant, w.ticket.customer_id, [event])  # type: ignore[union-attr]
        assert missing == []
        sql(gdb, "DELETE FROM sync_events WHERE id = :e", e=uid)
        try:
            missing, _ = w.service.missing_records(w.tenant, w.ticket.customer_id, [event])  # type: ignore[union-attr]
            assert missing == [event]  # still in the run's registry, gone from the database
        finally:
            cols = "id, tenant_id, customer_id, integration_id, event_type, outcome, error_code, message, occurred_at, metadata"
            sql(
                gdb,
                f"INSERT INTO sync_events ({cols}) VALUES (:a, :b, :c, :d, :e, :f, :g, :h, :i, CAST(:j AS jsonb))",
                a=row[0],
                b=row[1],
                c=row[2],
                d=row[3],
                e=row[4],
                f=row[5],
                g=row[6],
                h=row[7],
                i=row[8],
                j=json.dumps(row[9]),
            )
    finally:
        w.engine.dispose()
