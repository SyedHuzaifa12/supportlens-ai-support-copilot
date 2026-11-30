"""Database-level guard rails that back up the application code.

These prove the database *itself* refuses the dangerous writes, independent of the repositories:
cross-tenant parent links, non-allowlisted actions, audit mutation, tenant-inconsistent chunks.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    AnalysisRun,
    AuditEvent,
    DocumentChunk,
    Integration,
    KnowledgeDocument,
    ProposedAction,
    ReleaseEvent,
    SyncEvent,
    Ticket,
)
from app.seed import ids

NS, ORBIT = "tenant_northstar", "tenant_orbit"
NOW = datetime(2026, 11, 18, tzinfo=UTC)
VEC = [0.01] * 384


@contextmanager
def rejected(session: Session) -> Iterator[None]:
    """Expect the database to refuse the statement; keep the outer transaction usable."""
    with pytest.raises((IntegrityError, DBAPIError)), session.begin_nested():
        yield
        session.flush()


def make_run(session: Session, tenant: str = NS, ref: str = "NS-1001") -> AnalysisRun:
    run = AnalysisRun(
        tenant_id=ids.tenant_id(tenant),
        ticket_id=ids.ticket_id(tenant, ref),
        status="QUEUED",
        input_snapshot={},
    )
    session.add(run)
    session.flush()
    return run


# -- composite tenant foreign keys -----------------------------------------------------------
def test_ticket_cannot_reference_a_customer_of_another_tenant(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            Ticket(
                tenant_id=ids.tenant_id(ORBIT),
                customer_id=ids.customer_id(NS, "CUST-1001"),  # a Northstar customer
                ticket_ref="OR-9999",
                subject="x",
                message="y",
                priority="low",
                status="open",
                created_at=NOW,
            )
        )


def test_run_cannot_reference_a_ticket_of_another_tenant(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            AnalysisRun(
                tenant_id=ids.tenant_id(ORBIT),
                ticket_id=ids.ticket_id(NS, "NS-1001"),
                status="QUEUED",
            )
        )


def test_integration_cannot_reference_a_customer_of_another_tenant(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            Integration(
                tenant_id=ids.tenant_id(ORBIT),
                customer_id=ids.customer_id(NS, "CUST-1004"),
                integration_key="crm_sync",
                display_name="x",
                status="connected",
            )
        )


def test_sync_event_must_belong_to_its_integrations_customer(db_session: Session) -> None:
    """Same tenant, but the event names a different customer than its integration's."""
    with rejected(db_session):
        db_session.add(
            SyncEvent(
                tenant_id=ids.tenant_id(NS),
                customer_id=ids.customer_id(NS, "CUST-1002"),
                integration_id=ids.integration_id(NS, "CUST-1001", "crm_sync"),
                event_type="sync_attempt",
                outcome="failure",
                occurred_at=NOW,
            )
        )


def test_sync_event_cannot_use_another_tenants_integration(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            SyncEvent(
                tenant_id=ids.tenant_id(ORBIT),
                customer_id=ids.customer_id(NS, "CUST-1001"),
                integration_id=ids.integration_id(NS, "CUST-1001", "crm_sync"),
                event_type="sync_attempt",
                outcome="failure",
                occurred_at=NOW,
            )
        )


def test_action_and_audit_cannot_cross_tenants(db_session: Session) -> None:
    run = make_run(db_session, NS)
    with rejected(db_session):
        db_session.add(
            ProposedAction(
                tenant_id=ids.tenant_id(ORBIT),
                analysis_run_id=run.id,  # Northstar run
                action_type="schedule_sync_retry",
                rationale="r",
                risk_level="low",
                idempotency_key=f"k-{uuid.uuid4()}",
            )
        )
    with rejected(db_session):
        db_session.add(
            AuditEvent(tenant_id=ids.tenant_id(ORBIT), analysis_run_id=run.id, event_type="x")
        )


# -- action allowlist and idempotency --------------------------------------------------------
@pytest.mark.parametrize(
    "bad", ["drop_database", "send_email", "refund_customer", "", "SCHEDULE_SYNC_RETRY"]
)
def test_non_allowlisted_action_types_are_rejected_by_the_database(
    db_session: Session, bad: str
) -> None:
    run = make_run(db_session)
    with rejected(db_session):
        db_session.add(
            ProposedAction(
                tenant_id=run.tenant_id,
                analysis_run_id=run.id,
                action_type=bad,
                rationale="r",
                risk_level="low",
                idempotency_key=f"k-{uuid.uuid4()}",
            )
        )


@pytest.mark.parametrize("action", ["schedule_sync_retry", "create_escalation"])
def test_allowlisted_actions_are_accepted_and_default_to_pending(
    db_session: Session, action: str
) -> None:
    run = make_run(db_session)
    pa = ProposedAction(
        tenant_id=run.tenant_id,
        analysis_run_id=run.id,
        action_type=action,
        rationale="r",
        risk_level="low",
        idempotency_key=f"k-{uuid.uuid4()}",
    )
    db_session.add(pa)
    db_session.flush()
    assert pa.approval_status == "pending"


def test_idempotency_key_is_unique(db_session: Session) -> None:
    run = make_run(db_session)

    def action() -> ProposedAction:
        return ProposedAction(
            tenant_id=run.tenant_id,
            analysis_run_id=run.id,
            action_type="schedule_sync_retry",
            rationale="r",
            risk_level="low",
            idempotency_key="dup-key-1",
        )

    db_session.add(action())
    db_session.flush()
    with rejected(db_session):
        db_session.add(action())


def test_invalid_status_values_are_rejected(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            AnalysisRun(
                tenant_id=ids.tenant_id(NS),
                ticket_id=ids.ticket_id(NS, "NS-1001"),
                status="DONE-ISH",
            )
        )
    run = make_run(db_session)
    with rejected(db_session):
        db_session.add(
            ProposedAction(
                tenant_id=run.tenant_id,
                analysis_run_id=run.id,
                action_type="create_escalation",
                rationale="r",
                risk_level="catastrophic",
                idempotency_key=f"k-{uuid.uuid4()}",
            )
        )


# -- audit log is append-only ----------------------------------------------------------------
def test_audit_events_can_be_appended_but_not_updated_or_deleted(db_session: Session) -> None:
    run = make_run(db_session)
    event = AuditEvent(
        tenant_id=run.tenant_id,
        analysis_run_id=run.id,
        event_type="analysis_started",
        event_payload={"k": "v"},
    )
    db_session.add(event)
    db_session.flush()

    with rejected(db_session):
        db_session.execute(
            text("UPDATE audit_events SET event_type = 'tampered' WHERE id = :id"),
            {"id": event.id},
        )
    with rejected(db_session):
        db_session.execute(text("DELETE FROM audit_events WHERE id = :id"), {"id": event.id})
    with rejected(db_session):
        db_session.execute(text("TRUNCATE audit_events"))

    still = db_session.execute(
        text("SELECT event_type FROM audit_events WHERE id = :id"), {"id": event.id}
    ).scalar_one()
    assert still == "analysis_started"


# -- knowledge visibility and chunk tenancy --------------------------------------------------
def _doc(**kw: object) -> KnowledgeDocument:
    base: dict[str, object] = {
        "source_id": f"TEST-{uuid.uuid4().hex[:8]}",
        "title": "t",
        "document_type": "faq",
        "content_hash": uuid.uuid4().hex + uuid.uuid4().hex,
        "status": "active",
    }
    base.update(kw)
    return KnowledgeDocument(**base)


def test_global_document_must_not_have_a_tenant(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(_doc(visibility="global", tenant_id=ids.tenant_id(NS)))


def test_tenant_document_must_have_a_tenant(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(_doc(visibility="tenant", tenant_id=None))


def test_duplicate_source_and_content_in_same_scope_is_rejected(db_session: Session) -> None:
    kw = {"visibility": "global", "tenant_id": None, "source_id": "DUP-1", "content_hash": "a" * 64}
    db_session.add(_doc(**kw))
    db_session.flush()
    with rejected(db_session):
        db_session.add(_doc(**kw))


def test_same_source_and_content_is_allowed_in_different_scopes(db_session: Session) -> None:
    h = "b" * 64
    db_session.add(_doc(visibility="global", tenant_id=None, source_id="SCOPE-1", content_hash=h))
    db_session.add(
        _doc(visibility="tenant", tenant_id=ids.tenant_id(NS), source_id="SCOPE-1", content_hash=h)
    )
    db_session.add(
        _doc(
            visibility="tenant", tenant_id=ids.tenant_id(ORBIT), source_id="SCOPE-1", content_hash=h
        )
    )
    db_session.flush()  # no violation


def test_effective_window_must_be_ordered(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            _doc(
                visibility="global",
                tenant_id=None,
                effective_from=datetime(2026, 5, 1, tzinfo=UTC),
                effective_to=datetime(2026, 4, 1, tzinfo=UTC),
            )
        )


def _chunk(
    document_id: uuid.UUID, tenant_id: uuid.UUID | None, embedding: list[float] = VEC
) -> DocumentChunk:
    return DocumentChunk(
        document_id=document_id,
        tenant_id=tenant_id,
        chunk_index=0,
        content="c",
        embedding=embedding,
        content_hash="c" * 64,
    )


def test_chunk_tenant_must_match_document_tenant(db_session: Session) -> None:
    global_doc = _doc(visibility="global", tenant_id=None)
    ns_doc = _doc(visibility="tenant", tenant_id=ids.tenant_id(NS))
    db_session.add_all([global_doc, ns_doc])
    db_session.flush()

    # correct pairings are accepted
    db_session.add(_chunk(global_doc.id, None))
    db_session.add(_chunk(ns_doc.id, ids.tenant_id(NS)))
    db_session.flush()

    # a chunk may not claim a different tenant than its document...
    with rejected(db_session):
        db_session.add(_chunk(ns_doc.id, ids.tenant_id(ORBIT)))
    # ...nor become global when its document is private to a tenant...
    with rejected(db_session):
        db_session.add(_chunk(ns_doc.id, None))
    # ...nor become tenant-private when its document is global.
    with rejected(db_session):
        db_session.add(_chunk(global_doc.id, ids.tenant_id(NS)))


def test_wrong_embedding_dimension_is_rejected(db_session: Session) -> None:
    doc = _doc(visibility="global", tenant_id=None)
    db_session.add(doc)
    db_session.flush()
    with rejected(db_session):
        db_session.add(_chunk(doc.id, None, embedding=[0.1] * 383))


def test_document_tenant_ownership_is_immutable(db_session: Session) -> None:
    doc = _doc(visibility="tenant", tenant_id=ids.tenant_id(NS))
    db_session.add(doc)
    db_session.flush()
    with rejected(db_session):
        db_session.execute(
            text("UPDATE knowledge_documents SET tenant_id = :t WHERE id = :id"),
            {"t": ids.tenant_id(ORBIT), "id": doc.id},
        )
    with rejected(db_session):
        db_session.execute(
            text(
                "UPDATE knowledge_documents SET visibility = 'global', tenant_id = NULL "
                "WHERE id = :id"
            ),
            {"id": doc.id},
        )


def test_release_events_are_global_only(db_session: Session) -> None:
    with rejected(db_session):
        db_session.add(
            ReleaseEvent(
                integration_key="crm_sync", summary="s", occurred_at=NOW, visibility="tenant"
            )
        )
