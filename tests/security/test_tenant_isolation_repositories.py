"""Tenant A must never read or write tenant B's records through any repository.

Each test pairs a *positive control* (the owning tenant can see the record) with the negative
(the other tenant cannot), so a passing test cannot mean "the query is simply broken".
"""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from app.core.exceptions import TenantMismatchError
from app.db.models import AnalysisRun, AuditEvent, ProposedAction, Ticket
from app.db.repositories import (
    AnalysisRunRepository,
    ApplicationLogRepository,
    AuditEventRepository,
    CustomerRepository,
    IntegrationRepository,
    KnowledgeDocumentRepository,
    ProposedActionRepository,
    ReleaseEventRepository,
    SyncEventRepository,
    TicketRepository,
)
from app.seed import ids

NS, OR = "tenant_northstar", "tenant_orbit"
NS_ID, OR_ID = ids.tenant_id(NS), ids.tenant_id(OR)


# -- tickets and customers ----------------------------------------------------
def test_ticket_get_is_tenant_scoped(db_session: Session) -> None:
    ns_ticket = ids.ticket_id(NS, "NS-1001")
    assert TicketRepository(db_session, NS_ID).get(ns_ticket) is not None  # control
    assert TicketRepository(db_session, OR_ID).get(ns_ticket) is None
    assert TicketRepository(db_session, OR_ID).get_with_customer(ns_ticket) is None
    assert TicketRepository(db_session, OR_ID).get_by_ref("NS-1001") is None


def test_ticket_listing_never_crosses_tenants(db_session: Session) -> None:
    ns = TicketRepository(db_session, NS_ID).list_with_customer(limit=200)
    orbit = TicketRepository(db_session, OR_ID).list_with_customer(limit=200)
    assert len(ns) == 7 and len(orbit) == 2
    assert {t.tenant_id for t in ns} == {NS_ID}
    assert {t.tenant_id for t in orbit} == {OR_ID}
    assert {t.ticket_ref for t in orbit} == {"OR-2001", "OR-2002"}


def test_related_tickets_are_scoped_even_for_a_foreign_customer_id(db_session: Session) -> None:
    acme = ids.customer_id(NS, "CUST-1001")
    own = TicketRepository(db_session, NS_ID).list_related(customer_id=acme, integration_key=None)
    assert {t.ticket_ref for t in own} == {"NS-1001", "NS-0911"}
    assert (
        TicketRepository(db_session, OR_ID).list_related(customer_id=acme, integration_key=None)
        == []
    )


def test_customer_lookups_are_tenant_scoped(db_session: Session) -> None:
    acme = ids.customer_id(NS, "CUST-1001")
    assert CustomerRepository(db_session, NS_ID).get(acme) is not None  # control
    assert CustomerRepository(db_session, OR_ID).get(acme) is None
    assert CustomerRepository(db_session, OR_ID).get_by_external_ref("CUST-1001") is None
    assert CustomerRepository(db_session, OR_ID).get_by_external_ref("CUST-2001") is not None


# -- operational evidence ----------------------------------------------------
def test_integrations_are_tenant_scoped(db_session: Session) -> None:
    acme = ids.customer_id(NS, "CUST-1001")
    assert len(IntegrationRepository(db_session, NS_ID).list_for_customer(acme)) == 1  # control
    assert IntegrationRepository(db_session, OR_ID).list_for_customer(acme) == []
    assert IntegrationRepository(db_session, OR_ID).get_for_customer(acme, "crm_sync") is None


def test_sync_events_are_tenant_scoped(db_session: Session) -> None:
    acme = ids.customer_id(NS, "CUST-1001")
    own = SyncEventRepository(db_session, NS_ID).recent_for_integration(
        customer_id=acme, integration_key="crm_sync", limit=50
    )
    assert len(own) == 6 and all(e.tenant_id == NS_ID for e in own)  # control
    assert (
        SyncEventRepository(db_session, OR_ID).recent_for_integration(
            customer_id=acme, integration_key="crm_sync", limit=50
        )
        == []
    )
    assert SyncEventRepository(db_session, OR_ID).recent_for_customer(customer_id=acme) == []


def test_orbit_events_never_appear_in_northstar_queries(db_session: Session) -> None:
    """Orbit has its own invalid_grant events; Northstar's repository must not surface them."""
    evergreen = ids.customer_id(OR, "CUST-2001")
    assert (
        len(
            SyncEventRepository(db_session, OR_ID).recent_for_integration(
                customer_id=evergreen, integration_key="crm_sync"
            )
        )
        == 3
    )  # control
    assert (
        SyncEventRepository(db_session, NS_ID).recent_for_integration(
            customer_id=evergreen, integration_key="crm_sync"
        )
        == []
    )


def test_application_logs_are_tenant_scoped(db_session: Session) -> None:
    acme = ids.customer_id(NS, "CUST-1001")
    assert len(ApplicationLogRepository(db_session, NS_ID).recent(customer_id=acme)) == 4  # control
    assert ApplicationLogRepository(db_session, OR_ID).recent(customer_id=acme) == []
    assert (
        ApplicationLogRepository(db_session, OR_ID).recent(
            customer_id=acme, integration_key="crm_sync"
        )
        == []
    )


def test_release_events_are_global_and_unscoped_by_design(db_session: Session) -> None:
    events = ReleaseEventRepository(db_session).recent(integration_key="crm_sync")
    assert {e.release_name for e in events} >= {"CRM Contact Sync 4.2.0"}
    assert ReleaseEventRepository(db_session).recent(integration_key="slack_notify") == []


# -- knowledge documents ----------------------------------------------------
def test_private_documents_are_visible_only_to_their_owner(db_session: Session) -> None:
    ns_docs = {d.source_id for d in KnowledgeDocumentRepository(db_session, NS_ID).list_visible()}
    or_docs = {d.source_id for d in KnowledgeDocumentRepository(db_session, OR_ID).list_visible()}
    # controls: each tenant sees its own private doc
    assert "NORTHSTAR-PRIVATE-PLAYBOOK-001" in ns_docs
    assert "ORBIT-PRIVATE-RUNBOOK-001" in or_docs
    # isolation
    assert "ORBIT-PRIVATE-RUNBOOK-001" not in ns_docs
    assert "NORTHSTAR-PRIVATE-PLAYBOOK-001" not in or_docs
    # both see the explicitly global corpus
    shared = {"KB-RUNBOOK-AUTH-001", "KB-RUNBOOK-MAPPING-001", "KB-POLICY-SUPPORT-001"}
    assert shared <= ns_docs and shared <= or_docs
    assert len(ns_docs) == len(or_docs) == 14  # 13 global + 1 private each


def test_document_get_respects_visibility(db_session: Session) -> None:
    orbit_doc = ids.document_id(OR, "ORBIT-PRIVATE-RUNBOOK-001")
    assert KnowledgeDocumentRepository(db_session, OR_ID).get(orbit_doc) is not None  # control
    assert KnowledgeDocumentRepository(db_session, NS_ID).get(orbit_doc) is None
    assert (
        KnowledgeDocumentRepository(db_session, NS_ID).get_by_source_id("ORBIT-PRIVATE-RUNBOOK-001")
        is None
    )


def test_document_listing_filters_compose_with_visibility(db_session: Session) -> None:
    repo = KnowledgeDocumentRepository(db_session, NS_ID)
    runbooks = repo.list_visible(
        integration_key="crm_sync", document_type="runbook", status="active"
    )
    ids_ = {d.source_id for d in runbooks}
    assert "KB-RUNBOOK-AUTH-001" in ids_
    assert "KB-RUNBOOK-RATELIMIT-001" not in ids_  # superseded
    assert "KB-RUNBOOK-SLACK-001" not in ids_  # other integration
    assert "ORBIT-PRIVATE-RUNBOOK-001" not in ids_  # other tenant


def test_repository_refuses_non_uuid_tenant(db_session: Session) -> None:
    with pytest.raises(TypeError):
        KnowledgeDocumentRepository(db_session, "tenant_orbit")  # type: ignore[arg-type]


# -- runs, actions, audit (created inside the test's rolled-back transaction) ----------------------
def _ns_run(session: Session) -> AnalysisRun:
    run = AnalysisRunRepository(session, NS_ID).add(
        AnalysisRun(ticket_id=ids.ticket_id(NS, "NS-1001"), status="QUEUED")
    )
    session.flush()
    return run


def test_runs_are_tenant_scoped(db_session: Session) -> None:
    run = _ns_run(db_session)
    assert AnalysisRunRepository(db_session, NS_ID).get(run.id) is not None  # control
    assert AnalysisRunRepository(db_session, OR_ID).get(run.id) is None
    ticket = ids.ticket_id(NS, "NS-1001")
    assert len(AnalysisRunRepository(db_session, NS_ID).list_for_ticket(ticket)) == 1
    assert AnalysisRunRepository(db_session, OR_ID).list_for_ticket(ticket) == []


def test_actions_are_tenant_scoped(db_session: Session) -> None:
    run = _ns_run(db_session)
    action = ProposedActionRepository(db_session, NS_ID).add(
        ProposedAction(
            analysis_run_id=run.id,
            action_type="create_escalation",
            rationale="r",
            risk_level="low",
            idempotency_key="iso-test-1",
        )
    )
    db_session.flush()
    assert ProposedActionRepository(db_session, NS_ID).get(action.id) is not None  # control
    assert ProposedActionRepository(db_session, OR_ID).get(action.id) is None
    assert ProposedActionRepository(db_session, OR_ID).list_for_run(run.id) == []
    assert ProposedActionRepository(db_session, OR_ID).get_by_idempotency_key("iso-test-1") is None
    assert (
        ProposedActionRepository(db_session, NS_ID).get_by_idempotency_key("iso-test-1") is not None
    )


def test_audit_events_are_tenant_scoped(db_session: Session) -> None:
    run = _ns_run(db_session)
    event = AuditEventRepository(db_session, NS_ID).append(
        AuditEvent(analysis_run_id=run.id, event_type="analysis_started")
    )
    db_session.flush()
    assert AuditEventRepository(db_session, NS_ID).get(event.id) is not None  # control
    assert [e.id for e in AuditEventRepository(db_session, NS_ID).list_for_run(run.id)] == [
        event.id
    ]
    assert AuditEventRepository(db_session, OR_ID).get(event.id) is None
    assert AuditEventRepository(db_session, OR_ID).list_for_run(run.id) == []


# -- writes ----------------------------------------------------
@pytest.mark.parametrize(
    ("repo_cls", "entity"),
    [
        (TicketRepository, lambda: Ticket(tenant_id=OR_ID)),
        (AnalysisRunRepository, lambda: AnalysisRun(tenant_id=OR_ID, status="QUEUED")),
        (AuditEventRepository, lambda: AuditEvent(tenant_id=OR_ID, event_type="x")),
    ],
)
def test_repositories_refuse_to_stage_another_tenants_entity(
    db_session: Session, repo_cls: type, entity: object
) -> None:
    with pytest.raises(TenantMismatchError):
        repo_cls(db_session, NS_ID).add(entity())  # type: ignore[operator]
    assert not db_session.new  # nothing was staged
