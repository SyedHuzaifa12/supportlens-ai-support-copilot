"""Helpers for driving the Evidence Agent loop directly against a database with a scripted model."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.agents.evidence_agent import EvidenceAgentOutcome, run_evidence_agent
from app.schemas.agentic import ExecutionMode
from app.schemas.analysis import TicketClassification
from app.seed import ids
from app.services.customer_context_service import CustomerContextService
from tests.support.groq_mock import ScriptedTransport
from tests.support.tool_mock import NOW, done_completion, make_deps

NS, OR = "tenant_northstar", "tenant_orbit"


def snapshot(session: Session, ref: str = "NS-1001", tenant: str = NS) -> Any:
    snap = CustomerContextService(session).ticket_snapshot(
        ids.tenant_id(tenant), ids.ticket_id(tenant, ref)
    )
    assert snap is not None
    return snap


def classify(
    category: str = "AUTHENTICATION", key: str | None = "crm_sync", required: tuple[str, ...] = ()
) -> TicketClassification:
    return TicketClassification(
        issue_category=category,  # type: ignore[arg-type]
        integration_key=key,
        required_context=list(required),  # type: ignore[arg-type]
    )


def run(
    session: Session,
    db_url: str,
    steps: tuple[Any, ...],
    *,
    ref: str = "NS-1001",
    tenant: str = NS,
    category: str = "AUTHENTICATION",
    key: str | None = "crm_sync",
    required: tuple[str, ...] = (),
    llm: Any = None,
    llm_settings: dict[str, Any] | None = None,
    deadline_seconds: float = 120.0,
    **settings: Any,
) -> tuple[EvidenceAgentOutcome, ScriptedTransport]:
    snap = snapshot(session, ref, tenant)
    transport = ScriptedTransport(*steps) if steps else ScriptedTransport(done_completion())
    deps = make_deps(
        db_url,
        transport,
        tenant_id=ids.tenant_id(tenant),
        ticket_id=snap.ticket_id,
        llm=llm,
        llm_settings=llm_settings,
        deadline_seconds=deadline_seconds,
        **settings,
    )
    outcome = run_evidence_agent(
        deps=deps,
        tenant=ids.tenant_id(tenant),
        ticket=snap,
        classification=classify(category, key, required),
    )
    return outcome, transport


def assembled(session: Session, ref: str = "NS-1001", tenant: str = NS) -> Any:
    snap = snapshot(session, ref, tenant)
    return CustomerContextService(session).assemble(
        ids.tenant_id(tenant), snap, snap.integration_key, NOW
    )


def model_traces(o: EvidenceAgentOutcome) -> list[Any]:
    return [t for t in o.traces if t.execution_mode is ExecutionMode.MODEL_SELECTED]


def floor_traces(o: EvidenceAgentOutcome) -> list[Any]:
    return [t for t in o.traces if t.execution_mode is ExecutionMode.DETERMINISTIC_FLOOR]
