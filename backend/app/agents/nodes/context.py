"""Node B - ``fetch_customer_context``.

Deterministic by default: calls the tenant-scoped customer-context service for the injected tenant
and the ticket's customer, and registers the results as customer evidence. No LLM is involved and no
causal conclusion is drawn; gaps are reported as ``missing_data``.

With ``EVIDENCE_AGENT_ENABLED=true`` the same node instead runs the bounded Evidence Agent
(:mod:`app.agents.evidence_agent`): the model picks among six read-only tools, the deterministic
evidence
floor is backfilled, and any failure falls back to the collection above. The output keys the rest
of the
workflow reads (``customer_context``, ``customer_evidence``) are identical in both modes.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from app.agents.evidence import EvidenceRegistry
from app.agents.evidence_agent import EvidenceUnavailableError, run_evidence_agent
from app.agents.nodes.common import FatalNodeError, WorkflowDeps, tenant_of
from app.agents.state import SupportLensState
from app.core.exceptions import ErrorCode
from app.schemas.analysis import TicketClassification
from app.schemas.context import TicketSnapshot
from app.services.customer_context_service import CustomerContextService

NODE = "fetch_customer_context"
OWNS = frozenset({"customer_context", "customer_evidence", "evidence_agent"})


def _agent_update(
    deps: WorkflowDeps,
    tenant: Any,
    ticket: TicketSnapshot,
    classification: TicketClassification,
) -> dict[str, Any]:
    try:
        outcome = run_evidence_agent(
            deps=deps, tenant=tenant, ticket=ticket, classification=classification
        )
    except (SQLAlchemyError, EvidenceUnavailableError) as exc:
        raise FatalNodeError(
            ErrorCode.CUSTOMER_CONTEXT_UNAVAILABLE,
            f"Customer records could not be read ({type(exc).__name__}).",
            retryable=True,
        ) from exc
    registry = EvidenceRegistry.build(ticket, outcome.context, [])
    update: dict[str, Any] = {
        "customer_context": outcome.context.model_dump(mode="json"),
        "customer_evidence": [r.model_dump(mode="json") for r in registry.customer_evidence()],
        "evidence_agent": outcome.summary.model_dump(mode="json"),
        "tool_calls": [t.model_dump(mode="json") for t in outcome.traces],
        "fallback_events": [e.model_dump(mode="json") for e in outcome.fallback_events],
    }
    if outcome.usage.calls:
        update["llm_usage"] = [outcome.usage.model_dump()]
    return update


def make_node(deps: WorkflowDeps) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        tenant = tenant_of(state, deps)
        ticket = TicketSnapshot.model_validate(state["ticket"])
        classification = TicketClassification.model_validate(state["classification"])
        if deps.settings.evidence_agent_enabled:
            return _agent_update(deps, tenant, ticket, classification)
        try:
            with deps.session_factory() as session:
                context = CustomerContextService(session).assemble(
                    tenant, ticket, classification.integration_key, deps.clock()
                )
        except SQLAlchemyError as exc:
            raise FatalNodeError(
                ErrorCode.CUSTOMER_CONTEXT_UNAVAILABLE,
                f"Customer records could not be read ({type(exc).__name__}).",
                retryable=True,
            ) from exc
        registry = EvidenceRegistry.build(ticket, context, [])
        return {
            "customer_context": context.model_dump(mode="json"),
            "customer_evidence": [r.model_dump(mode="json") for r in registry.customer_evidence()],
        }

    return node
