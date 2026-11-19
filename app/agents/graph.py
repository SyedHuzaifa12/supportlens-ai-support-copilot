"""The LangGraph workflow: explicit nodes, typed state, bounded transitions.

::

    START -> validate_and_classify -> fetch_customer_context -> retrieve_knowledge
          -> diagnose_issue -+-> draft_resolution ----+
                             +-> draft_clarification -+-> verify_evidence_references
                                                          -> finalize_analysis -> END
    (any node that fails routes straight to finalize_analysis, which persists the failure)

The graph is a DAG - no loops - so it terminates by construction; a recursion limit and a wall
clock deadline are enforced on top. It uses sequential nodes (parallel customer-context and
retrieval is a possible later optimisation, deliberately not added now).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.nodes import classify, context, diagnose, finalize, resolve, retrieve, verify
from app.agents.nodes.common import TenantInvariantViolation, WorkflowDeps, guarded
from app.agents.state import (
    IMMUTABLE_KEYS,
    STATUS_RUNNING,
    SupportLensState,
    is_failed,
)
from app.schemas.context import TicketSnapshot

RECURSION_LIMIT = 25  # the graph has 8 nodes; this only guards against a future wiring mistake

N_CLASSIFY = classify.NODE
N_CONTEXT = context.NODE
N_RETRIEVE = retrieve.NODE
N_DIAGNOSE = diagnose.NODE
N_RESOLUTION = resolve.NODE_RESOLUTION
N_CLARIFICATION = resolve.NODE_CLARIFICATION
N_VERIFY = verify.NODE
N_FINALIZE = finalize.NODE


def _continue_or_finalize(next_node: str) -> Callable[[SupportLensState], str]:
    def route(state: SupportLensState) -> str:
        return N_FINALIZE if is_failed(state) else next_node

    return route


def route_after_diagnosis(state: SupportLensState) -> str:
    """Safe routing: no resolution is drafted from an insufficient or review-needed diagnosis."""
    if is_failed(state):
        return N_FINALIZE
    status = (state.get("diagnosis") or {}).get("status")
    if status in ("INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW"):
        return N_CLARIFICATION
    return N_RESOLUTION


def build_graph(deps: WorkflowDeps, started_monotonic: float) -> Any:
    # Typed as Any: LangGraph's overloaded add_node typing cannot see through the guarded wrapper.
    g: Any = StateGraph(SupportLensState)
    g.add_node(N_CLASSIFY, guarded(N_CLASSIFY, classify.OWNS, classify.make_node(deps), deps))
    g.add_node(N_CONTEXT, guarded(N_CONTEXT, context.OWNS, context.make_node(deps), deps))
    g.add_node(N_RETRIEVE, guarded(N_RETRIEVE, retrieve.OWNS, retrieve.make_node(deps), deps))
    g.add_node(N_DIAGNOSE, guarded(N_DIAGNOSE, diagnose.OWNS, diagnose.make_node(deps), deps))
    g.add_node(
        N_RESOLUTION, guarded(N_RESOLUTION, resolve.OWNS, resolve.make_resolution_node(deps), deps)
    )
    g.add_node(
        N_CLARIFICATION,
        guarded(N_CLARIFICATION, resolve.OWNS, resolve.make_clarification_node(deps), deps),
    )
    g.add_node(N_VERIFY, guarded(N_VERIFY, verify.OWNS, verify.make_node(deps), deps))
    g.add_node(
        N_FINALIZE,
        guarded(
            N_FINALIZE,
            finalize.OWNS,
            finalize.make_node(deps, started_monotonic),
            deps,
            terminal=True,
        ),
    )

    g.add_edge(START, N_CLASSIFY)
    for src, nxt in ((N_CLASSIFY, N_CONTEXT), (N_CONTEXT, N_RETRIEVE), (N_RETRIEVE, N_DIAGNOSE)):
        g.add_conditional_edges(src, _continue_or_finalize(nxt), {nxt: nxt, N_FINALIZE: N_FINALIZE})
    g.add_conditional_edges(
        N_DIAGNOSE,
        route_after_diagnosis,
        {N_RESOLUTION: N_RESOLUTION, N_CLARIFICATION: N_CLARIFICATION, N_FINALIZE: N_FINALIZE},
    )
    for drafter in (N_RESOLUTION, N_CLARIFICATION):
        g.add_conditional_edges(
            drafter, _continue_or_finalize(N_VERIFY), {N_VERIFY: N_VERIFY, N_FINALIZE: N_FINALIZE}
        )
    g.add_edge(N_VERIFY, N_FINALIZE)
    g.add_edge(N_FINALIZE, END)
    return g.compile()


def initial_state(deps: WorkflowDeps, ticket: TicketSnapshot) -> SupportLensState:
    return SupportLensState(
        run_id=str(deps.run_id),
        tenant_id=str(deps.tenant_id),
        ticket_id=str(deps.ticket_id),
        started_at=deps.clock().isoformat(),
        ticket=ticket.model_dump(mode="json"),
        workflow_status=STATUS_RUNNING,
        errors=[],
        node_timings=[],
        llm_usage=[],
        policy_adjustments=[],
    )


def assert_tenant_unchanged(initial: SupportLensState, final: SupportLensState) -> None:
    """The state-invariant check around the whole run (docs/03 section 6)."""
    for key in IMMUTABLE_KEYS:
        if final.get(key) != initial.get(key):
            raise TenantInvariantViolation(f"immutable state field {key!r} changed during the run")


def run_workflow(deps: WorkflowDeps, ticket: TicketSnapshot) -> SupportLensState:
    """Execute the graph for one ticket and verify the invariants afterwards."""
    if ticket.ticket_id != deps.ticket_id or not isinstance(deps.tenant_id, uuid.UUID):
        raise TenantInvariantViolation("ticket does not match the run being executed")
    started = deps.monotonic()
    graph = build_graph(deps, started)
    initial = initial_state(deps, ticket)
    final: SupportLensState = graph.invoke(
        dict(initial), config={"recursion_limit": RECURSION_LIMIT}
    )
    assert_tenant_unchanged(initial, final)
    return final
