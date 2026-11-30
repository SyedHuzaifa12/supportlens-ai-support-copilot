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

With ``ORCHESTRATION_MODE=supervisor`` the same nodes are driven by a ``supervise`` node instead
(:func:`build_supervisor_graph`): every worker returns to it, it picks the next eligible worker
(see :mod:`app.agents.supervisor`), and a failed worker still goes straight to finalisation.
Each worker runs at most once, so that graph also terminates by construction.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents import critic, supervisor
from app.agents.budgets import RunBudget, recursion_limit
from app.agents.llm_guard import SingleAttemptLLM
from app.agents.nodes import (
    classify,
    context,
    diagnose,
    finalize,
    refine,
    resolve,
    retrieve,
    verify,
)
from app.agents.nodes.common import TenantInvariantViolation, WorkflowDeps, guarded
from app.agents.state import (
    IMMUTABLE_KEYS,
    STATUS_RUNNING,
    SupportLensState,
    is_failed,
)
from app.schemas.context import TicketSnapshot

# The graph has 8 nodes (9 with the Knowledge Agent); the limit only guards a wiring mistake.
RECURSION_LIMIT = 25

N_CLASSIFY = classify.NODE
N_CONTEXT = context.NODE
N_RETRIEVE = retrieve.NODE
N_REFINE = refine.NODE
N_CRITIC = critic.NODE_CRITIC
N_REVISE = critic.NODE_REVISE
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


def route_after_critic(state: SupportLensState) -> str:
    """A ``CONTRADICTED`` verdict is owed exactly one revision; anything else resolves as before."""
    if is_failed(state):
        return N_FINALIZE
    return N_REVISE if critic.revision_pending(state) else route_after_diagnosis(state)


def build_graph(deps: WorkflowDeps, started_monotonic: float) -> Any:
    """The graph for the configured orchestration mode (``deterministic`` unless told otherwise)."""
    if deps.settings.orchestration_mode == "supervisor":
        return build_supervisor_graph(deps, started_monotonic)
    return build_deterministic_graph(deps, started_monotonic)


def build_deterministic_graph(deps: WorkflowDeps, started_monotonic: float) -> Any:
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
    # With the Knowledge Agent off the wiring is exactly the original: retrieve goes straight to
    # diagnosis, and no refine node exists in the graph at all.
    knowledge = deps.settings.knowledge_agent_enabled
    if knowledge:
        g.add_node(N_REFINE, guarded(N_REFINE, refine.OWNS, refine.make_node(deps), deps))
    chain = [(N_CLASSIFY, N_CONTEXT), (N_CONTEXT, N_RETRIEVE)]
    chain += (
        [(N_RETRIEVE, N_REFINE), (N_REFINE, N_DIAGNOSE)]
        if knowledge
        else [(N_RETRIEVE, N_DIAGNOSE)]
    )
    for src, nxt in chain:
        g.add_conditional_edges(src, _continue_or_finalize(nxt), {nxt: nxt, N_FINALIZE: N_FINALIZE})
    drafters = {
        N_RESOLUTION: N_RESOLUTION,
        N_CLARIFICATION: N_CLARIFICATION,
        N_FINALIZE: N_FINALIZE,
    }
    if deps.settings.critic_enabled:
        # diagnose -> critique -> [revise] -> draft. The critique node decides for itself whether
        # its criteria are met; each worker runs once, so there is no loop. With the Critic off none
        # of this exists and diagnosis goes straight to drafting, exactly as before.
        g.add_node(N_CRITIC, guarded(N_CRITIC, critic.OWNS, critic.make_critic_node(deps), deps))
        g.add_node(N_REVISE, guarded(N_REVISE, critic.OWNS, critic.make_revision_node(deps), deps))
        g.add_conditional_edges(
            N_DIAGNOSE,
            _continue_or_finalize(N_CRITIC),
            {N_CRITIC: N_CRITIC, N_FINALIZE: N_FINALIZE},
        )
        g.add_conditional_edges(N_CRITIC, route_after_critic, {N_REVISE: N_REVISE, **drafters})
        g.add_conditional_edges(N_REVISE, route_after_diagnosis, drafters)
    else:
        g.add_conditional_edges(N_DIAGNOSE, route_after_diagnosis, drafters)
    for drafter in (N_RESOLUTION, N_CLARIFICATION):
        g.add_conditional_edges(
            drafter, _continue_or_finalize(N_VERIFY), {N_VERIFY: N_VERIFY, N_FINALIZE: N_FINALIZE}
        )
    g.add_edge(N_VERIFY, N_FINALIZE)
    g.add_edge(N_FINALIZE, END)
    return g.compile()


N_SUPERVISE = supervisor.NODE


def _route_after_supervise(state: SupportLensState) -> str:
    """Map the supervisor's choice to a node.

    ``RESOLVE`` picks the drafter from the diagnosis in code (never the model); anything unknown,
    and ``FINISH``, ends in finalisation."""
    if is_failed(state):
        return N_FINALIZE
    worker = state.get("next_worker")
    if worker == "RESOLVE":
        return route_after_diagnosis(state)
    return {
        "TRIAGE": N_CLASSIFY,
        "EVIDENCE": N_CONTEXT,
        "RETRIEVE": N_RETRIEVE,
        "REFINE_RETRIEVAL": N_REFINE,
        "DIAGNOSE": N_DIAGNOSE,
        "CRITIC": N_CRITIC,
        "DIAGNOSE_REVISE": N_REVISE,
        "VERIFY": N_VERIFY,
    }.get(str(worker), N_FINALIZE)


def build_supervisor_graph(deps: WorkflowDeps, started_monotonic: float) -> Any:
    """Supervisor mode: ``START -> supervise -> <worker> -> supervise -> ... -> finalize``.

    The workers are the deterministic graph's own nodes, unchanged. Only the edges differ: after a
    worker the run goes back to ``supervise`` (or to finalisation if the worker failed), and
    ``supervise`` is the only node that decides what runs next.
    """
    settings = deps.settings
    config = supervisor.PolicyConfig.from_settings(settings)
    budget = RunBudget.from_settings(settings)
    g: Any = StateGraph(SupportLensState)
    g.add_node(
        N_SUPERVISE,
        guarded(
            N_SUPERVISE, supervisor.OWNS, supervisor.make_supervise_node(deps, config, budget), deps
        ),
    )
    g.add_node(N_CLASSIFY, guarded(N_CLASSIFY, classify.OWNS, classify.make_node(deps), deps))
    g.add_node(N_CONTEXT, guarded(N_CONTEXT, context.OWNS, context.make_node(deps), deps))
    g.add_node(N_RETRIEVE, guarded(N_RETRIEVE, retrieve.OWNS, retrieve.make_node(deps), deps))
    if config.knowledge_enabled:
        # Under the supervisor the rewrite is one provider attempt (its reserve is proven for one
        # request). Deterministic mode keeps the configured retries and repairs.
        refine_deps = replace(deps, llm=SingleAttemptLLM(deps.llm))
        g.add_node(N_REFINE, guarded(N_REFINE, refine.OWNS, refine.make_node(refine_deps), deps))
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

    workers = [
        N_CLASSIFY,
        N_CONTEXT,
        N_RETRIEVE,
        N_DIAGNOSE,
        N_RESOLUTION,
        N_CLARIFICATION,
        N_VERIFY,
    ]
    if config.knowledge_enabled:
        workers.append(N_REFINE)
    if config.critic_enabled:
        g.add_node(N_CRITIC, guarded(N_CRITIC, critic.OWNS, critic.make_critic_node(deps), deps))
        g.add_node(N_REVISE, guarded(N_REVISE, critic.OWNS, critic.make_revision_node(deps), deps))
        workers += [N_CRITIC, N_REVISE]
    g.add_edge(START, N_SUPERVISE)
    g.add_conditional_edges(
        N_SUPERVISE,
        _route_after_supervise,
        {name: name for name in [*workers, N_FINALIZE]},
    )
    for worker in workers:
        g.add_conditional_edges(
            worker,
            _continue_or_finalize(N_SUPERVISE),
            {N_SUPERVISE: N_SUPERVISE, N_FINALIZE: N_FINALIZE},
        )
    g.add_edge(N_FINALIZE, END)
    return g.compile()


def initial_state(deps: WorkflowDeps, ticket: TicketSnapshot) -> SupportLensState:
    state = SupportLensState(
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
        tool_calls=[],
        fallback_events=[],
    )
    if deps.settings.orchestration_mode == "supervisor":  # a deterministic run's state is unchanged
        state["steps_taken"] = 0
        state["supervisor_decisions"] = []
        state["workers_dispatched"] = []
    return state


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
    limit = (
        recursion_limit(deps.settings.max_worker_steps)
        if deps.settings.orchestration_mode == "supervisor"
        else RECURSION_LIMIT
    )
    final: SupportLensState = graph.invoke(dict(initial), config={"recursion_limit": limit})
    assert_tenant_unchanged(initial, final)
    return final
