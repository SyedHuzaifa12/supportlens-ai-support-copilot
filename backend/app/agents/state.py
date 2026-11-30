"""Typed LangGraph state (docs/03 section 6).

``tenant_id``, ``run_id``, ``ticket_id`` and ``started_at`` are injected by the backend before the
graph starts and are **immutable**: :func:`app.agents.nodes.common.guarded` rejects any node
update that contains them, and :func:`app.agents.graph.run_workflow` re-checks them after the run.
Nodes return only the fields they own; ``errors``, ``node_timings``, ``llm_usage`` and
``policy_adjustments`` are append-only (list reducers).

The state holds plain JSON-compatible dicts (dumped Pydantic models), never SDK clients,
database sessions, provider secrets or raw prompts.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

IMMUTABLE_KEYS = frozenset({"tenant_id", "run_id", "ticket_id", "started_at"})

STATUS_RUNNING = "RUNNING"
STATUS_FAILED_RETRYABLE = "FAILED_RETRYABLE"
STATUS_FAILED_FINAL = "FAILED_FINAL"


class SupportLensState(TypedDict, total=False):
    # --- injected by the server; immutable ---------------------------------------------------
    run_id: str
    tenant_id: str
    ticket_id: str
    started_at: str
    # --- owned by nodes ----------------------------------------------------------------------
    ticket: dict[str, Any]
    classification: dict[str, Any]
    customer_context: dict[str, Any]
    customer_evidence: list[dict[str, Any]]
    retrieval_query: str
    retrieved_chunks: list[dict[str, Any]]
    retrieval_diagnostics: dict[str, Any]
    diagnosis: dict[str, Any]
    resolution: dict[str, Any]
    verification: dict[str, Any]
    final_result: dict[str, Any]
    #: Summary of the optional Evidence Agent (absent when it is not used).
    evidence_agent: dict[str, Any]
    #: Provenance of the optional Knowledge Agent (absent when it is not used).
    knowledge_agent: dict[str, Any]
    workflow_status: str
    # --- supervisor mode only (absent in deterministic mode) ----------------------------------
    #: The worker the supervise node chose; the graph routes on it.
    next_worker: str
    steps_taken: int
    #: Per-run supervisor bookkeeping: model calls made, bad proposals seen, whether it is disabled.
    supervisor: dict[str, Any]
    #: Result of the optional Critic (Phase 4; the policy already understands it).
    critique: dict[str, Any]
    # --- append-only -------------------------------------------------------------------------
    errors: Annotated[list[dict[str, Any]], operator.add]
    node_timings: Annotated[list[dict[str, Any]], operator.add]
    llm_usage: Annotated[list[dict[str, Any]], operator.add]
    policy_adjustments: Annotated[list[str], operator.add]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    fallback_events: Annotated[list[dict[str, Any]], operator.add]
    supervisor_decisions: Annotated[list[dict[str, Any]], operator.add]
    workers_dispatched: Annotated[list[str], operator.add]


def is_failed(state: SupportLensState) -> bool:
    return str(state.get("workflow_status", STATUS_RUNNING)).startswith("FAILED")
