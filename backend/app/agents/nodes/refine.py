"""Node C2 - ``refine_retrieval`` (Knowledge Agent; only wired into the graph when it is enabled).

Sits between ``retrieve_knowledge`` and ``diagnose_issue``. It assesses the first pass and, if
that was weak, makes at most one extra retrieval with a rewritten query (see
:mod:`app.agents.knowledge_agent`). It never fails the run: every problem keeps the first-pass
result and is recorded as a fallback event.
"""

from __future__ import annotations

from typing import Any

from app.agents.knowledge_agent import refine_retrieval
from app.agents.nodes.common import WorkflowDeps, tenant_of
from app.agents.state import SupportLensState

NODE = "refine_retrieval"
OWNS = frozenset({"retrieved_chunks", "retrieval_diagnostics", "knowledge_agent"})


def make_node(deps: WorkflowDeps) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        return refine_retrieval(deps, tenant_of(state, deps), state)

    return node
