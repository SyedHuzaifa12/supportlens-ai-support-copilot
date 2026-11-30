"""Node G - ``verify_evidence_references``: the deterministic grounding gate.

A thin node around :class:`~app.safety.grounding.EvidenceVerificationService` (Day 4), which holds
every rule and documents what it can and cannot prove. No LLM is involved. The node's contract:

* a **hard** failure (unknown or invisible evidence, ineligible documentation, a broken diagnosis
  rule, an unsafe or unsupported action, a credential in the output) *withholds* the answer: the
  diagnosis becomes a ``NEEDS_HUMAN_REVIEW`` notice, the resolution is removed and no action is
  persisted;
* a **soft** failure (confidence or conflict rules) *downgrades* the answer visibly and keeps it
  reviewable;
* otherwise the result is ``VERIFIED``.

``check_references`` and ``withheld_diagnosis`` are re-exported because the Day 3 tests and the
workflow evaluation call them directly.
"""

from __future__ import annotations

from typing import Any

from app.agents.nodes.common import WorkflowDeps, tenant_of
from app.agents.state import SupportLensState
from app.safety.grounding import (
    EvidenceVerificationService,
    GroundingInput,
    check_references,
    withheld_diagnosis,
)
from app.schemas.analysis import (
    DiagnosisResult,
    KnowledgeCitation,
    ResolutionDraft,
    TicketClassification,
)
from app.schemas.context import CustomerContext, TicketSnapshot

NODE = "verify_evidence_references"
OWNS = frozenset({"verification", "diagnosis", "resolution"})

__all__ = ["NODE", "OWNS", "check_references", "make_node", "withheld_diagnosis"]


def make_node(deps: WorkflowDeps) -> Any:
    service = EvidenceVerificationService(deps.session_factory)

    def node(state: SupportLensState) -> dict[str, Any]:
        tenant = tenant_of(state, deps)
        outcome = service.verify(
            GroundingInput(
                tenant_id=tenant,
                run_id=deps.run_id,
                ticket=TicketSnapshot.model_validate(state["ticket"]),
                classification=TicketClassification.model_validate(state["classification"]),
                ctx=CustomerContext.model_validate(state["customer_context"]),
                citations=[
                    KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])
                ],
                diagnosis=DiagnosisResult.model_validate(state["diagnosis"]),
                resolution=(
                    ResolutionDraft.model_validate(state["resolution"])
                    if state.get("resolution")
                    else None
                ),
                now=deps.clock(),
                prior_adjustments=list(state.get("policy_adjustments", [])),
            )
        )
        update: dict[str, Any] = {"verification": outcome.verification.model_dump(mode="json")}
        update["diagnosis"] = outcome.diagnosis.model_dump(mode="json")
        # withheld => ``{}`` (never present an unverified draft); otherwise the (possibly
        # downgraded) resolution is carried forward unchanged in shape
        update["resolution"] = (
            outcome.resolution.model_dump(mode="json") if outcome.resolution is not None else {}
        )
        return update

    return node
