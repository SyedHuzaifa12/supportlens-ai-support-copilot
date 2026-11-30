"""Node D - ``diagnose_issue``.

Gives the model the ticket, the customer's records and the retrieved documentation as *separate,
labelled, escaped* sections and asks for a typed :class:`DiagnosisResult`. Deterministic checks
run inside the LLM loop (a violation gets one bounded repair attempt):

* every evidence ID must exist in this run's registry (and the provider schema already restricts
  the ID fields to that set, so a strict-mode model cannot even emit another ID);
* a *confirmed fact* must cite at least one customer record (connector / sync event / log /
  profile): a document or the customer's own claim cannot confirm what happened;
* ``DIAGNOSED`` needs a primary hypothesis that cites a customer record, and no diagnosis or
  hypothesis ranking is allowed at all when no customer-specific record exists.

Output that is still invalid after the repairs fails the run (``INVALID_AGENT_OUTPUT``); it is
never presented as a diagnosis.
"""

from __future__ import annotations

from typing import Any

from app.agents.evidence import EvidenceRegistry
from app.agents.llm import LLMError
from app.agents.nodes.common import WorkflowDeps, llm_failure_update, tenant_of
from app.agents.nodes.retrieve import retrieval_note
from app.agents.prompting import render_diagnosis_user
from app.agents.prompts import load_prompt
from app.agents.state import SupportLensState
from app.schemas.analysis import (
    DiagnosisResult,
    KnowledgeCitation,
    RetrievalSummary,
    TicketClassification,
)
from app.schemas.context import CustomerContext, TicketSnapshot

NODE = "diagnose_issue"
OWNS = frozenset({"diagnosis"})
#: Caps the model's output (reasoning included). Providers count the cap against per-minute token
#: budgets, so it is kept as low as the task allows rather than at the global maximum.
MAX_OUTPUT_TOKENS = 3000


def unknown_id_problems(d: DiagnosisResult, registry: EvidenceRegistry) -> list[str]:
    unknown = [i for i in d.cited_ids() if i not in registry]
    if not unknown:
        return []
    shown = ", ".join(unknown[:4])
    return [f"these evidence ids are not in <allowed_evidence_ids>: {shown}. Cite only listed ids"]


def structure_problems(
    d: DiagnosisResult, registry: EvidenceRegistry, ctx: CustomerContext
) -> list[str]:
    """Rules about *what kind* of evidence supports which claim."""
    problems: list[str] = []
    fact_ids = registry.customer_fact_ids()
    confirmable = registry.confirmable_ids()
    for fact in d.confirmed_facts:
        if not set(fact.evidence_ids) & confirmable:
            problems.append(
                "a confirmed_fact must cite at least one structured record (a customer, "
                "connector, sync_event, app_log or release id), not only documentation or the "
                f"ticket text: {fact.statement[:60]!r}"
            )
    if d.status in ("DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES"):
        if not ctx.has_structured_evidence:
            problems.append(
                f"{d.status} is not allowed because no customer-specific records exist "
                "(no connector, sync events or logs); use INSUFFICIENT_EVIDENCE and list what is "
                "missing"
            )
        elif d.status == "DIAGNOSED" and not set(d.hypotheses[0].evidence_ids) & fact_ids:
            problems.append(
                "for DIAGNOSED the first hypothesis must cite at least one customer record "
                "(connector:, sync_event:, app_log: or customer: id)"
            )
    return problems


def evidence_problems(
    d: DiagnosisResult, registry: EvidenceRegistry, ctx: CustomerContext
) -> list[str]:
    """All deterministic evidence rules (used by the LLM repair loop)."""
    return [*unknown_id_problems(d, registry), *structure_problems(d, registry, ctx)]


def make_node(deps: WorkflowDeps) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        tenant_of(state, deps)  # invariant check only
        ticket = TicketSnapshot.model_validate(state["ticket"])
        classification = TicketClassification.model_validate(state["classification"])
        ctx = CustomerContext.model_validate(state["customer_context"])
        citations = [KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])]
        summary = RetrievalSummary.model_validate(state.get("retrieval_diagnostics", {}))
        registry = EvidenceRegistry.build(ticket, ctx, citations)
        aliases = registry.alias_map()  # short IDs shown to the model; mapped back on parse

        prompt = load_prompt("diagnosis")
        user = render_diagnosis_user(
            ticket, classification, ctx, registry, citations, retrieval_note(summary)
        )
        try:
            result = deps.llm.generate_structured(
                task="diagnosis",
                system=prompt.system,
                user=user,
                schema=DiagnosisResult,
                validator=lambda parsed: evidence_problems(parsed, registry, ctx),
                evidence_ids=list(aliases),
                id_aliases=aliases,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                deadline=deps.deadline,
            )
        except LLMError as exc:
            return llm_failure_update(exc, NODE)
        return {
            "diagnosis": result.parsed.model_dump(mode="json"),
            "llm_usage": [result.usage.model_dump()],
        }

    return node
