"""Node A - ``validate_and_classify``.

Asks the model to categorise the ticket and plan searches, then *validates the result with code*:
the model's integration key is never trusted. It is accepted only if it matches an integration the
ticket or customer actually has, so a ticket cannot steer customer-data queries toward an
integration it does not own. Tenant scope is not part of this node at all.

Failure policy: a provider failure (timeout, rate limit, outage, rejection) stops the run with a
typed retryable/final error; malformed output after the bounded repairs degrades to a
deterministic ``UNKNOWN`` classification (flagged) so the rest of the workflow can still try.
"""

from __future__ import annotations

from typing import Any

from app.agents.llm import InvalidAgentOutput, LLMError
from app.agents.nodes.common import (
    WorkflowDeps,
    llm_failure_update,
    make_error,
    tenant_of,
)
from app.agents.prompting import render_classification_user
from app.agents.prompts import load_prompt
from app.agents.state import SupportLensState
from app.core.exceptions import ErrorCode
from app.schemas.analysis import TicketClassification
from app.schemas.context import TicketSnapshot
from app.services.customer_context_service import CustomerContextService

NODE = "validate_and_classify"
OWNS = frozenset({"classification"})
MAX_OUTPUT_TOKENS = 1200  # classification needs a few hundred tokens; see diagnose.py
MAX_FLAGS = 5


def resolve_integration(
    ticket_key: str | None, model_key: str | None, known_keys: list[str]
) -> tuple[str | None, list[str]]:
    """Decide the integration used for customer-data queries, and say why.

    Precedence: the integration named on the ticket record; else the model's suggestion *if it is
    one of the customer's integrations*; else the customer's only integration; else ``None``.
    """
    flags: list[str] = []
    known = set(known_keys)
    if ticket_key:
        if model_key and model_key != ticket_key:
            flags.append("model_integration_ignored")
        if known and ticket_key not in known:
            flags.append("ticket_integration_not_on_customer_record")
        return ticket_key, flags
    if model_key and model_key in known:
        return model_key, flags
    if model_key:
        flags.append("model_integration_rejected_unknown_to_customer")
    if len(known_keys) == 1:
        flags.append("integration_inferred_from_customer_record")
        return known_keys[0], flags
    return None, flags


def clean_queries(queries: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for q in queries:
        text = " ".join(q.split())
        if len(text) >= 3:
            seen.setdefault(text, None)
    return list(seen)[:3]


def make_node(deps: WorkflowDeps) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        tenant = tenant_of(state, deps)
        ticket = TicketSnapshot.model_validate(state["ticket"])
        connector_status: str | None = None
        error_codes: list[str] = []
        with deps.session_factory() as session:
            service = CustomerContextService(session)
            known = service.known_integration_keys(tenant, ticket.customer_id)
            key = ticket.integration_key or (known[0] if len(known) == 1 else None)
            if key:  # categorisation hints from tenant-scoped records, never from the model
                connector = service.get_connector_status(tenant, ticket.customer_id, key)
                connector_status = connector.status if connector else None
                events = service.get_recent_sync_events(tenant, ticket.customer_id, key, limit=5)
                error_codes = list(dict.fromkeys(e.error_code for e in events if e.error_code))

        prompt = load_prompt("classification")
        update: dict[str, Any] = {}
        try:
            result = deps.llm.generate_structured(
                task="classification",
                system=prompt.system,
                user=render_classification_user(ticket, known, connector_status, error_codes),
                schema=TicketClassification,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                deadline=deps.deadline,
            )
            raw = result.parsed
            update["llm_usage"] = [result.usage.model_dump()]
        except InvalidAgentOutput as exc:
            raw = TicketClassification(
                issue_category="UNKNOWN", ambiguity_flags=["classification_output_invalid"]
            )
            update["errors"] = [
                make_error(ErrorCode.INVALID_AGENT_OUTPUT, NODE, exc.message, retryable=False)
            ]
        except LLMError as exc:
            return llm_failure_update(exc, NODE)

        key, flags = resolve_integration(ticket.integration_key, raw.integration_key, known)
        merged_flags = list(dict.fromkeys([*raw.ambiguity_flags, *flags]))[:MAX_FLAGS]
        classification = raw.model_copy(
            update={
                "integration_key": key,
                "search_queries": clean_queries(raw.search_queries),
                "ambiguity_flags": merged_flags,
            }
        )
        update["classification"] = classification.model_dump(mode="json")
        return update

    return node
