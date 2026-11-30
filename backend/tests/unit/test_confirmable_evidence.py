"""What may back a confirmed fact vs. what may back a diagnosis (found in live runs)."""

from __future__ import annotations

import uuid
from typing import Any

from app.agents.evidence import EvidenceRegistry
from app.agents.nodes.diagnose import structure_problems
from app.schemas.analysis import DiagnosisResult
from tests.unit.test_sanitize_and_evidence import citation, context, ticket
from tests.unit.test_workflow_units import connector, event

RELEASE = f"release:{uuid.UUID(int=7)}"
KB = f"kb:{uuid.UUID(int=101)}"
CONNECTOR = f"connector:{uuid.UUID(int=3)}"
EVENT = f"sync_event:{uuid.UUID(int=501)}"


def setup() -> tuple[EvidenceRegistry, Any]:
    ctx = context(connector=connector("rate_limited"), sync_events=[event(1, "http_429")])
    return EvidenceRegistry.build(ticket(), ctx, [citation()]), ctx


def diag(
    hypothesis_ids: list[str], fact_ids: list[str], status: str = "DIAGNOSED"
) -> DiagnosisResult:
    return DiagnosisResult(
        status=status,  # type: ignore[arg-type]
        summary="The connector is being rate limited.",
        overall_confidence="HIGH" if status == "DIAGNOSED" else "MEDIUM",
        confidence_rationale="Records and documentation agree.",
        hypotheses=[
            {
                "title": "Rate limiting",
                "explanation": "HTTP 429 responses are recorded for the connector.",
                "confidence": "HIGH" if status == "DIAGNOSED" else "MEDIUM",
                "evidence_ids": hypothesis_ids,
            }
        ],
        confirmed_facts=[
            {"statement": "A relevant release note exists.", "evidence_ids": fact_ids}
        ],
    )


def test_release_events_are_confirmable_but_not_customer_specific() -> None:
    reg, _ = setup()
    assert RELEASE in reg.confirmable_ids() and RELEASE not in reg.customer_fact_ids()
    assert reg.customer_fact_ids() < reg.confirmable_ids()
    assert (
        KB not in reg.confirmable_ids()
        and f"ticket:{ticket().ticket_id}" not in reg.confirmable_ids()
    )


def test_a_fact_about_a_release_may_cite_the_release_record() -> None:
    """The first live NS-1002 run did exactly this and was wrongly rejected."""
    reg, ctx = setup()
    assert structure_problems(diag([EVENT, CONNECTOR], [RELEASE]), reg, ctx) == []


def test_documentation_or_the_ticket_still_cannot_confirm_a_fact() -> None:
    reg, ctx = setup()
    for weak in ([KB], [f"ticket:{ticket().ticket_id}"], [KB, f"ticket:{ticket().ticket_id}"]):
        assert any("confirmed_fact" in p for p in structure_problems(diag([EVENT], weak), reg, ctx))


def test_a_release_record_alone_cannot_support_a_diagnosis() -> None:
    """Release notes describe the product, not what happened to this customer."""
    reg, ctx = setup()
    problems = structure_problems(diag([RELEASE], [RELEASE]), reg, ctx)
    assert any("first hypothesis" in p for p in problems)
    assert (
        structure_problems(diag([RELEASE, EVENT], [RELEASE]), reg, ctx) == []
    )  # with a customer record


def test_documentation_alone_still_cannot_support_a_diagnosis() -> None:
    reg, ctx = setup()
    assert any(
        "first hypothesis" in p for p in structure_problems(diag([KB], [CONNECTOR]), reg, ctx)
    )
