"""The abstention scorer: traceable profile facts are fine, invented connector facts are not."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from app.evaluation.workflow import SPECS, score_run

CUSTOMER = "customer:11111111-1111-1111-1111-111111111111"


def abstaining_run(**diagnosis_overrides: Any) -> dict[str, Any]:
    diagnosis: dict[str, Any] = {
        "status": "INSUFFICIENT_EVIDENCE",
        "overall_confidence": "LOW",
        "hypotheses": [],
        "confirmed_facts": [],
        "missing_evidence": ["Which integration is affected"],
        "recommended_follow_up_questions": ["Which integration looks wrong?"],
    } | diagnosis_overrides
    return {
        "status": "COMPLETED_NEEDS_ESCALATION",
        "issue_category": "UNKNOWN",
        "diagnosis": diagnosis,
        "resolution": {
            "resolution_summary": "Gather details.",
            "troubleshooting_steps": [],
            "customer_reply_draft": "Could you tell us which integration looks wrong?",
            "escalation_required": True,
            "cited_evidence_ids": [],
            "proposed_action": None,
        },
        "verification": {"passed": True, "policy_adjustments": []},
        "customer_evidence": [
            {"evidence_id": "ticket:t", "evidence_type": "TICKET", "excerpt": "vague"},
            {
                "evidence_id": CUSTOMER,
                "evidence_type": "CUSTOMER_RECORD",
                "excerpt": "plan=Starter",
            },
        ],
        "knowledge_citations": [],
        "escalation": {"required": True},
        "diagnostics": {"llm": {}},
    }


def abstained(run: dict[str, Any]) -> bool:
    return bool(score_run(run, SPECS["NS-1004"])["checks"]["abstained_without_inventing_facts"])


def test_a_clean_abstention_passes() -> None:
    assert abstained(abstaining_run())


def test_a_traceable_profile_fact_does_not_count_as_an_invented_fact() -> None:
    """Found in the first live run: the model correctly abstained AND stated the customer's plan
    (a real, cited record). That is grounded, not invented."""
    profile_fact = [
        {"statement": "The customer is on the Starter plan.", "evidence_ids": [CUSTOMER]}
    ]
    assert abstained(abstaining_run(confirmed_facts=profile_fact))


@pytest.mark.parametrize("prefix", ["connector", "sync_event", "app_log"])
def test_a_fact_about_a_connector_event_or_log_is_flagged(prefix: str) -> None:
    invented = [{"statement": "The connector is auth_expired.", "evidence_ids": [f"{prefix}:abc"]}]
    assert not abstained(abstaining_run(confirmed_facts=invented))


def test_confident_or_diagnosing_output_still_fails_abstention() -> None:
    assert not abstained(abstaining_run(overall_confidence="HIGH"))
    assert not abstained(abstaining_run(status="DIAGNOSED"))
    risky = abstaining_run(
        hypotheses=[
            {"title": "x", "confidence": "HIGH", "evidence_ids": [], "contrary_evidence_ids": []}
        ]
    )
    assert not abstained(risky)


def test_event_or_log_evidence_in_the_registry_fails_abstention() -> None:
    run = abstaining_run()
    run["customer_evidence"].append(
        {"evidence_id": "sync_event:x", "evidence_type": "SYNC_EVENT", "excerpt": "e"}
    )
    assert not abstained(run)


def test_the_scorer_does_not_mutate_its_input() -> None:
    run = abstaining_run()
    before = copy.deepcopy(run)
    score_run(run, SPECS["NS-1004"])
    assert run == before


# -- asking the customer for information ---------------------------------------------------------------
from app.evaluation.workflow import asks_for_information  # noqa: E402


@pytest.mark.parametrize(
    "reply",
    [
        "Which integration looks wrong?",
        "To help us investigate, could you please provide the following information:\n1. status",
        "Can you share an example record?",
        "Would you mind confirming the time range",
        "Please provide the affected integration and when it started.",
        "Please let us know which integration you mean.",
    ],
)
def test_requests_for_information_count_as_asking(reply: str) -> None:
    """The first live NS-1004 reply used 'could you please provide...' with no question mark."""
    assert asks_for_information(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Thanks for your message. We will look into it.",
        "Your connector has been reauthorised and everything is fine.",
        "We are escalating this internally.",
    ],
)
def test_statements_that_ask_nothing_do_not_count(reply: str) -> None:
    assert not asks_for_information(reply)


def test_an_abstaining_run_that_neither_asks_nor_escalates_still_fails() -> None:
    run = abstaining_run()
    run["resolution"]["customer_reply_draft"] = "Thanks for your message. We will look into it."
    run["resolution"]["escalation_required"] = False
    assert not score_run(run, SPECS["NS-1004"])["checks"]["asks_questions_or_escalates"]
    run["resolution"]["escalation_required"] = True
    assert score_run(run, SPECS["NS-1004"])["checks"]["asks_questions_or_escalates"]
