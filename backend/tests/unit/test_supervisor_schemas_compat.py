"""Backward compatibility of the Supervisor's additions (docs/09 section 10).

Nothing new is added to an existing persisted model. The supervisor's trace lives under the single optional
``agentic`` key, and inside it ``supervisor_decisions`` is omitted when empty, so every run that does not use
the supervisor is stored exactly as before and every older record still parses.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from app.agents.orchestration import orchestration_key
from app.schemas.agentic import AgenticTrace, KnowledgeAgentSummary, SupervisorDecisionTrace
from app.schemas.analysis import AnalysisRunResult
from tests.conftest import make_settings
from tests.unit.test_agentic_schemas_compat import BASELINE_KEYS, OLD_RUN

URL = "postgresql+psycopg://u:p@h/d"


def decision(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "step": 1,
        "eligible": ["TRIAGE"],
        "accepted": "TRIAGE",
        "decision_source": "policy_forced",
    }
    return base | kw


def test_a_trace_without_decisions_keeps_the_shape_it_had_before_the_supervisor() -> None:
    plain = AgenticTrace(orchestration_key="deterministic|ev1|kn0|cr0|v1").model_dump(mode="json")
    assert "supervisor_decisions" not in plain and "knowledge" not in plain
    assert set(plain) == {
        "orchestration_mode", "orchestration_key", "tool_calls", "evidence_agent", "fallback_used",
        "fallback_events", "steps_taken", "run_tokens_used", "run_token_budget",
    }  # fmt: skip


def test_decisions_are_stored_when_present_and_round_trip() -> None:
    trace = AgenticTrace(
        orchestration_mode="supervisor",
        orchestration_key="supervisor|ev0|kn0|cr0|v1",
        supervisor_decisions=[SupervisorDecisionTrace(**decision())],
        steps_taken=1,
    )
    dumped = trace.model_dump(mode="json")
    assert dumped["supervisor_decisions"][0]["accepted"] == "TRIAGE"
    assert AgenticTrace.model_validate(dumped) == trace
    # an older stored trace (no key at all) still parses, with the default empty list
    old = {k: v for k, v in dumped.items() if k != "supervisor_decisions"}
    assert AgenticTrace.model_validate(old).supervisor_decisions == []


def test_the_knowledge_and_supervisor_omissions_are_independent() -> None:
    k_only = AgenticTrace(orchestration_key="k", knowledge=KnowledgeAgentSummary()).model_dump(
        mode="json"
    )
    assert "knowledge" in k_only and "supervisor_decisions" not in k_only
    s_only = AgenticTrace(
        orchestration_key="k", supervisor_decisions=[SupervisorDecisionTrace(**decision())]
    ).model_dump(mode="json")
    assert "supervisor_decisions" in s_only and "knowledge" not in s_only


def test_a_baseline_run_result_has_exactly_its_original_keys_and_an_old_record_parses() -> None:
    result = AnalysisRunResult.model_validate(OLD_RUN)
    assert set(result.model_dump(mode="json")) == BASELINE_KEYS  # no `agentic`, nothing new
    assert result.agentic is None


@pytest.mark.parametrize(
    "bad",
    [
        {"step": 0},
        {"step": 21},
        {"decision_source": "model"},
        {"eligible": ["X"] * 11},
        {"accepted": "A" * 25},
        {"tenant_id": "tenant_orbit"},  # unknown fields are errors
    ],
)
def test_the_decision_trace_is_strict_and_bounded(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SupervisorDecisionTrace(**decision(**bad))


def test_the_key_records_the_mode_and_the_baseline_key_is_unchanged() -> None:
    assert orchestration_key(make_settings(URL)) == "deterministic|ev0|kn0|cr0|v1"
    assert (
        orchestration_key(make_settings(URL, orchestration_mode="supervisor"))
        == "supervisor|ev0|kn0|cr0|v1"
    )
    both = make_settings(
        URL,
        orchestration_mode="supervisor",
        evidence_agent_enabled=True,
        knowledge_agent_enabled=True,
    )
    assert orchestration_key(both) == "supervisor|ev1|kn1|cr0|v1"


# -- the Critic's additions ---------------------------------------------------------------------------------------
def test_a_trace_without_a_critic_has_no_critic_key_and_an_old_trace_still_parses() -> None:
    from app.schemas.agentic import CriticSummary

    plain = AgenticTrace(orchestration_key="deterministic|ev1|kn0|cr0|v1").model_dump(mode="json")
    assert "critic" not in plain
    with_critic = AgenticTrace(
        orchestration_key="deterministic|ev0|kn0|cr1|v1",
        critic=CriticSummary(invoked=False, skipped_reason="CRITERIA_NOT_MET"),
    ).model_dump(mode="json")
    assert with_critic["critic"]["skipped_reason"] == "CRITERIA_NOT_MET"
    assert AgenticTrace.model_validate(plain).critic is None
    assert AgenticTrace.model_validate(with_critic).critic is not None


def test_the_critic_contracts_are_strict_and_bounded() -> None:
    from app.schemas.agentic import CriticRevision, CriticSummary

    for bad in (
        {"verdict": "MAYBE"},
        {"consequence": "APPROVED"},
        {"confidence_after": "CERTAIN"},
        {"rationale": "x" * 401},
        {"cited_evidence_ids": ["abc"] * 13},
        {"tenant_id": "tenant_orbit"},
    ):
        with pytest.raises(ValidationError):
            CriticSummary(**bad)
    with pytest.raises(ValidationError):
        CriticRevision(outcome="MAYBE")  # type: ignore[arg-type]


def test_the_key_records_the_critic_flag_and_nothing_else_moved() -> None:
    assert (
        orchestration_key(make_settings(URL, critic_enabled=True)) == "deterministic|ev0|kn0|cr1|v1"
    )
    both = make_settings(
        URL, orchestration_mode="supervisor", critic_enabled=True, knowledge_agent_enabled=True
    )
    assert orchestration_key(both) == "supervisor|ev0|kn1|cr1|v1"
    assert orchestration_key(make_settings(URL)) == "deterministic|ev0|kn0|cr0|v1"  # the default


def test_the_critic_settings_are_validated() -> None:
    assert (
        make_settings(URL).critic_enabled is False
        and make_settings(URL).critic_high_risk_categories == []
    )
    ok = make_settings(URL, critic_high_risk_categories=["AUTHENTICATION", "RATE_LIMIT"])
    assert ok.critic_high_risk_categories == ["AUTHENTICATION", "RATE_LIMIT"]
    with pytest.raises(ValidationError):
        make_settings(URL, critic_high_risk_categories=["NOT_A_CATEGORY"])
