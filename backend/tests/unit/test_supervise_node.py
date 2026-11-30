"""P3.3: the supervise node on a scripted model (no database, no network).

Pins the effectful part of the Supervisor: it makes **zero** model calls at a forced step, asks at most once
per genuine choice, offers only the eligible names in a strict per-call schema, shows only a code-built
summary, re-validates every answer, falls back to the deterministic default on any failure, and stops asking
after two bad proposals.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.agents.budgets import Reserve, RunBudget
from app.agents.nodes.common import COMMON_KEYS
from app.agents.prompts import load_supervisor_prompt
from app.agents.state import IMMUTABLE_KEYS
from app.agents.supervisor import (
    NODE,
    OWNS,
    REJECTION_CODES,
    SUPERVISOR_MAX_OUTPUT_TOKENS,
    PolicyConfig,
    make_supervise_node,
)
from app.schemas.agentic import FallbackEvent, KnowledgeAgentSummary, SupervisorDecisionTrace
from tests.conftest import make_settings
from tests.support.supervisor_stub import (
    USAGE,
    NoCallsLLM,
    StubLLM,
    bad_output,
    proposal,
    provider_down,
)
from tests.unit.test_workflow_units import TENANT, deps

URL = "postgresql+psycopg://u:p@h/d"
KNOW = PolicyConfig(knowledge_enabled=True)
SECRET = "UNIQUE-TICKET-MARKER-91f3"


def base_state(**kw: Any) -> dict[str, Any]:
    """After TRIAGE, EVIDENCE and RETRIEVE, with an *empty* (weak) retrieval: a genuine choice point."""
    state = {
        "tenant_id": str(TENANT),
        "run_id": "r",
        "ticket_id": "t",
        "started_at": "s",
        "ticket": {"subject": SECRET, "message": f"password is {SECRET}"},
        "classification": {"issue_category": "AUTHENTICATION"},
        "customer_context": {"x": 1},
        "retrieved_chunks": [],
        "retrieval_diagnostics": {
            "final_chunks": 0,
            "degraded": [],
            "reranker_modes": ["cross_encoder"],
        },
        "knowledge_agent": {"attempts": [{"attempt": 1, "retry_reason_codes": []}]},
        "workers_dispatched": ["TRIAGE", "EVIDENCE", "RETRIEVE"],
        "steps_taken": 3,
        "llm_usage": [{"input_tokens": 5000, "output_tokens": 500}],
        "workflow_status": "RUNNING",
    }
    return {**state, **kw}


def run_node(
    state: dict[str, Any],
    llm: StubLLM,
    *,
    config: PolicyConfig = KNOW,
    budget: RunBudget | None = None,
    **deps_kw: Any,
) -> dict[str, Any]:
    d = deps(
        llm=llm,
        settings=make_settings(URL, orchestration_mode="supervisor", knowledge_agent_enabled=True),
        **deps_kw,
    )
    return make_supervise_node(d, config, budget or RunBudget())(state)  # type: ignore[no-any-return]


def decision(update: dict[str, Any]) -> SupervisorDecisionTrace:
    (trace,) = update["supervisor_decisions"]
    return SupervisorDecisionTrace.model_validate(trace)


# -- forced steps: zero model calls ---------------------------------------------------------------------------------
FORCED_STATES = [
    ("nothing", {"classification": None, "customer_context": None, "workers_dispatched": []}, "TRIAGE"),
    ("classified", {"customer_context": None, "workers_dispatched": ["TRIAGE"]}, "EVIDENCE"),
    ("evidence", {"retrieved_chunks": None, "workers_dispatched": ["TRIAGE", "EVIDENCE"]}, "RETRIEVE"),
    ("healthy retrieval", {"retrieved_chunks": [{"document_id": "d", "score": 1.0, "score_kind": "cross_encoder"}]}, "DIAGNOSE"),
    ("diagnosed", {"diagnosis": {"status": "DIAGNOSED"}, "workers_dispatched": ["TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE"]}, "RESOLVE"),
    ("resolved", {"diagnosis": {"status": "DIAGNOSED"}, "resolution": {"a": 1}, "workers_dispatched": ["TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "RESOLVE"]}, "VERIFY"),
    ("verified", {"diagnosis": {"status": "DIAGNOSED"}, "resolution": {"a": 1}, "verification": {"passed": True}, "workers_dispatched": ["TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "RESOLVE", "VERIFY"]}, "FINISH"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "patch", "expected"), FORCED_STATES, ids=[s[0] for s in FORCED_STATES]
)
def test_a_forced_step_makes_zero_model_calls(
    name: str, patch: dict[str, Any], expected: str
) -> None:
    state = base_state()
    for key, value in patch.items():
        if value is None:
            state.pop(key, None)
        else:
            state[key] = value
    llm = NoCallsLLM()  # raises if the supervisor calls the model at all
    update = run_node(state, llm)
    t = decision(update)
    assert update["next_worker"] == t.accepted == expected
    assert (
        t.decision_source == "policy_forced"
        and t.reason_code == "FORCED"
        and t.eligible == [expected]
    )
    assert update["supervisor"]["llm_calls"] == 0 and "llm_usage" not in update
    assert update["workers_dispatched"] == [expected] and update["steps_taken"] == 4
    assert "fallback_events" not in update  # a forced step is not a fallback


def test_with_the_knowledge_agent_off_a_weak_retrieval_is_still_forced() -> None:
    update = run_node(base_state(), NoCallsLLM(), config=PolicyConfig(knowledge_enabled=False))
    assert (
        update["next_worker"] == "DIAGNOSE" and decision(update).decision_source == "policy_forced"
    )


# -- a genuine choice point -------------------------------------------------------------------------------------------
def test_a_choice_point_asks_the_model_once_with_a_strict_schema_and_accepts_an_eligible_answer() -> (
    None
):
    llm = StubLLM([proposal("REFINE_RETRIEVAL")])
    update = run_node(base_state(), llm)
    t = decision(update)
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["task"] == "supervisor" and call["system"] == load_supervisor_prompt().system
    schema = call["schema"]
    assert set(schema.model_fields) == {"next_worker", "reason_code", "concise_reason"}
    assert schema.model_json_schema()["properties"]["next_worker"]["enum"] == [
        "DIAGNOSE",
        "REFINE_RETRIEVAL",
    ]  # only what is eligible *now*
    assert call["max_output_tokens"] == SUPERVISOR_MAX_OUTPUT_TOKENS == 500
    assert not {"tools", "tool_choice", "evidence_ids", "id_aliases"} & set(call)
    assert t.decision_source == "llm" and t.accepted == t.proposed == "REFINE_RETRIEVAL"
    assert t.reason_code == "RETRIEVAL_WEAK" and t.rejection_code is None
    assert (t.input_tokens, t.output_tokens) == (USAGE["input_tokens"], USAGE["output_tokens"])
    assert (
        update["llm_usage"][0]["input_tokens"] == USAGE["input_tokens"]
    )  # counted in the run's usage
    assert update["supervisor"] == {"llm_calls": 1, "strikes": 0, "disabled": False}
    assert t.eligible == ["DIAGNOSE", "REFINE_RETRIEVAL"] and "fallback_events" not in update


def test_the_model_may_also_choose_the_mandatory_worker() -> None:
    update = run_node(base_state(), StubLLM([proposal("DIAGNOSE", "RETRIEVAL_SUFFICIENT")]))
    assert update["next_worker"] == "DIAGNOSE" and decision(update).decision_source == "llm"


def test_the_model_sees_only_the_code_built_summary_never_ticket_text() -> None:
    llm = StubLLM([proposal("DIAGNOSE")])
    run_node(base_state(), llm)
    user = llm.calls[0]["user"]
    assert SECRET not in user and "password" not in user.lower()
    for expected in ("<run_state>", "<eligible_workers>", "- DIAGNOSE", "- REFINE_RETRIEVAL"):
        assert expected in user
    assert "category: AUTHENTICATION" in user and "retrieval_weak: True" in user
    assert (
        "retrieval_weak_criteria: W1_NO_RESULTS" in user
        and "workers_done: EVIDENCE, RETRIEVE, TRIAGE" in user
    )
    blob = json.dumps(llm.calls[0], default=str)
    assert SECRET not in blob  # not in the system prompt, the schema or anywhere else


# -- every rejection, through the node -----------------------------------------------------------------------------
BAD = [
    (proposal("TRIAGE"), "REPEAT"),
    (proposal("EVIDENCE"), "REPEAT"),
    (proposal("VERIFY"), "NOT_ELIGIBLE"),
    (proposal("RESOLVE"), "NOT_ELIGIBLE"),
    (proposal("CRITIC"), "NOT_ELIGIBLE"),
    (proposal("FINALIZE"), "OFF_LIST"),
    (proposal("tenant_orbit"), "OFF_LIST"),
    (proposal(None), "MALFORMED"),
    (proposal(7), "MALFORMED"),
    (proposal("FINISH"), "PREMATURE_FINISH"),
]


@pytest.mark.parametrize(("bad", "code"), BAD, ids=[f"{c}-{i}" for i, (_, c) in enumerate(BAD)])
def test_a_rejected_proposal_falls_back_to_the_default_and_is_recorded(bad: Any, code: str) -> None:
    update = run_node(base_state(), StubLLM([bad]))
    t = decision(update)
    assert t.rejection_code == code and code in REJECTION_CODES
    # the default is what the deterministic graph runs next after a weak retrieval: the refine step
    assert t.accepted == update["next_worker"] == "REFINE_RETRIEVAL"
    assert t.decision_source == "policy_default"
    assert update["supervisor"] == {"llm_calls": 1, "strikes": 1, "disabled": False}
    (event,) = update["fallback_events"]
    assert FallbackEvent.model_validate(event).component == "supervisor"
    assert event["reason_code"] == f"SUPERVISOR_PROPOSAL_REJECTED:{code}"
    assert "llm_usage" in update  # the rejected call still cost tokens


def test_the_over_budget_code_is_unreachable_through_the_node_by_construction() -> None:
    """At a choice point the optional worker is eligible only if it fits, so the model is never offered
    one that does not. The code still exists in the gate (see test_supervisor_policy) as defence in depth."""
    broke = base_state(llm_usage=[{"input_tokens": 44_900, "output_tokens": 0}])
    update = run_node(
        broke, NoCallsLLM()
    )  # refine does not fit, so only DIAGNOSE is eligible: forced
    assert (
        decision(update).decision_source == "policy_forced" and update["next_worker"] == "DIAGNOSE"
    )


def test_a_provider_failure_uses_the_default_and_counts_a_strike() -> None:
    update = run_node(base_state(), StubLLM([provider_down()]))
    t = decision(update)
    assert t.accepted == "REFINE_RETRIEVAL" and t.decision_source == "policy_default"
    assert t.reason_code == "PROVIDER_ERROR" and t.rejection_code is None and t.proposed is None
    assert (
        update["fallback_events"][0]["reason_code"]
        == "SUPERVISOR_LLM_FAILED:LLMProviderUnavailable"
    )
    assert update["supervisor"]["strikes"] == 1 and update["llm_usage"]


def test_unusable_output_is_a_malformed_rejection() -> None:
    update = run_node(base_state(), StubLLM([bad_output()]))
    t = decision(update)
    assert (t.reason_code, t.rejection_code, t.accepted) == (
        "INVALID_OUTPUT",
        "MALFORMED",
        "REFINE_RETRIEVAL",
    )
    assert update["fallback_events"][0]["reason_code"] == "SUPERVISOR_LLM_FAILED:InvalidAgentOutput"


# -- two strikes, then the model is not asked again ---------------------------------------------------------------
def test_after_two_bad_proposals_the_model_is_disabled_for_the_rest_of_the_run() -> None:
    state = base_state()
    llm = StubLLM([proposal("TRIAGE"), provider_down()])
    first = run_node(state, llm)
    assert first["supervisor"] == {"llm_calls": 1, "strikes": 1, "disabled": False}
    second = run_node({**state, "supervisor": first["supervisor"]}, llm)
    assert second["supervisor"] == {"llm_calls": 2, "strikes": 2, "disabled": True}
    assert [e["reason_code"] for e in second["fallback_events"]][-1] == "SUPERVISOR_LLM_DISABLED"
    third = run_node({**state, "supervisor": second["supervisor"]}, NoCallsLLM())  # not asked again
    t = decision(third)
    assert t.decision_source == "policy_default" and t.reason_code == "LLM_DISABLED"
    assert third["next_worker"] == "REFINE_RETRIEVAL" and third["supervisor"]["llm_calls"] == 2
    assert len(llm.calls) == 2


def test_a_good_answer_after_one_strike_does_not_disable() -> None:
    state = base_state()
    llm = StubLLM([proposal("VERIFY"), proposal("REFINE_RETRIEVAL")])
    first = run_node(state, llm)
    second = run_node({**state, "supervisor": first["supervisor"]}, llm)
    assert second["next_worker"] == "REFINE_RETRIEVAL" and second["supervisor"]["disabled"] is False
    assert second["supervisor"]["strikes"] == 1


def test_the_decision_cap_stops_the_model_calls() -> None:
    state = {**base_state(), "supervisor": {"llm_calls": 4, "strikes": 0, "disabled": False}}
    update = run_node(state, NoCallsLLM())  # RunBudget().max_decisions == 4
    t = decision(update)
    assert t.reason_code == "MAX_DECISIONS" and t.decision_source == "policy_default"
    assert update["fallback_events"][0]["reason_code"] == "SUPERVISOR_SKIPPED:MAX_DECISIONS"
    assert (
        run_node(base_state(), NoCallsLLM(), budget=RunBudget(max_decisions=0))["next_worker"]
        == "REFINE_RETRIEVAL"
    )


# -- the supervisor's own budget (reserve larger than refine's, to expose the skip paths) -----------------------
GREEDY = {
    "REFINE_RETRIEVAL": Reserve(tokens=100, seconds=1),
    "SUPERVISOR": Reserve(tokens=10_000, seconds=500),
}


def test_a_supervisor_call_that_does_not_fit_is_skipped_for_tokens_or_time() -> None:
    tokens = run_node(
        base_state(llm_usage=[{"input_tokens": 38_000, "output_tokens": 0}]),
        NoCallsLLM(),
        budget=RunBudget(reserves=GREEDY),
    )
    assert decision(tokens).reason_code == "OVER_BUDGET"
    assert tokens["next_worker"] == "REFINE_RETRIEVAL"  # the deterministic next step
    assert tokens["fallback_events"][0]["reason_code"] == "SUPERVISOR_SKIPPED:OVER_BUDGET"
    late = run_node(
        base_state(), NoCallsLLM(), budget=RunBudget(reserves=GREEDY), deadline=150.0
    )  # 50 s remain; the supervisor reserve is 500 s
    assert decision(late).reason_code == "NO_DEADLINE"
    fits = run_node(
        base_state(), StubLLM([proposal("DIAGNOSE")]),
        budget=RunBudget(reserves={**GREEDY, "SUPERVISOR": Reserve(tokens=100, seconds=1)}),
    )  # fmt: skip
    assert decision(fits).decision_source == "llm"


# -- the trust boundary ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scripted", [proposal("DIAGNOSE"), proposal("TRIAGE"), provider_down(), bad_output()]
)
def test_the_node_only_ever_returns_the_keys_it_owns(scripted: Any) -> None:
    update = run_node(base_state(), StubLLM([scripted]))
    assert set(update) <= OWNS | COMMON_KEYS
    assert not set(update) & IMMUTABLE_KEYS  # never tenant, run, ticket or start time
    for forbidden in ("tenant_id", "customer_id", "role", "approval", "tools", "budget"):
        assert forbidden not in json.dumps(update)


def test_an_empty_eligible_set_is_handed_to_finalisation_with_a_record() -> None:
    state = base_state(workers_dispatched=["TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "FINISH"])
    state["diagnosis"] = {"status": "DIAGNOSED"}
    state.update(resolution={"a": 1}, verification={"passed": True})
    update = run_node(state, NoCallsLLM())
    assert (
        update["next_worker"] == "FINISH" and decision(update).reason_code == "NO_ELIGIBLE_WORKER"
    )
    assert update["fallback_events"][0]["reason_code"] == "SUPERVISOR_NO_ELIGIBLE_WORKER"


def test_the_node_name_is_stable() -> None:
    assert NODE == "supervise"


# -- the weak-retrieval assessment is persisted whichever worker is chosen (close-out item 3) --------------
def knowledge(update: dict[str, Any]) -> KnowledgeAgentSummary:
    return KnowledgeAgentSummary.model_validate(update["knowledge_agent"])


def test_declining_refinement_records_the_assessment_and_why() -> None:
    llm = StubLLM([proposal("DIAGNOSE", "RETRIEVAL_SUFFICIENT")])
    update = run_node(base_state(), llm)
    k = knowledge(update)
    assert k.weak is True and k.criteria == ["W1_NO_RESULTS"] and k.retry_performed is False
    assert k.attempts[0].retry_reason_codes == ["W1_NO_RESULTS", "REFINE_DECLINED_BY_SUPERVISOR"]
    assert len(llm.calls) == 1  # recording it cost nothing: still just the one routing call
    assert "llm_usage" in update and len(update["llm_usage"]) == 1


@pytest.mark.parametrize(
    ("patch", "budget", "deps_kw", "code"),
    [
        ({"llm_usage": [{"input_tokens": 44_900, "output_tokens": 0}]}, None, {}, "OVER_BUDGET"),
        ({}, None, {"deadline": 140.0}, "NO_DEADLINE"),  # 40 s left; refine needs 55
        ({"steps_taken": 12}, None, {}, "STEP_CAP"),
    ],
    ids=["tokens", "time", "steps"],
)
def test_an_unaffordable_refinement_is_recorded_with_the_budget_reason_and_no_model_call(
    patch: dict[str, Any], budget: Any, deps_kw: dict[str, Any], code: str
) -> None:
    update = run_node(base_state(**patch), NoCallsLLM(), budget=budget, **deps_kw)
    assert (
        update["next_worker"] == "DIAGNOSE" and decision(update).decision_source == "policy_forced"
    )
    k = knowledge(update)
    assert k.weak is True and k.attempts[0].retry_reason_codes == [
        "W1_NO_RESULTS",
        f"REFINE_SKIPPED:{code}",
    ]


def test_a_healthy_retrieval_records_not_weak_without_any_model_call() -> None:
    state = base_state(
        retrieved_chunks=[{"document_id": "d", "score": 1.0, "score_kind": "cross_encoder"}]
    )
    k = knowledge(run_node(state, NoCallsLLM()))
    assert k.weak is False and k.criteria == [] and k.final_chunks == 1
    assert k.attempts[0].retry_reason_codes == [
        "NOT_WEAK"
    ]  # what the refine node would have written


def test_an_infrastructure_failure_is_recorded_as_such_not_as_a_weak_query() -> None:
    state = base_state(
        retrieval_diagnostics={
            "final_chunks": 0,
            "degraded": ["retrieval_failed"],
            "reranker_modes": [],
        }
    )
    k = knowledge(run_node(state, NoCallsLLM()))
    assert k.weak is False and k.attempts[0].retry_reason_codes == ["INFRASTRUCTURE_FAILURE"]


def test_choosing_refinement_leaves_the_recording_to_the_refine_node() -> None:
    update = run_node(base_state(), StubLLM([proposal("REFINE_RETRIEVAL")]))
    assert update["next_worker"] == "REFINE_RETRIEVAL" and "knowledge_agent" not in update


@pytest.mark.parametrize(
    "case",
    ["knowledge off", "no knowledge state", "already diagnosed", "not yet retrieved"],
)
def test_nothing_is_written_where_there_is_nothing_to_record(case: str) -> None:
    state, config = base_state(), KNOW
    if case == "knowledge off":
        config = PolicyConfig(knowledge_enabled=False)
    elif case == "no knowledge state":
        state.pop("knowledge_agent")
    elif case == "already diagnosed":
        state.update(
            diagnosis={"status": "DIAGNOSED"},
            workers_dispatched=[*state["workers_dispatched"], "DIAGNOSE"],
        )
    else:
        state.pop("retrieved_chunks")
        state["workers_dispatched"] = ["TRIAGE", "EVIDENCE"]
    # without knowledge state the policy still offers the choice (the retrieval is weak): ask the stub
    llm = StubLLM([proposal("DIAGNOSE")]) if case == "no knowledge state" else NoCallsLLM()
    update = run_node(state, llm, config=config)
    assert "knowledge_agent" not in update


def test_recording_does_not_modify_the_state_it_was_given() -> None:
    state = base_state()
    before = json.dumps(state, sort_keys=True)
    run_node(state, StubLLM([proposal("DIAGNOSE")]))
    assert json.dumps(state, sort_keys=True) == before


def test_the_recorded_summary_is_a_valid_persisted_contract() -> None:
    update = run_node(base_state(), StubLLM([proposal("DIAGNOSE")]))
    summary = KnowledgeAgentSummary.model_validate(update["knowledge_agent"])
    assert (
        summary.attempts[0].attempt == 1 and summary.prompt_version is None
    )  # no rewrite prompt used


def test_after_refinement_ran_its_own_record_is_never_overwritten_by_a_re_assessment() -> None:
    """Regression: the forced DIAGNOSE step after a refinement saw the *merged* (now healthy) result and
    rewrote the stored verdict to NOT_WEAK. Once the refine worker has run, the supervisor records nothing."""
    state = base_state(
        retrieved_chunks=[{"document_id": "d", "score": 1.0, "score_kind": "cross_encoder"}],
        workers_dispatched=["TRIAGE", "EVIDENCE", "RETRIEVE", "REFINE_RETRIEVAL"],
    )
    update = run_node(state, NoCallsLLM())
    assert update["next_worker"] == "DIAGNOSE" and "knowledge_agent" not in update
