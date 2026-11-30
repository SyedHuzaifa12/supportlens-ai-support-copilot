"""Close-out of Phase 3: every Supervisor provider request is counted, and HTTP 429 stops it at once.

Three layers, each proved on a mocked provider: the adapter's ``single_attempt`` guarantee (exactly one HTTP
request, no sleep, no repair, no mode switch), the supervise node's use of it (deadline cap, immediate stop on
429 or a rejected request, usage recorded for every failure) and the worst-case token reserve that bounds one
decision. No database and no network.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from app.agents.budgets import DEFAULT_RESERVES, SUPERVISOR_CALL_TOKENS, Reserve, RunBudget
from app.agents.llm import LLMProviderRateLimited, LLMProviderRejected
from app.agents.llm_base import (
    InvalidAgentOutput,
    LLMProviderTimeout,
    LLMProviderUnavailable,
)
from app.agents.llm_fallback import FallbackLLMService
from app.agents.prompting import render_supervisor_user
from app.agents.prompts import load_supervisor_prompt
from app.agents.supervisor import (
    SUPERVISOR_MAX_OUTPUT_TOKENS,
    make_supervise_node,
    route_schema,
)
from app.schemas.agentic import SupervisorDecisionTrace
from tests.conftest import make_settings
from tests.support.gemini_mock import gemini_completion, make_gemini
from tests.support.groq_mock import (
    RoutedTransport,
    ScriptedTransport,
    chat_completion,
    error_response,
    make_llm,
)
from tests.support.supervisor_stub import NoCallsLLM, StubLLM, proposal
from tests.unit.test_supervise_node import KNOW, base_state, decision, run_node
from tests.unit.test_workflow_units import deps

URL = "postgresql+psycopg://u:p@h/d"
GOOD = {"next_worker": "REFINE_RETRIEVAL", "reason_code": "RETRIEVAL_WEAK", "concise_reason": "x"}


def route_call(llm: Any, **kw: Any) -> Any:
    return llm.generate_structured(
        task="supervisor",
        system="TASK: supervisor\nrules",
        user="state",
        schema=route_schema(["DIAGNOSE", "REFINE_RETRIEVAL"]),
        **kw,
    )


def real_llm(*steps: Any, sleeps: list[float] | None = None) -> tuple[Any, ScriptedTransport]:
    transport = ScriptedTransport(*steps)
    return make_llm(transport, sleeps=sleeps if sleeps is not None else []), transport


# -- 1. the adapter: single_attempt is exactly one provider request ----------------------------------------------
@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (error_response(500), LLMProviderUnavailable),
        (error_response(429, headers={"retry-after": "30"}), LLMProviderRateLimited),
        (error_response(401), LLMProviderRejected),
        (error_response(404), LLMProviderRejected),
    ],
)
def test_a_single_attempt_call_makes_one_request_and_never_sleeps(
    failure: Any, error: type
) -> None:
    sleeps: list[float] = []
    llm, transport = real_llm(failure, chat_completion(GOOD), chat_completion(GOOD), sleeps=sleeps)
    with pytest.raises(error):
        route_call(llm, single_attempt=True)
    assert (
        len(transport.requests) == 1 and sleeps == []
    )  # no retry, no back-off, no Retry-After wait


def test_the_default_still_retries_so_nothing_else_changed() -> None:
    sleeps: list[float] = []
    llm, transport = real_llm(error_response(500), chat_completion(GOOD), sleeps=sleeps)
    assert (
        route_call(llm).parsed.next_worker == "REFINE_RETRIEVAL"
    )  # the other agents keep retrying
    assert len(transport.requests) == 2 and len(sleeps) == 1


def test_a_single_attempt_call_is_not_repaired_with_a_second_request() -> None:
    llm, transport = real_llm(chat_completion("not json"), chat_completion(GOOD))
    with pytest.raises(InvalidAgentOutput):
        route_call(llm, single_attempt=True)
    assert len(transport.requests) == 1
    out_of_enum = chat_completion({**GOOD, "next_worker": "VERIFY"})
    llm2, transport2 = real_llm(out_of_enum, chat_completion(GOOD))
    with pytest.raises(InvalidAgentOutput):
        route_call(llm2, single_attempt=True)
    assert len(transport2.requests) == 1


def test_a_single_attempt_call_does_not_switch_structured_output_mode() -> None:
    llm, transport = real_llm(
        error_response(400, "This model does not support response format `json_schema`"),
        chat_completion(GOOD),
    )
    with pytest.raises(LLMProviderRejected):
        route_call(llm, single_attempt=True)
    assert len(transport.requests) == 1 and llm.structured_mode == "json_schema"  # mode untouched


def test_a_single_attempt_success_is_a_normal_validated_result_with_its_usage() -> None:
    llm, transport = real_llm(chat_completion(GOOD, prompt_tokens=700, completion_tokens=40))
    result = route_call(llm, single_attempt=True)
    assert result.parsed.next_worker == "REFINE_RETRIEVAL"
    assert (result.usage.input_tokens, result.usage.output_tokens, result.usage.calls) == (
        700,
        40,
        1,
    )
    assert len(transport.requests) == 1


def test_a_failed_single_attempt_still_reports_its_tokens() -> None:
    llm, _ = real_llm(chat_completion("not json", prompt_tokens=650, completion_tokens=12))
    with pytest.raises(InvalidAgentOutput) as exc:
        route_call(llm, single_attempt=True)
    assert (exc.value.usage.input_tokens, exc.value.usage.output_tokens) == (650, 12)


def test_the_fallback_wrapper_passes_single_attempt_to_both_providers_and_counts_both() -> None:
    primary_t = ScriptedTransport(error_response(429), chat_completion(GOOD))
    fallback_t = ScriptedTransport(error_response(500), gemini_completion(GOOD))
    llm = FallbackLLMService(make_llm(primary_t, sleeps=[]), make_gemini(fallback_t))
    with pytest.raises(LLMProviderUnavailable):  # the fallback's own failure is the last word
        route_call(llm, single_attempt=True)
    assert (
        len(primary_t.requests) == 1 and len(fallback_t.requests) == 1
    )  # one attempt each, no more
    # and a hand-over that works is exactly two requests in total
    ok = FallbackLLMService(
        make_llm(ScriptedTransport(error_response(429)), sleeps=[]),
        make_gemini(ScriptedTransport(gemini_completion(GOOD))),
    )
    result = route_call(ok, single_attempt=True)
    assert result.usage.fallback_calls == 1 and result.parsed.next_worker == "REFINE_RETRIEVAL"


# -- 2. the supervise node ----------------------------------------------------------------------------------
def test_the_node_makes_one_bounded_attempt_per_decision() -> None:
    llm = StubLLM([proposal("DIAGNOSE")])
    run_node(base_state(), llm)  # deps(): monotonic 100, run deadline 200
    (call,) = llm.calls
    assert call["single_attempt"] is True
    assert (
        call["deadline"] == 100.0 + DEFAULT_RESERVES["SUPERVISOR"].seconds
    )  # capped at the reserve
    assert call["deadline"] <= 200.0


def test_the_call_deadline_never_exceeds_the_runs_own_deadline() -> None:
    """A choice exists only if refinement fits (55 s), which is more than the supervisor's own 50 s, so
    whenever the model is asked the run has at least 55 s left and the call is capped at 50 s of it."""
    llm = StubLLM([proposal("DIAGNOSE")])
    run_node(base_state(), llm, deadline=155.0)  # exactly the refine reserve remains
    assert llm.calls[0]["deadline"] == 150.0 <= 155.0
    # one tick less and refinement no longer fits: no choice, so no call at all
    short = run_node(base_state(), NoCallsLLM(), deadline=154.9)
    assert decision(short).decision_source == "policy_forced" and short["next_worker"] == "DIAGNOSE"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (LLMProviderRateLimited("429"), "RATE_LIMITED"),
        (LLMProviderRejected("401"), "REQUEST_REJECTED"),
    ],
)
def test_http_429_or_a_rejected_request_ends_the_supervisors_model_calls_at_once(
    error: Exception, reason: str
) -> None:
    state = base_state()
    first = run_node(state, StubLLM([error]))
    t = decision(first)
    assert (
        t.reason_code == reason and t.accepted == "REFINE_RETRIEVAL"
    )  # the deterministic next step
    assert first["supervisor"] == {"llm_calls": 1, "strikes": 1, "disabled": True}  # not after two
    assert [e["reason_code"] for e in first["fallback_events"]] == [
        f"SUPERVISOR_LLM_FAILED:{type(error).__name__}",
        "SUPERVISOR_LLM_DISABLED",
    ]
    again = run_node(
        {**state, "supervisor": first["supervisor"]}, NoCallsLLM()
    )  # never asked again
    assert decision(again).reason_code == "LLM_DISABLED" and again["supervisor"]["llm_calls"] == 1


@pytest.mark.parametrize("error", [LLMProviderUnavailable("5xx"), LLMProviderTimeout("slow")])
def test_a_server_error_or_timeout_is_one_strike_not_an_immediate_stop(error: Exception) -> None:
    update = run_node(base_state(), StubLLM([error]))
    assert update["supervisor"] == {"llm_calls": 1, "strikes": 1, "disabled": False}


def test_every_failed_attempts_tokens_are_recorded_in_the_runs_usage() -> None:
    for scripted in (
        LLMProviderRateLimited("429"),
        LLMProviderUnavailable("x"),
        InvalidAgentOutput("y"),
    ):
        update = run_node(base_state(), StubLLM([scripted]))
        assert update["llm_usage"][0]["input_tokens"] == 400  # StubLLM reports 400 in / 40 out
        t = decision(update)
        assert (t.input_tokens, t.output_tokens) == (400, 40)


def test_the_run_budget_sees_a_failed_supervisor_attempt_before_the_next_decision() -> None:
    """The failed call's tokens are in ``llm_usage``, which is what the next budget check sums."""
    from app.agents.budgets import tokens_used

    update = run_node(base_state(), StubLLM([LLMProviderUnavailable("x")]))
    before = tokens_used(base_state()["llm_usage"])
    after = tokens_used([*base_state()["llm_usage"], *update["llm_usage"]])
    assert after == before + 440


def test_a_provider_attempt_that_cannot_fit_the_budget_is_never_made() -> None:
    """The supervisor's reserve (3,000) is below refine's (4,500), so with the plan's reserves a choice
    never exists without room for the supervisor too. A budget that reserves less for refinement
    exposes the supervisor's own check: the model is not asked, the default is taken."""
    cheap_refine = RunBudget(
        reserves={**DEFAULT_RESERVES, "REFINE_RETRIEVAL": Reserve(tokens=100, seconds=1)}
    )
    near = base_state(llm_usage=[{"input_tokens": 45_000 - SUPERVISOR_CALL_TOKENS + 1}])
    update = run_node(near, NoCallsLLM(), budget=cheap_refine)
    assert decision(update).reason_code == "OVER_BUDGET"
    assert decision(update).decision_source == "policy_default"
    assert update["next_worker"] == "REFINE_RETRIEVAL"
    fits = base_state(llm_usage=[{"input_tokens": 45_000 - SUPERVISOR_CALL_TOKENS}])
    update = run_node(fits, StubLLM([proposal("DIAGNOSE")]), budget=cheap_refine)
    assert decision(update).decision_source == "llm"


def test_the_decision_count_is_a_count_of_provider_attempts() -> None:
    state = base_state()
    llm = StubLLM([LLMProviderUnavailable("x")] * 3)
    calls = 0
    sup: dict[str, Any] = {}
    for _ in range(6):
        update = run_node({**state, "supervisor": sup}, llm, budget=RunBudget(max_decisions=2))
        sup = update["supervisor"]
        calls = sup["llm_calls"]
    assert calls <= 2 and len(llm.calls) <= 2  # one attempt each, never more than the cap


# -- 3. the reserve bounds one decision --------------------------------------------------------------------
def worst_case_request_chars() -> int:
    """The longest request a supervisor decision can send: every summary field at its maximum."""
    prompt = load_supervisor_prompt().system
    summary = {
        "category": "AUTHENTICATION",
        "domains": dict.fromkeys(("connector_status", "sync_events", "app_logs", "tickets"), "QUERIED_WITH_RESULTS"),
        "sufficiency": "SUFFICIENT",
        "retrieval": {
            "final_chunks": 99,
            "reranker_modes": ["cross_encoder", "fallback_rrf", "disabled"],
            "weak": True,
            "weak_criteria": ["W1_NO_RESULTS", "W2_LOW_TOP_SCORE", "W3_THIN_COVERAGE"],
        },
        "diagnosis": {"status": "MULTIPLE_POSSIBLE_CAUSES", "confidence": "MEDIUM"},
        "critique_verdict": "CONTRADICTED",
        "steps_taken": 14,
        "max_steps": 14,
        "tokens_used": 200_000,
        "token_budget": 200_000,
        "seconds_remaining": 10_000,
        "workers_done": ["TRIAGE", "EVIDENCE", "RETRIEVE", "REFINE_RETRIEVAL", "DIAGNOSE", "CRITIC", "DIAGNOSE_REVISE"],
        "eligible": ["DIAGNOSE_REVISE", "RESOLVE"],
    }  # fmt: skip
    schema = str(route_schema(["DIAGNOSE_REVISE", "RESOLVE"]).model_json_schema())
    return len(prompt) + len(render_supervisor_user(summary)) + len(schema)


def test_the_token_reserve_bounds_the_worst_single_supervisor_request() -> None:
    pessimistic = math.ceil(worst_case_request_chars() / 2.4) + 300 + SUPERVISOR_MAX_OUTPUT_TOKENS
    assert pessimistic <= SUPERVISOR_CALL_TOKENS, (pessimistic, SUPERVISOR_CALL_TOKENS)
    assert DEFAULT_RESERVES["SUPERVISOR"].tokens == SUPERVISOR_CALL_TOKENS
    measured = math.ceil(worst_case_request_chars() / 4.5) + SUPERVISOR_MAX_OUTPUT_TOKENS
    assert measured < SUPERVISOR_CALL_TOKENS  # at the live-measured ratio there is real headroom


def test_the_time_reserve_covers_a_full_provider_timeout() -> None:
    s = make_settings(URL)
    assert (
        DEFAULT_RESERVES["SUPERVISOR"].seconds >= s.llm_timeout_seconds
    )  # one attempt cannot outlast it


def test_the_node_trace_stays_valid_for_every_failure_kind() -> None:
    for scripted in (
        LLMProviderRateLimited("a"), LLMProviderRejected("b"), LLMProviderUnavailable("c"),
        LLMProviderTimeout("d"), InvalidAgentOutput("e"), proposal("TRIAGE"),
    ):  # fmt: skip
        update = run_node(base_state(), StubLLM([scripted]))
        assert SupervisorDecisionTrace.model_validate(update["supervisor_decisions"][0])


def test_the_supervisor_still_never_uses_the_tool_path() -> None:
    d = deps(
        llm=StubLLM([proposal("DIAGNOSE")]),
        settings=make_settings(URL, orchestration_mode="supervisor", knowledge_agent_enabled=True),
    )
    make_supervise_node(d, KNOW, RunBudget())(base_state())
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & set(d.llm.calls[0])  # type: ignore[attr-defined]
    assert RoutedTransport  # (imported for the integration helpers that share this module's style)
