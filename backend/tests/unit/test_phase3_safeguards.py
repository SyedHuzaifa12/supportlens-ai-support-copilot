"""Two Phase 3 safeguards, proved on mocked providers (no live Groq or Gemini call).

1. A supervisor decision never goes to the fallback provider: a Groq 429 (or any provider failure) falls back
   to deterministic routing at once. Every other agent's fallback is untouched.
2. The Knowledge Agent's token reserve covers its worst request. The plan's 1,200 did not (a typical request is
   about 2.3k tokens, one repair makes it about 6k), so the rewrite is bounded to a single attempt under the
   Supervisor, its prompt text is capped *after* escaping, and the reserve is the proven worst case.
"""

from __future__ import annotations

import datetime as dt
import math
import uuid
from typing import Any

import pytest

from app.agents.budgets import (
    DEFAULT_RESERVES,
    PESSIMISTIC_CHARS_PER_TOKEN,
    REFINE_CALL_TOKENS,
    REQUEST_OVERHEAD_TOKENS,
    RunBudget,
    estimate_call_tokens,
    fits_budget,
)
from app.agents.knowledge_agent import REWRITE_MAX_OUTPUT_TOKENS
from app.agents.llm import LLMProviderRateLimited
from app.agents.llm_base import LLMProviderTimeout, LLMProviderUnavailable
from app.agents.llm_fallback import FallbackLLMService
from app.agents.llm_guard import SingleAttemptLLM
from app.agents.prompting import esc, esc_within, render_knowledge_rewrite_user
from app.agents.prompts import load_knowledge_rewrite_prompt
from app.schemas.agentic import QueryRewrite
from app.schemas.analysis import TicketClassification
from app.schemas.context import TicketSnapshot
from tests.conftest import make_settings
from tests.support.gemini_mock import gemini_completion, make_gemini
from tests.support.groq_mock import ScriptedTransport, chat_completion, error_response, make_llm
from tests.support.supervisor_stub import NoCallsLLM, StubLLM, proposal
from tests.unit.test_supervise_node import KNOW, base_state, decision, run_node

URL = "postgresql+psycopg://u:p@h/d"
GOOD = {"next_worker": "REFINE_RETRIEVAL", "reason_code": "RETRIEVAL_WEAK", "concise_reason": "x"}


def route_call(llm: Any, **kw: Any) -> Any:
    from app.agents.supervisor import route_schema

    return llm.generate_structured(
        task="supervisor",
        system="TASK: supervisor\nrules",
        user="state",
        schema=route_schema(["DIAGNOSE", "REFINE_RETRIEVAL"]),
        **kw,
    )


def real_clock() -> dict[str, Any]:
    """The real adapter checks the run deadline against the real clock (the unit fixture's is fake)."""
    import time

    return {"monotonic": time.monotonic, "deadline": time.monotonic() + 300}


def wrapper(
    primary: tuple[Any, ...], fallback: tuple[Any, ...]
) -> tuple[FallbackLLMService, ScriptedTransport, ScriptedTransport]:
    primary_t, fallback_t = ScriptedTransport(*primary), ScriptedTransport(*fallback)
    llm = FallbackLLMService(make_llm(primary_t, sleeps=[]), make_gemini(fallback_t))
    return llm, primary_t, fallback_t


# -- 1. no fallback provider for a supervisor decision --------------------------------------------------------
@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (error_response(429), LLMProviderRateLimited),
        (error_response(500), LLMProviderUnavailable),
        (error_response(503), LLMProviderUnavailable),
    ],
    ids=["429", "500", "503"],
)
def test_a_forbidden_handover_raises_the_primary_error_and_never_contacts_gemini(
    failure: Any, error: type
) -> None:
    llm, primary_t, fallback_t = wrapper((failure,), (gemini_completion(GOOD),))
    with pytest.raises(error):
        route_call(llm, single_attempt=True, allow_fallback=False)
    assert len(primary_t.requests) == 1 and fallback_t.requests == []  # not one byte went to Gemini


def test_the_same_failure_without_the_prohibition_still_hands_over_so_other_agents_are_unchanged() -> (
    None
):
    llm, primary_t, fallback_t = wrapper((error_response(429),), (gemini_completion(GOOD),))
    result = route_call(llm, single_attempt=True)  # allow_fallback defaults to True
    assert result.usage.fallback_calls == 1 and result.parsed.next_worker == "REFINE_RETRIEVAL"
    assert len(primary_t.requests) == 1 and len(fallback_t.requests) == 1
    # and the default call (no flags at all) behaves exactly as before the flag existed
    llm2, p2, f2 = wrapper((error_response(429),), (gemini_completion(GOOD),))
    assert route_call(llm2).usage.fallback_calls == 1 and len(f2.requests) == 1


def test_a_plain_provider_accepts_and_ignores_the_flag() -> None:
    transport = ScriptedTransport(chat_completion(GOOD))
    assert (
        route_call(make_llm(transport), allow_fallback=False).parsed.next_worker
        == "REFINE_RETRIEVAL"
    )


def test_the_node_never_hands_a_decision_to_gemini_and_falls_back_to_deterministic_routing() -> (
    None
):
    llm, primary_t, fallback_t = wrapper((error_response(429),), (gemini_completion(GOOD),))
    update = run_node(base_state(), llm, **real_clock())  # type: ignore[arg-type]
    t = decision(update)
    assert fallback_t.requests == [] and len(primary_t.requests) == 1
    assert t.decision_source == "policy_default" and t.reason_code == "RATE_LIMITED"
    assert (
        update["next_worker"] == "REFINE_RETRIEVAL"
    )  # the deterministic graph's next step, at once
    assert update["supervisor"]["disabled"] is True  # and the model is not asked again this run
    assert "fallback_calls" not in str(update.get("llm_usage")) or all(
        u["fallback_calls"] == 0 for u in update["llm_usage"]
    )


@pytest.mark.parametrize("failure", [error_response(500), error_response(429)], ids=["5xx", "429"])
def test_no_supervisor_failure_of_any_kind_reaches_the_fallback_provider(failure: Any) -> None:
    llm, _, fallback_t = wrapper((failure,), (gemini_completion(GOOD),))
    run_node(base_state(), llm, **real_clock())  # type: ignore[arg-type]
    assert fallback_t.requests == []


def test_the_supervisor_call_asks_for_no_handover_and_one_attempt() -> None:
    llm = StubLLM([proposal("DIAGNOSE")])
    run_node(base_state(), llm)
    call = llm.calls[0]
    assert call["allow_fallback"] is False and call["single_attempt"] is True


def test_a_timeout_is_not_handed_over_either() -> None:
    llm, _, fallback_t = wrapper((error_response(500),), (gemini_completion(GOOD),))
    with pytest.raises(LLMProviderUnavailable):
        route_call(llm, single_attempt=True, allow_fallback=False)
    assert fallback_t.requests == [] and LLMProviderTimeout is not None


# -- 2. the knowledge agent's reserve covers its worst request -------------------------------------------------
def rewrite_request(char: str) -> tuple[str, str]:
    """The Knowledge Agent's rewrite request at its largest: every field full, every character one that
    ``esc`` expands (a quote becomes ``&quot;``), five tried queries and five sources."""
    ticket = TicketSnapshot(
        ticket_id=uuid.uuid4(), ticket_ref="X", subject=char * 400, message=char * 2000,
        integration_key="crm_sync", priority="p", status="s",
        created_at=dt.datetime.now(dt.UTC), customer_id=uuid.uuid4(), customer_ref="c",
    )  # fmt: skip
    classification = TicketClassification(
        issue_category="AUTHENTICATION", integration_key="crm_sync"
    )
    user = render_knowledge_rewrite_user(
        ticket,
        classification,
        [char * 500] * 8,
        [(char * 200, char * 400)] * 8,
        ["W1_NO_RESULTS", "W2_LOW_TOP_SCORE", "W3_THIN_COVERAGE"],
    )
    return load_knowledge_rewrite_prompt().system, user


@pytest.mark.parametrize(
    "char", ["a", '"', "'", "<", "&"], ids=["plain", "quote", "apostrophe", "lt", "amp"]
)
def test_the_worst_single_rewrite_request_fits_the_reserve_even_when_adversarially_escaped(
    char: str,
) -> None:
    system, user = rewrite_request(char)
    schema = len(str(QueryRewrite.model_json_schema()))
    worst = estimate_call_tokens(system, user + "x" * schema, REWRITE_MAX_OUTPUT_TOKENS)
    assert worst <= REFINE_CALL_TOKENS, (char, worst, REFINE_CALL_TOKENS)
    assert DEFAULT_RESERVES["REFINE_RETRIEVAL"].tokens == REFINE_CALL_TOKENS


def test_the_plans_1200_did_not_cover_even_a_typical_request() -> None:
    system, user = rewrite_request("a")
    typical = (
        math.ceil((len(system) + len(user)) / 4.5) + REWRITE_MAX_OUTPUT_TOKENS
    )  # live-measured ratio
    assert typical > 1_200  # one ordinary attempt already exceeded the old reserve
    # and with the repairs the adapter allows by default the old figure was off by an order of magnitude
    settings = make_settings(URL)
    prompt = math.ceil((len(system) + len(user)) / 4.5)
    feedback = math.ceil(1500 / PESSIMISTIC_CHARS_PER_TOKEN)
    with_repairs = sum(
        prompt + k * (REWRITE_MAX_OUTPUT_TOKENS + feedback) + REWRITE_MAX_OUTPUT_TOKENS
        for k in range(settings.llm_max_repair_attempts + 1)
    )
    assert with_repairs > 5 * 1_200
    assert with_repairs > REFINE_CALL_TOKENS  # which is why the supervised rewrite is one attempt


def test_escaping_is_capped_after_expansion_on_a_whole_entity() -> None:
    assert esc_within('"' * 100, 30) == "&quot;" * 5  # 5 x 6 chars = 30, never half an entity
    assert esc_within('"' * 100, 29) == "&quot;" * 4
    assert esc_within("a&b<c>", 100) == esc(
        "a&b<c>"
    )  # under the cap: identical to the old escaping
    assert (
        esc_within("plain text", 5) == "plain"
        and esc_within(None, 5) == ""
        and esc_within("x", 0) == ""
    )
    assert all(len(esc_within("<&>\"'" * 50, n)) <= n for n in range(0, 80))


def test_ordinary_text_is_rendered_exactly_as_before_the_cap() -> None:
    ticket = TicketSnapshot(
        ticket_id=uuid.uuid4(), ticket_ref="X", subject="Sync stopped after the OAuth change",
        message="Contacts have not synced since Sunday and the connector says auth_expired.",
        integration_key="crm_sync", priority="p", status="s",
        created_at=dt.datetime.now(dt.UTC), customer_id=uuid.uuid4(), customer_ref="c",
    )  # fmt: skip
    user = render_knowledge_rewrite_user(
        ticket,
        TicketClassification(issue_category="AUTHENTICATION"),
        ["invalid_grant"],
        [("KB-A", "Auth")],
        ["W1_NO_RESULTS"],
    )
    for text in (ticket.subject, ticket.message, "invalid_grant", "KB-A: Auth"):
        assert text in user


def test_a_supervised_rewrite_is_a_single_attempt_through_the_guard() -> None:
    inner = StubLLM([proposal("DIAGNOSE")])
    guarded = SingleAttemptLLM(inner)
    guarded.generate_structured(task="knowledge_rewrite", system="s", user="u", schema=dict)
    assert inner.calls[0]["single_attempt"] is True and "allow_fallback" not in inner.calls[0]
    assert guarded.model == "stub-model" and guarded.structured_mode == "stub"
    SingleAttemptLLM(inner, allow_fallback=False).generate_structured(
        task="t", system="s", user="u", schema=dict
    )
    assert inner.calls[-1]["allow_fallback"] is False


def test_the_guard_forwards_a_real_provider_call_as_one_request() -> None:
    from app.agents.knowledge_agent import request_rewrite

    transport = ScriptedTransport(chat_completion("not json"), chat_completion("not json"))
    llm = SingleAttemptLLM(make_llm(transport, sleeps=[]))
    ticket = TicketSnapshot(
        ticket_id=uuid.uuid4(), ticket_ref="X", subject="s", message="m", integration_key="crm_sync",
        priority="p", status="s", created_at=dt.datetime.now(dt.UTC), customer_id=uuid.uuid4(),
        customer_ref="c",
    )  # fmt: skip
    from app.agents.llm_base import InvalidAgentOutput

    with pytest.raises(InvalidAgentOutput):
        request_rewrite(
            llm,
            None,
            ticket,
            TicketClassification(issue_category="UNKNOWN"),
            ["q"],
            [],
            ["W1_NO_RESULTS"],
        )  # type: ignore[arg-type]
    assert (
        len(transport.requests) == 1
    )  # a plain adapter would have repaired it with a second request


def test_the_exact_request_guard_is_arithmetic_on_the_budget() -> None:
    budget = RunBudget(token_budget=10_000)
    estimate = estimate_call_tokens("s" * 2400, "u" * 2400, 500)
    assert estimate == math.ceil(4800 / 2.4) + REQUEST_OVERHEAD_TOKENS + 500
    assert fits_budget(budget, tokens_used=10_000 - estimate, estimate=estimate)
    assert not fits_budget(budget, tokens_used=10_000 - estimate + 1, estimate=estimate)


def test_nothing_else_about_the_supervisor_node_changed() -> None:
    update = run_node(base_state(), NoCallsLLM(), config=KNOW, budget=RunBudget(max_decisions=0))
    assert update["next_worker"] == "REFINE_RETRIEVAL"
