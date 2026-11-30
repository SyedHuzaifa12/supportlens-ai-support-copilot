"""The token governor (P4.3): every guarantee the live evaluation relies on, proved on a mocked provider.

Nothing here is live. The real Groq adapter, with its default transient retries and repair rounds, runs on top
of the governed transport so that the retries and repairs that happen *inside* one logical call are exactly the
ones being counted.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
from typing import Any

import httpx
import pytest

from app.agents.llm_base import LLMProviderRateLimited
from app.evaluation.agentic.governor import (
    CEILING_TOKENS,
    DEFAULT_MAX_OUTPUT,
    PESSIMISTIC_CHARS_PER_TOKEN,
    TPM_LIMIT,
    ExperimentStopped,
    GovernedTransport,
    TokenGovernor,
)
from tests.support.groq_mock import chat_completion, error_response, make_llm

OK = {"label": "A", "items": ["x"]}


class FakeTime:
    def __init__(self) -> None:
        self.now = 1_000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class Inner(httpx.BaseTransport):
    """The provider: scripted responses (the last one repeats), a log of what reached it."""

    def __init__(self, *steps: Any, fake: FakeTime | None = None) -> None:
        self.steps = list(steps)
        self.requests: list[dict[str, Any]] = []
        self.fake = fake
        self.window_seen: list[int] = []
        self.governor: TokenGovernor | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        if self.governor is not None and self.fake is not None:
            self.window_seen.append(self.governor.window_tokens(self.fake.now))
        step = self.steps[min(len(self.requests), len(self.steps)) - 1]
        if isinstance(step, Exception):
            raise step
        return step  # type: ignore[no-any-return]


def governed(
    *steps: Any, ceiling: int = CEILING_TOKENS, tpm: int = TPM_LIMIT, fake: FakeTime | None = None
) -> tuple[GovernedTransport, Inner, TokenGovernor]:
    fake = fake or FakeTime()
    inner = Inner(*steps, fake=fake)
    governor = TokenGovernor(ceiling=ceiling, tpm_limit=tpm, clock=fake.clock, sleep=fake.sleep)
    inner.governor = governor
    return GovernedTransport(inner, governor), inner, governor


def post(
    transport: GovernedTransport,
    *,
    text: str = "hi",
    max_tokens: int | None = 500,
    task: str = "unit",
) -> httpx.Response:
    body: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": f"TASK: {task}\nrules"},
            {"role": "user", "content": text},
        ]
    }
    if max_tokens is not None:
        body["max_completion_tokens"] = max_tokens
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions", json=body)
    return transport.handle_request(request)


def real_llm(transport: GovernedTransport, governor: TokenGovernor, **settings: Any) -> Any:
    llm = make_llm(transport, **settings)
    llm._sleep = governor.sleep_unless_halted  # type: ignore[attr-defined]  # the adapter's back-off
    return llm


def call(llm: Any) -> Any:
    from typing import Literal

    from pydantic import BaseModel, ConfigDict

    class Answer(BaseModel):
        model_config = ConfigDict(extra="forbid")
        label: Literal["A", "B"]
        items: list[str]

    return llm.generate_structured(
        task="unit", system="TASK: unit\nrules", user="hello", schema=Answer
    )


# -- counting -------------------------------------------------------------------------------------------------------
def test_actual_usage_is_counted_and_a_request_is_logged_without_any_text() -> None:
    transport, _, g = governed(chat_completion(OK, prompt_tokens=700, completion_tokens=90))
    g.label = "case-1/A4"
    post(transport, text="SECRET-PROMPT-TEXT", task="critic")
    assert g.used_tokens == 790 and g.in_flight_worst == 0
    (r,) = g.records
    assert (r.task, r.label, r.status, r.total_tokens, r.charged_tokens) == (
        "critic",
        "case-1/A4",
        "200",
        790,
        790,
    )
    assert "SECRET-PROMPT-TEXT" not in repr(g.records) and "SECRET-PROMPT-TEXT" not in json.dumps(
        g.summary()
    )
    assert g.summary()["by_task"] == {"critic": {"requests": 1, "tokens": 790}}


def test_task_and_output_cap_are_read_from_the_request() -> None:
    assert (
        TokenGovernor.task_of({"messages": [{"role": "system", "content": "TASK: supervisor\nx"}]})
        == "supervisor"
    )
    assert (
        TokenGovernor.task_of({"messages": [{"role": "user", "content": "TASK: x"}]}) == "unknown"
    )
    assert TokenGovernor.max_output({"max_completion_tokens": 800}) == 800
    assert TokenGovernor.max_output({"max_tokens": 300}) == 300
    assert (
        TokenGovernor.max_output({}) == DEFAULT_MAX_OUTPUT
    )  # unknown cap: assume the large default


# -- the hard ceiling -----------------------------------------------------------------------------------------------
def test_a_request_that_could_pass_the_ceiling_is_not_sent_and_the_experiment_halts() -> None:
    # Each request: about 1,040 prompt tokens (pessimistic, JSON envelope included) + 3,000 output cap.
    full = chat_completion(OK, prompt_tokens=2_000, completion_tokens=0)
    transport, inner, g = governed(full, ceiling=6_100)
    post(transport, text="x" * 2400, max_tokens=3000)  # 0 spent + ~4,040 worst <= 6,100: sent
    assert len(inner.requests) == 1 and g.used_tokens == 2_000
    post(transport, text="x" * 2400, max_tokens=3000)  # 2,000 + ~4,040 <= 6,100: still sent
    assert len(inner.requests) == 2 and g.used_tokens == 4_000
    with pytest.raises(ExperimentStopped) as stop:
        post(transport, text="x" * 2400, max_tokens=3000)  # 4,000 + ~4,040 > 6,100: refused
    assert stop.value.reason == "TOKEN_CEILING" and g.halted == "TOKEN_CEILING"
    assert (
        len(inner.requests) == 2
    )  # the one that could pass the ceiling never reached the provider
    assert g.used_tokens <= 6_100


@pytest.mark.parametrize("seed", range(25))
def test_the_ceiling_is_never_exceeded_by_any_sequence_of_requests(seed: int) -> None:
    """For any request mix, with usage as large as a provider could bill for it (the prompt at the
    pessimistic ratio plus the whole output cap, the worst case the governor reserves), the spend
    never passes the ceiling and the request that would pass it is never sent."""
    rng = random.Random(seed)  # noqa: S311 - a test fixture, not security
    ceiling = rng.randint(8_000, 40_000)
    transport, inner, g = governed(
        ceiling=ceiling, tpm=10**9
    )  # no steps: each is added per request
    sent = 0
    for _ in range(300):
        chars = rng.randint(200, 8_000)
        cap = rng.choice([300, 800, 1200, 3000])
        prompt = rng.randint(1, math.ceil(chars / PESSIMISTIC_CHARS_PER_TOKEN))
        inner.steps.append(
            chat_completion(OK, prompt_tokens=prompt, completion_tokens=rng.randint(0, cap))
        )
        try:
            post(transport, text="x" * chars, max_tokens=cap)
        except ExperimentStopped:
            break
        sent += 1
        assert g.used_tokens <= ceiling
    assert g.used_tokens <= ceiling and g.halted in (None, "TOKEN_CEILING")
    assert len(inner.requests) == sent  # a refused request never reached the provider


def test_actual_usage_over_the_ceiling_is_detected_even_though_it_cannot_be_prevented() -> None:
    """If a provider ever billed more than the worst-case estimate, the run still halts and says so."""
    transport, _, g = governed(
        chat_completion(OK, prompt_tokens=50_000, completion_tokens=0), ceiling=10_000
    )
    post(transport, text="x" * 100, max_tokens=100)
    assert g.halted == "TOKEN_CEILING_EXCEEDED" and g.summary()["within_ceiling"] is False
    with pytest.raises(ExperimentStopped):
        post(transport)


def test_a_failed_send_is_charged_its_worst_case_prompt() -> None:
    transport, inner, g = governed(httpx.ReadTimeout("slow"))
    with pytest.raises(httpx.ReadTimeout):
        post(transport, text="x" * 2400, max_tokens=500)
    (r,) = g.records
    assert g.used_tokens == r.charged_tokens >= math.ceil(2400 / PESSIMISTIC_CHARS_PER_TOKEN)
    assert r.status == "EXCEPTION:ReadTimeout" and r.charged_tokens > 0 and g.in_flight_worst == 0


def test_in_flight_reservations_are_released_after_every_outcome() -> None:
    transport, _, g = governed(
        chat_completion(OK), error_response(500), httpx.ConnectError("down"), chat_completion(OK)
    )
    for _ in range(4):
        with contextlib.suppress(httpx.ConnectError):
            post(transport)
        assert g.in_flight_worst == 0


# -- every retry and repair of the real adapter is counted -----------------------------------------------------------
def test_the_adapters_repair_rounds_are_each_counted() -> None:
    transport, inner, g = governed(
        chat_completion("not json", prompt_tokens=600, completion_tokens=40),
        chat_completion({"label": "ZZ", "items": []}, prompt_tokens=700, completion_tokens=40),
        chat_completion(OK, prompt_tokens=800, completion_tokens=40),
    )
    result = call(real_llm(transport, g))  # default: up to 2 repairs
    assert result.parsed.label == "A" and result.usage.repairs == 2
    assert len(inner.requests) == 3 and len(g.records) == 3  # every attempt reached the governor
    assert g.used_tokens == (600 + 40) + (700 + 40) + (800 + 40)  # and every attempt was paid for
    assert result.usage.input_tokens + result.usage.output_tokens == g.used_tokens  # the app agrees


def test_the_adapters_transient_retries_are_each_counted_as_requests() -> None:
    transport, inner, g = governed(
        error_response(500),
        error_response(503),
        chat_completion(OK, prompt_tokens=500, completion_tokens=30),
    )
    call(real_llm(transport, g))
    assert len(inner.requests) == 3 and len(g.records) == 3
    assert [r.status for r in g.records] == ["500", "503", "200"]
    # a 5xx carries no usage block, so the provider may have generated: it is charged its worst case
    first, second, last = g.records
    assert first.charged_tokens == first.worst_case_tokens > 0
    assert second.charged_tokens == second.worst_case_tokens > 0
    assert last.charged_tokens == 530
    assert g.used_tokens == 530 + first.worst_case_tokens + second.worst_case_tokens
    assert g.http_errors == 2


def test_a_timeout_retry_is_charged_and_counted() -> None:
    transport, inner, g = governed(
        httpx.ReadTimeout("slow"), chat_completion(OK, prompt_tokens=400, completion_tokens=20)
    )
    call(real_llm(transport, g))
    assert len(g.records) == 2 and g.records[0].status == "EXCEPTION:ReadTimeout"
    assert g.used_tokens > 420  # the timed-out attempt was charged on top of the successful one


def test_a_ceiling_reached_in_the_middle_of_repairs_stops_the_spend() -> None:
    bad = chat_completion("not json", prompt_tokens=900, completion_tokens=100)
    transport, inner, g = governed(bad, bad, bad, bad, ceiling=3_000)
    with pytest.raises(ExperimentStopped):
        call(real_llm(transport, g))  # a repair that would pass the ceiling is never sent
    assert g.used_tokens <= 3_000 and g.halted == "TOKEN_CEILING"
    sent = len(inner.requests)
    with pytest.raises(ExperimentStopped):
        call(real_llm(transport, g))
    assert len(inner.requests) == sent  # nothing more after the halt


# -- HTTP 429 stops everything at once --------------------------------------------------------------------------------
def test_the_first_429_halts_and_no_further_request_is_ever_sent() -> None:
    fake = FakeTime()
    transport, inner, g = governed(
        error_response(
            429, "Rate limit reached for tokens per day (TPD)", headers={"retry-after": "30"}
        ),
        chat_completion(OK),
        fake=fake,
    )
    llm = real_llm(transport, g)
    with pytest.raises((ExperimentStopped, LLMProviderRateLimited)):
        call(llm)
    # one request; the adapter's retry was blocked and it did not wait out Retry-After
    assert g.halted == "HTTP_429" and len(inner.requests) == 1 and fake.slept == []
    with pytest.raises(ExperimentStopped):
        call(llm)
    assert len(inner.requests) == 1 and fake.slept == []  # nothing more, and still no waiting


def test_a_429_is_a_stop_for_a_daily_quota_and_for_a_per_minute_limit_alike() -> None:
    for message in ("tokens per day (TPD)", "tokens per minute (TPM)", "requests per day"):
        transport, _, g = governed(error_response(429, f"Rate limit reached for {message}"))
        post(transport)
        assert g.halted == "HTTP_429"


def test_too_many_http_errors_halt_the_run() -> None:
    transport, _, g = governed(error_response(500))
    for _ in range(20):
        try:
            post(transport)
        except ExperimentStopped:
            break
    assert g.halted == "TOO_MANY_HTTP_ERRORS" and g.http_errors == 16


def test_the_adapters_back_off_never_sleeps_after_a_halt() -> None:
    transport, _, g = governed(chat_completion(OK))
    g.halt("HTTP_429")
    with pytest.raises(ExperimentStopped):
        g.sleep_unless_halted(30)


# -- the 8,000 tokens-per-minute limit ------------------------------------------------------------------------------------
def test_requests_are_paced_so_the_window_plus_the_request_never_exceeds_the_limit() -> None:
    fake = FakeTime()
    transport, inner, g = governed(
        chat_completion(OK, prompt_tokens=2_500, completion_tokens=300), fake=fake
    )
    for _ in range(12):
        post(transport, text="x" * 4_000, max_tokens=2_500)  # footprint about 1,250 + 2,500 = 3,750
    for window in inner.window_seen:
        assert window + g.footprint(4_000 + 120, 2_500) <= TPM_LIMIT or window == 0
    assert (
        sum(g.records[i].paced_wait_s for i in range(len(g.records))) == g.paced_seconds_total > 60
    )
    assert len(fake.slept) > 0 and all(s > 0 for s in fake.slept)


def test_the_window_forgets_requests_after_sixty_seconds() -> None:
    fake = FakeTime()
    transport, _, g = governed(
        chat_completion(OK, prompt_tokens=5_000, completion_tokens=500), fake=fake
    )
    post(transport, max_tokens=500)
    assert g.window_tokens(fake.now) == 5_500
    fake.now += 61.9  # a minute plus the 2 s margin (clock skew, time in flight)
    assert g.window_tokens(fake.now) == 5_500
    fake.now += 0.2
    assert g.window_tokens(fake.now) == 0


def test_an_oversized_single_request_goes_through_an_empty_window_instead_of_deadlocking() -> None:
    fake = FakeTime()
    transport, inner, g = governed(
        chat_completion(OK, prompt_tokens=100, completion_tokens=10), fake=fake
    )
    post(transport, text="x" * 40_000, max_tokens=3_000)  # footprint far above the 8k limit
    assert (
        len(inner.requests) == 1 and fake.slept == []
    )  # nothing to wait for: the window was empty


def test_pacing_learns_the_real_characters_per_token_but_stays_conservative() -> None:
    fake = FakeTime()
    transport, _, g = governed(
        chat_completion(OK, prompt_tokens=1_000, completion_tokens=50), fake=fake
    )
    assert g.pacing_ratio == 3.2
    post(transport, text="x" * 4_500, max_tokens=300)  # about 4.6 chars per reported prompt token
    assert 3.2 < g.pacing_ratio <= 5.0
    transport2, _, g2 = governed(
        chat_completion(OK, prompt_tokens=10_000, completion_tokens=50), fake=FakeTime()
    )
    post(transport2, text="x" * 1_000, max_tokens=300)
    assert g2.pacing_ratio >= 2.4  # never below the pessimistic ratio


# -- the whole stack ------------------------------------------------------------------------------------------------------
def test_unknown_response_shapes_do_not_break_accounting() -> None:
    transport, _, g = governed(httpx.Response(200, content=b"not json"))
    post(transport)
    (record,) = g.records
    # no usage block: the provider may have generated, so the worst case is charged, never zero
    assert g.used_tokens == record.charged_tokens == record.worst_case_tokens > 0


# -- the pre-run drain --------------------------------------------------------------------------------------------------
def test_drain_waits_until_the_window_is_empty_and_counts_the_wait() -> None:
    fake = FakeTime()
    transport, _, g = governed(
        chat_completion(OK, prompt_tokens=5_000, completion_tokens=500), fake=fake
    )
    post(transport, max_tokens=500)
    assert g.window_tokens(fake.now) == 5_500
    waited = g.drain()
    assert 61 < waited < 64 and g.window_tokens(fake.now) == 0
    assert g.paced_seconds_total == waited and fake.slept  # counted as pacing, not as run time


def test_drain_does_not_wait_when_the_window_is_already_empty() -> None:
    fake = FakeTime()
    _, _, g = governed(chat_completion(OK), fake=fake)
    assert g.drain() == 0.0 and fake.slept == []


def test_drain_never_waits_on_a_halted_experiment() -> None:
    fake = FakeTime()
    transport, _, g = governed(
        chat_completion(OK, prompt_tokens=100, completion_tokens=5), fake=fake
    )
    post(transport)
    g.halt("HTTP_429")
    with pytest.raises(ExperimentStopped):
        g.drain()
    assert fake.slept == []


# -- a refused credential or model ------------------------------------------------------------------------------------
@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refused_credential_or_model_halts_at_once(status: int) -> None:
    transport, inner, g = governed(error_response(status, "refused"), chat_completion(OK))
    post(transport)
    assert g.halted == "REQUEST_REJECTED"
    with pytest.raises(ExperimentStopped):
        post(transport)
    assert len(inner.requests) == 1


@pytest.mark.parametrize("status", [400, 408, 500, 503])
def test_other_errors_do_not_halt_by_themselves(status: int) -> None:
    """A 400 is, for example, Groq's recoverable "JSON generation failed", which the adapter repairs."""
    transport, _, g = governed(error_response(status), chat_completion(OK))
    post(transport)
    assert g.halted is None and g.http_errors == 1
