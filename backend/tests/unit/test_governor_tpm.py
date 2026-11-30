"""The governor's TPM reservation and no-usage charging after the P4.3 audit (P5.2). Mocked only.

P4.3 stopped on a per-minute HTTP 429 although the governor believed it was inside the limit. The audit
found three accounting defects (see ``agentic_p5_governor_audit_v1.md``): a response with no usage block
was charged zero tokens; the pacing window held reported usage instead of the reservation a provider
admits on (prompt + ``max_completion_tokens``); and the check had no safety margin. These tests pin the
corrected rules and, above all, run the governor against a model of a provider limiter that bills what
the real one is observed to bill.
"""

from __future__ import annotations

import contextlib
import json
import random
from typing import Any

import httpx
import pytest

from app.evaluation.agentic import governor as gov
from app.evaluation.agentic.governor import (
    RESERVATION_FLAT_TOKENS,
    RESERVATION_MARGIN,
    TPM_LIMIT,
    ExperimentStopped,
    GovernedTransport,
    TokenGovernor,
)
from tests.support.groq_mock import chat_completion, error_response


class Clock:
    def __init__(self) -> None:
        self.now = 10_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def body(chars: int, max_tokens: int) -> httpx.Request:
    text = "x" * max(1, chars - 160)
    payload = {
        "messages": [
            {"role": "system", "content": "TASK: unit\nrules"},
            {"role": "user", "content": text},
        ],
        "max_completion_tokens": max_tokens,
    }
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions", json=payload)


# -- what is charged ------------------------------------------------------------------------------------
class Scripted(httpx.BaseTransport):
    def __init__(self, *steps: Any) -> None:
        self.steps, self.n = list(steps), 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        step = self.steps[min(self.n, len(self.steps) - 1)]
        self.n += 1
        if isinstance(step, Exception):
            raise step
        return step  # type: ignore[no-any-return]


def governed(*steps: Any) -> tuple[GovernedTransport, TokenGovernor, Clock]:
    clock = Clock()
    g = TokenGovernor(clock=clock, sleep=clock.sleep)
    return GovernedTransport(Scripted(*steps), g), g, clock


@pytest.mark.parametrize(
    "response",
    [
        error_response(
            400, "Generated JSON does not match the expected schema (json_validate_failed)"
        ),
        error_response(500),
        error_response(503),
        error_response(408),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"choices": []}),  # a 200 without a usage block
        httpx.ReadTimeout("slow"),
    ],
    ids=["400-failed-generation", "500", "503", "408", "200-not-json", "200-no-usage", "timeout"],
)
def test_a_response_without_usage_is_charged_its_worst_case_never_zero(response: Any) -> None:
    transport, g, _ = governed(response)
    with contextlib.suppress(httpx.ReadTimeout):
        transport.handle_request(body(6_000, 1_500))
    (record,) = g.records
    assert (
        record.charged_tokens == record.worst_case_tokens > 1_500
    )  # prompt estimate + the full output cap
    assert g.used_tokens == record.charged_tokens and g.in_flight_worst == 0


@pytest.mark.parametrize("status", [401, 403, 404, 429])
def test_a_request_refused_before_generation_is_not_charged_and_does_not_fill_the_window(
    status: int,
) -> None:
    transport, g, clock = governed(error_response(status))
    transport.handle_request(body(6_000, 1_500))
    (record,) = g.records
    assert record.charged_tokens == 0 and g.used_tokens == 0 and g.window_tokens(clock.now) == 0


def test_a_normal_response_is_charged_its_reported_usage() -> None:
    transport, g, _ = governed(
        chat_completion({"a": 1}, prompt_tokens=2_000, completion_tokens=300)
    )
    transport.handle_request(body(6_000, 1_500))
    assert g.used_tokens == 2_300


# -- the reservation ------------------------------------------------------------------------------------
def test_the_reservation_covers_prompt_output_cap_and_a_margin() -> None:
    g = TokenGovernor()
    chars, cap = 9_000, 2_000
    raw = -(-chars // 1) / g.pacing_ratio + cap  # prompt at the pacing ratio + the whole output cap
    assert g.footprint(chars, cap) >= raw * (1 + RESERVATION_MARGIN) + RESERVATION_FLAT_TOKENS - 1
    assert g.footprint(chars, cap) > g.footprint(chars, cap // 2)  # the output cap is counted
    assert g.footprint(chars, cap) > g.footprint(chars // 2, cap)  # so is the prompt


def test_the_window_keeps_the_reservation_when_the_response_reports_less() -> None:
    """A provider admits on prompt + max_completion_tokens; a finished request that used 120 tokens
    must still weigh what it reserved, not what it happened to use."""
    transport, g, clock = governed(
        chat_completion({"a": 1}, prompt_tokens=100, completion_tokens=20)
    )
    request = body(3_000, 2_400)
    transport.handle_request(request)
    assert g.used_tokens == 120  # the ceiling is about actual spend
    assert g.window_tokens(clock.now) >= g.footprint(len(request.content), 2_400) - 1 > 2_400


def test_a_failed_generation_fills_the_window_so_the_next_request_waits() -> None:
    transport, g, clock = governed(
        error_response(400, "json_validate_failed"), chat_completion({"a": 1})
    )
    transport.handle_request(body(11_000, 3_000))
    assert g.window_tokens(clock.now) >= 3_000
    started = clock.now
    transport.handle_request(
        body(11_000, 3_000)
    )  # window + reservation would pass 8,000: it must wait
    assert clock.now - started > 5 and g.paced_seconds_total > 5


def test_the_window_plus_a_new_reservation_never_exceeds_the_limit_unless_the_window_is_empty() -> (
    None
):
    rng = random.Random(7)  # noqa: S311 - fixture randomness
    clock = Clock()
    seen: list[tuple[int, int]] = []

    class Spy(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            seen.append((g.window_tokens(clock.now), len(request.content)))
            clock.now += rng.uniform(1, 6)
            return chat_completion({"a": 1}, prompt_tokens=600, completion_tokens=80)

    g = TokenGovernor(clock=clock, sleep=clock.sleep)
    transport = GovernedTransport(Spy(), g)
    caps = []
    for _ in range(80):
        cap = rng.choice([300, 800, 1_500, 2_500])
        caps.append(cap)
        transport.handle_request(body(rng.randint(2_000, 12_000), cap))
    for (window, chars), cap in zip(seen, caps, strict=True):
        assert window == 0 or window + g.footprint(chars, cap) <= TPM_LIMIT + 1


# -- against a model of the provider's limiter ---------------------------------------------------------------
class ProviderLimiter(httpx.BaseTransport):
    """What Groq is observed to do: a sliding minute of *billed* tokens, a request admitted only if the
    minute's usage plus what it asks for (its real prompt + ``max_tokens``) fits the limit, and a failed
    generation (HTTP 400 json_validate_failed) billed although its response carries no usage block."""

    def __init__(self, clock: Clock, rng: random.Random) -> None:
        self.clock, self.rng = clock, rng
        self.billed: list[tuple[float, int]] = []
        self.rejections = 0
        self.requests = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        data = json.loads(request.content)
        chars_per_token = self.rng.uniform(2.9, 4.8)
        prompt = int(len(request.content) / chars_per_token)
        cap = data["max_completion_tokens"]
        now = self.clock.now
        used = sum(t for ts, t in self.billed if now - ts < 60.0)
        if used + prompt + cap > TPM_LIMIT:
            self.rejections += 1
            return error_response(
                429, f"Rate limit reached: Limit 8000, Used {used}, Requested {prompt + cap}"
            )
        self.clock.now += self.rng.uniform(1.5, 7.0)  # generation time
        if self.rng.random() < 0.12:  # a failed generation: billed, but no usage block comes back
            self.billed.append((now, prompt + self.rng.randint(cap // 3, cap)))
            return error_response(400, "Generated JSON does not match the expected schema")
        completion = self.rng.randint(cap // 6, cap)
        self.billed.append((now, prompt + completion))
        return chat_completion({"a": 1}, prompt_tokens=prompt, completion_tokens=completion)


def simulate(
    seed: int, *, runs: int = 6, per_run: int = 9
) -> tuple[ProviderLimiter, TokenGovernor]:
    rng = random.Random(seed)  # noqa: S311 - fixture randomness
    clock = Clock()
    provider = ProviderLimiter(clock, rng)
    g = TokenGovernor(clock=clock, sleep=clock.sleep)
    transport = GovernedTransport(provider, g)
    for _ in range(runs):
        try:
            g.drain()  # a run starts with an empty window, as the paired loop does
        except ExperimentStopped:
            return provider, g
        for _ in range(per_run):
            cap = rng.choice([400, 800, 1_200, 2_000, 3_000])
            chars = rng.randint(3_000, 14_000)
            try:
                transport.handle_request(body(chars, cap))
            except ExperimentStopped:
                return provider, g
    return provider, g


@pytest.mark.parametrize("seed", range(40))
def test_the_governor_never_triggers_a_provider_429_over_random_request_mixes(seed: int) -> None:
    provider, g = simulate(seed)
    assert provider.rejections == 0, (
        f"seed {seed}: the provider refused {provider.rejections} request(s)"
    )
    assert g.halted is None and provider.requests == len(g.records) >= 50


def test_the_ceiling_still_covers_the_provider_s_real_billing_including_failed_generations() -> (
    None
):
    """The ceiling counts what the provider billed: failed generations included (they carry no usage)."""
    for seed in range(15):
        provider, g = simulate(seed)
        billed = sum(t for _, t in provider.billed)
        assert g.used_tokens >= billed, (seed, g.used_tokens, billed)  # never an undercount
        assert g.used_tokens <= billed * 1.8  # and not absurdly pessimistic either


def test_the_simulation_is_able_to_detect_the_old_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: with the margin, the window margin and the no-usage charge removed (the P4.3
    behaviour), the same limiter model does refuse requests."""
    monkeypatch.setattr(gov, "RESERVATION_MARGIN", 0.0)
    monkeypatch.setattr(gov, "RESERVATION_FLAT_TOKENS", 0)
    monkeypatch.setattr(gov, "WINDOW_MARGIN_SECONDS", 0.0)
    monkeypatch.setattr(
        gov, "UNBILLED_STATUSES", frozenset({400, 401, 403, 404, 408, 429, 500, 502, 503})
    )
    refused = sum(simulate(seed)[0].rejections for seed in range(40))
    assert refused > 0
