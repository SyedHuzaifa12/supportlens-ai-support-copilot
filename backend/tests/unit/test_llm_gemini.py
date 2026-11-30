"""Gemini adapter (the fallback provider): request shape, shared retry/repair policy, error mapping.

The REAL google-genai SDK runs against an httpx transport (see tests/support/gemini_mock.py):
mocked-provider tests, deterministic, offline, no quota spent.
"""

from __future__ import annotations

from typing import Literal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.agents.llm_base import (
    InvalidAgentOutput,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderTimeout,
    LLMProviderUnavailable,
    LLMRequestTooLarge,
)
from app.agents.llm_gemini import GeminiLLMService
from app.core.exceptions import LLMNotConfiguredError
from tests.conftest import make_settings
from tests.support.gemini_mock import (
    TEST_FALLBACK_MODEL,
    TEST_GOOGLE_KEY,
    gemini_completion,
    gemini_error,
    make_gemini,
)
from tests.support.groq_mock import ScriptedTransport

OK = {"label": "A", "items": ["x"]}


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["A", "B"]
    items: list[str] = Field(default_factory=list, max_length=2)


def call(llm: GeminiLLMService, **kw: object):  # type: ignore[no-untyped-def]
    return llm.generate_structured(
        task="unit", system="TASK: unit\nrules", user="hello", schema=Answer, **kw
    )  # type: ignore[arg-type]


# -- configuration ---------------------------------------------------------------------------------
def test_missing_key_or_model_is_a_clear_configuration_error() -> None:
    base = "postgresql+psycopg://u:p@h/d"
    with pytest.raises(LLMNotConfiguredError, match="GOOGLE_API_KEY"):
        GeminiLLMService(make_settings(base, llm_fallback_model="m"))
    with pytest.raises(LLMNotConfiguredError, match="LLM_FALLBACK_MODEL"):
        GeminiLLMService(make_settings(base, google_api_key=TEST_GOOGLE_KEY))


# -- request shape ---------------------------------------------------------------------------------
def test_request_uses_json_schema_system_instruction_temperature_and_token_limit() -> None:
    t = ScriptedTransport(gemini_completion(OK))
    llm = make_gemini(t, llm_temperature=0.2, llm_max_output_tokens=1234)
    result = call(llm)
    assert result.parsed == Answer(label="A", items=["x"])
    assert result.mode == "json_schema" and result.provider == "google"
    assert result.model == TEST_FALLBACK_MODEL
    body = t.requests[0]
    cfg = body["generationConfig"]
    assert cfg["temperature"] == 0.2 and cfg["maxOutputTokens"] == 1234
    assert cfg["responseMimeType"] == "application/json"
    schema = cfg["responseJsonSchema"]
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"label", "items"}
    assert body["systemInstruction"]["parts"][0]["text"].startswith("TASK: unit")
    assert body["contents"][0]["parts"][0]["text"] == "hello"


def test_api_key_is_sent_in_the_header_and_never_leaks(capsys) -> None:  # type: ignore[no-untyped-def]
    t = ScriptedTransport(gemini_error(403, "denied", "PERMISSION_DENIED"))
    with pytest.raises(LLMProviderRejected) as exc:
        call(make_gemini(t))
    assert t.headers[0]["x-goog-api-key"] == TEST_GOOGLE_KEY
    out = capsys.readouterr()
    assert TEST_GOOGLE_KEY not in str(exc.value)
    assert TEST_GOOGLE_KEY not in out.out and TEST_GOOGLE_KEY not in out.err


def test_usage_includes_thinking_tokens() -> None:
    t = ScriptedTransport(
        gemini_completion(OK, prompt_tokens=200, completion_tokens=40, thoughts_tokens=25)
    )
    result = call(make_gemini(t))
    assert result.usage.calls == 1
    assert result.usage.input_tokens == 200 and result.usage.output_tokens == 65


def test_per_call_output_cap_can_only_lower_the_configured_cap() -> None:
    t = ScriptedTransport(gemini_completion(OK), gemini_completion(OK))
    llm = make_gemini(t, llm_max_output_tokens=1000)
    call(llm, max_output_tokens=400)
    call(llm, max_output_tokens=5000)
    assert t.requests[0]["generationConfig"]["maxOutputTokens"] == 400
    assert t.requests[1]["generationConfig"]["maxOutputTokens"] == 1000


# -- shared repair policy --------------------------------------------------------------------------
def test_invalid_json_is_repaired_with_feedback_then_succeeds() -> None:
    t = ScriptedTransport(gemini_completion("not json"), gemini_completion(OK))
    result = call(make_gemini(t))
    assert result.usage.repairs == 1 and len(t.requests) == 2
    texts = [p["text"] for p in t.requests[1]["contents"][0]["parts"]]
    assert texts[0] == "hello" and "rejected" in texts[1] and "not valid JSON" in texts[1]


def test_truncated_output_is_repairable_and_eventually_invalid() -> None:
    t = ScriptedTransport(gemini_completion('{"label":', finish_reason="MAX_TOKENS"))
    llm = make_gemini(t, llm_max_repair_attempts=1)
    with pytest.raises(InvalidAgentOutput):
        call(llm)
    assert len(t.requests) == 2  # first try + one repair
    assert "cut off" in t.requests[1]["contents"][0]["parts"][1]["text"]


def test_empty_candidates_are_repairable() -> None:
    empty = httpx.Response(200, json={"candidates": [], "usageMetadata": {"promptTokenCount": 5}})
    t = ScriptedTransport(empty, gemini_completion(OK))
    assert call(make_gemini(t)).parsed.label == "A"


def test_schema_violation_message_names_the_field_but_not_the_value() -> None:
    t = ScriptedTransport(
        gemini_completion({"label": "ZZZ-SECRET", "items": []}), gemini_completion(OK)
    )
    call(make_gemini(t))
    feedback = t.requests[1]["contents"][0]["parts"][1]["text"]
    assert "label" in feedback and "ZZZ-SECRET" not in feedback


# -- transient failures ----------------------------------------------------------------------------
def test_503_is_retried_with_backoff_then_succeeds() -> None:
    sleeps: list[float] = []
    t = ScriptedTransport(gemini_error(503, "overloaded", "UNAVAILABLE"), gemini_completion(OK))
    result = call(make_gemini(t, sleeps=sleeps))
    assert result.usage.retries == 1 and len(sleeps) == 1 and sleeps[0] > 0


def test_persistent_503_raises_unavailable_after_bounded_retries() -> None:
    t = ScriptedTransport(gemini_error(503, "overloaded", "UNAVAILABLE"))
    with pytest.raises(LLMProviderUnavailable) as exc:
        call(make_gemini(t, llm_max_retries=2))
    assert len(t.requests) == 3 and exc.value.retryable and exc.value.fallback_eligible
    assert "HTTP 503" in exc.value.message and "UNAVAILABLE" in exc.value.message


def test_429_honours_the_retry_delay_from_the_error_details() -> None:
    sleeps: list[float] = []
    t = ScriptedTransport(
        gemini_error(429, "quota", "RESOURCE_EXHAUSTED", retry_delay="7s"), gemini_completion(OK)
    )
    call(make_gemini(t, sleeps=sleeps))
    assert sleeps == [7.0]


def test_persistent_429_raises_rate_limited() -> None:
    t = ScriptedTransport(gemini_error(429, "quota", "RESOURCE_EXHAUSTED"))
    with pytest.raises(LLMProviderRateLimited) as exc:
        call(make_gemini(t, llm_max_retries=1))
    assert exc.value.fallback_eligible and "RESOURCE_EXHAUSTED" in exc.value.message


def test_timeout_and_connection_errors_are_transient() -> None:
    t = ScriptedTransport(httpx.ReadTimeout("slow"))
    with pytest.raises(LLMProviderTimeout):
        call(make_gemini(t, llm_max_retries=1))
    assert len(t.requests) == 2
    t2 = ScriptedTransport(httpx.ConnectError("down"))
    with pytest.raises(LLMProviderUnavailable):
        call(make_gemini(t2, llm_max_retries=0))


# -- non-retryable failures ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("response", "eligible"),
    [
        (
            gemini_error(
                400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"
            ),
            False,
        ),
        (gemini_error(401, "unauthenticated", "UNAUTHENTICATED"), False),
        (gemini_error(403, "denied", "PERMISSION_DENIED"), False),
        (gemini_error(404, "model not found", "NOT_FOUND"), False),
        (gemini_error(400, "bad field", "INVALID_ARGUMENT"), False),
        (gemini_error(413, "too big", "FAILED_PRECONDITION"), True),
    ],
)
def test_client_errors_are_not_retried_and_only_413_is_fallback_eligible(
    response: httpx.Response, eligible: bool
) -> None:
    t = ScriptedTransport(response)
    with pytest.raises(LLMProviderRejected) as exc:
        call(make_gemini(t))
    assert len(t.requests) == 1 and exc.value.retryable is False
    assert exc.value.fallback_eligible is eligible
    assert isinstance(exc.value, LLMRequestTooLarge) is eligible


def test_unsupported_schema_mode_downgrades_to_json_object_once() -> None:
    t = ScriptedTransport(
        gemini_error(
            400, "response_json_schema is not supported by this model", "INVALID_ARGUMENT"
        ),
        gemini_completion(OK),
    )
    llm = make_gemini(t)
    result = call(llm)
    assert result.mode == "json_object" and llm.structured_mode == "json_object"
    cfg = t.requests[1]["generationConfig"]
    assert "responseJsonSchema" not in cfg and cfg["responseMimeType"] == "application/json"
    # the schema is spelled out in the prompt instead
    assert "JSON Schema" in t.requests[1]["systemInstruction"]["parts"][0]["text"]


def test_deadline_bounds_the_call() -> None:
    clock_now = [100.0]
    t = ScriptedTransport(gemini_completion(OK))
    llm = make_gemini(t)
    llm._clock = lambda: clock_now[0]
    with pytest.raises(LLMProviderTimeout):
        call(llm, deadline=99.0)
    assert t.requests == []
