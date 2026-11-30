"""Groq adapter: configuration, structured output, bounded retries/repairs and failure mapping.

Everything runs the REAL Groq SDK against an httpx.MockTransport (see tests/support/groq_mock.py):
mocked-provider tests, deterministic, offline, no quota spent.
"""

from __future__ import annotations

from typing import Literal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.agents.llm import (
    GroqLLMService,
    InvalidAgentOutput,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderTimeout,
    LLMProviderUnavailable,
    build_llm_service,
)
from app.core.exceptions import ErrorCode, LLMNotConfiguredError
from tests.conftest import make_settings
from tests.support.groq_mock import (
    TEST_KEY,
    TEST_MODEL,
    ScriptedTransport,
    chat_completion,
    error_response,
    make_llm,
)

OK = {"label": "A", "items": ["x"]}


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["A", "B"]
    items: list[str] = Field(default_factory=list, max_length=2)


def call(llm: GroqLLMService, **kw: object):  # type: ignore[no-untyped-def]
    return llm.generate_structured(
        task="unit", system="TASK: unit\nrules", user="hello", schema=Answer, **kw
    )  # type: ignore[arg-type]


# -- configuration / factory ---------------------------------------------------------------------
def test_missing_key_is_a_clear_configuration_error() -> None:
    settings = make_settings("postgresql+psycopg://u:p@h/d", llm_model="m")
    with pytest.raises(LLMNotConfiguredError, match="GROQ_API_KEY") as exc:
        build_llm_service(settings)
    assert exc.value.code is ErrorCode.LLM_NOT_CONFIGURED and exc.value.status_code == 503


def test_missing_model_is_a_clear_configuration_error() -> None:
    settings = make_settings("postgresql+psycopg://u:p@h/d", groq_api_key=TEST_KEY)
    with pytest.raises(LLMNotConfiguredError, match="LLM_MODEL"):
        build_llm_service(settings)


def test_blank_key_counts_as_missing() -> None:
    settings = make_settings("postgresql+psycopg://u:p@h/d", groq_api_key="  ", llm_model="m")
    with pytest.raises(LLMNotConfiguredError):
        build_llm_service(settings)


def test_there_is_no_fake_or_alternative_provider_in_the_application() -> None:
    import app.agents.llm as module

    names = {n.lower() for n in dir(module)}
    assert not any("fake" in n or "mock" in n or "canned" in n for n in names)
    assert {"groqllmservice", "build_llm_service", "build_groq_service"} <= names


# -- request shape ---------------------------------------------------------------------------------
def test_request_uses_strict_json_schema_model_temperature_and_token_limit() -> None:
    t = ScriptedTransport(chat_completion(OK))
    llm = make_llm(t, llm_temperature=0.2, llm_max_output_tokens=1234, llm_reasoning_effort="low")
    result = call(llm)
    assert result.parsed == Answer(label="A", items=["x"]) and result.mode == "json_schema"
    body = t.requests[0]
    assert body["model"] == TEST_MODEL and body["temperature"] == 0.2
    assert body["max_completion_tokens"] == 1234 and body["reasoning_effort"] == "low"
    rf = body["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    schema = rf["json_schema"]["schema"]
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"label", "items"}
    assert body["messages"][0]["role"] == "system" and body["messages"][1]["content"] == "hello"


def test_reasoning_effort_is_omitted_when_not_configured() -> None:
    t = ScriptedTransport(chat_completion(OK))
    call(make_llm(t))
    assert "reasoning_effort" not in t.requests[0]


def test_api_key_is_sent_as_bearer_but_never_appears_in_results_or_logs(capsys) -> None:  # type: ignore[no-untyped-def]
    t = ScriptedTransport(error_response(401, "bad key"))
    with pytest.raises(LLMProviderRejected) as exc:
        call(make_llm(t))
    assert t.headers[0]["authorization"] == f"Bearer {TEST_KEY}"
    out = capsys.readouterr()
    assert TEST_KEY not in str(exc.value) and TEST_KEY not in out.out and TEST_KEY not in out.err


def test_usage_and_latency_are_accumulated() -> None:
    t = ScriptedTransport(chat_completion(OK, prompt_tokens=200, completion_tokens=40))
    result = call(make_llm(t))
    assert (result.usage.calls, result.usage.input_tokens, result.usage.output_tokens) == (
        1,
        200,
        40,
    )


def test_prompts_and_ticket_text_are_not_logged(capsys, caplog) -> None:  # type: ignore[no-untyped-def]
    t = ScriptedTransport(chat_completion(OK))
    llm = make_llm(t)
    llm.generate_structured(
        task="unit", system="TASK: unit", user="CUSTOMER-SECRET-TEXT-123", schema=Answer
    )
    out = capsys.readouterr()
    # Depending on whether another test already configured stdlib logging, the structlog line
    # lands on stdout or in pytest's log capture: read both so the check is order-independent.
    everything = out.out + out.err + caplog.text
    assert "CUSTOMER-SECRET-TEXT-123" not in everything
    assert "llm_call" in everything  # but the metadata line is there


def test_evidence_ids_are_turned_into_an_enum_in_the_provider_schema() -> None:
    from app.schemas.analysis import DiagnosisResult

    t = ScriptedTransport(chat_completion({}))
    llm = make_llm(t, llm_max_repair_attempts=0)
    with pytest.raises(InvalidAgentOutput):
        llm.generate_structured(
            task="d",
            system="TASK: d",
            user="u",
            schema=DiagnosisResult,
            evidence_ids=["kb:1", "sync_event:2"],
        )
    text = str(t.requests[0]["response_format"]["json_schema"]["schema"])
    assert "'enum': ['kb:1', 'sync_event:2']" in text


# -- repair of invalid output -------------------------------------------------------------------------
def test_invalid_json_is_repaired_with_feedback_and_counted() -> None:
    t = ScriptedTransport(chat_completion("not json at all"), chat_completion(OK))
    result = call(make_llm(t))
    assert result.parsed.label == "A" and result.usage.repairs == 1 and result.usage.calls == 2
    feedback = t.requests[1]["messages"][-1]
    assert feedback["role"] == "user" and "rejected" in feedback["content"]
    assert "not valid JSON" in feedback["content"]


def test_schema_violation_is_repaired_and_feedback_never_echoes_submitted_values() -> None:
    bad = {"label": "ZZZ-SECRET-VALUE", "items": []}
    t = ScriptedTransport(chat_completion(bad), chat_completion(OK))
    result = call(make_llm(t))
    assert result.usage.repairs == 1
    feedback = t.requests[1]["messages"][-1]["content"]
    assert "label" in feedback and "ZZZ-SECRET-VALUE" not in feedback


def test_extra_unexpected_fields_are_rejected_not_ignored() -> None:
    smuggled = {"label": "A", "items": [], "tenant_id": "tenant_orbit"}
    t = ScriptedTransport(chat_completion(smuggled))
    with pytest.raises(InvalidAgentOutput):
        call(make_llm(t, llm_max_repair_attempts=0))


def test_repairs_are_bounded_then_fail_with_invalid_agent_output() -> None:
    t = ScriptedTransport(chat_completion("garbage"))
    with pytest.raises(InvalidAgentOutput) as exc:
        call(make_llm(t, llm_max_repair_attempts=2))
    assert len(t.requests) == 3  # 1 + 2 repairs, never more
    assert exc.value.code is ErrorCode.INVALID_AGENT_OUTPUT and exc.value.retryable is False


def test_zero_repairs_means_a_single_attempt() -> None:
    t = ScriptedTransport(chat_completion("garbage"))
    with pytest.raises(InvalidAgentOutput):
        call(make_llm(t, llm_max_repair_attempts=0))
    assert len(t.requests) == 1


def test_semantic_validator_rejection_triggers_repair_with_its_message() -> None:
    t = ScriptedTransport(chat_completion({"label": "B", "items": []}), chat_completion(OK))
    seen: list[str] = []

    def validator(parsed: Answer) -> list[str]:
        seen.append(parsed.label)
        return ["label must be A"] if parsed.label != "A" else []

    result = call(make_llm(t), validator=validator)
    assert result.parsed.label == "A" and seen == ["B", "A"]
    assert "label must be A" in t.requests[1]["messages"][-1]["content"]


def test_truncated_output_finish_reason_length_is_repairable() -> None:
    t = ScriptedTransport(
        chat_completion('{"label": "A", "ite', finish_reason="length"), chat_completion(OK)
    )
    result = call(make_llm(t))
    assert result.usage.repairs == 1
    assert "cut off" in t.requests[1]["messages"][-1]["content"]


def test_empty_content_is_repairable() -> None:
    t = ScriptedTransport(chat_completion(""), chat_completion(OK))
    assert call(make_llm(t)).usage.repairs == 1


def test_provider_json_validation_failure_400_is_repairable() -> None:
    t = ScriptedTransport(
        error_response(400, "json_validate_failed: Failed to generate JSON"), chat_completion(OK)
    )
    assert call(make_llm(t)).usage.repairs == 1


# -- transient failures: bounded retries -------------------------------------------------------------------
def test_timeout_is_retried_with_backoff_then_succeeds() -> None:
    sleeps: list[float] = []
    t = ScriptedTransport(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), chat_completion(OK))
    result = call(make_llm(t, sleeps=sleeps, llm_max_retries=2))
    assert result.usage.retries == 2 and len(t.requests) == 3
    assert sleeps == [0.5, 1.0]  # capped exponential backoff


def test_timeouts_beyond_the_retry_budget_raise_a_retryable_typed_error() -> None:
    t = ScriptedTransport(httpx.ReadTimeout("slow"))
    with pytest.raises(LLMProviderTimeout) as exc:
        call(make_llm(t, llm_max_retries=2))
    assert len(t.requests) == 3 and exc.value.retryable is True
    assert exc.value.code is ErrorCode.LLM_PROVIDER_TIMEOUT


def test_zero_retries_means_one_attempt() -> None:
    t = ScriptedTransport(httpx.ReadTimeout("slow"))
    with pytest.raises(LLMProviderTimeout):
        call(make_llm(t, llm_max_retries=0))
    assert len(t.requests) == 1


def test_connection_errors_are_retried_then_typed() -> None:
    t = ScriptedTransport(httpx.ConnectError("down"))
    with pytest.raises(LLMProviderUnavailable) as exc:
        call(make_llm(t, llm_max_retries=1))
    assert len(t.requests) == 2 and exc.value.retryable is True


@pytest.mark.parametrize("status", [500, 502, 503])
def test_server_errors_are_retried_then_typed(status: int) -> None:
    t = ScriptedTransport(error_response(status), chat_completion(OK))
    assert call(make_llm(t)).usage.retries == 1
    t2 = ScriptedTransport(error_response(status))
    with pytest.raises(LLMProviderUnavailable):
        call(make_llm(t2, llm_max_retries=2))
    assert len(t2.requests) == 3


def test_rate_limit_honours_retry_after_within_bounds() -> None:
    sleeps: list[float] = []
    t = ScriptedTransport(
        error_response(429, "slow down", {"retry-after": "3"}), chat_completion(OK)
    )
    call(make_llm(t, sleeps=sleeps))
    assert sleeps == [3.0]


def test_absurd_retry_after_is_capped() -> None:
    sleeps: list[float] = []
    t = ScriptedTransport(error_response(429, headers={"retry-after": "3600"}), chat_completion(OK))
    call(make_llm(t, sleeps=sleeps))
    assert sleeps == [45.0]


def test_rate_limit_exhaustion_is_a_typed_retryable_error() -> None:
    t = ScriptedTransport(error_response(429))
    with pytest.raises(LLMProviderRateLimited) as exc:
        call(make_llm(t, llm_max_retries=1))
    assert len(t.requests) == 2 and exc.value.code is ErrorCode.LLM_PROVIDER_RATE_LIMITED


# -- non-retryable failures ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "credentials"), (403, "may not use"), (404, "not found"), (400, "rejected")],
)
def test_client_errors_are_never_retried(status: int, needle: str) -> None:
    t = ScriptedTransport(error_response(status, "nope"))
    with pytest.raises(LLMProviderRejected, match=needle) as exc:
        call(make_llm(t, llm_max_retries=5))
    assert len(t.requests) == 1 and exc.value.retryable is False


def test_provider_error_text_is_not_echoed_to_callers() -> None:
    t = ScriptedTransport(error_response(400, "internal detail: SELECT * FROM secrets"))
    with pytest.raises(LLMProviderRejected) as exc:
        call(make_llm(t))
    assert "SELECT" not in str(exc.value)


# -- structured-output mode negotiation -----------------------------------------------------------------------
def test_auto_mode_falls_back_to_json_object_when_the_model_rejects_json_schema() -> None:
    t = ScriptedTransport(
        error_response(400, "This model does not support response format `json_schema`"),
        chat_completion(OK),
    )
    llm = make_llm(t)
    result = call(llm)
    assert result.mode == "json_object" and llm.structured_mode == "json_object"
    assert t.requests[0]["response_format"]["type"] == "json_schema"
    second = t.requests[1]
    assert second["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in second["messages"][0]["content"]  # schema spelled out in the prompt
    assert '"label"' in second["messages"][0]["content"]


def test_fallback_still_validates_with_pydantic() -> None:
    t = ScriptedTransport(
        error_response(400, "json_schema not supported"), chat_completion({"label": "NOPE"})
    )
    with pytest.raises(InvalidAgentOutput):
        call(make_llm(t, llm_max_repair_attempts=0))


def test_forced_json_schema_mode_does_not_silently_downgrade() -> None:
    t = ScriptedTransport(error_response(400, "json_schema not supported"))
    with pytest.raises(LLMProviderRejected):
        call(make_llm(t, llm_structured_output_mode="json_schema"))
    assert len(t.requests) == 1


def test_forced_json_object_mode_sends_json_object_and_validates() -> None:
    t = ScriptedTransport(chat_completion(OK))
    result = call(make_llm(t, llm_structured_output_mode="json_object"))
    assert result.mode == "json_object" and t.requests[0]["response_format"] == {
        "type": "json_object"
    }


def test_mode_downgrade_is_attempted_only_once() -> None:
    t = ScriptedTransport(error_response(400, "json_schema not supported"))
    with pytest.raises(LLMProviderRejected):
        call(make_llm(t))  # auto: downgrade once, then the repeated 400 is final
    assert len(t.requests) == 2


# -- deadline -------------------------------------------------------------------------------------------------------
def test_an_exhausted_deadline_makes_no_provider_call() -> None:
    t = ScriptedTransport(chat_completion(OK))
    with pytest.raises(LLMProviderTimeout):
        call(make_llm(t, clock=lambda: 100.0), deadline=99.0)
    assert t.requests == []


def test_backoff_that_would_overrun_the_deadline_aborts_instead_of_sleeping() -> None:
    now = [0.0]
    sleeps: list[float] = []
    t = ScriptedTransport(httpx.ReadTimeout("slow"))
    llm = make_llm(t, sleeps=sleeps, clock=lambda: now[0], llm_max_retries=5)
    with pytest.raises(LLMProviderTimeout):
        call(llm, deadline=0.4)  # first backoff is 0.5s > remaining 0.4s
    assert sleeps == [] and len(t.requests) == 1


def test_per_call_timeout_is_capped_by_the_remaining_budget() -> None:
    seen: list[float] = []

    def spy(body: dict) -> httpx.Response:  # type: ignore[type-arg]
        return chat_completion(OK)

    t = ScriptedTransport(spy)
    llm = make_llm(t, llm_timeout_seconds=45, clock=lambda: 0.0)
    original = llm._client.chat.completions.create  # type: ignore[attr-defined]

    def wrapped(**kwargs):  # type: ignore[no-untyped-def]
        seen.append(kwargs["timeout"])
        return original(**kwargs)

    llm._client.chat.completions.create = wrapped  # type: ignore[attr-defined,method-assign]
    call(llm, deadline=7.5)
    assert seen == [7.5]
