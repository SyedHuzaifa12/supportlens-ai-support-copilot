"""Native Groq function calling through the REAL Groq SDK on a mocked HTTP boundary (mocked-provider tests).

They pin the request shape that the live smoke test verified (``tools`` + ``tool_choice="auto"``, sequential
calls, never a ``response_format``), the response parsing, the redaction boundary, the error mapping, and that
the Gemini fallback can never serve - or even see - a tool request.
"""

from __future__ import annotations

import time

import httpx
import pytest

from app.agents.llm_base import (
    InvalidAgentOutput,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderTimeout,
    LLMProviderUnavailable,
    ToolStep,
)
from app.agents.llm_fallback import FallbackLLMService
from app.agents.tools.registry import tool_schemas
from tests.support.gemini_mock import make_gemini
from tests.support.groq_mock import ScriptedTransport, chat_completion, error_response, make_llm
from tests.support.tool_mock import call, done_completion, tool_call_completion

MESSAGES = [
    {"role": "system", "content": "TASK: evidence\nsystem text"},
    {"role": "user", "content": "ticket body"},
]


def chat(llm: object, **kw: object) -> ToolStep:
    args: dict[str, object] = {"task": "evidence", "messages": MESSAGES, "tools": tool_schemas()}
    args.update(kw)
    return llm.chat_with_tools(**args)  # type: ignore[attr-defined, no-any-return]


# -- the request ----------------------------------------------------------------------------------------------------
def test_the_request_has_the_tools_and_never_a_response_format() -> None:
    transport = ScriptedTransport(tool_call_completion([call("get_integration_status")]))
    chat(make_llm(transport))
    (body,) = transport.requests
    assert [t["function"]["name"] for t in body["tools"]] == [
        "get_integration_status",
        "get_sync_events",
        "get_credential_state",
        "get_rate_limit_state",
        "search_application_logs",
        "find_related_tickets",
    ]
    assert body["tool_choice"] == "auto" and body["parallel_tool_calls"] is False
    assert (
        "response_format" not in body
    )  # the provider rejects tools + a strict schema (verified live)
    assert body["model"] and body["max_completion_tokens"] <= 3000 and "stream" not in body


def test_the_output_cap_can_only_be_lowered() -> None:
    transport = ScriptedTransport(done_completion())
    chat(make_llm(transport), max_output_tokens=600)
    assert transport.requests[0]["max_completion_tokens"] == 600
    transport = ScriptedTransport(done_completion())
    chat(make_llm(transport, llm_max_output_tokens=1000), max_output_tokens=50_000)
    assert transport.requests[0]["max_completion_tokens"] == 1000


def test_outbound_text_is_masked_but_the_tool_call_protocol_is_preserved() -> None:
    transport = ScriptedTransport(done_completion())
    messages = [
        {"role": "system", "content": "TASK: evidence"},
        {"role": "user", "content": "reach me at jane.doe@example.com please"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "fc_1",
                    "type": "function",
                    "function": {"name": "get_sync_events", "arguments": '{"limit": 5}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "fc_1", "content": "contact bob@example.org about it"},
    ]
    chat(make_llm(transport), messages=messages)
    sent = transport.requests[0]["messages"]
    assert (
        "jane.doe@example.com" not in sent[1]["content"]
        and "bob@example.org" not in sent[3]["content"]
    )
    assert sent[2]["tool_calls"][0]["id"] == "fc_1" == sent[3]["tool_call_id"]
    assert sent[2]["tool_calls"][0]["function"]["arguments"] == '{"limit": 5}'


# -- the response ---------------------------------------------------------------------------------------------------
def test_tool_calls_usage_and_the_reasoning_flag_are_parsed() -> None:
    transport = ScriptedTransport(
        tool_call_completion(
            [call("get_sync_events", error_code="http_429"), call("get_credential_state")],
            prompt_tokens=412,
            completion_tokens=37,
            reasoning="private thoughts",
        )
    )
    step = chat(make_llm(transport))
    assert step.finish_reason == "tool_calls" and step.content is None
    assert [(c.name, c.arguments_json) for c in step.tool_calls] == [
        ("get_sync_events", '{"error_code": "http_429"}'),
        ("get_credential_state", "{}"),
    ]
    assert all(c.id.startswith("fc_test_") for c in step.tool_calls)
    assert (step.usage.input_tokens, step.usage.output_tokens, step.usage.calls) == (412, 37, 1)
    assert step.reasoning_present is True and step.mode == "native_groq_function_calling"
    assert "private thoughts" not in repr(step)  # only the fact is kept, never the text


def test_a_plain_answer_has_no_tool_calls() -> None:
    step = chat(make_llm(ScriptedTransport(done_completion("DONE"))))
    assert step.tool_calls == [] and step.finish_reason == "stop" and step.content == "DONE"
    assert step.reasoning_present is False


# -- errors ---------------------------------------------------------------------------------------------------------
def test_a_rate_limit_is_retried_with_backoff_then_raised() -> None:
    sleeps: list[float] = []
    transport = ScriptedTransport(error_response(429, "slow down", {"retry-after": "2"}))
    with pytest.raises(LLMProviderRateLimited) as exc:
        chat(make_llm(transport, sleeps=sleeps, llm_max_retries=2))
    assert len(transport.requests) == 3 and len(sleeps) == 2  # first try + 2 retries
    assert exc.value.usage is not None and exc.value.usage.retries == 2


def test_a_5xx_is_retried_then_reported_as_unavailable() -> None:
    transport = ScriptedTransport(error_response(503, "overloaded"))
    with pytest.raises(LLMProviderUnavailable):
        chat(make_llm(transport, llm_max_retries=1))
    assert len(transport.requests) == 2


def test_a_timeout_maps_to_the_timeout_error() -> None:
    with pytest.raises(LLMProviderTimeout):
        chat(make_llm(ScriptedTransport(httpx.ReadTimeout("slow")), llm_max_retries=0))


@pytest.mark.parametrize("status", [401, 403, 404])
def test_credentials_and_unknown_model_errors_are_never_retried(status: int) -> None:
    transport = ScriptedTransport(error_response(status, "nope"))
    with pytest.raises(LLMProviderRejected):
        chat(make_llm(transport, llm_max_retries=3))
    assert len(transport.requests) == 1


def test_a_400_is_a_plain_rejection_with_no_repair_and_no_json_mode_switch() -> None:
    """On the tool path a 400 mentioning json_schema must not trigger the structured-output downgrade."""
    transport = ScriptedTransport(
        error_response(400, "json_schema response_format is not supported")
    )
    with pytest.raises(LLMProviderRejected):
        chat(make_llm(transport, llm_max_retries=3, llm_max_repair_attempts=3))
    assert len(transport.requests) == 1


def test_a_reply_without_choices_is_an_invalid_output() -> None:
    body = {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": []}
    with pytest.raises(InvalidAgentOutput):
        chat(make_llm(ScriptedTransport(httpx.Response(200, json=body))))


def test_an_exhausted_deadline_raises_before_any_request() -> None:
    transport = ScriptedTransport(done_completion())
    with pytest.raises(LLMProviderTimeout):
        chat(make_llm(transport), deadline=time.monotonic() - 1)
    assert transport.requests == []


# -- Gemini never serves tool calls ---------------------------------------------------------------------------------
def test_only_groq_supports_native_tools() -> None:
    groq = make_llm(ScriptedTransport(done_completion()))
    gemini = make_gemini(ScriptedTransport(done_completion()))
    assert groq.supports_native_tools is True and gemini.supports_native_tools is False
    assert FallbackLLMService(groq, gemini).supports_native_tools is True  # mirrors the primary
    assert FallbackLLMService(gemini, groq).supports_native_tools is False


def test_gemini_refuses_a_tool_request_without_sending_anything() -> None:
    transport = ScriptedTransport(done_completion())
    gemini = make_gemini(transport)
    with pytest.raises(LLMProviderRejected):
        chat(gemini)
    assert transport.requests == []


def test_a_primary_failure_never_hands_a_tool_request_to_gemini() -> None:
    groq_t = ScriptedTransport(error_response(429, "rate limited"))
    gem_t = ScriptedTransport(chat_completion("should never be called"))
    llm = FallbackLLMService(make_llm(groq_t, llm_max_retries=2), make_gemini(gem_t))
    with pytest.raises(LLMProviderRateLimited):
        chat(llm)
    assert gem_t.requests == []  # the fallback provider saw nothing
    assert len(groq_t.requests) == 1  # and a 429 is raised at once (no waiting for a fallback)


def test_a_successful_tool_request_through_the_wrapper_uses_the_primary_only() -> None:
    groq_t = ScriptedTransport(tool_call_completion([call("get_integration_status")]))
    gem_t = ScriptedTransport(chat_completion("unused"))
    llm = FallbackLLMService(make_llm(groq_t), make_gemini(gem_t))
    step = chat(llm)
    assert [c.name for c in step.tool_calls] == ["get_integration_status"]
    assert len(groq_t.requests) == 1 and gem_t.requests == []
