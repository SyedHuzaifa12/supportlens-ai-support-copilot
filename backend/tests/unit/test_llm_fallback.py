"""The explicit Groq -> Gemini fallback: when it engages, when it must not, and what it records.

Both providers run their REAL SDKs on mocked HTTP boundaries (mocked-provider tests).
"""

from __future__ import annotations

from typing import Literal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as SettingsError

from app.agents.llm import build_groq_service, build_llm_service
from app.agents.llm_base import (
    InvalidAgentOutput,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderUnavailable,
)
from app.agents.llm_fallback import FallbackLLMService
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
from tests.support.groq_mock import (
    TEST_KEY,
    TEST_MODEL,
    ScriptedTransport,
    chat_completion,
    error_response,
    make_llm,
)

OK = {"label": "A", "items": ["x"]}
DB = "postgresql+psycopg://u:p@h/d"


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["A", "B"]
    items: list[str] = Field(default_factory=list, max_length=2)


def pair(
    groq_steps: tuple[httpx.Response | Exception, ...],
    gemini_steps: tuple[httpx.Response | Exception, ...],
    **overrides: object,
) -> tuple[FallbackLLMService, ScriptedTransport, ScriptedTransport]:
    groq_t, gem_t = ScriptedTransport(*groq_steps), ScriptedTransport(*gemini_steps)
    primary = make_llm(groq_t, **overrides)
    fallback = make_gemini(gem_t, **overrides)
    return FallbackLLMService(primary, fallback), groq_t, gem_t


def call(llm: FallbackLLMService, **kw: object):  # type: ignore[no-untyped-def]
    return llm.generate_structured(
        task="unit", system="TASK: unit\nrules", user="hello", schema=Answer, **kw
    )  # type: ignore[arg-type]


# -- happy path: the fallback is invisible ---------------------------------------------------------
def test_primary_success_never_contacts_the_fallback() -> None:
    llm, groq_t, gem_t = pair((chat_completion(OK),), (gemini_completion(OK),))
    result = call(llm)
    assert result.provider == "groq" and result.model == TEST_MODEL
    assert gem_t.requests == []
    u = result.usage
    assert u.fallback_calls == 0 and u.fallback_reasons == [] and u.providers_used == ["groq"]


def test_wrapper_presents_the_primary_as_its_identity() -> None:
    llm, *_ = pair((chat_completion(OK),), (gemini_completion(OK),))
    assert llm.model == TEST_MODEL and llm.provider == "groq"
    assert llm.fallback_provider == "google" and llm.fallback_model == TEST_FALLBACK_MODEL


# -- engages for "could not serve" failures --------------------------------------------------------
def test_rate_limited_primary_hands_over_immediately_without_waiting() -> None:
    sleeps: list[float] = []
    groq_t = ScriptedTransport(error_response(429, "tpm", {"retry-after": "30"}))
    gem_t = ScriptedTransport(gemini_completion(OK))
    primary = make_llm(groq_t, sleeps=sleeps)
    llm = FallbackLLMService(primary, make_gemini(gem_t))
    result = call(llm)
    assert len(groq_t.requests) == 1 and sleeps == []  # no Retry-After wait on the primary
    assert result.provider == "google" and result.model == TEST_FALLBACK_MODEL
    assert result.parsed.label == "A"
    u = result.usage
    assert u.fallback_calls == 1 and u.fallback_reasons == ["LLMProviderRateLimited"]
    assert u.providers_used == ["groq", "google"]


def test_unavailable_primary_retries_then_falls_back() -> None:
    llm, groq_t, gem_t = pair(
        (error_response(503, "down"),), (gemini_completion(OK),), llm_max_retries=1
    )
    result = call(llm)
    assert len(groq_t.requests) == 2  # the primary's own bounded retries come first
    assert result.provider == "google" and result.usage.fallback_reasons == [
        "LLMProviderUnavailable"
    ]
    assert result.usage.retries == 1  # the primary's retry is counted in the merged usage


def test_timeout_falls_back() -> None:
    llm, _, gem_t = pair((httpx.ReadTimeout("slow"),), (gemini_completion(OK),), llm_max_retries=0)
    result = call(llm)
    assert result.provider == "google" and result.usage.fallback_reasons == ["LLMProviderTimeout"]


def test_request_too_large_falls_back() -> None:
    llm, _, gem_t = pair((error_response(413, "too large"),), (gemini_completion(OK),))
    result = call(llm)
    assert result.provider == "google" and result.usage.fallback_reasons == ["LLMRequestTooLarge"]
    assert len(gem_t.requests) == 1


def test_usage_merges_both_providers() -> None:
    llm, *_ = pair(
        (error_response(429, "tpm"),),
        (gemini_completion(OK, prompt_tokens=300, completion_tokens=20),),
    )
    u = call(llm).usage
    assert u.calls == 1 and u.input_tokens == 300 and u.output_tokens == 20  # 429 spent no tokens


def test_fallback_output_is_validated_and_repaired_like_the_primary() -> None:
    llm, _, gem_t = pair(
        (error_response(429, "tpm"),),
        (gemini_completion({"label": "NOPE", "items": []}), gemini_completion(OK)),
    )
    result = call(llm)
    assert result.provider == "google" and result.usage.repairs == 1 and len(gem_t.requests) == 2


# -- never engages --------------------------------------------------------------------------------
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_credential_and_request_errors_never_fall_back(status: int) -> None:
    llm, groq_t, gem_t = pair((error_response(status, "nope"),), (gemini_completion(OK),))
    with pytest.raises(LLMProviderRejected):
        call(llm)
    assert gem_t.requests == []  # a misconfiguration must stay visible, not be papered over


def test_invalid_primary_output_never_falls_back() -> None:
    llm, groq_t, gem_t = pair(
        (chat_completion("not json"),), (gemini_completion(OK),), llm_max_repair_attempts=1
    )
    with pytest.raises(InvalidAgentOutput):
        call(llm)
    assert len(groq_t.requests) == 2 and gem_t.requests == []


# -- both fail ------------------------------------------------------------------------------------
def test_when_both_fail_the_fallbacks_error_is_raised_with_combined_usage() -> None:
    llm, groq_t, gem_t = pair(
        (error_response(429, "tpm"),),
        (gemini_error(503, "overloaded", "UNAVAILABLE"),),
        llm_max_retries=1,
    )
    with pytest.raises(LLMProviderUnavailable) as exc:
        call(llm)
    u = exc.value.usage
    assert u is not None and u.fallback_calls == 1 and u.providers_used == ["groq", "google"]
    assert u.retries == 1  # the fallback's own retry
    assert len(groq_t.requests) == 1 and len(gem_t.requests) == 2


def test_fallback_credential_failure_is_reported_as_rejected() -> None:
    llm, *_ = pair(
        (error_response(429, "tpm"),), (gemini_error(403, "denied", "PERMISSION_DENIED"),)
    )
    with pytest.raises(LLMProviderRejected):
        call(llm)


def test_shared_deadline_applies_to_the_fallback_too() -> None:
    clock = [0.0]
    groq_t = ScriptedTransport(error_response(429, "tpm"))
    gem_t = ScriptedTransport(gemini_completion(OK))
    primary = make_llm(groq_t)
    fallback = make_gemini(gem_t)
    primary._clock = fallback._clock = lambda: clock[0]  # type: ignore[attr-defined]

    def spend(_body: object) -> httpx.Response:
        clock[0] = 50.0  # the primary's attempt used up the whole budget
        return error_response(429, "tpm")

    groq_t.steps = [spend]
    llm = FallbackLLMService(primary, fallback)
    with pytest.raises(Exception) as exc:  # noqa: PT011
        call(llm, deadline=30.0)
    assert "budget" in str(exc.value) and gem_t.requests == []


# -- logging --------------------------------------------------------------------------------------
def test_hand_over_is_logged_without_prompt_text_or_keys(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    llm, *_ = pair((error_response(429, "tpm"),), (gemini_completion(OK),))
    call(llm)
    out = capsys.readouterr()
    text = out.out + out.err + caplog.text  # where structlog lands depends on test order
    assert "llm_fallback_engaged" in text and "LLMProviderRateLimited" in text
    assert "hello" not in text.replace("hello world", "")  # the user prompt is never logged
    assert TEST_KEY not in text and TEST_GOOGLE_KEY not in text


# -- factory & configuration ----------------------------------------------------------------------
def test_factory_returns_the_plain_primary_when_no_fallback_is_configured() -> None:
    s = make_settings(
        DB, groq_api_key=TEST_KEY, llm_model=TEST_MODEL, google_api_key=TEST_GOOGLE_KEY
    )
    llm = build_llm_service(s)
    assert not isinstance(llm, FallbackLLMService) and llm.model == TEST_MODEL
    # a key alone does not enable the fallback: it is an explicit opt-in
    assert s.llm_fallback_provider == ""


def test_factory_wraps_the_primary_when_the_fallback_is_configured() -> None:
    s = make_settings(
        DB,
        groq_api_key=TEST_KEY,
        llm_model=TEST_MODEL,
        google_api_key=TEST_GOOGLE_KEY,
        llm_fallback_provider="google",
        llm_fallback_model=TEST_FALLBACK_MODEL,
    )
    llm = build_llm_service(s)
    assert isinstance(llm, FallbackLLMService) and llm.fallback_model == TEST_FALLBACK_MODEL
    assert isinstance(build_groq_service(s), type(llm._primary))  # type: ignore[attr-defined]
    assert isinstance(llm._fallback, GeminiLLMService)  # type: ignore[attr-defined]


def test_fallback_without_key_or_model_is_rejected_at_startup() -> None:
    with pytest.raises(SettingsError, match="GOOGLE_API_KEY"):
        make_settings(DB, llm_fallback_provider="google", llm_fallback_model="m")
    with pytest.raises(SettingsError, match="LLM_FALLBACK_MODEL"):
        make_settings(DB, llm_fallback_provider="google", google_api_key=TEST_GOOGLE_KEY)
    with pytest.raises(SettingsError):
        make_settings(DB, llm_fallback_provider="openai")


def test_gemini_api_key_alias_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", TEST_GOOGLE_KEY)
    s = make_settings(DB, llm_fallback_provider="google", llm_fallback_model=TEST_FALLBACK_MODEL)
    assert s.google_api_key is not None and s.google_api_key.get_secret_value() == TEST_GOOGLE_KEY


def test_public_view_never_contains_either_key() -> None:
    s = make_settings(
        DB,
        groq_api_key=TEST_KEY,
        llm_model=TEST_MODEL,
        google_api_key=TEST_GOOGLE_KEY,
        llm_fallback_provider="google",
        llm_fallback_model=TEST_FALLBACK_MODEL,
    )
    view = s.public_view()
    assert TEST_KEY not in str(view) and TEST_GOOGLE_KEY not in str(view)
    assert (
        view["llm_fallback_configured"] is True
        and view["llm_fallback_model"] == TEST_FALLBACK_MODEL
    )
    assert "google_api_key" not in view


def test_missing_primary_key_is_still_an_error_even_with_a_fallback() -> None:
    s = make_settings(
        DB,
        llm_model=TEST_MODEL,
        google_api_key=TEST_GOOGLE_KEY,
        llm_fallback_provider="google",
        llm_fallback_model=TEST_FALLBACK_MODEL,
    )
    with pytest.raises(LLMNotConfiguredError, match="GROQ_API_KEY"):
        build_llm_service(s)


def test_rate_limited_error_class_is_fallback_eligible_but_rejected_is_not() -> None:
    assert LLMProviderRateLimited("x").fallback_eligible
    assert not LLMProviderRejected("x").fallback_eligible
    assert not InvalidAgentOutput("x").fallback_eligible
