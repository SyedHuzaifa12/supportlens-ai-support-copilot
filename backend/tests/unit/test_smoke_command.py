"""The live smoke command's logic, exercised against the mocked HTTP boundary (no real API)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.agents import smoke
from app.agents.llm import build_groq_service
from app.core.exceptions import LLMNotConfiguredError
from tests.conftest import make_settings
from tests.support.groq_mock import TEST_KEY, TEST_MODEL, chat_completion

CLASSIFICATION = {
    "issue_category": "AUTHENTICATION",
    "integration_key": "crm_sync",
    "search_queries": ["invalid_grant"],
    "required_context": ["connector_status"],
    "ambiguity_flags": [],
}


def provider(models: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            data = [
                {
                    "id": m,
                    "object": "model",
                    "created": 1,
                    "owned_by": "t",
                    "active": True,
                    "context_window": 8192,
                }
                for m in models
            ]
            return httpx.Response(200, json={"object": "list", "data": data})
        return chat_completion(CLASSIFICATION)

    return httpx.MockTransport(handler)


def settings(**kw: object):  # type: ignore[no-untyped-def]
    return make_settings(
        "postgresql+psycopg://u:p@h/d", groq_api_key=TEST_KEY, llm_model=TEST_MODEL, **kw
    )


def patch_service(monkeypatch: pytest.MonkeyPatch, models: list[str]) -> None:
    transport = provider(models)
    monkeypatch.setattr(
        smoke,
        "build_groq_service",
        lambda s: build_groq_service(s, http_client=httpx.Client(transport=transport)),
    )


def test_smoke_confirms_the_model_is_available_and_makes_a_structured_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_service(monkeypatch, [TEST_MODEL, "other-model"])
    report = smoke.run_smoke(settings())
    assert report["status"] == "ok" and report["model_available_to_this_key"] is True
    assert report["models_available"] == ["other-model", TEST_MODEL]
    assert report["structured_output_mode"] == "json_schema" and report["input_tokens"] > 0
    assert report["classification"]["issue_category"] == "AUTHENTICATION"
    assert "LIVE" in report["kind"]
    assert TEST_KEY not in json.dumps(report)


def test_smoke_fails_clearly_when_the_model_is_not_offered_to_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_service(monkeypatch, ["some-other-model"])
    report = smoke.run_smoke(settings())
    assert report["status"] == "failed" and report["model_available_to_this_key"] is False
    assert "classification" not in report  # no model call was made for an unavailable model


def test_smoke_requires_configuration() -> None:
    with pytest.raises(LLMNotConfiguredError):
        smoke.run_smoke(make_settings("postgresql+psycopg://u:p@h/d"))


def test_main_returns_a_nonzero_exit_code_without_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        smoke, "get_settings", lambda: make_settings("postgresql+psycopg://u:p@h/d")
    )
    assert smoke.main() == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "failed" and "GROQ_API_KEY" in out["error"]


# -- --fallback: the Gemini provider checked on its own ---------------------------------------------
def test_smoke_fallback_checks_gemini_directly_and_never_contacts_the_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.agents.llm_gemini as gemini_module
    from tests.support.gemini_mock import (
        TEST_FALLBACK_MODEL,
        TEST_GOOGLE_KEY,
        gemini_completion,
    )

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": f"models/{TEST_FALLBACK_MODEL}",
                            "supportedGenerationMethods": ["generateContent"],
                            "inputTokenLimit": 1000,
                        },
                        {"name": "models/embedder", "supportedGenerationMethods": ["embedContent"]},
                    ]
                },
            )
        return gemini_completion(CLASSIFICATION)

    real = gemini_module.GeminiLLMService
    monkeypatch.setattr(
        gemini_module,
        "GeminiLLMService",
        lambda s: real(s, http_client=httpx.Client(transport=httpx.MockTransport(handler))),
    )
    s = make_settings(
        "postgresql+psycopg://u:p@h/d",
        google_api_key=TEST_GOOGLE_KEY,
        llm_fallback_provider="google",
        llm_fallback_model=TEST_FALLBACK_MODEL,
    )  # note: no Groq key at all - the primary must not be needed
    report = smoke.run_smoke(s, fallback=True)
    assert report["status"] == "ok" and "Gemini" in report["kind"] and "LIVE" in report["kind"]
    assert report["models_available"] == [TEST_FALLBACK_MODEL]  # non-generative models filtered out
    assert report["classification"]["issue_category"] == "AUTHENTICATION"
    assert TEST_GOOGLE_KEY not in json.dumps(report)
    assert all("groq" not in p for p in seen)


def test_smoke_fallback_without_configuration_is_a_clear_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        smoke, "get_settings", lambda: make_settings("postgresql+psycopg://u:p@h/d")
    )
    assert smoke.main(["--fallback"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "failed" and "GOOGLE_API_KEY" in out["error"]
