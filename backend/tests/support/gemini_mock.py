"""Deterministic Gemini HTTP boundary for tests. FOR TESTS ONLY.

Same idea as :mod:`tests.support.groq_mock`: the REAL ``google-genai`` SDK runs against an
``httpx`` transport, so request building, response parsing and error mapping are exercised without
a network call or spent quota. Results are *mocked-provider* results, never live Gemini output.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

from app.agents.llm_gemini import GeminiLLMService
from tests.conftest import make_settings

TEST_GOOGLE_KEY = "AIza_TEST_ONLY_not_a_real_key_00000000000"
TEST_FALLBACK_MODEL = "gemini-test-1"


def gemini_completion(
    content: str | dict[str, Any],
    *,
    finish_reason: str = "STOP",
    prompt_tokens: int = 110,
    completion_tokens: int = 50,
    thoughts_tokens: int = 0,
) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    usage: dict[str, int] = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": completion_tokens,
        "totalTokenCount": prompt_tokens + completion_tokens + thoughts_tokens,
    }
    if thoughts_tokens:
        usage["thoughtsTokenCount"] = thoughts_tokens
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": finish_reason,
                    "index": 0,
                }
            ],
            "usageMetadata": usage,
            "modelVersion": TEST_FALLBACK_MODEL,
        },
    )


def gemini_error(
    code: int,
    message: str = "provider error",
    status: str = "INTERNAL",
    *,
    retry_delay: str | None = None,
) -> httpx.Response:
    error: dict[str, Any] = {"code": code, "message": message, "status": status}
    if retry_delay:
        error["details"] = [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        ]
    return httpx.Response(code, json={"error": error})


def make_gemini(
    transport: httpx.BaseTransport,
    *,
    sleeps: list[float] | None = None,
    **settings_overrides: Any,
) -> GeminiLLMService:
    """A real :class:`GeminiLLMService` whose HTTP boundary is ``transport``."""
    settings = make_settings(
        "postgresql+psycopg://u:p@h/d",
        google_api_key=TEST_GOOGLE_KEY,
        llm_fallback_provider="google",
        llm_fallback_model=TEST_FALLBACK_MODEL,
        **settings_overrides,
    )
    service = GeminiLLMService(settings, http_client=httpx.Client(transport=transport))
    sleep: Callable[[float], None] = sleeps.append if sleeps is not None else (lambda _s: None)
    service._sleep = sleep  # type: ignore[attr-defined]  # no real sleeping in tests
    return service


class GeminiRoutedTransport(httpx.BaseTransport):
    """Serves the *scenario responders* (written for the Groq message format) over the Gemini wire
    format: the Gemini request is translated to the chat shape the responders read, and their
    reply is wrapped as a ``generateContent`` response. Counts calls per task like
    :class:`~tests.support.groq_mock.RoutedTransport`."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def calls(self) -> dict[str, int]:
        return dict(self.inner.calls)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = chr(10).join(p["text"] for p in body["systemInstruction"]["parts"])
        users = [p["text"] for c in body["contents"] for p in c["parts"]]
        chat = {
            "messages": [
                {"role": "system", "content": system},
                *({"role": "user", "content": u} for u in users),
            ]
        }
        reply = self.inner.handle_request(httpx.Request("POST", request.url, json=chat))
        if reply.status_code != 200:
            return gemini_error(reply.status_code)
        message = reply.json()["choices"][0]["message"]["content"]
        return gemini_completion(message)
