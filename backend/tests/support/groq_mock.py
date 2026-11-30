"""Deterministic Groq HTTP boundary for tests. FOR TESTS ONLY.

The application always uses the real Groq SDK. Tests hand ``build_llm_service(...,
http_client=...)`` an ``httpx.Client`` whose transport is one of the objects below, so the real SDK
request building, response parsing and error mapping are exercised while no network call is made
and no provider quota is spent. Nothing here is importable from ``app/``; results produced with
it are *mocked-provider* results and must never be presented as live Groq output.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

from app.agents.llm import GroqLLMService, build_groq_service
from tests.conftest import make_settings

TEST_KEY = "gsk_TEST_ONLY_not_a_real_key_0000000000000000"
TEST_MODEL = "test-model-1"


def chat_completion(
    content: str | dict[str, Any],
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 120,
    completion_tokens: int = 60,
    model: str = TEST_MODEL,
) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def error_response(
    status: int, message: str = "provider error", headers: dict[str, str] | None = None
) -> httpx.Response:
    return httpx.Response(
        status,
        headers=headers or {},
        json={"error": {"message": message, "type": "test_error", "code": str(status)}},
    )


Step = httpx.Response | Exception | Callable[[dict[str, Any]], httpx.Response]


class ScriptedTransport(httpx.BaseTransport):
    """Returns the scripted steps in order; the last step repeats if the script runs out."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx.Headers] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        self.requests.append(body)
        self.headers.append(request.headers)
        index = min(len(self.requests) - 1, len(self.steps) - 1)
        step = self.steps[index]
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(body)
        return step


class RoutedTransport(httpx.BaseTransport):
    """Routes by the ``TASK: <name>`` line every Day 3 system prompt starts with.

    ``routes`` maps a task name to a step (or a list of steps used in order). Unrouted tasks
    fail loudly so a test never silently gets an unplanned response.
    """

    def __init__(self, routes: dict[str, Step | list[Step]]) -> None:
        self.routes = routes
        self.requests: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.calls: dict[str, int] = {}

    @staticmethod
    def task_of(body: dict[str, Any]) -> str:
        system = next(m["content"] for m in body["messages"] if m["role"] == "system")
        first = system.splitlines()[0]
        if not first.startswith("TASK: "):
            raise AssertionError(f"system prompt does not start with 'TASK: ': {first!r}")
        return first.removeprefix("TASK: ").strip()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        self.requests.append(body)
        self.urls.append(str(request.url))
        task = self.task_of(body)
        if task not in self.routes:
            raise AssertionError(f"unplanned LLM call for task {task!r}")
        steps = self.routes[task]
        step_list = steps if isinstance(steps, list) else [steps]
        n = self.calls.get(task, 0)
        self.calls[task] = n + 1
        step = step_list[min(n, len(step_list) - 1)]
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(body)
        return step

    def requests_for(self, task: str) -> list[dict[str, Any]]:
        return [r for r in self.requests if self.task_of(r) == task]


def make_llm(
    transport: httpx.BaseTransport,
    *,
    sleeps: list[float] | None = None,
    clock: Callable[[], float] | None = None,
    **settings_overrides: Any,
) -> GroqLLMService:
    """A real :class:`GroqLLMService` whose HTTP boundary is ``transport``."""
    settings = make_settings(
        "postgresql+psycopg://u:p@h/d",
        groq_api_key=TEST_KEY,
        llm_model=TEST_MODEL,
        **settings_overrides,
    )
    service = build_groq_service(settings, http_client=httpx.Client(transport=transport))
    if sleeps is not None:
        service._sleep = sleeps.append  # type: ignore[attr-defined]  # no real sleeping in tests
    else:
        service._sleep = lambda _s: None  # type: ignore[attr-defined]
    if clock is not None:
        service._clock = clock  # type: ignore[attr-defined]
    return service
