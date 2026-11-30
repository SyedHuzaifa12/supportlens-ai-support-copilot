"""The governor on a REAL httpx transport (P4.3), against a loopback server. No external network.

The other governor tests sit on scripted transports. Production puts the governor on ``httpx.HTTPTransport``
under the real Groq SDK, which is a different code path (streamed responses, real sockets, the SDK's own
request building). This proves that path with the application's real adapter, pointed at 127.0.0.1.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar, Literal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from app.agents.llm import build_llm_service
from app.evaluation.agentic.governor import ExperimentStopped, GovernedTransport, TokenGovernor
from tests.conftest import make_settings
from tests.support.groq_mock import TEST_KEY, TEST_MODEL


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["A", "B"]
    items: list[str]


class Handler(BaseHTTPRequestHandler):
    script: ClassVar[list[tuple[int, dict[str, Any], dict[str, str]]]] = []
    received: ClassVar[list[dict[str, Any]]] = []
    auth: ClassVar[list[str]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append(body)
        type(self).auth.append(self.headers.get("Authorization", ""))
        steps = type(self).script
        status, payload, headers = steps[min(len(type(self).received), len(steps)) - 1]
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_a: object) -> None:  # silence
        pass


def completion(
    content: str, prompt: int, completion_tokens: int
) -> tuple[int, dict[str, Any], dict[str, str]]:
    return (
        200,
        {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": TEST_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt + completion_tokens,
            },
        },
        {},
    )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[Handler]]:
    Handler.script, Handler.received, Handler.auth = [], [], []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("GROQ_BASE_URL", f"http://127.0.0.1:{httpd.server_address[1]}")
    try:
        yield Handler
    finally:
        httpd.shutdown()
        httpd.server_close()


def llm_and_governor(**kw: Any) -> tuple[Any, TokenGovernor, list[float]]:
    slept: list[float] = []
    governor = TokenGovernor(sleep=slept.append, **kw)
    settings = make_settings(
        "postgresql+psycopg://u:p@h/d", groq_api_key=TEST_KEY, llm_model=TEST_MODEL
    )
    transport = GovernedTransport(httpx.HTTPTransport(), governor)
    llm = build_llm_service(settings, http_client=httpx.Client(transport=transport))
    llm._sleep = governor.sleep_unless_halted  # type: ignore[attr-defined]
    return llm, governor, slept


def ask(llm: Any) -> Any:
    return llm.generate_structured(
        task="unit", system="TASK: unit\nrules", user="hello", schema=Answer
    )


def test_a_real_request_is_counted_from_the_real_usage_block(server: type[Handler]) -> None:
    server.script = [completion(json.dumps({"label": "A", "items": ["x"]}), 812, 41)]
    llm, governor, _ = llm_and_governor()
    result = ask(llm)
    assert result.parsed.label == "A" and len(server.received) == 1
    assert governor.used_tokens == 853 and governor.in_flight_worst == 0
    (record,) = governor.records
    assert (record.task, record.status, record.prompt_tokens, record.completion_tokens) == (
        "unit",
        "200",
        812,
        41,
    )
    assert record.latency_ms >= 0 and governor.summary()["provider_requests"] == 1


def test_the_credential_reaches_the_provider_but_never_the_governors_records(
    server: type[Handler],
) -> None:
    server.script = [completion(json.dumps({"label": "A", "items": []}), 100, 10)]
    llm, governor, _ = llm_and_governor()
    ask(llm)
    assert server.auth == [f"Bearer {TEST_KEY}"]  # the request was authenticated as normal
    assert TEST_KEY not in json.dumps(governor.summary()) + repr(governor.records)


def test_repairs_and_retries_over_a_real_socket_are_each_counted(server: type[Handler]) -> None:
    server.script = [
        (503, {"error": {"message": "unavailable", "type": "x"}}, {}),
        completion("not json at all", 600, 30),
        completion(json.dumps({"label": "B", "items": ["y"]}), 700, 30),
    ]
    llm, governor, slept = llm_and_governor()
    result = ask(llm)
    assert result.parsed.label == "B" and len(server.received) == 3 == len(governor.records)
    assert [r.status for r in governor.records] == ["503", "200", "200"]
    assert governor.used_tokens == 630 + 730 + governor.records[0].worst_case_tokens
    assert governor.http_errors == 1
    assert slept  # the 503 back-off went through the governor's sleep hook (faked here)


def test_the_first_real_429_halts_and_nothing_further_is_sent(server: type[Handler]) -> None:
    server.script = [
        (
            429,
            {"error": {"message": "Rate limit reached for tokens per day (TPD)", "type": "tokens"}},
            {"retry-after": "30"},
        ),
        completion(json.dumps({"label": "A", "items": []}), 100, 10),
    ]
    llm, governor, slept = llm_and_governor()
    with pytest.raises(Exception):  # noqa: B017 - ExperimentStopped or the adapter's wrapper of it
        ask(llm)
    assert governor.halted == "HTTP_429" and len(server.received) == 1
    assert slept == []  # it did not wait out Retry-After
    with pytest.raises(Exception):  # noqa: B017
        ask(llm)
    assert len(server.received) == 1  # the second call never left the process


def test_the_ceiling_stops_a_real_run_before_the_request_that_would_pass_it(
    server: type[Handler],
) -> None:
    server.script = [completion(json.dumps({"label": "A", "items": []}), 1_500, 100)]
    llm, governor, _ = llm_and_governor(ceiling=6_000)
    ask(llm)
    sent = 0
    with pytest.raises((ExperimentStopped, Exception)):  # noqa: B017
        for _ in range(10):
            ask(llm)
            sent += 1
    assert governor.halted == "TOKEN_CEILING" and governor.used_tokens <= 6_000
    assert (
        len(server.received) == 1 + sent
    )  # every request that left was counted; the refused one did not


def test_a_connection_failure_is_charged_and_raised() -> None:
    governor = TokenGovernor(sleep=lambda _s: None)
    transport = GovernedTransport(httpx.HTTPTransport(), governor)
    client = httpx.Client(transport=transport)
    with pytest.raises(httpx.TransportError):
        client.post(
            "http://127.0.0.1:9",
            json={"messages": [{"role": "system", "content": "TASK: x"}], "max_tokens": 50},
        )
    (record,) = governor.records
    assert (
        record.status.startswith("EXCEPTION:")
        and governor.used_tokens > 0
        and governor.in_flight_worst == 0
    )
