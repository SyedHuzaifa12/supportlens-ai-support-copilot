"""Scripted native tool-calling conversations for the mocked Groq boundary. FOR TESTS ONLY.

The *real* Groq SDK and the real adapter run against an ``httpx`` transport, so request building,
response parsing, the ``tools`` protocol and error mapping are exercised without a network call or any
spent quota. Everything built here is a mocked-provider result, never live model output.
"""

from __future__ import annotations

import itertools
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from app.agents.nodes.common import WorkflowDeps
from app.core.config import Settings
from app.schemas.context import (
    ApplicationLogView,
    ConnectorStatus,
    CustomerProfile,
    EventDetails,
    SyncEventView,
)
from tests.conftest import make_settings
from tests.support.groq_mock import TEST_KEY, TEST_MODEL, ScriptedTransport, make_llm

NOW = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
_ids = itertools.count(1)

Call = tuple[str, str]  # (tool name, raw JSON arguments)


def call(name: str, **arguments: Any) -> Call:
    return name, json.dumps(arguments)


def tool_call_completion(
    calls: list[Call],
    *,
    content: str | None = None,
    prompt_tokens: int = 300,
    completion_tokens: int = 40,
    reasoning: str | None = None,
) -> httpx.Response:
    tool_calls = [
        {
            "id": f"fc_test_{next(_ids):04d}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
        for name, arguments in calls
    ]
    message: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    if reasoning:
        message["reasoning"] = reasoning
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": TEST_MODEL,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def done_completion(
    text: str = "DONE", *, prompt_tokens: int = 320, completion_tokens: int = 3
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": TEST_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def script(*rounds: list[Call], final: str | None = "DONE") -> list[httpx.Response]:
    """One tool-call response per round, then (optionally) a closing ``DONE``."""
    steps = [tool_call_completion(list(r)) for r in rounds]
    if final is not None:
        steps.append(done_completion(final))
    return steps


def evidence_transport(*steps: Any) -> ScriptedTransport:
    return ScriptedTransport(*steps)


# -- stock transcripts for the four seeded scenarios --------------------------------------------------------------------
SCENARIO_CALLS: dict[str, list[list[Call]]] = {
    "NS-1001": [
        [call("get_integration_status")],
        [call("get_credential_state")],
        [call("get_sync_events")],
        [call("search_application_logs", error_code="invalid_grant")],
    ],
    "NS-1002": [
        [call("get_integration_status")],
        [call("get_rate_limit_state")],
        [call("get_sync_events", error_code="http_429")],
        [call("search_application_logs")],
    ],
    "NS-1003": [
        [call("get_integration_status")],
        [call("get_sync_events", error_code="field_validation_failed")],
        [call("search_application_logs", error_code="field_validation_failed")],
    ],
    "NS-1004": [
        [call("find_related_tickets")],
    ],
}


def scenario_evidence_script(ref: str) -> list[httpx.Response]:
    return script(*SCENARIO_CALLS[ref])


# -- builders for context views (no database) ---------------------------------------------------------------------------
def event(
    *,
    code: str | None = None,
    at: datetime = NOW,
    retry_after: int | None = None,
    event_type: str = "sync_attempt",
    outcome: str = "failure",
    message: str | None = "msg",
) -> SyncEventView:
    return SyncEventView(
        event_id=uuid.uuid4(),
        event_type=event_type,
        outcome=outcome,
        error_code=code,
        message=message,
        occurred_at=at,
        details=EventDetails(retry_after_seconds=retry_after),
    )


def log(
    *, code: str | None = None, at: datetime = NOW, message: str = "log line"
) -> ApplicationLogView:
    return ApplicationLogView(
        log_id=uuid.uuid4(), severity="error", error_code=code, message=message, occurred_at=at
    )


def profile() -> CustomerProfile:
    return CustomerProfile(
        customer_id=uuid.uuid4(),
        external_ref="CUST-T1",
        name="Test Co",
        plan="Growth",
        product_version="4.2",
        status="active",
    )


def connector(status: str = "connected") -> ConnectorStatus:
    return ConnectorStatus(
        integration_id=uuid.uuid4(),
        integration_key="crm_sync",
        display_name="CRM Contact Sync",
        status=status,
    )


# -- workflow dependencies for driving the agent directly -------------------------------------------------------------
def make_deps(
    db_url: str,
    transport: httpx.BaseTransport | None,
    *,
    tenant_id: uuid.UUID,
    ticket_id: uuid.UUID,
    llm: Any = None,
    deadline_seconds: float = 120.0,
    llm_settings: dict[str, Any] | None = None,
    **settings_overrides: Any,
) -> WorkflowDeps:
    """``WorkflowDeps`` over a real session factory, with the real Groq adapter on ``transport``."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    settings: Settings = make_settings(
        db_url,
        groq_api_key=TEST_KEY,
        llm_model=TEST_MODEL,
        evidence_agent_enabled=True,
        **settings_overrides,
    )
    engine = create_engine(db_url)
    factory = sessionmaker(engine, expire_on_commit=False)
    if llm is None:
        assert transport is not None
        llm = make_llm(transport, sleeps=[], **(llm_settings or {}))
    import time

    clock: Callable[[], float] = time.monotonic
    return WorkflowDeps(
        settings=settings,
        tenant_id=tenant_id,
        run_id=uuid.uuid4(),
        ticket_id=ticket_id,
        session_factory=factory,
        llm=llm,
        retrieval=None,  # type: ignore[arg-type]  # not used by the evidence step
        finish_run=lambda outcome: None,
        clock=lambda: NOW,
        monotonic=clock,
        deadline=clock() + deadline_seconds,
    )
