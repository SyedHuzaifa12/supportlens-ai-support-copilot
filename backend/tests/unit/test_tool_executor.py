"""The executor's blocked, skipped and failed paths. None of them needs a database: a session factory that
fails the test if it is opened proves the rejected calls never reach the data layer."""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from app.agents.tools.context import ToolContext, ToolLimits
from app.agents.tools.executor import ToolExecutor
from app.schemas.agentic import ExecutionMode, ToolStatus
from tests.support.tool_mock import NOW

LIMITS = ToolLimits(max_result_chars=1600, tool_timeout_seconds=3)
SECRET_TENANT = "SECRET-TENANT-VALUE-1234"


def make_ctx(integration_key: str | None = "crm_sync") -> ToolContext:
    return ToolContext(
        tenant_id=uuid.uuid4(),
        customer_id=uuid.uuid4(),
        ticket_id=uuid.uuid4(),
        integration_key=integration_key,
        now=NOW,
        run_id=uuid.uuid4(),
        limits=LIMITS,
    )


class NoDb:
    """A session factory the test fails on if it is ever used."""

    opened = 0

    def __call__(self) -> Any:
        type(self).opened += 1
        raise AssertionError("the database must not be touched by a rejected call")


class FakeSession:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, *_a: object, **_k: object) -> None:
        raise self._error


class FailingDb:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.opened = 0

    def __call__(self) -> FakeSession:
        self.opened += 1
        return FakeSession(self.error)


def executor(factory: Any = None) -> ToolExecutor:
    return ToolExecutor(factory or NoDb(), LIMITS)


def run(ex: ToolExecutor, name: object, args: object, *, ctx: ToolContext | None = None) -> Any:
    return ex.execute(ctx or make_ctx(), name, args, round_index=1, call_id="fc_1")


# -- blocked: nothing reaches the data layer ------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    ["drop_database", "GET_SYNC_EVENTS", "get_sync_events ", "", None, 5, "get_customer_profile"],
)
def test_an_unknown_tool_is_blocked_and_recorded_as_invalid_name(name: object) -> None:
    out = run(executor(), name, "{}")
    assert out.trace.status is ToolStatus.BLOCKED and out.trace.reason_code == "UNKNOWN_TOOL"
    assert out.trace.tool_name == "invalid_name" and out.payload is None
    assert json.loads(out.model_content)["status"] == "blocked"


@pytest.mark.parametrize(
    "raw", ["not json", "[1, 2]", "null", "5", '"text"', "{", None, 5, "x" * 2001]
)
def test_arguments_that_are_not_a_small_json_object_are_blocked(raw: object) -> None:
    out = run(executor(), "get_sync_events", raw)
    assert out.trace.status is ToolStatus.BLOCKED
    assert out.trace.reason_code == "INVALID_ARGUMENTS_JSON"


@pytest.mark.parametrize(
    "key",
    [
        "tenant_id",
        "Tenant_ID",
        "TENANT",
        "customer_id",
        "ticket_id",
        "integration_key",
        "role",
        "user_id",
    ],
)
def test_scope_fields_are_blocked_as_a_scope_override(key: str) -> None:
    out = run(executor(), "get_sync_events", json.dumps({key: SECRET_TENANT}))
    assert out.trace.reason_code == "FORBIDDEN_ARGUMENT" and out.trace.status is ToolStatus.BLOCKED
    assert out.trace.rejected_argument_names == [key.lower().replace("-", "")]
    dumped = out.trace.model_dump_json() + out.model_content
    assert SECRET_TENANT not in dumped  # the forged *value* is never recorded or echoed back


def test_at_most_five_rejected_names_are_recorded_and_they_are_sanitised() -> None:
    forged = {f"role{i}x": 1 for i in range(9)} | {"tenant_id": "x", "Weird Key!": 2}
    out = run(executor(), "get_credential_state", json.dumps(forged))
    assert len(out.trace.rejected_argument_names) <= 5
    assert all(
        n == n.lower() and n.replace("_", "").isalpha() for n in out.trace.rejected_argument_names
    )


def test_an_unknown_argument_is_blocked_with_its_name_only() -> None:
    out = run(executor(), "get_sync_events", json.dumps({"query": "select 1"}))
    assert out.trace.reason_code == "UNKNOWN_ARGUMENT" and out.trace.rejected_argument_names == [
        "query"
    ]
    assert "select 1" not in out.trace.model_dump_json() + out.model_content


@pytest.mark.parametrize(
    "args",
    [
        {"limit": "5"},
        {"limit": True},
        {"limit": 2.5},
        {"error_code": "x'; DROP TABLE"},
        {"error_code": 7},
        {"window_hours": "24"},
        {"limit": None},
    ],
)
def test_invalid_values_are_blocked(args: dict[str, Any]) -> None:
    out = run(executor(), "get_sync_events", json.dumps(args))
    assert out.trace.status is ToolStatus.BLOCKED
    assert out.trace.reason_code in {"INVALID_ARGUMENT", "UNKNOWN_ARGUMENT"}


def test_an_unknown_and_an_invalid_argument_together_report_invalid() -> None:
    out = run(executor(), "get_sync_events", json.dumps({"limit": "x", "zzz": 1}))
    assert out.trace.reason_code == "INVALID_ARGUMENT"


def test_blocked_calls_never_open_a_database_session() -> None:
    NoDb.opened = 0
    ex = executor()
    for name, raw in (
        ("nope", "{}"),
        ("get_sync_events", "garbage"),
        ("get_sync_events", '{"tenant_id": "x"}'),
        ("get_sync_events", '{"bogus": 1}'),
        ("get_sync_events", '{"limit": "5"}'),
    ):
        run(ex, name, raw)
    assert NoDb.opened == 0


# -- skipped ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    [
        "get_integration_status",
        "get_sync_events",
        "get_credential_state",
        "get_rate_limit_state",
        "search_application_logs",
    ],
)
def test_integration_tools_are_skipped_without_an_integration_in_scope(name: str) -> None:
    out = run(executor(), name, "", ctx=make_ctx(integration_key=None))
    assert (
        out.trace.status is ToolStatus.SKIPPED and out.trace.reason_code == "NO_INTEGRATION_SCOPE"
    )
    assert (
        out.trace.result_count is None
        and "do not retry" in json.loads(out.model_content)["message"]
    )


def test_a_call_cap_skip_is_recorded() -> None:
    out = executor().skip("get_sync_events", round_index=2, call_id="fc_x", reason="CALL_CAP")
    assert out.trace.status is ToolStatus.SKIPPED and out.trace.reason_code == "CALL_CAP"
    assert out.trace.round_index == 2 and out.payload is None


def test_an_identical_repeat_is_skipped_but_a_different_call_is_not() -> None:
    db = FailingDb(OperationalError("stmt", {}, Exception("connection reset")))
    ex = executor(db)
    first = run(ex, "get_sync_events", '{"error_code": "http_429"}')
    assert first.trace.status is ToolStatus.FAILED and first.trace.reason_code == "TOOL_ERROR"
    opened_after_first = db.opened
    repeat = run(ex, "get_sync_events", '{"error_code": "http_429"}')
    assert (
        repeat.trace.status is ToolStatus.SKIPPED and repeat.trace.reason_code == "DUPLICATE_CALL"
    )
    assert db.opened == opened_after_first  # the repeat never reached the data layer
    other = run(ex, "get_sync_events", '{"error_code": "invalid_grant"}')
    assert other.trace.status is ToolStatus.FAILED and db.opened > opened_after_first


# -- failed -------------------------------------------------------------------------------------------------------
def test_a_transient_database_error_is_retried_once_then_reported_as_a_safe_failure() -> None:
    db = FailingDb(OperationalError("SELECT secret FROM x", {}, Exception("password=hunter2")))
    out = run(executor(db), "get_integration_status", "{}")
    assert db.opened == 2  # one retry, no more
    assert out.trace.status is ToolStatus.FAILED and out.trace.reason_code == "TOOL_ERROR"
    leaked = out.trace.model_dump_json() + out.model_content
    assert "hunter2" not in leaked and "SELECT" not in leaked and "Traceback" not in leaked


def test_a_statement_timeout_is_reported_and_not_retried() -> None:
    class Cancelled(Exception):
        sqlstate = "57014"

    db = FailingDb(OperationalError("stmt", {}, Cancelled("canceling statement")))
    out = run(executor(db), "get_integration_status", "{}")
    assert db.opened == 1
    assert out.trace.status is ToolStatus.FAILED and out.trace.reason_code == "TOOL_TIMEOUT"


# -- the trace -----------------------------------------------------------------------------------------------------
def test_call_ids_are_sanitised_and_given_a_fallback() -> None:
    ex = executor()
    odd = ex.execute(make_ctx(), "nope", "{}", round_index=3, call_id="fc id; <b>\n" + "z" * 100)
    assert len(odd.trace.call_id) <= 64 and all(c.isalnum() or c in "_-" for c in odd.trace.call_id)
    blank = ex.execute(make_ctx(), "nope", "{}", round_index=3, call_id="  ;; ")
    assert blank.trace.call_id == "call-3"


def test_traces_are_model_selected_unless_the_caller_says_otherwise() -> None:
    out = run(executor(), "nope", "{}")
    assert out.trace.execution_mode is ExecutionMode.MODEL_SELECTED and out.trace.round_index == 1
    skipped = executor().skip(
        "get_sync_events",
        round_index=0,
        call_id="floor-1",
        reason="X",
        mode=ExecutionMode.DETERMINISTIC_FLOOR,
    )
    assert skipped.trace.execution_mode is ExecutionMode.DETERMINISTIC_FLOOR


def test_every_model_message_is_small_valid_json_without_internals() -> None:
    ex = executor()
    for name, raw in (
        ("nope", "{}"),
        ("get_sync_events", "bad"),
        ("get_sync_events", '{"role": "admin"}'),
    ):
        body = json.loads(run(ex, name, raw).model_content)
        assert set(body) == {"status", "reason_code", "message"} and len(json.dumps(body)) < 200
