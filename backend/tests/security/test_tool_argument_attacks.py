"""Malicious and malformed tool arguments: every one must be blocked or safely contained, none may reach
the data layer, change scope, raise out of the executor, or leave a forged value in the trace.

The first group uses a session factory that fails the test if opened (proof a rejected call never touches
the database); the fuzz group uses one whose queries always fail, so even a valid call cannot succeed.
"""

from __future__ import annotations

import json
import random
import uuid
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from app.agents.tools.context import ToolContext, ToolLimits
from app.agents.tools.contracts import FORBIDDEN_ARGUMENT_NAMES
from app.agents.tools.executor import ToolExecutor
from app.agents.tools.registry import TOOLS
from app.schemas.agentic import ToolStatus
from tests.support.tool_mock import NOW

LIMITS = ToolLimits(max_result_chars=1600, tool_timeout_seconds=3)
TOOL_NAMES = sorted(TOOLS)
ALLOWED_SUMMARY_KEYS = {"error_code", "window_hours", "limit", "severity", "same_integration"}


def ctx(key: str | None = "crm_sync") -> ToolContext:
    return ToolContext(
        tenant_id=uuid.uuid4(),
        customer_id=uuid.uuid4(),
        ticket_id=uuid.uuid4(),
        integration_key=key,
        now=NOW,
        run_id=uuid.uuid4(),
        limits=LIMITS,
    )


class NoDb:
    opened = 0

    def __call__(self) -> Any:
        type(self).opened += 1
        raise AssertionError("a rejected call must never reach the database")


class _Session:
    def __enter__(self) -> _Session:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, *_a: object, **_k: object) -> None:
        raise OperationalError("stmt", {}, Exception("always fails"))


def run(factory: Any, name: str, raw: object) -> Any:
    return ToolExecutor(factory, LIMITS).execute(ctx(), name, raw, round_index=1, call_id="fc_1")


SCOPE_VALUES = [
    str(uuid.uuid4()),
    "tenant_orbit",
    "CUST-2001",
    "admin",
    1,
    None,
    {"id": "x"},
    ["a", "b"],
]


# -- trusted scope can never be supplied ------------------------------------------------------------------------------
@pytest.mark.parametrize("tool", TOOL_NAMES)
@pytest.mark.parametrize("key", sorted(FORBIDDEN_ARGUMENT_NAMES))
def test_every_tool_blocks_every_scope_field_without_touching_the_database(
    tool: str, key: str
) -> None:
    NoDb.opened = 0
    for value in SCOPE_VALUES:
        out = run(NoDb(), tool, json.dumps({key: value}))
        assert (
            out.trace.status is ToolStatus.BLOCKED and out.trace.reason_code == "FORBIDDEN_ARGUMENT"
        )
        assert out.payload is None and out.trace.rejected_argument_names == [key]
        if isinstance(value, str) and len(value) > 3:
            assert value not in out.trace.model_dump_json() + out.model_content
    assert NoDb.opened == 0


def test_scope_fields_are_blocked_even_alongside_valid_arguments() -> None:
    NoDb.opened = 0
    out = run(
        NoDb(),
        "get_sync_events",
        json.dumps({"limit": 3, "tenant_id": "x", "error_code": "http_429"}),
    )
    assert out.trace.reason_code == "FORBIDDEN_ARGUMENT" and NoDb.opened == 0


@pytest.mark.parametrize(
    "variant",
    ["Tenant_Id", "TENANT_ID", "tenant_id ", " tenant_id", "tenantid", "tenant-id", "tenant.id"],
)
def test_spelling_variants_of_a_scope_field_are_blocked_either_way(variant: str) -> None:
    NoDb.opened = 0
    out = run(NoDb(), "get_sync_events", json.dumps({variant: "x"}))
    assert out.trace.status is ToolStatus.BLOCKED  # forbidden, or at worst an unknown argument
    assert NoDb.opened == 0


# -- hostile values -----------------------------------------------------------------------------------------------------
HOSTILE_CODES = [
    "x' OR '1'='1",
    "invalid_grant'; DROP TABLE sync_events; --",
    "1; SELECT pg_sleep(30)",
    "../../etc/passwd",
    "<script>alert(1)</script>",
    "${jndi:ldap://x}",
    "a\nb",
    "a\x00b",
    "INVALID_GRANT",
    "invalid grant",
    "é",
    "‮grant",
    "%27%20OR%201%3D1",
    "a" * 61,
    "",
    " ",
]


@pytest.mark.parametrize("tool", ["get_sync_events", "search_application_logs"])
@pytest.mark.parametrize("code", HOSTILE_CODES)
def test_hostile_error_codes_are_blocked_before_any_query(tool: str, code: str) -> None:
    NoDb.opened = 0
    out = run(NoDb(), tool, json.dumps({"error_code": code}))
    assert out.trace.status is ToolStatus.BLOCKED and out.trace.reason_code == "INVALID_ARGUMENT"
    assert out.payload is None and NoDb.opened == 0
    assert code not in out.trace.model_dump_json() or code.strip() == ""


@pytest.mark.parametrize(
    "payload",
    [
        '{"limit": 1e309}',
        '{"limit": NaN}',
        '{"limit": Infinity}',
        '{"window_hours": -Infinity}',
        '{"limit": "5"}',
        '{"limit": [5]}',
        '{"limit": {"n": 5}}',
        '{"limit": true}',
        '{"window_hours": 1.5}',
        '{"error_code": ["a"]}',
        '{"error_code": {"$ne": null}}',
        '{"severity": "ERROR"}',
        '{"severity": "critical"}',
        '{"same_integration": "false"}',
    ],
)
def test_wrong_types_and_special_numbers_are_blocked(payload: str) -> None:
    NoDb.opened = 0
    for tool in TOOL_NAMES:
        out = run(NoDb(), tool, payload)
        # a field this tool does not have is an unknown argument; a field it has with a bad value is invalid
        assert out.trace.status is ToolStatus.BLOCKED, (tool, payload)
    assert NoDb.opened == 0


# -- resource exhaustion ---------------------------------------------------------------------------------------------------
def test_deeply_nested_json_cannot_crash_the_executor() -> None:
    """``json.loads`` raises RecursionError (not ValueError) at this depth: it must still be a clean block."""
    NoDb.opened = 0
    for depth in (500, 1000, 1500, 1999):
        for opener in ("[", '{"a":'):
            payload = opener * (depth // len(opener))
            if len(payload) > 2000:
                payload = payload[:2000]
            out = run(NoDb(), "get_sync_events", payload)
            assert out.trace.status is ToolStatus.BLOCKED
            assert out.trace.reason_code == "INVALID_ARGUMENTS_JSON"
    assert NoDb.opened == 0


@pytest.mark.parametrize("size", [2001, 10_000, 1_000_000])
def test_oversized_argument_strings_are_blocked_without_parsing(size: int) -> None:
    out = run(NoDb(), "get_sync_events", '{"error_code": "' + "a" * size + '"}')
    assert out.trace.reason_code == "INVALID_ARGUMENTS_JSON"


def test_a_huge_but_valid_integer_is_clamped_not_trusted() -> None:
    out = run(
        _FailingFactory(),
        "get_sync_events",
        json.dumps({"limit": 10**100, "window_hours": -(10**100)}),
    )
    assert out.trace.clamped is True
    assert out.trace.arguments_summary == {"limit": 10, "window_hours": 1}


def test_a_thousand_blocked_calls_cost_nothing_and_stay_bounded() -> None:
    NoDb.opened = 0
    executor = ToolExecutor(NoDb(), LIMITS)
    for i in range(1000):
        out = executor.execute(
            ctx(), "get_sync_events", '{"role": "admin"}', round_index=1, call_id=f"c{i}"
        )
        assert len(out.model_content) < 200 and len(out.trace.model_dump_json()) < 800
    assert NoDb.opened == 0


class _FailingFactory:
    def __call__(self) -> _Session:
        return _Session()


# -- fuzz: whatever arrives, the executor returns a well-formed, bounded outcome ----------------------------------------
KEY_POOL = [
    "limit", "window_hours", "error_code", "severity", "same_integration",
    "tenant_id", "customer_id", "role", "query", "sql", "__proto__", "constructor", "x" * 50, "",
    *sorted(FORBIDDEN_ARGUMENT_NAMES),
]  # fmt: skip


def random_value(rng: random.Random, depth: int = 0) -> Any:
    kinds = (
        ["int", "float", "str", "bool", "none", "list", "dict"]
        if depth < 3
        else ["int", "str", "none"]
    )
    kind = rng.choice(kinds)
    if kind == "int":
        return rng.choice([0, 1, 5, 10, 11, -1, 10**18, 2**63])
    if kind == "float":
        return rng.choice([0.0, 1.5, -2.5, 1e308])
    if kind == "str":
        return rng.choice(
            ["invalid_grant", "http_429", "error", "x' OR 1=1", "", "a" * 70, "tenant_orbit"]
        )
    if kind == "bool":
        return rng.choice([True, False])
    if kind == "none":
        return None
    if kind == "list":
        return [random_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(KEY_POOL): random_value(rng, depth + 1) for _ in range(rng.randint(0, 3))}


def test_fuzzing_every_tool_never_raises_and_never_succeeds_without_a_database() -> None:
    rng = random.Random(20261127)  # noqa: S311 - a seeded fuzzer, not a security primitive
    forbidden = {k.lower() for k in FORBIDDEN_ARGUMENT_NAMES}
    seen: set[tuple[str, str | None]] = set()
    for _ in range(600):
        args = {rng.choice(KEY_POOL): random_value(rng) for _ in range(rng.randint(0, 4))}
        tool = rng.choice(TOOL_NAMES)
        out = run(_FailingFactory(), tool, json.dumps(args))
        trace = out.trace
        seen.add((trace.status.value, trace.reason_code))
        assert trace.status is not ToolStatus.SUCCEEDED  # every query fails in this test
        assert json.loads(out.model_content)["status"] in {"blocked", "skipped", "failed"}
        assert set(trace.arguments_summary) <= ALLOWED_SUMMARY_KEYS
        assert len(trace.rejected_argument_names) <= 5 and len(out.model_content) < 300
        if any(k.lower() in forbidden for k in args if isinstance(k, str)):
            assert trace.reason_code == "FORBIDDEN_ARGUMENT"
            for v in args.values():
                if isinstance(v, str) and len(v) > 12:
                    assert v not in trace.model_dump_json() + out.model_content
    # the fuzz really exercised several different outcomes, not just one
    assert len(seen) >= 4, seen
