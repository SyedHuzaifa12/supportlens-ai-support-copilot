"""The six tools: registry, argument contracts, derived-state rules and result fitting (no database)."""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agents.tools import executor as executor_module
from app.agents.tools import registry as registry_module
from app.agents.tools.contracts import (
    FORBIDDEN_ARGUMENT_NAMES,
    FindRelatedTicketsArgs,
    GetCredentialStateArgs,
    GetIntegrationStatusArgs,
    GetRateLimitStateArgs,
    GetSyncEventsArgs,
    SearchApplicationLogsArgs,
)
from app.agents.tools.executor import fit_to_limit
from app.agents.tools.registry import TOOLS, tool_schemas
from app.services.evidence_rules import derive_credential_state, derive_rate_limit_state
from tests.support.tool_mock import NOW, connector, event, log

SIX = {
    "get_integration_status",
    "get_sync_events",
    "get_credential_state",
    "get_rate_limit_state",
    "search_application_logs",
    "find_related_tickets",
}


# -- the registry is exactly the six, read-only tools ---------------------------------------------------------------
def test_the_registry_contains_exactly_the_six_approved_tools() -> None:
    assert set(TOOLS) == SIX and len(TOOLS) == 6
    assert [s["function"]["name"] for s in tool_schemas()] == list(TOOLS)


def test_each_provider_schema_matches_its_pydantic_arguments() -> None:
    for name, spec in TOOLS.items():
        params = spec.parameters
        assert params["type"] == "object" and params["additionalProperties"] is False, name
        assert set(params["properties"]) == set(spec.args_model.model_fields), name
        assert not set(params["properties"]) & FORBIDDEN_ARGUMENT_NAMES, name
        assert "required" not in params or not params["required"], name
        assert set(spec.clamps) <= set(params["properties"]), name


def test_the_provider_schemas_have_the_shape_the_live_provider_accepted() -> None:
    for tool in tool_schemas():
        assert tool["type"] == "function"
        fn = tool["function"]
        assert set(fn) == {"name", "description", "parameters"} and fn["description"]


def test_only_the_integration_free_tool_runs_without_an_integration() -> None:
    free = {n for n, s in TOOLS.items() if not s.requires_integration}
    assert free == {"find_related_tickets"}


def _attrs_on(tree: ast.AST, receiver: str) -> set[str]:
    return {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == receiver
    }


def test_no_registry_or_executor_code_can_write() -> None:
    """Static guard: handlers only call ``get_*`` service reads, and neither module contains any SQL.

    The one raw statement the tools need (the per-call timeout) lives in the data layer
    (``app.db.session.limit_statement_time``). ``set.add`` on the seen-calls set is not a write.
    """
    reg_tree = ast.parse(Path(registry_module.__file__).read_text(encoding="utf-8"))
    service_calls = _attrs_on(reg_tree, "svc")
    assert service_calls and all(a.startswith("get_") for a in service_calls), service_calls
    assert not _attrs_on(reg_tree, "session")
    registry_source = Path(registry_module.__file__).read_text(encoding="utf-8")
    assert "text(" not in registry_source and "execute(" not in registry_source

    exec_source = Path(executor_module.__file__).read_text(encoding="utf-8")
    exec_tree = ast.parse(exec_source)
    assert not _attrs_on(exec_tree, "session")  # the session is only handed to a service/helper
    assert "session.execute(" not in exec_source and "text(" not in exec_source
    for verb in (
        "SELECT ",
        "INSERT",
        "UPDATE ",
        "DELETE",
        "DROP",
        "TRUNCATE",
        "ALTER",
        "SET LOCAL",
    ):
        assert verb not in exec_source.replace("# ", ""), verb


def test_the_timeout_helper_is_the_only_raw_statement_and_is_a_transaction_local_set() -> None:
    from app.db import session as db_session_module

    source = Path(db_session_module.__file__).read_text(encoding="utf-8")
    assert source.count("SET LOCAL statement_timeout") == 1  # LOCAL: it ends with the transaction
    assert "int(milliseconds)" in source  # nothing but an integer is ever interpolated


# -- argument contracts ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model",
    [
        GetIntegrationStatusArgs,
        GetSyncEventsArgs,
        GetCredentialStateArgs,
        GetRateLimitStateArgs,
        SearchApplicationLogsArgs,
        FindRelatedTicketsArgs,
    ],
)
@pytest.mark.parametrize(
    "field", ["tenant_id", "customer_id", "role", "ticket_id", "anything_else"]
)
def test_unknown_and_scope_fields_are_rejected_by_every_argument_model(
    model: type, field: str
) -> None:
    with pytest.raises(ValidationError) as exc:
        model.model_validate({field: "x"})
    assert exc.value.errors()[0]["type"] == "extra_forbidden"


def test_defaults_are_the_unfiltered_view() -> None:
    assert GetSyncEventsArgs().model_dump() == {
        "error_code": None,
        "window_hours": None,
        "limit": 10,
    }
    assert SearchApplicationLogsArgs().limit == 10 and FindRelatedTicketsArgs().limit == 3
    assert FindRelatedTicketsArgs().same_integration is True


@pytest.mark.parametrize("value", ["invalid_grant", "http_429", "a", "x.y-z_9", "a" * 60])
def test_valid_error_codes_are_accepted(value: str) -> None:
    assert GetSyncEventsArgs.model_validate({"error_code": value}).error_code == value


@pytest.mark.parametrize(
    "value",
    [
        "Invalid_Grant",  # uppercase
        "x' OR '1'='1",
        "invalid_grant; DROP TABLE sync_events",
        "a b",
        "",
        "a" * 61,
        "../etc/passwd",
        "%",
        "é",
        "<script>",
        "\n",
        5,
        ["x"],
        {"a": 1},
    ],
)
def test_malformed_or_free_text_error_codes_are_rejected(value: object) -> None:
    with pytest.raises(ValidationError):
        GetSyncEventsArgs.model_validate({"error_code": value})


@pytest.mark.parametrize("bad", ["10", 10.5, True, False, [1], {"n": 1}])
def test_integers_are_strict(bad: object) -> None:
    for model, field in (
        (GetSyncEventsArgs, "limit"),
        (GetSyncEventsArgs, "window_hours"),
        (SearchApplicationLogsArgs, "limit"),
        (GetRateLimitStateArgs, "window_hours"),
        (FindRelatedTicketsArgs, "limit"),
    ):
        with pytest.raises(ValidationError):
            model.model_validate({field: bad})


def test_booleans_and_severity_are_strict() -> None:
    for bad in ("true", 1, 0, "yes"):
        with pytest.raises(ValidationError):
            FindRelatedTicketsArgs.model_validate({"same_integration": bad})
    assert SearchApplicationLogsArgs.model_validate({"severity": "warn"}).severity == "warn"
    for bad in ("WARN", "critical", "", 3):
        with pytest.raises(ValidationError):
            SearchApplicationLogsArgs.model_validate({"severity": bad})


def test_out_of_range_numbers_validate_and_are_clamped_later_by_the_executor() -> None:
    assert GetSyncEventsArgs.model_validate({"limit": 9999, "window_hours": -3}).limit == 9999


# -- derived credential state ---------------------------------------------------------------------------------------
def test_credential_state_expired_from_the_connector_status() -> None:
    view = derive_credential_state(connector("auth_expired"), [], [])
    assert view.state == "EXPIRED_OR_REJECTED" and view.signals == ["connector_status_auth_expired"]
    assert view.evidence_ids and view.evidence_ids[0].startswith("connector:")


def test_credential_state_expired_from_events_even_when_the_connector_says_connected() -> None:
    bad = event(code="invalid_grant")
    view = derive_credential_state(connector("connected"), [bad], [])
    assert view.state == "EXPIRED_OR_REJECTED" and view.signals == ["error_code_invalid_grant"]
    assert view.evidence_ids == [f"sync_event:{bad.event_id}"]


def test_credential_state_from_a_log_line_alone() -> None:
    entry = log(code="invalid_grant")
    view = derive_credential_state(None, [], [entry])
    assert view.state == "EXPIRED_OR_REJECTED" and view.evidence_ids == [f"app_log:{entry.log_id}"]


def test_credential_state_never_claims_validity_and_is_unknown_without_evidence() -> None:
    ok = derive_credential_state(connector("connected"), [event(code=None, outcome="success")], [])
    assert ok.state == "NO_AUTH_ERRORS_OBSERVED" and ok.signals == [] and ok.evidence_ids == []
    assert derive_credential_state(None, [], []).state == "UNKNOWN"
    assert derive_credential_state(None, [], [log(code=None)]).state == "UNKNOWN"


# -- derived rate-limit state ---------------------------------------------------------------------------------------
def test_rate_limit_cooldown_active_ended_and_the_boundary() -> None:
    active = event(code="http_429", at=NOW - timedelta(minutes=5), retry_after=900)
    view = derive_rate_limit_state([active], NOW)
    assert view.state == "COOLDOWN_ACTIVE" and view.cooldown_ends_at == NOW + timedelta(minutes=10)
    assert view.max_retry_after_seconds == 900 and view.rate_limited_events == 1
    ended = event(code="http_429", at=NOW - timedelta(hours=2), retry_after=900)
    assert derive_rate_limit_state([ended], NOW).state == "COOLDOWN_ENDED"
    exact = event(code="http_429", at=NOW - timedelta(seconds=900), retry_after=900)
    assert derive_rate_limit_state([exact], NOW).state == "COOLDOWN_ENDED"  # ends exactly now


def test_rate_limit_uses_the_latest_cooldown_across_events() -> None:
    old = event(code="http_429", at=NOW - timedelta(hours=3), retry_after=600)
    new = event(code="http_429", at=NOW - timedelta(minutes=1), retry_after=300)
    view = derive_rate_limit_state([old, new], NOW)
    assert view.state == "COOLDOWN_ACTIVE" and view.rate_limited_events == 2


def test_rate_limit_is_unknown_when_evidence_is_absent_or_the_cooldown_cannot_be_determined() -> (
    None
):
    assert derive_rate_limit_state([], NOW).state == "UNKNOWN"
    # a 429 with no Retry-After leaves the cooldown undeterminable: never reported as "no signals"
    view = derive_rate_limit_state([event(code="http_429")], NOW)
    assert (
        view.state == "UNKNOWN" and view.rate_limited_events == 1 and view.cooldown_ends_at is None
    )


def test_rate_limit_no_signals_when_the_events_are_healthy() -> None:
    view = derive_rate_limit_state([event(code=None, outcome="success")], NOW)
    assert view.state == "NO_RATE_LIMIT_SIGNALS" and view.rate_limited_events == 0


# -- fitting a result into the size limit ---------------------------------------------------------------------------
def _payload(n: int, message: str = "m" * 120) -> dict[str, object]:
    return {
        "returned": n,
        "events": [
            {"type": "sync_attempt", "at": "t", "message": message, "i": i} for i in range(n)
        ],
    }


def test_a_small_result_is_returned_whole() -> None:
    text, truncated = fit_to_limit(_payload(2), 1600)
    assert truncated is False and '"truncated":false' in text and len(text) <= 1600


def test_a_large_result_drops_whole_records_and_says_so() -> None:
    data = _payload(10)
    text, truncated = fit_to_limit(data, 700)
    assert truncated is True and len(text) <= 700 and '"truncated":true' in text
    shown = data["events"]
    assert isinstance(shown, list) and 0 < len(shown) < 10
    assert all(
        isinstance(e, dict) and e["message"] == "m" * 120 for e in shown
    )  # none cut mid-record


def test_an_impossible_limit_still_returns_valid_bounded_json() -> None:
    text, truncated = fit_to_limit(_payload(5), 60)
    assert truncated is True and len(text) <= 60 and text.startswith('{"status":"ok"')
