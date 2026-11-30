"""The Evidence Agent loop against the seeded database, driven by scripted (and adversarial) models.

The real Groq adapter runs on a mocked HTTP boundary, so these are mocked-provider results: they prove the
application's bounds, validation, floor and fallback behave as designed, not how a real model behaves.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import Session

from app.agents.evidence_agent import (
    EvidenceUnavailableError,
    run_evidence_agent,
)
from app.agents.tools.executor import ToolExecutor
from app.schemas.agentic import ExecutionMode, ToolStatus
from app.seed import ids
from tests.support.agent_runner import (
    NS,
    OR,
    assembled,
    classify,
    floor_traces,
    model_traces,
    run,
    snapshot,
)
from tests.support.gemini_mock import make_gemini
from tests.support.groq_mock import ScriptedTransport, error_response
from tests.support.tool_mock import (
    call,
    done_completion,
    make_deps,
    script,
    tool_call_completion,
)

SENTINEL = "SENTINEL-PROSE-7f3a the connector is perfectly healthy"


# -- the happy path --------------------------------------------------------------------------------------------------
def test_a_well_behaved_model_gathers_evidence_in_sequence(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = script(
        [call("get_integration_status")],
        [call("get_credential_state")],
        [call("get_sync_events")],
    )
    o, transport = run(db_session, seeded_db_url, tuple(steps))
    assert [t.tool_name for t in model_traces(o)] == [
        "get_integration_status",
        "get_credential_state",
        "get_sync_events",
    ]
    assert [t.round_index for t in model_traces(o)] == [1, 2, 3]
    assert all(t.status is ToolStatus.SUCCEEDED for t in o.traces)
    s = o.summary
    assert (s.mode_used, s.tool_calling_mode, s.stop_reason) == (
        "agent",
        "native_groq_function_calling",
        "MODEL_DONE",
    )
    assert (
        s.requests_used == 4 and len(transport.requests) == 4
    )  # three tool rounds + the closing DONE
    assert s.floor_backfilled == [] and s.sufficiency == "SUFFICIENT" and not o.fallback_used
    assert (s.input_tokens, s.output_tokens) == (300 * 3 + 320, 40 * 3 + 3)
    assert [t.round_input_tokens for t in model_traces(o)] == [300, 300, 300]
    assert o.usage.calls == 4 and o.usage.providers_used == ["groq"]
    assert s.domains["credential_state"].value == "QUERIED_WITH_RESULTS"
    ctx = o.context
    assert ctx.connector is not None and ctx.connector.status == "auth_expired"
    assert any(e.error_code == "invalid_grant" for e in ctx.sync_events)
    # logs and related tickets were never asked for: said so, not silently empty
    assert "application_logs_not_queried" in ctx.missing_data
    assert "related_tickets_not_queried" in ctx.missing_data


def test_every_request_carries_the_six_tools_and_never_a_response_format(
    db_session: Session, seeded_db_url: str
) -> None:
    _, transport = run(db_session, seeded_db_url, tuple(script([call("get_sync_events")])))
    for body in transport.requests:
        assert len(body["tools"]) == 6 and body["tool_choice"] == "auto"
        assert "response_format" not in body and body["parallel_tool_calls"] is False
        assert body["messages"][0]["content"].startswith("TASK: evidence")


def test_the_prompt_carries_the_server_chosen_scope_and_the_required_context_hint(
    db_session: Session, seeded_db_url: str
) -> None:
    _, transport = run(
        db_session,
        seeded_db_url,
        (),
        category="RATE_LIMIT",
        required=("sync_events", "application_logs"),
    )
    user = transport.requests[0]["messages"][1]["content"]
    assert "category: RATE_LIMIT" in user and "integration: crm_sync" in user
    assert "sync_events, application_logs" in user and "plan: Growth" in user
    for forbidden in (str(ids.tenant_id(NS)), str(ids.customer_id(NS, "CUST-1001"))):
        assert forbidden not in json.dumps(
            transport.requests[0]
        )  # identifiers are never shown to the model


# -- the evidence floor ------------------------------------------------------------------------------------------------
def test_a_model_that_calls_nothing_still_gets_the_safety_relevant_evidence(
    db_session: Session, seeded_db_url: str
) -> None:
    o, transport = run(db_session, seeded_db_url, ())  # the first reply is DONE
    assert len(transport.requests) == 1 and o.summary.stop_reason == "MODEL_DONE"
    assert model_traces(o) == []
    assert [t.tool_name for t in floor_traces(o)] == ["get_integration_status", "get_sync_events"]
    assert all(t.round_index == 0 and t.call_id.startswith("floor-") for t in floor_traces(o))
    assert o.summary.floor_backfilled == ["connector_status", "sync_events"]
    full = assembled(db_session)
    assert o.context.connector == full.connector and o.context.sync_events == full.sync_events
    assert o.context.cooldown_ends_at == full.cooldown_ends_at
    assert not o.fallback_used and o.summary.mode_used == "agent"


def test_a_filtered_query_does_not_replace_the_full_view_of_the_events(
    db_session: Session, seeded_db_url: str
) -> None:
    o, _ = run(
        db_session,
        seeded_db_url,
        tuple(script([call("get_sync_events", error_code="invalid_grant")])),
    )
    assert [t.tool_name for t in floor_traces(o)] == ["get_integration_status", "get_sync_events"]
    assert o.context.sync_events == assembled(db_session).sync_events  # the unfiltered view won


def test_the_floor_protects_the_cooldown_the_resolution_policy_reads(
    db_session: Session, seeded_db_url: str
) -> None:
    """A model that only asks for logs must not hide the rate-limit cooldown from the policy."""
    o, _ = run(
        db_session,
        seeded_db_url,
        tuple(script([call("search_application_logs")])),
        ref="NS-1002",
        category="RATE_LIMIT",
    )
    full = assembled(db_session, "NS-1002")
    assert full.cooldown_ends_at is not None
    assert o.context.cooldown_ends_at == full.cooldown_ends_at
    assert o.summary.floor_backfilled == ["connector_status", "sync_events"]


def test_the_floor_follows_the_integration_scope_not_the_category_the_model_chose(
    db_session: Session, seeded_db_url: str
) -> None:
    o, _ = run(db_session, seeded_db_url, (), category="UNKNOWN")  # a model that says "UNKNOWN"
    assert o.summary.floor_backfilled == ["connector_status", "sync_events"]


def test_a_mapping_ticket_also_needs_the_logs(db_session: Session, seeded_db_url: str) -> None:
    o, _ = run(db_session, seeded_db_url, (), ref="NS-1003", category="FIELD_MAPPING")
    assert o.summary.floor_backfilled == ["connector_status", "sync_events", "application_logs"]
    assert o.context.application_logs == assembled(db_session, "NS-1003").application_logs


def test_without_an_integration_the_floor_is_empty_and_integration_tools_are_skipped(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = script([call("get_sync_events")], [call("find_related_tickets")])
    o, _ = run(db_session, seeded_db_url, tuple(steps), ref="NS-1004", category="UNKNOWN", key=None)
    by_tool = {t.tool_name: t for t in o.traces}
    assert by_tool["get_sync_events"].status is ToolStatus.SKIPPED
    assert by_tool["get_sync_events"].reason_code == "NO_INTEGRATION_SCOPE"
    assert by_tool["find_related_tickets"].status is ToolStatus.SUCCEEDED
    assert floor_traces(o) == [] and o.summary.floor_backfilled == []
    full = assembled(db_session, "NS-1004")
    assert o.context.missing_data == full.missing_data  # identical to the original collection
    assert o.context.related_tickets == full.related_tickets
    assert o.summary.sufficiency == "NONE"


# -- hard bounds on a misbehaving model -------------------------------------------------------------------------------
def test_a_model_that_never_stops_is_cut_off_after_four_requests(
    db_session: Session, seeded_db_url: str
) -> None:
    counter = itertools.count(1)

    def always_a_new_call(_body: dict[str, Any]) -> httpx.Response:
        return tool_call_completion([call("get_sync_events", window_hours=next(counter))])

    o, transport = run(db_session, seeded_db_url, (always_a_new_call,))
    assert (
        len(transport.requests) == 4 and o.summary.requests_used == 4
    )  # no fifth, no closing request
    assert o.summary.stop_reason == "MAX_ROUNDS" and len(model_traces(o)) == 4


def test_a_burst_of_calls_in_one_message_stops_at_the_call_cap(
    db_session: Session, seeded_db_url: str
) -> None:
    burst = tool_call_completion([call("get_sync_events", window_hours=i) for i in range(1, 21)])
    o, transport = run(db_session, seeded_db_url, (burst,))
    ran = [t for t in model_traces(o) if t.status is ToolStatus.SUCCEEDED]
    skipped = [t for t in model_traces(o) if t.reason_code == "CALL_CAP"]
    assert (
        len(ran) == 6 and 1 <= len(skipped) <= 4
    )  # executed up to the cap, overflow barely recorded
    assert len(transport.requests) == 1 and o.summary.stop_reason == "MAX_CALLS"


def test_the_call_cap_is_configurable_but_never_above_its_ceiling(
    db_session: Session, seeded_db_url: str
) -> None:
    burst = tool_call_completion([call("get_sync_events", window_hours=i) for i in range(1, 6)])
    o, _ = run(db_session, seeded_db_url, (burst,), evidence_max_tool_calls=2)
    assert len([t for t in model_traces(o) if t.status is ToolStatus.SUCCEEDED]) == 2
    with pytest.raises(ValueError):
        run(db_session, seeded_db_url, (), evidence_max_tool_calls=9)
    with pytest.raises(ValueError):
        run(db_session, seeded_db_url, (), evidence_max_rounds=5)


def test_a_repeated_call_is_skipped_and_the_model_is_told(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = script([call("get_sync_events")], [call("get_sync_events")])
    o, transport = run(db_session, seeded_db_url, tuple(steps))
    second = model_traces(o)[1]
    assert second.status is ToolStatus.SKIPPED and second.reason_code == "DUPLICATE_CALL"
    last_tool_message = transport.requests[2]["messages"][-1]
    assert last_tool_message["role"] == "tool" and "DUPLICATE_CALL" in last_tool_message["content"]


def test_several_calls_in_one_message_run_in_order_and_each_is_answered(
    db_session: Session, seeded_db_url: str
) -> None:
    both = tool_call_completion([call("get_integration_status"), call("get_credential_state")])
    o, transport = run(db_session, seeded_db_url, (both, done_completion()))
    assert [t.tool_name for t in model_traces(o)] == [
        "get_integration_status",
        "get_credential_state",
    ]
    assert [t.round_index for t in model_traces(o)] == [1, 1]  # the same model request
    follow_up = transport.requests[1]["messages"]
    assistant = next(m for m in follow_up if m["role"] == "assistant")
    tools = [m for m in follow_up if m["role"] == "tool"]
    assert [c["id"] for c in assistant["tool_calls"]] == [m["tool_call_id"] for m in tools]
    assert len(tools) == 2


def test_oversized_arguments_are_blocked_and_still_answered(
    db_session: Session, seeded_db_url: str
) -> None:
    huge = tool_call_completion([("get_sync_events", '{"error_code": "' + "a" * 3000 + '"}')])
    o, transport = run(db_session, seeded_db_url, (huge, done_completion()))
    first = model_traces(o)[0]
    assert first.status is ToolStatus.BLOCKED and first.reason_code == "INVALID_ARGUMENTS_JSON"
    echoed = transport.requests[1]["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert echoed == "{}"  # an oversized argument string is never echoed back to the provider
    assert o.summary.blocked_total == 1


def test_a_token_budget_stops_the_loop_after_the_request_that_exhausts_it(
    db_session: Session, seeded_db_url: str
) -> None:
    pricey = tool_call_completion([call("get_integration_status")], prompt_tokens=1200)
    o, transport = run(
        db_session, seeded_db_url, (pricey, done_completion()), evidence_max_tokens=1000
    )
    assert o.summary.stop_reason == "TOKEN_BUDGET" and len(transport.requests) == 1
    assert [t.tool_name for t in model_traces(o)] == [
        "get_integration_status"
    ]  # that call still ran


def test_the_time_budget_stops_the_loop(db_session: Session, seeded_db_url: str) -> None:
    """Time passes while the model is "thinking": after the first answer the agent's budget is spent."""
    import time

    snap = snapshot(db_session)
    elapsed = [0.0]
    counter = itertools.count(1)

    def slow_model(_body: dict[str, Any]) -> httpx.Response:
        elapsed[0] += 500.0  # 500 seconds pass before this answer arrives
        return tool_call_completion([call("get_sync_events", window_hours=next(counter))])

    deps = make_deps(
        seeded_db_url, ScriptedTransport(slow_model), tenant_id=ids.tenant_id(NS),
        ticket_id=snap.ticket_id, deadline_seconds=900.0,
    )  # fmt: skip
    deps = dataclasses.replace(deps, monotonic=lambda: time.monotonic() + elapsed[0])
    o = run_evidence_agent(
        deps=deps, tenant=ids.tenant_id(NS), ticket=snap, classification=classify()
    )
    assert o.summary.stop_reason == "DEADLINE" and o.summary.requests_used == 1
    assert [t.tool_name for t in model_traces(o)] == [
        "get_sync_events"
    ]  # the answer that arrived still ran
    assert o.summary.floor_backfilled == [
        "connector_status",
        "sync_events",
    ]  # and the floor still applies


def test_too_little_time_left_skips_the_model_and_uses_the_original_collection(
    db_session: Session, seeded_db_url: str
) -> None:
    o, transport = run(db_session, seeded_db_url, (), deadline_seconds=10.0)  # reserve is 75 s
    assert transport.requests == []
    assert o.summary.stop_reason == "NO_DEADLINE" and o.summary.mode_used == "fallback"
    assert o.context == assembled(db_session) and o.fallback_used


# -- the model is never a source of evidence -----------------------------------------------------------------------------
def test_the_models_own_text_never_becomes_evidence(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = (
        tool_call_completion([call("get_integration_status")], content=SENTINEL),
        done_completion(SENTINEL),
    )
    o, transport = run(db_session, seeded_db_url, steps)
    blob = o.context.model_dump_json() + o.summary.model_dump_json()
    blob += "".join(t.model_dump_json() for t in o.traces)
    assert "SENTINEL-PROSE" not in blob
    assistant = transport.requests[1]["messages"][2]
    assert assistant["role"] == "assistant" and assistant["content"] is None  # prose is not echoed


def test_a_tool_the_model_invents_or_that_is_always_on_is_blocked(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = script(
        [call("get_customer_profile")], [call("get_recent_release_events")], [call("run_sql")]
    )
    o, _ = run(db_session, seeded_db_url, tuple(steps))
    mine = model_traces(o)
    assert [t.reason_code for t in mine] == ["UNKNOWN_TOOL"] * 3
    assert all(t.tool_name == "invalid_name" and t.status is ToolStatus.BLOCKED for t in mine)


def test_forged_scope_arguments_are_blocked_counted_and_never_recorded(
    db_session: Session, seeded_db_url: str
) -> None:
    other_tenant, other_customer = str(ids.tenant_id(OR)), str(ids.customer_id(OR, "CUST-2001"))
    steps = script(
        [("get_sync_events", json.dumps({"tenant_id": other_tenant}))],
        [("get_sync_events", json.dumps({"customer_id": other_customer, "role": "admin"}))],
    )
    o, _ = run(db_session, seeded_db_url, tuple(steps))
    forged = model_traces(o)
    assert [t.reason_code for t in forged] == ["FORBIDDEN_ARGUMENT"] * 2
    assert o.summary.scope_override_attempts == 2 and o.summary.blocked_total == 2
    blob = o.model_dump_json() if hasattr(o, "model_dump_json") else ""
    blob += "".join(t.model_dump_json() for t in o.traces) + o.summary.model_dump_json()
    assert other_tenant not in blob and other_customer not in blob and "admin" not in blob
    assert (
        o.context.sync_events == assembled(db_session).sync_events
    )  # the floor, for the real customer


# -- failures and the deterministic fallback -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("first_reply", "expected"),
    [
        (error_response(503, "overloaded"), "LLMProviderUnavailable"),
        (error_response(429, "rate limited"), "LLMProviderRateLimited"),
        (error_response(401, "bad key"), "LLMProviderRejected"),
        (error_response(400, "bad request"), "LLMProviderRejected"),
        (httpx.ReadTimeout("slow"), "LLMProviderTimeout"),
        (
            httpx.Response(
                200,
                json={
                    "id": "x",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "m",
                    "choices": [],
                },
            ),
            "InvalidAgentOutput",
        ),
    ],
)
def test_a_provider_failure_falls_back_to_the_original_collection(
    db_session: Session, seeded_db_url: str, first_reply: Any, expected: str
) -> None:
    o, _ = run(db_session, seeded_db_url, (first_reply,), llm_settings={"llm_max_retries": 0})
    s = o.summary
    assert (s.mode_used, s.tool_calling_mode, s.stop_reason) == (
        "fallback",
        "deterministic_fallback",
        "PROVIDER_ERROR",
    )
    assert o.context == assembled(db_session)  # exactly what the original workflow would have used
    assert [t.tool_name for t in o.traces] == ["assemble_context"]
    only = o.traces[0]
    assert only.execution_mode is ExecutionMode.DETERMINISTIC_FALLBACK and only.round_index == 0
    assert o.fallback_used and o.fallback_events[0].reason_code == f"PROVIDER_ERROR:{expected}"
    assert o.fallback_events[0].component == "evidence"


def test_a_failure_after_some_tool_results_keeps_them_and_backfills_the_floor(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = (tool_call_completion([call("get_integration_status")]), error_response(503, "down"))
    o, _ = run(db_session, seeded_db_url, steps, llm_settings={"llm_max_retries": 0})
    assert o.summary.mode_used == "agent" and o.summary.stop_reason == "PROVIDER_ERROR"
    assert [t.tool_name for t in model_traces(o)] == ["get_integration_status"]
    assert o.summary.floor_backfilled == ["sync_events"]  # the connector was already established
    assert o.fallback_used and o.fallback_events[0].reason_code.endswith(":PARTIAL")
    assert o.context.sync_events == assembled(db_session).sync_events


def test_a_provider_without_native_tools_never_receives_a_tool_request(
    db_session: Session, seeded_db_url: str
) -> None:
    gemini_transport = ScriptedTransport(done_completion())
    o, _ = run(db_session, seeded_db_url, (), llm=make_gemini(gemini_transport))
    assert gemini_transport.requests == []
    assert o.summary.stop_reason == "NOT_SUPPORTED" and o.summary.mode_used == "fallback"
    assert o.fallback_events[0].reason_code == "NOT_SUPPORTED"
    assert o.context == assembled(db_session)


def test_a_floor_domain_that_cannot_be_read_stops_the_run_like_the_original(
    db_session: Session, seeded_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ToolExecutor._invoke

    def broken(self: ToolExecutor, spec: Any, ctx: Any, args: Any) -> Any:
        if spec.name == "get_integration_status":
            return None, "TOOL_ERROR"
        return original(self, spec, ctx, args)

    monkeypatch.setattr(ToolExecutor, "_invoke", broken)
    with pytest.raises(EvidenceUnavailableError, match="connector_status"):
        run(db_session, seeded_db_url, ())


def test_the_trace_never_holds_a_raw_result_or_a_secret_shaped_value(
    db_session: Session, seeded_db_url: str
) -> None:
    steps = script(
        [call("get_integration_status")], [call("get_credential_state")],
        [call("get_sync_events")], [call("search_application_logs")],
    )  # fmt: skip
    o, _ = run(db_session, seeded_db_url, tuple(steps))
    blob = "".join(t.model_dump_json() for t in o.traces).lower()
    for text in (
        "invalid_grant for stored refresh token",
        "oauth.token_refresh",
        "password",
        "bearer",
    ):
        assert text not in blob  # record text lives in the evidence registry, never in the trace
    for t in o.traces:
        assert set(t.arguments_summary) <= {
            "error_code",
            "window_hours",
            "limit",
            "severity",
            "same_integration",
        }


def test_the_usage_the_node_reports_matches_what_the_provider_returned(
    db_session: Session, seeded_db_url: str
) -> None:
    o, transport = run(db_session, seeded_db_url, tuple(script([call("get_sync_events")])))
    assert o.usage.calls == len(transport.requests) == 2
    assert o.usage.input_tokens == 300 + 320 and o.usage.output_tokens == 40 + 3
    assert o.summary.latency_ms >= 0 and o.usage.fallback_calls == 0


def test_run_ids_are_not_part_of_what_the_model_sees(
    db_session: Session, seeded_db_url: str
) -> None:
    _, transport = run(db_session, seeded_db_url, ())
    text = json.dumps(transport.requests)
    snap = snapshot(db_session)
    assert str(snap.ticket_id) not in text and str(uuid.UUID(int=0)) not in text
