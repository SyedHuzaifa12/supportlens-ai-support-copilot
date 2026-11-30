"""The full workflow with the Evidence Agent switched on, through the real API (mocked Groq boundary).

Everything downstream of evidence collection - retrieval, diagnosis, resolution policy, verification,
persistence, proposed actions - is the real, unchanged code. Mocked-provider results.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.support.groq_mock import RoutedTransport, error_response
from tests.support.tool_mock import SCENARIO_CALLS, call, scenario_evidence_script, script
from tests.support.tool_surface import assert_tool_surface
from tests.support.workflow_helpers import (
    analyse,
    db_scalar,
    get_run,
    make_client,
    routes_for,
    scenario_client,
)

REFS = ["NS-1001", "NS-1002", "NS-1003", "NS-1004"]
KEY_ON = "deterministic|ev1|kn0|cr0|v1"


def agent_client(db_url: str, ref: str, evidence: list[Any] | None = None, **settings: Any) -> Any:
    steps = evidence if evidence is not None else scenario_evidence_script(ref)
    transport = RoutedTransport(routes_for(ref, evidence=steps))
    return make_client(db_url, transport, evidence_agent_enabled=True, **settings), transport


def summary(run: dict[str, Any]) -> dict[str, Any]:
    d = run.get("diagnosis") or {}
    return {
        "status": run["status"],
        "category": run["classification"]["issue_category"],
        "diagnosis": d.get("status"),
        "verified": (run.get("verification") or {}).get("passed"),
        "escalation": (run.get("escalation") or {}).get("required"),
        "actions": sorted(a["action_type"] for a in run.get("proposed_actions", [])),
    }


# -- the same outcomes as the original workflow ---------------------------------------------------------------------
@pytest.mark.parametrize("ref", REFS)
def test_each_seeded_scenario_reaches_the_same_outcome_with_the_agent_on(
    workflow_db_url: str, ref: str
) -> None:
    client, _ = scenario_client(workflow_db_url, ref)
    with client:
        baseline = get_run(client, analyse(client, ref)["run_id"])
    agent, transport = agent_client(workflow_db_url, ref)
    with agent:
        run = get_run(agent, analyse(agent, ref)["run_id"])
    assert summary(run) == summary(baseline)
    assert_tool_surface(transport, allowed_tasks={"evidence"})


@pytest.mark.parametrize("ref", REFS)
def test_the_run_exposes_the_agentic_trace_and_its_mirrors(workflow_db_url: str, ref: str) -> None:
    client, transport = agent_client(workflow_db_url, ref)
    with client:
        run = get_run(client, analyse(client, ref)["run_id"])
    a = run["agentic"]
    expected_rounds = SCENARIO_CALLS[ref]
    assert a["orchestration_mode"] == "deterministic" and a["orchestration_key"] == KEY_ON
    assert a["fallback_used"] is False and run["fallback_used"] is False
    assert run["tool_calls"] == a["tool_calls"]
    model = [t for t in a["tool_calls"] if t["execution_mode"] == "model_selected"]
    assert len(model) == sum(len(r) for r in expected_rounds)
    assert [t["round_index"] for t in model] == list(range(1, len(expected_rounds) + 1))
    ev = a["evidence_agent"]
    assert ev["mode_used"] == "agent" and ev["tool_calling_mode"] == "native_groq_function_calling"
    # a script that uses all four rounds is cut off at the cap with no closing request; a shorter one ends
    # with the model's DONE (rounds + 1 requests)
    cut_off = len(expected_rounds) >= 4
    assert ev["stop_reason"] == ("MAX_ROUNDS" if cut_off else "MODEL_DONE")
    assert ev["requests_used"] == (4 if cut_off else len(expected_rounds) + 1)
    assert ev["prompt_version"] == "evidence.v1+common_evidence.v1"
    assert len(transport.requests_for("evidence")) == ev["requests_used"]
    # every request of the run was one of the five tasks; only the evidence ones carry tools
    assert {RoutedTransport.task_of(r) for r in transport.requests} >= {
        "classification",
        "diagnosis",
    }


def test_the_floor_backfill_is_visible_in_the_trace(workflow_db_url: str) -> None:
    """The scripted NS-1004 model never calls an integration tool; NS-1002's asks only for logs here."""
    steps = script([call("search_application_logs")])
    client, _ = agent_client(workflow_db_url, "NS-1002", evidence=steps)
    with client:
        run = get_run(client, analyse(client, "NS-1002")["run_id"])
    ev = run["agentic"]["evidence_agent"]
    assert ev["floor_backfilled"] == ["connector_status", "sync_events"]
    floor = [
        t for t in run["agentic"]["tool_calls"] if t["execution_mode"] == "deterministic_floor"
    ]
    assert [t["tool_name"] for t in floor] == ["get_integration_status", "get_sync_events"]
    assert (
        run["status"] == "COMPLETED_AWAITING_REVIEW" and run["diagnosis"]["status"] == "DIAGNOSED"
    )


def test_agent_tokens_are_part_of_the_runs_usage(workflow_db_url: str) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        base = get_run(client, analyse(client, "NS-1001")["run_id"])["diagnostics"]["llm"]
    agent, _ = agent_client(workflow_db_url, "NS-1001")
    with agent:
        run = get_run(agent, analyse(agent, "NS-1001")["run_id"])
    ev = run["agentic"]["evidence_agent"]
    llm = run["diagnostics"]["llm"]
    assert llm["calls"] == base["calls"] + ev["requests_used"]
    assert llm["input_tokens"] == base["input_tokens"] + ev["input_tokens"]
    assert run["agentic"]["run_tokens_used"] == llm["input_tokens"] + llm["output_tokens"]


# -- the original path is untouched when the flag is off -----------------------------------------------------------------
@pytest.mark.parametrize("ref", REFS)
def test_with_the_flag_off_nothing_agentic_is_stored_or_sent(
    workflow_db_url: str, ref: str
) -> None:
    client, transport = scenario_client(workflow_db_url, ref)
    with client:
        body = analyse(client, ref)
        run = get_run(client, body["run_id"])
    assert run["agentic"] is None and run["tool_calls"] == [] and run["fallback_used"] is False
    assert transport.requests_for("evidence") == []
    assert_tool_surface(transport)  # no request carries any tool field
    stored_has_key = db_scalar(
        workflow_db_url,
        "SELECT result ? 'agentic' FROM analysis_runs WHERE id = :i",
        i=body["run_id"],
    )
    assert stored_has_key is False  # the stored JSON is exactly what it was before the upgrade
    snapshot = db_scalar(
        workflow_db_url, "SELECT input_snapshot FROM analysis_runs WHERE id = :i", i=body["run_id"]
    )
    assert snapshot["orchestration"]["key"] == "deterministic|ev0|kn0|cr0|v1"


def test_a_run_with_the_agent_stores_the_trace_under_the_single_agentic_key(
    workflow_db_url: str,
) -> None:
    client, _ = agent_client(workflow_db_url, "NS-1001")
    with client:
        body = analyse(client, "NS-1001")
    stored = db_scalar(
        workflow_db_url, "SELECT result FROM analysis_runs WHERE id = :i", i=body["run_id"]
    )
    assert "agentic" in stored and stored["agentic"]["orchestration_key"] == KEY_ON
    extra = set(stored) - {
        "schema_version", "classification", "context_summary", "customer_evidence",
        "knowledge_citations", "diagnosis", "resolution", "verification", "escalation",
        "retrieval", "diagnostics", "errors", "agentic",
    }  # fmt: skip
    assert extra == set()  # nothing new anywhere else in the document


# -- failure handling end to end -------------------------------------------------------------------------------------------
def test_a_provider_failure_in_the_agent_falls_back_and_the_run_still_completes(
    workflow_db_url: str,
) -> None:
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        baseline = get_run(client, analyse(client, "NS-1001")["run_id"])
    agent, _ = agent_client(
        workflow_db_url, "NS-1001", evidence=[error_response(503, "down")] * 3, llm_max_retries=0
    )
    with agent:
        run = get_run(agent, analyse(agent, "NS-1001")["run_id"])
    assert summary(run) == summary(baseline)
    a = run["agentic"]
    assert a["fallback_used"] is True and run["fallback_used"] is True
    assert a["evidence_agent"]["mode_used"] == "fallback"
    assert a["evidence_agent"]["tool_calling_mode"] == "deterministic_fallback"
    assert [t["tool_name"] for t in a["tool_calls"]] == ["assemble_context"]
    assert a["fallback_events"] == [
        {"component": "evidence", "reason_code": "PROVIDER_ERROR:LLMProviderUnavailable"}
    ]
    # the evidence the diagnosis saw is the original collection's: same evidence ids as the baseline
    assert {e["evidence_id"] for e in run["customer_evidence"]} == {
        e["evidence_id"] for e in baseline["customer_evidence"]
    }


def test_blocked_scope_attempts_are_audited_by_name_and_count_only(workflow_db_url: str) -> None:
    forged = script(
        [("get_sync_events", json.dumps({"tenant_id": "tenant_orbit"}))],
        [("get_credential_state", json.dumps({"customer_id": "CUST-2001", "role": "admin"}))],
        [call("get_integration_status")],
    )
    client, _ = agent_client(workflow_db_url, "NS-1001", evidence=forged)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
        trail = client.get(f"/api/v1/runs/{body['run_id']}/audit")
    assert trail.status_code == 200
    blocked = [e for e in trail.json()["events"] if e["event_type"] == "analysis.tool_call_blocked"]
    assert len(blocked) == 1
    payload = blocked[0]["payload"]
    assert payload["scope_override_attempts"] == 2 and payload["blocked_total"] == 2
    assert payload["reason_codes"] == ["FORBIDDEN_ARGUMENT"]
    assert payload["tools"] == ["get_credential_state", "get_sync_events"]
    assert set(payload["rejected_argument_names"]) == {"tenant_id", "customer_id", "role"}
    text = json.dumps(payload)
    assert "tenant_orbit" not in text and "CUST-2001" not in text and "admin" not in text
    assert run["agentic"]["evidence_agent"]["scope_override_attempts"] == 2


def test_a_clean_run_writes_no_blocked_audit_event(workflow_db_url: str) -> None:
    client, _ = agent_client(workflow_db_url, "NS-1001")
    with client:
        body = analyse(client, "NS-1001")
        trail = client.get(f"/api/v1/runs/{body['run_id']}/audit").json()
    assert "analysis.tool_call_blocked" not in {e["event_type"] for e in trail["events"]}
