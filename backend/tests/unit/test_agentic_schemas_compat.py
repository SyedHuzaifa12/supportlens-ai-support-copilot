"""Backward and rollback compatibility of the run contracts (docs/09 section 10).

Rule under test: nothing new is added to an existing persisted model. Everything lives under one optional
``agentic`` key that is *omitted* when absent, so a baseline run is stored exactly as before and an old
record still parses.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from app.agents.orchestration import BASELINE_ORCHESTRATION_KEY, orchestration_key
from app.schemas.agentic import (
    AgenticTrace,
    DomainState,
    EvidenceAgentSummary,
    ExecutionMode,
    FallbackEvent,
    ToolCallTrace,
    ToolStatus,
)
from app.schemas.analysis import AnalysisRunResponse, AnalysisRunResult
from app.services.analysis_service import AnalysisService
from tests.conftest import make_settings

#: Top-level keys a stored baseline run had before the upgrade existed.
BASELINE_KEYS = {
    "schema_version",
    "classification",
    "context_summary",
    "customer_evidence",
    "knowledge_citations",
    "diagnosis",
    "resolution",
    "verification",
    "escalation",
    "retrieval",
    "diagnostics",
    "errors",
}
OLD_RUN: dict[str, Any] = {
    "schema_version": 1,
    "classification": {"issue_category": "UNKNOWN"},
    "context_summary": {},
    "escalation": {"required": False},
}


def trace(**kw: Any) -> ToolCallTrace:
    base: dict[str, Any] = {
        "call_id": "fc_1",
        "tool_name": "get_sync_events",
        "round_index": 1,
        "status": ToolStatus.SUCCEEDED,
        "execution_mode": ExecutionMode.MODEL_SELECTED,
    }
    return ToolCallTrace(**{**base, **kw})


def agentic() -> AgenticTrace:
    return AgenticTrace(
        orchestration_key=BASELINE_ORCHESTRATION_KEY.replace("ev0", "ev1"),
        tool_calls=[trace()],
        evidence_agent=EvidenceAgentSummary(
            mode_used="agent",
            tool_calling_mode="native_groq_function_calling",
            stop_reason="MODEL_DONE",
            domains={"sync_events": DomainState.QUERIED_WITH_RESULTS},
        ),
        fallback_events=[FallbackEvent(component="evidence", reason_code="X")],
        fallback_used=True,
    )


# -- old records and baseline output -------------------------------------------------------------------------------------
def test_a_record_stored_before_the_upgrade_still_parses() -> None:
    result = AnalysisRunResult.model_validate(OLD_RUN)
    assert result.agentic is None and result.schema_version == 1


def test_a_baseline_run_serialises_without_any_new_key() -> None:
    dumped = AnalysisRunResult.model_validate(OLD_RUN).model_dump(mode="json")
    assert set(dumped) == BASELINE_KEYS and "agentic" not in dumped
    assert "agentic" not in AnalysisRunResult.model_validate(OLD_RUN).model_dump_json()


def test_an_explicit_none_is_omitted_too() -> None:
    result = AnalysisRunResult.model_validate({**OLD_RUN, "agentic": None})
    assert "agentic" not in result.model_dump(mode="json")


def test_a_run_with_a_trace_round_trips_through_json() -> None:
    result = AnalysisRunResult.model_validate(
        {**OLD_RUN, "agentic": agentic().model_dump(mode="json")}
    )
    stored = json.loads(result.model_dump_json())
    assert set(stored) == BASELINE_KEYS | {"agentic"}
    again = AnalysisRunResult.model_validate(stored)
    assert again.agentic is not None and again.agentic.tool_calls[0].tool_name == "get_sync_events"
    assert again.agentic.evidence_agent is not None
    assert again.agentic.evidence_agent.domains == {"sync_events": DomainState.QUERIED_WITH_RESULTS}


def test_the_run_response_gains_only_optional_defaulted_fields() -> None:
    fields = AnalysisRunResponse.model_fields
    for name in ("agentic", "tool_calls", "fallback_used"):
        assert not fields[name].is_required(), name
    resp = AnalysisRunResponse(
        run_id="00000000-0000-0000-0000-000000000001",
        ticket_id="00000000-0000-0000-0000-000000000002",
        status="COMPLETED_AWAITING_REVIEW",
        created_at="2026-11-17T14:00:00Z",
    )
    assert resp.agentic is None and resp.tool_calls == [] and resp.fallback_used is False


# -- the contract is strict ------------------------------------------------------------------------------------------------
def test_unknown_fields_are_rejected_inside_the_trace() -> None:
    with pytest.raises(ValidationError):
        AgenticTrace.model_validate({"orchestration_key": "k", "smuggled": 1})
    with pytest.raises(ValidationError):
        ToolCallTrace.model_validate({**trace().model_dump(mode="json"), "raw_result": {"x": 1}})
    with pytest.raises(ValidationError):
        AnalysisRunResult.model_validate({**OLD_RUN, "agentic": {"orchestration_key": "k", "x": 1}})


def test_the_trace_fields_are_bounded() -> None:
    with pytest.raises(ValidationError):
        trace(evidence_ids=[f"sync_event:{i}" for i in range(13)])
    with pytest.raises(ValidationError):
        trace(rejected_argument_names=["a"] * 6)
    with pytest.raises(ValidationError):
        trace(call_id="x" * 65)
    with pytest.raises(ValidationError):
        trace(round_index=9)
    with pytest.raises(ValidationError):
        trace(status="MAYBE")


def test_a_trace_has_no_field_that_could_hold_a_raw_result_or_raw_arguments() -> None:
    names = set(ToolCallTrace.model_fields)
    assert not names & {
        "result",
        "raw_result",
        "output",
        "arguments",
        "raw_arguments",
        "content",
        "response",
    }
    # argument values are limited to scalars: no nested object can smuggle a record in
    with pytest.raises(ValidationError):
        trace(arguments_summary={"limit": {"nested": 1}})


# -- the orchestration key -------------------------------------------------------------------------------------------------
def test_the_baseline_key_is_what_a_default_configuration_produces() -> None:
    settings = make_settings("postgresql+psycopg://u:p@h/d")
    assert settings.evidence_agent_enabled is False
    assert (
        orchestration_key(settings) == BASELINE_ORCHESTRATION_KEY == "deterministic|ev0|kn0|cr0|v1"
    )


def test_enabling_the_evidence_agent_changes_the_key() -> None:
    on = make_settings("postgresql+psycopg://u:p@h/d", evidence_agent_enabled=True)
    assert orchestration_key(on) == "deterministic|ev1|kn0|cr0|v1" != BASELINE_ORCHESTRATION_KEY


def test_later_flags_slot_into_the_same_format_without_changing_it() -> None:
    class Later:
        orchestration_mode = "supervisor"
        evidence_agent_enabled = True
        knowledge_agent_enabled = True
        critic_enabled = True

    assert orchestration_key(Later()) == "supervisor|ev1|kn1|cr1|v1"


class _Run:
    def __init__(self, snapshot: dict[str, Any] | None) -> None:
        self.input_snapshot = snapshot


def test_a_stored_run_without_a_key_is_a_baseline_run() -> None:
    run_key = AnalysisService._run_key
    assert run_key(_Run({})) == BASELINE_ORCHESTRATION_KEY  # type: ignore[arg-type]
    assert run_key(_Run(None)) == BASELINE_ORCHESTRATION_KEY  # type: ignore[arg-type]
    assert run_key(_Run({"orchestration": {}})) == BASELINE_ORCHESTRATION_KEY  # type: ignore[arg-type]
    assert run_key(_Run({"orchestration": {"key": "deterministic|ev1|kn0|cr0|v1"}})) == (  # type: ignore[arg-type]
        "deterministic|ev1|kn0|cr0|v1"
    )
