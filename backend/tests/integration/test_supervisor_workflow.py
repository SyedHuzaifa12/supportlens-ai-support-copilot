"""P3.4 and P3.5: the whole workflow in Supervisor mode, through the real API (mocked Groq boundary).

Everything but the model's answers is real: the API, the database, the retrieval service, every worker, the
verifier and persistence. Three things are proved here:

* **Equivalence.** With the current default flags Supervisor mode makes zero routing calls and reproduces the
  deterministic result exactly, on every seeded scenario.
* **Genuine choices.** With the Knowledge Agent on and a weak first retrieval there are two eligible workers;
  the model is asked once, with a strict per-call schema, and the code gate has the last word.
* **Safety.** Failures, bad proposals and budgets degrade to the deterministic path; verification always runs.

Mocked-provider results; no live Groq call is made by any test in this file.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import create_engine, text

from app.agents.budgets import recursion_limit
from tests.support.groq_mock import RoutedTransport, chat_completion, error_response
from tests.support.supervisor_runs import (
    GOOD,
    KEY,
    KEY_KNOWLEDGE,
    REWRITE_OK,
    core,
    route,
    run_supervised,
    supervised_client,
)
from tests.support.tool_surface import assert_tool_surface
from tests.support.workflow_helpers import analyse, get_run

REFS = ["NS-1001", "NS-1002", "NS-1003", "NS-1004"]
PATH = ["TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"]
#: What the deterministic graph does after a weak retrieval with the Knowledge Agent on, and so
#: what every fallback of the supervisor must do too.
REFINE_PATH = [
    "TRIAGE", "EVIDENCE", "RETRIEVE", "REFINE_RETRIEVAL", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"
]  # fmt: skip


def decisions(run: dict[str, Any]) -> list[dict[str, Any]]:
    return run["agentic"]["supervisor_decisions"]


def accepted(run: dict[str, Any]) -> list[str]:
    return [d["accepted"] for d in decisions(run)]


def supervisor_requests(transport: RoutedTransport) -> list[dict[str, Any]]:
    return transport.requests_for("supervisor")


# -- equivalence with the deterministic path, with the current default flags -----------------------------------------
@pytest.mark.parametrize("ref", REFS)
def test_default_flags_reproduce_the_deterministic_result_exactly(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    base, _, base_t = run_supervised(workflow_db_url, monkeypatch, ref, mode="deterministic")
    sup, _, sup_t = run_supervised(workflow_db_url, monkeypatch, ref)
    assert core(sup) == core(
        base
    )  # status, diagnosis, resolution, citations, actions, usage: all equal
    assert supervisor_requests(sup_t) == []  # zero routing calls
    assert len(sup_t.requests) == len(base_t.requests)  # exactly the same provider calls
    assert [RoutedTransport.task_of(r) for r in sup_t.requests] == [
        RoutedTransport.task_of(r) for r in base_t.requests
    ]
    assert_tool_surface(sup_t)  # and no request carries a tool surface


@pytest.mark.parametrize("ref", REFS)
def test_every_step_of_a_default_run_is_forced_and_traced(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    run, _, transport = run_supervised(workflow_db_url, monkeypatch, ref)
    a = run["agentic"]
    assert a["orchestration_mode"] == "supervisor" and a["orchestration_key"] == KEY
    assert accepted(run) == PATH and a["steps_taken"] == 7
    for step, d in enumerate(decisions(run), start=1):
        assert d["step"] == step and d["decision_source"] == "policy_forced"
        assert d["eligible"] == [d["accepted"]] and d["reason_code"] == "FORCED"
        assert d["proposed"] is None and d["rejection_code"] is None
        assert d["input_tokens"] is None and d["duration_ms"] == 0.0
    assert a["fallback_used"] is False and run["fallback_used"] is False
    assert a["run_token_budget"] == 45_000 and a["run_tokens_used"] > 0
    assert a["evidence_agent"] is None and a.get("knowledge") is None
    assert supervisor_requests(transport) == []


def test_the_drafter_is_chosen_from_the_diagnosis_in_code_not_by_the_model(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved, _, t1 = run_supervised(workflow_db_url, monkeypatch, "NS-1001")
    clarified, _, t4 = run_supervised(workflow_db_url, monkeypatch, "NS-1004")
    assert t1.requests_for("resolution") and not t1.requests_for("clarification")
    assert t4.requests_for("clarification") and not t4.requests_for("resolution")
    assert accepted(resolved) == accepted(clarified) == PATH  # both are the single worker RESOLVE
    assert clarified["diagnosis"]["status"] == "INSUFFICIENT_EVIDENCE"


def test_the_node_order_is_supervise_then_worker_throughout(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = run_supervised(workflow_db_url, monkeypatch, "NS-1001")
    nodes = [n["node"] for n in run["diagnostics"]["nodes"]]
    assert nodes == [
        "supervise",
        "validate_and_classify",
        "supervise",
        "fetch_customer_context",
        "supervise",
        "retrieve_knowledge",
        "supervise",
        "diagnose_issue",
        "supervise",
        "draft_resolution",
        "supervise",
        "verify_evidence_references",
        "supervise",
    ]  # fmt: skip  (finalisation persists the run before its own timing exists, as in every mode)


# -- the deterministic mode is untouched ------------------------------------------------------------------------------
@pytest.mark.parametrize("ref", REFS)
def test_the_deterministic_default_stores_no_agentic_trace_and_no_supervise_node(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    run, _, transport = run_supervised(workflow_db_url, monkeypatch, ref, mode="deterministic")
    assert run.get("agentic") is None
    nodes = [n["node"] for n in run["diagnostics"]["nodes"]]
    assert "supervise" not in nodes and "refine_retrieval" not in nodes
    assert run["fallback_used"] is False and run["tool_calls"] == []
    assert supervisor_requests(transport) == []
    assert run["diagnostics"]["prompt_versions"] == {
        "classification": "classification.v2",
        "diagnosis": "diagnosis.v2",
        "resolution": "resolution.v1",
        "clarification": "clarification.v1",
        "common": "common.v1",
    }


# -- a genuine two-worker choice -----------------------------------------------------------------------------------------
def test_a_weak_retrieval_with_the_knowledge_agent_on_is_a_genuine_choice_the_model_makes(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = run_supervised(
        workflow_db_url,
        monkeypatch,
        supervisor=route("REFINE_RETRIEVAL"),
        rewrite=REWRITE_OK,
        retrieval="empty_first",
        knowledge_agent_enabled=True,
    )
    (request,) = supervisor_requests(transport)  # asked exactly once
    schema = request["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["next_worker"]["enum"] == ["DIAGNOSE", "REFINE_RETRIEVAL"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"next_worker", "reason_code", "concise_reason"}
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & set(request)  # no tool surface
    assert accepted(run) == [
        "TRIAGE", "EVIDENCE", "RETRIEVE", "REFINE_RETRIEVAL", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"
    ]  # fmt: skip
    choice = decisions(run)[3]
    assert choice["decision_source"] == "llm" and choice["eligible"] == [
        "DIAGNOSE",
        "REFINE_RETRIEVAL",
    ]
    assert choice["proposed"] == choice["accepted"] == "REFINE_RETRIEVAL"
    assert choice["reason_code"] == "RETRIEVAL_WEAK" and choice["input_tokens"] == 120
    assert [d["decision_source"] for d in decisions(run)].count("llm") == 1  # the rest are forced
    assert run["agentic"]["orchestration_key"] == KEY_KNOWLEDGE
    # the chosen worker really ran: a rewrite call and exactly one retry with the first pass's filters
    assert len(transport.requests_for("knowledge_rewrite")) == 1 and len(spy.retries) == 1
    assert run["agentic"]["knowledge"]["retry_performed"] is True and run["knowledge_citations"]
    assert run["status"] == "COMPLETED_AWAITING_REVIEW" and run["verification"]["passed"] is True
    assert_tool_surface(transport)


def test_the_model_may_decline_the_optional_worker(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = run_supervised(
        workflow_db_url,
        monkeypatch,
        supervisor=route("DIAGNOSE", "RETRIEVAL_SUFFICIENT"),
        retrieval="empty_first",
        knowledge_agent_enabled=True,
    )
    assert accepted(run) == PATH and decisions(run)[3]["decision_source"] == "llm"
    assert transport.requests_for("knowledge_rewrite") == [] and spy.retries == []
    assert run["knowledge_citations"] == []  # nothing was retried, so nothing was retrieved
    assert run["verification"] is not None and run["fallback_used"] is False


def test_a_healthy_retrieval_has_no_choice_even_with_the_knowledge_agent_on(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, transport = run_supervised(workflow_db_url, monkeypatch, knowledge_agent_enabled=True)
    assert supervisor_requests(transport) == [] and accepted(run) == PATH
    assert all(d["decision_source"] == "policy_forced" for d in decisions(run))


def test_with_the_knowledge_agent_off_a_weak_retrieval_is_not_a_choice(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, transport = run_supervised(workflow_db_url, monkeypatch, retrieval="empty_first")
    assert supervisor_requests(transport) == [] and accepted(run) == PATH


# -- failures and bad proposals fall back to the deterministic default -------------------------------------------
FAILURES = [
    ("provider error", error_response(500), "SUPERVISOR_LLM_FAILED:LLMProviderUnavailable", None),
    ("not json", chat_completion("this is not json"), "SUPERVISOR_LLM_FAILED:InvalidAgentOutput", "MALFORMED"),
    (
        "off-list worker",
        route("VERIFY"),  # valid JSON, valid vocabulary, but not in this call's enum
        "SUPERVISOR_LLM_FAILED:InvalidAgentOutput",
        "MALFORMED",
    ),
    (
        "outside the vocabulary",
        route("FINALIZE"),
        "SUPERVISOR_LLM_FAILED:InvalidAgentOutput",
        "MALFORMED",
    ),
    (
        "extra authority fields",
        chat_completion(
            {"next_worker": "REFINE_RETRIEVAL", "reason_code": "RETRIEVAL_WEAK", "concise_reason": "x",
             "tenant_id": "tenant_orbit", "approve": True}
        ),
        "SUPERVISOR_LLM_FAILED:InvalidAgentOutput",
        "MALFORMED",
    ),
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "reply", "event", "rejection"), FAILURES, ids=[f[0] for f in FAILURES]
)
def test_a_failed_or_invalid_reply_takes_the_default_and_the_run_still_completes(
    workflow_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    reply: Any,
    event: str,
    rejection: str | None,
) -> None:
    run, spy, transport = run_supervised(
        workflow_db_url,
        monkeypatch,
        supervisor=reply,
        rewrite=REWRITE_OK,
        retrieval="empty_first",
        knowledge_agent_enabled=True,
    )
    choice = decisions(run)[3]
    # the fallback is what the deterministic graph does: run the refine step
    assert (
        choice["accepted"] == "REFINE_RETRIEVAL" and choice["decision_source"] == "policy_default"
    )
    assert choice["rejection_code"] == rejection and choice["eligible"] == [
        "DIAGNOSE",
        "REFINE_RETRIEVAL",
    ]
    assert accepted(run) == REFINE_PATH
    assert len(spy.retries) == 1 and len(transport.requests_for("knowledge_rewrite")) == 1
    events = run["agentic"]["fallback_events"]
    assert [e["component"] for e in events] == ["supervisor"] and events[0]["reason_code"] == event
    assert run["agentic"]["fallback_used"] is True and run["fallback_used"] is True
    assert run["status"] in ("COMPLETED_AWAITING_REVIEW", "COMPLETED_NEEDS_ESCALATION")
    assert run["verification"] is not None  # verification still ran
    assert len(supervisor_requests(transport)) == 1  # one provider attempt per decision


def test_an_invalid_reply_is_never_repaired_with_a_second_supervisor_request(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, transport = run_supervised(
        workflow_db_url,
        monkeypatch,
        supervisor=chat_completion("nope"),
        rewrite=REWRITE_OK,
        retrieval="empty_first",
        knowledge_agent_enabled=True,
    )
    assert (
        len(supervisor_requests(transport)) == 1
    )  # the configured repairs apply to other agents only


# -- budgets -----------------------------------------------------------------------------------------------------------------
def test_when_the_optional_worker_does_not_fit_the_budget_it_is_not_offered_and_no_call_is_made(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Classification is made to use 4,500 tokens; with a 5,000-token run budget a 1,200-token retry no
    longer fits, so the choice disappears: zero routing calls, and every mandatory worker still runs."""
    heavy = chat_completion(
        {
            "issue_category": "AUTHENTICATION",
            "integration_key": "crm_sync",
            "search_queries": [],
            "required_context": ["connector_status", "sync_events", "application_logs"],
            "ambiguity_flags": [],
        },
        prompt_tokens=4000,
        completion_tokens=500,
    )
    spy_mode = "empty_first"
    from tests.support.knowledge_spy import Spy
    from tests.support.workflow_helpers import routes_for

    spy = Spy(spy_mode)
    spy.install(monkeypatch)
    transport = RoutedTransport(
        routes_for("NS-1001", classification=heavy, supervisor=route("REFINE_RETRIEVAL"))
    )
    from tests.support.workflow_helpers import make_client

    client = make_client(
        workflow_db_url,
        transport,
        orchestration_mode="supervisor",
        knowledge_agent_enabled=True,
        run_token_budget=5_000,
    )
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert supervisor_requests(transport) == [] and spy.retries == []
    assert accepted(run) == PATH and decisions(run)[3]["decision_source"] == "policy_forced"
    assert run["status"] in ("COMPLETED_AWAITING_REVIEW", "COMPLETED_NEEDS_ESCALATION")
    assert run["verification"] is not None and run["agentic"]["run_token_budget"] == 5_000


def test_a_step_cap_at_the_minimum_still_completes_the_mandatory_path(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, transport = run_supervised(
        workflow_db_url, monkeypatch, supervisor=route("REFINE_RETRIEVAL"), rewrite=REWRITE_OK,
        retrieval="empty_first", knowledge_agent_enabled=True, max_worker_steps=8,
    )  # fmt: skip
    assert run["status"] == "COMPLETED_AWAITING_REVIEW" and run["verification"] is not None
    assert len(supervisor_requests(transport)) == 1  # 3 steps taken < 8: the choice still exists


def test_a_zero_decision_budget_never_asks_the_model(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = run_supervised(
        workflow_db_url, monkeypatch, supervisor=route("REFINE_RETRIEVAL"), rewrite=REWRITE_OK,
        retrieval="empty_first", knowledge_agent_enabled=True, supervisor_max_decisions=0,
    )  # fmt: skip
    assert supervisor_requests(transport) == [] and len(spy.retries) == 1
    choice = decisions(run)[3]
    assert (
        choice["decision_source"] == "policy_default" and choice["reason_code"] == "MAX_DECISIONS"
    )
    assert run["agentic"]["fallback_events"][0]["reason_code"] == "SUPERVISOR_SKIPPED:MAX_DECISIONS"
    assert accepted(run) == REFINE_PATH  # switched off means: exactly the deterministic path


def test_the_supervisor_calls_count_in_the_runs_token_usage(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, _, _ = run_supervised(
        workflow_db_url, monkeypatch, supervisor=route("DIAGNOSE"), retrieval="empty_first",
        knowledge_agent_enabled=True, mode="deterministic",
    )  # fmt: skip
    run, _, _ = run_supervised(
        workflow_db_url, monkeypatch, supervisor=route("DIAGNOSE"), retrieval="empty_first",
        knowledge_agent_enabled=True,
    )  # fmt: skip
    llm, base_llm = run["diagnostics"]["llm"], base["diagnostics"]["llm"]
    assert llm["calls"] == base_llm["calls"] + 1  # one routing call, deterministic mode makes none
    assert llm["input_tokens"] == base_llm["input_tokens"] + 120
    assert run["agentic"]["run_tokens_used"] == llm["input_tokens"] + llm["output_tokens"]


# -- the finalisation invariant, end to end --------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["deterministic", "supervisor"])
def test_a_run_whose_verification_is_skipped_fails_and_proposes_nothing(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from app.agents.nodes import verify

    monkeypatch.setattr(verify, "make_node", lambda deps: lambda state: {})  # verification omitted
    run, _, _ = run_supervised(workflow_db_url, monkeypatch, "NS-1002", mode=mode)
    assert run["status"] == "FAILED_FINAL" and run["error"]["code"] == "INTERNAL_ERROR"
    assert any(e["message"].startswith("VERIFICATION_SKIPPED") for e in run["errors"])
    assert run["verification"] is None and run["escalation"]["required"] is True
    assert run["proposed_actions"] == []  # no action can be proposed from an unverified run
    engine = create_engine(workflow_db_url)
    try:
        with engine.connect() as conn:
            n = conn.execute(
                text("SELECT count(*) FROM proposed_actions WHERE analysis_run_id = :r"),
                {"r": run["run_id"]},
            ).scalar_one()
    finally:
        engine.dispose()
    assert n == 0


# -- the recursion limit and termination ---------------------------------------------------------------------------
def test_the_recursion_limit_comes_from_the_step_cap_and_covers_the_longest_run() -> None:
    assert recursion_limit(12) == 44
    longest_dispatches = 8  # TRIAGE EVIDENCE RETRIEVE REFINE DIAGNOSE RESOLVE VERIFY + FINISH
    assert 2 * longest_dispatches + 1 < recursion_limit(8)  # even the smallest cap has headroom


def test_a_hostile_model_that_always_names_a_finished_worker_cannot_loop_or_skip_anything(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for hostile in ("TRIAGE", "FINISH", "VERIFY"):
        run, _, transport = run_supervised(
            workflow_db_url, monkeypatch, supervisor=route(hostile), rewrite=REWRITE_OK,
            retrieval="empty_first", knowledge_agent_enabled=True,
        )  # fmt: skip
        assert accepted(run) == REFINE_PATH, hostile  # always the default; nothing repeated
        assert run["verification"] is not None and run["status"].startswith("COMPLETED")
        assert len(supervisor_requests(transport)) == 1


# -- cache and key --------------------------------------------------------------------------------------------------------
def test_the_supervisor_flag_changes_only_the_mode_position_of_the_key(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = run_supervised(workflow_db_url, monkeypatch)
    assert run["agentic"]["orchestration_key"] == "supervisor|ev0|kn0|cr0|v1"
    both, _, _ = run_supervised(
        workflow_db_url, monkeypatch, knowledge_agent_enabled=True, supervisor=route("DIAGNOSE")
    )
    assert both["agentic"]["orchestration_key"] == "supervisor|ev0|kn1|cr0|v1"


def test_supervisor_client_default_is_deterministic(workflow_db_url: str) -> None:
    client, _ = supervised_client(workflow_db_url, "NS-1001", mode="deterministic")
    assert client.app.state.analysis_deps.settings.orchestration_mode == "deterministic"
    assert GOOD  # the shared scripted rewrite is importable from the helper module
