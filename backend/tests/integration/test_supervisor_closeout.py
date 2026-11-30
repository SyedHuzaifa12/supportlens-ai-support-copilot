"""Phase 3 close-out, end to end on the mocked boundary (no live Groq request is made).

1. **Fallback equivalence.** Under one configuration (Knowledge Agent on, weak first retrieval, refinement
   affordable) every way the supervisor can fail, be rejected or be switched off ends exactly where the
   deterministic graph ends: it runs ``refine_retrieval`` and then diagnoses.
2. **Request accounting.** A supervisor decision is one provider request. A failure, an invalid reply or an
   HTTP 429 is never repeated, and its tokens are in the run's usage.
3. **Observability.** The weak-retrieval assessment and the routing decision are persisted even when
   ``DIAGNOSE`` is chosen and refinement is skipped, with no extra model call.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.support.groq_mock import RoutedTransport, chat_completion, error_response
from tests.support.supervisor_runs import REWRITE_OK, core, route, run_supervised

WEAK = {"retrieval": "empty_first", "knowledge_agent_enabled": True}
REFINE_PATH = [
    "TRIAGE", "EVIDENCE", "RETRIEVE", "REFINE_RETRIEVAL", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"
]  # fmt: skip
# the deterministic graph's node order for the same run (the supervise node is not part of it)
DETERMINISTIC_NODES = [
    "validate_and_classify", "fetch_customer_context", "retrieve_knowledge", "refine_retrieval",
    "diagnose_issue", "draft_resolution", "verify_evidence_references",
]  # fmt: skip


def nodes(run: dict[str, Any], *, without_supervise: bool = True) -> list[str]:
    return [
        n["node"]
        for n in run["diagnostics"]["nodes"]
        if not (without_supervise and n["node"] == "supervise")
    ]


def conclusions(run: dict[str, Any]) -> dict[str, Any]:
    """What the run concluded, without the provider-usage fields a supervisor call legitimately adds."""
    out = core(run)
    for key in ("llm_calls", "input_tokens", "output_tokens"):
        out.pop(key)
    return out


def knowledge_view(run: dict[str, Any]) -> dict[str, Any]:
    k = run["agentic"]["knowledge"]
    return {
        "weak": k["weak"],
        "criteria": k["criteria"],
        "retry_performed": k["retry_performed"],
        "final_chunks": k["final_chunks"],
        "added": k["retry_added_source_ids"],
        "attempts": [
            {
                f: a[f]
                for f in (
                    "attempt",
                    "queries",
                    "rewrite_strategy",
                    "selected_source_ids",
                    "final_chunks",
                )
            }
            for a in k["attempts"]
        ],
    }


def deterministic(db: str, mp: pytest.MonkeyPatch, **extra: Any) -> Any:
    return run_supervised(
        db, mp, supervisor=None, rewrite=REWRITE_OK, mode="deterministic", **{**WEAK, **extra}
    )


def supervised(db: str, mp: pytest.MonkeyPatch, reply: Any, **extra: Any) -> Any:
    return run_supervised(db, mp, supervisor=reply, rewrite=REWRITE_OK, **{**WEAK, **extra})


# -- 1. fallback equivalence --------------------------------------------------------------------------------
def test_the_deterministic_graph_runs_the_refine_step_right_after_a_weak_retrieval(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = deterministic(workflow_db_url, monkeypatch)
    assert nodes(run) == DETERMINISTIC_NODES  # retrieve -> refine -> diagnose, always
    assert len(spy.retries) == 1 and len(transport.requests_for("knowledge_rewrite")) == 1
    assert run["agentic"]["knowledge"]["retry_performed"] is True


FALLBACKS = [
    ("provider error", error_response(500), {}),
    ("HTTP 429", error_response(429), {}),
    ("request rejected", error_response(401), {}),
    ("not JSON", chat_completion("nope"), {}),
    ("worker outside this call's enum", route("VERIFY"), {}),
    ("worker outside the vocabulary", route("FINALIZE"), {}),
    (
        "forged authority fields",
        chat_completion(
            {"next_worker": "DIAGNOSE", "reason_code": "RETRIEVAL_WEAK", "concise_reason": "x",
             "tenant_id": "tenant_orbit", "approve": True}
        ),
        {},
    ),
    ("already-run worker proposed", route("TRIAGE"), {}),
    ("supervisor decisions disabled by setting", route("DIAGNOSE"), {"supervisor_max_decisions": 0}),
]  # fmt: skip


@pytest.mark.parametrize(("name", "reply", "extra"), FALLBACKS, ids=[f[0] for f in FALLBACKS])
def test_every_supervisor_failure_rejection_or_shutdown_ends_where_deterministic_mode_ends(
    workflow_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    reply: Any,
    extra: dict[str, Any],
) -> None:
    det, det_spy, det_t = deterministic(workflow_db_url, monkeypatch)
    sup, sup_spy, sup_t = supervised(workflow_db_url, monkeypatch, reply, **extra)
    assert nodes(sup) == nodes(det) == DETERMINISTIC_NODES  # the same workers in the same order
    assert [d["accepted"] for d in sup["agentic"]["supervisor_decisions"]] == REFINE_PATH
    assert sup_spy.calls == det_spy.calls  # the same searches: queries, filters, retry, order
    assert (
        len(sup_t.requests_for("knowledge_rewrite"))
        == len(det_t.requests_for("knowledge_rewrite"))
        == 1
    )
    assert conclusions(sup) == conclusions(
        det
    )  # diagnosis, citations, resolution, actions: identical
    assert knowledge_view(sup) == knowledge_view(det)
    expected_asks = 0 if extra else 1
    assert len(sup_t.requests_for("supervisor")) == expected_asks


def test_only_the_model_choosing_diagnose_skips_refinement_and_it_is_recorded_as_its_choice(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = supervised(
        workflow_db_url, monkeypatch, route("DIAGNOSE", "RETRIEVAL_SUFFICIENT")
    )
    assert nodes(run) == [n for n in DETERMINISTIC_NODES if n != "refine_retrieval"]
    assert spy.retries == [] and transport.requests_for("knowledge_rewrite") == []
    choice = run["agentic"]["supervisor_decisions"][3]
    assert (
        choice["decision_source"] == "llm"
        and choice["proposed"] == choice["accepted"] == "DIAGNOSE"
    )


def test_the_fallbacks_are_not_a_second_opinion_they_are_the_default_without_the_model(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = supervised(workflow_db_url, monkeypatch, error_response(500))
    choice = run["agentic"]["supervisor_decisions"][3]
    assert (
        choice["decision_source"] == "policy_default" and choice["accepted"] == "REFINE_RETRIEVAL"
    )
    assert choice["proposed"] is None  # nothing the model said influenced the outcome


def test_when_refinement_does_not_fit_the_budget_the_supervisor_degrades_visibly_unlike_deterministic_mode(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one deliberate difference (plan X8): the supervisor has a run budget, deterministic mode has none.
    It is never silent: refinement is not offered, no model is asked, and the skip is recorded."""
    heavy = chat_completion(
        {"issue_category": "AUTHENTICATION", "integration_key": "crm_sync", "search_queries": [],
         "required_context": [], "ambiguity_flags": []},
        prompt_tokens=4000, completion_tokens=500,
    )  # fmt: skip
    from tests.support.knowledge_spy import Spy
    from tests.support.workflow_helpers import analyse, get_run, make_client, routes_for

    Spy("empty_first").install(monkeypatch)
    transport = RoutedTransport(
        routes_for("NS-1001", classification=heavy, knowledge_rewrite=REWRITE_OK)
    )
    client = make_client(
        workflow_db_url, transport, orchestration_mode="supervisor", knowledge_agent_enabled=True,
        run_token_budget=5_000,
    )  # fmt: skip
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert (
        transport.requests_for("supervisor") == []
        and transport.requests_for("knowledge_rewrite") == []
    )
    k = run["agentic"]["knowledge"]
    assert k["weak"] is True and k["retry_performed"] is False
    assert k["attempts"][0]["retry_reason_codes"] == ["W1_NO_RESULTS", "REFINE_SKIPPED:OVER_BUDGET"]
    assert run["status"].startswith("COMPLETED") and run["verification"] is not None


# -- 2. one request per decision -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "reply",
    [
        error_response(500),
        error_response(429),
        error_response(401),
        chat_completion("nope"),
        route("VERIFY"),
    ],
    ids=["5xx", "429", "401", "not-json", "off-enum"],
)
def test_a_supervisor_decision_is_exactly_one_provider_request(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, reply: Any
) -> None:
    run, _, transport = supervised(workflow_db_url, monkeypatch, reply)
    assert len(transport.requests_for("supervisor")) == 1  # no retry, no repair, no re-send
    assert run["status"].startswith("COMPLETED") and run["verification"] is not None


def test_http_429_stops_the_supervisor_at_once_and_is_recorded(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, transport = supervised(workflow_db_url, monkeypatch, error_response(429))
    assert len(transport.requests_for("supervisor")) == 1
    choice = run["agentic"]["supervisor_decisions"][3]
    assert choice["reason_code"] == "RATE_LIMITED" and choice["decision_source"] == "policy_default"
    reasons = [e["reason_code"] for e in run["agentic"]["fallback_events"]]
    assert reasons == ["SUPERVISOR_LLM_FAILED:LLMProviderRateLimited", "SUPERVISOR_LLM_DISABLED"]
    # the rest of the run is unaffected: only the supervisor's own calls stopped
    assert run["status"].startswith("COMPLETED") and len(transport.requests_for("diagnosis")) >= 1


def test_the_tokens_of_a_failed_supervisor_attempt_are_in_the_runs_usage(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    det, _, _ = deterministic(workflow_db_url, monkeypatch)
    bad = chat_completion("nope", prompt_tokens=777, completion_tokens=33)
    run, _, _ = supervised(workflow_db_url, monkeypatch, bad)
    d, s = det["diagnostics"]["llm"], run["diagnostics"]["llm"]
    assert s["calls"] == d["calls"] + 1  # exactly one extra provider call: the failed decision
    assert (
        s["input_tokens"] == d["input_tokens"] + 777
        and s["output_tokens"] == d["output_tokens"] + 33
    )
    assert run["agentic"]["run_tokens_used"] == s["input_tokens"] + s["output_tokens"]
    choice = run["agentic"]["supervisor_decisions"][3]
    assert (choice["input_tokens"], choice["output_tokens"]) == (777, 33)


def test_a_successful_decision_costs_one_call_and_its_exact_tokens(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    det, _, _ = deterministic(workflow_db_url, monkeypatch)
    ok = chat_completion(
        {"next_worker": "REFINE_RETRIEVAL", "reason_code": "RETRIEVAL_WEAK", "concise_reason": "x"},
        prompt_tokens=612, completion_tokens=21,
    )  # fmt: skip
    run, _, _ = supervised(workflow_db_url, monkeypatch, ok)
    d, s = det["diagnostics"]["llm"], run["diagnostics"]["llm"]
    assert (s["calls"], s["input_tokens"], s["output_tokens"]) == (
        d["calls"] + 1, d["input_tokens"] + 612, d["output_tokens"] + 21,
    )  # fmt: skip
    assert conclusions(run) == conclusions(det)


# -- 3. observability ---------------------------------------------------------------------------------------------
def test_declining_refinement_persists_the_assessment_and_the_decision(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = supervised(
        workflow_db_url, monkeypatch, route("DIAGNOSE", "RETRIEVAL_SUFFICIENT")
    )
    k = run["agentic"]["knowledge"]
    assert (
        k["weak"] is True and k["criteria"] == ["W1_NO_RESULTS"] and k["retry_performed"] is False
    )
    assert k["attempts"][0]["retry_reason_codes"] == [
        "W1_NO_RESULTS",
        "REFINE_DECLINED_BY_SUPERVISOR",
    ]
    assert len(k["attempts"]) == 1 and k["final_chunks"] == 0
    choice = run["agentic"]["supervisor_decisions"][3]
    assert (
        choice["eligible"] == ["DIAGNOSE", "REFINE_RETRIEVAL"] and choice["proposed"] == "DIAGNOSE"
    )
    assert choice["reason_code"] == "RETRIEVAL_SUFFICIENT" and choice["rejection_code"] is None
    # recording it cost no model call: exactly the one routing request, and no rewrite
    assert len(transport.requests_for("supervisor")) == 1
    assert transport.requests_for("knowledge_rewrite") == [] and spy.retries == []


def test_a_healthy_retrieval_persists_not_weak_even_though_the_refine_node_never_runs(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, transport = run_supervised(workflow_db_url, monkeypatch, knowledge_agent_enabled=True)
    k = run["agentic"]["knowledge"]
    assert (
        k["weak"] is False
        and k["criteria"] == []
        and k["final_chunks"] == len(run["knowledge_citations"])
    )
    assert k["attempts"][0]["retry_reason_codes"] == ["NOT_WEAK"]
    assert "refine_retrieval" not in nodes(run)
    assert transport.requests_for("supervisor") == []  # forced steps: no routing call to record it


def test_the_deterministic_and_supervisor_records_agree_for_a_healthy_retrieval(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    det, _, _ = run_supervised(
        workflow_db_url, monkeypatch, knowledge_agent_enabled=True, mode="deterministic"
    )
    sup, _, _ = run_supervised(workflow_db_url, monkeypatch, knowledge_agent_enabled=True)
    assert knowledge_view(sup) == knowledge_view(det)
    assert det["agentic"]["knowledge"]["attempts"][0]["retry_reason_codes"] == ["NOT_WEAK"]
    assert sup["agentic"]["knowledge"]["attempts"][0]["retry_reason_codes"] == ["NOT_WEAK"]


def test_choosing_refinement_leaves_the_refine_nodes_own_record_intact(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = supervised(workflow_db_url, monkeypatch, route("REFINE_RETRIEVAL"))
    k = run["agentic"]["knowledge"]
    assert k["weak"] is True and k["retry_performed"] is True and len(k["attempts"]) == 2
    assert k["attempts"][0]["retry_reason_codes"] == ["W1_NO_RESULTS"]  # written by the refine node
    assert k["attempts"][1]["rewrite_strategy"] == "USE_ERROR_CODES"


def test_nothing_about_knowledge_is_recorded_when_the_knowledge_agent_is_off(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = run_supervised(workflow_db_url, monkeypatch, retrieval="empty_first")
    assert "knowledge" not in run["agentic"] or run["agentic"]["knowledge"] is None


# -- Phase 4 prerequisites: the two Phase 3 safeguards, end to end ------------------------------------------------
def test_with_a_fallback_provider_configured_a_supervisor_429_never_reaches_it(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.gemini_mock import gemini_completion
    from tests.support.groq_mock import ScriptedTransport

    gemini = ScriptedTransport(gemini_completion({"unused": True}))
    run, _, transport = run_supervised(
        workflow_db_url, monkeypatch, supervisor=error_response(429), rewrite=REWRITE_OK,
        fallback_transport=gemini, **WEAK,
    )  # fmt: skip
    assert gemini.requests == []  # not one request of the whole run went to the second provider
    assert len(transport.requests_for("supervisor")) == 1
    choice = run["agentic"]["supervisor_decisions"][3]
    assert choice["reason_code"] == "RATE_LIMITED" and choice["accepted"] == "REFINE_RETRIEVAL"
    assert run["status"].startswith("COMPLETED") and run["verification"] is not None
    assert run["diagnostics"]["llm"]["fallback_calls"] == 0  # and the run records no hand-over


def test_the_other_agents_still_hand_over_to_the_fallback_provider(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unchanged behaviour: a Groq 429 on the *classification* call is served by Gemini."""
    from tests.support.gemini_mock import gemini_completion
    from tests.support.groq_mock import ScriptedTransport
    from tests.support.knowledge_spy import Spy
    from tests.support.workflow_helpers import analyse, get_run, make_client, routes_for

    Spy("real").install(monkeypatch)
    classification = {
        "issue_category": "AUTHENTICATION", "integration_key": "crm_sync", "search_queries": [],
        "required_context": ["connector_status"], "ambiguity_flags": [],
    }  # fmt: skip
    transport = RoutedTransport(routes_for("NS-1001", classification=error_response(429)))
    gemini = ScriptedTransport(gemini_completion(classification))
    client = make_client(workflow_db_url, transport, fallback_transport=gemini)
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert len(gemini.requests) == 1  # classification was handed over, as before
    assert run["diagnostics"]["llm"]["fallback_calls"] == 1


def test_under_the_supervisor_the_rewrite_is_one_attempt_but_in_deterministic_mode_it_is_unchanged(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refine reserve is proven for ONE request, so under the supervisor an invalid rewrite is not
    repaired; deterministic mode keeps its configured repairs (no run budget exists there to protect)."""
    invalid = chat_completion("not json")
    _, _, det_t = deterministic(workflow_db_url, monkeypatch)  # a valid rewrite: control
    assert len(det_t.requests_for("knowledge_rewrite")) == 1
    from tests.support.workflow_helpers import MAX_ATTEMPTS

    _, _, det_bad = run_supervised(
        workflow_db_url, monkeypatch, rewrite=invalid, mode="deterministic", **WEAK
    )
    assert len(det_bad.requests_for("knowledge_rewrite")) == MAX_ATTEMPTS  # first try + the repairs
    _, _, sup_bad = run_supervised(
        workflow_db_url, monkeypatch, rewrite=invalid, supervisor=route("REFINE_RETRIEVAL"), **WEAK
    )
    assert len(sup_bad.requests_for("knowledge_rewrite")) == 1  # one attempt, no repair


def test_the_refine_worker_in_supervisor_mode_still_keeps_the_first_pass_when_its_one_attempt_fails(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, _ = run_supervised(
        workflow_db_url,
        monkeypatch,
        rewrite=error_response(500),
        supervisor=route("REFINE_RETRIEVAL"),
        **WEAK,
    )
    assert (
        spy.retries == [] and run["knowledge_citations"] == []
    )  # nothing retried, first pass kept
    assert run["status"].startswith("COMPLETED") and run["verification"] is not None
    assert run["agentic"]["fallback_events"][0]["reason_code"].startswith(
        "KNOWLEDGE_REWRITE_FAILED:"
    )
