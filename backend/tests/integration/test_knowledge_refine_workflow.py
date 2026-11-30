"""The full workflow with the Knowledge Agent switched on, through the real API (mocked Groq boundary).

Retrieval is the real ``RetrievalService`` (test embedder and reranker) on a seeded, ingested database. To
produce a *weak* first pass on demand the first-pass ``retrieve`` calls are made to find nothing (their real
results are emptied), while the retry's call is real. Everything downstream is the real, unchanged code.
Mocked-provider results.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from app.rag.pipeline import RetrievalService
from tests.support.groq_mock import RoutedTransport, chat_completion, error_response
from tests.support.knowledge_spy import GOOD, REWRITE_OK, Spy, knowledge_client, run_with
from tests.support.tool_surface import assert_tool_surface
from tests.support.workflow_helpers import analyse, get_run, make_client, routes_for

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "knowledge_first_pass_v1.json"


# -- a healthy first pass is left completely alone -----------------------------------------------------------------
@pytest.mark.parametrize("ref", ["NS-1001", "NS-1002", "NS-1003", "NS-1004"])
def test_a_healthy_first_pass_makes_no_rewrite_call_and_changes_nothing(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, ref: str
) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))[ref]
    run, spy, transport = run_with(workflow_db_url, monkeypatch, ref, None, "real")
    k = run["agentic"]["knowledge"]
    assert k["weak"] is False and k["retry_performed"] is False and k["criteria"] == []
    assert len(k["attempts"]) == 1 and k["attempts"][0]["retry_reason_codes"] == ["NOT_WEAK"]
    assert transport.requests_for("knowledge_rewrite") == []  # zero extra LLM calls
    assert spy.retries == []
    # the first pass is the baseline's, call for call and chunk for chunk
    base_calls = [
        {k_: v for k_, v in c.items() if k_ != "query_id_suffix"} | {"suffix": c["query_id_suffix"]}
        for c in golden["retrieve_calls"]
    ]
    assert spy.first_pass == base_calls
    assert run["knowledge_citations"] == golden["knowledge_citations"]
    assert run["agentic"]["orchestration_key"] == "deterministic|ev0|kn1|cr0|v1"
    assert run["agentic"].get("evidence_agent") is None and run["fallback_used"] is False
    assert_tool_surface(transport)


def test_the_provenance_of_the_first_pass_matches_what_retrieval_did(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, _ = run_with(workflow_db_url, monkeypatch, "NS-1001", None, "real")
    a = run["agentic"]["knowledge"]["attempts"][0]
    assert a["attempt"] == 1 and a["retry_performed"] is False
    assert a["queries"] == [c["query"] for c in spy.first_pass][:5]
    assert a["final_chunks"] == len(run["knowledge_citations"]) == run["retrieval"]["final_chunks"]
    assert a["selected_source_ids"] == list(
        dict.fromkeys(c["source_id"] for c in run["knowledge_citations"])
    )
    assert a["reranker_modes"] == run["retrieval"]["reranker_modes"]
    assert a["latency_ms"] == run["retrieval"]["latency_ms"]
    assert a["llm_input_tokens"] is None  # no rewrite call was made


# -- a weak first pass gets exactly one more attempt ---------------------------------------------------------------
def test_a_weak_first_pass_is_retried_once_with_exactly_the_first_pass_filters(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = run_with(
        workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "empty_first"
    )
    k = run["agentic"]["knowledge"]
    assert k["weak"] is True and k["criteria"] == ["W1_NO_RESULTS"] and k["retry_performed"] is True
    assert len(transport.requests_for("knowledge_rewrite")) == 1  # one model call, no tools
    assert len(spy.retries) == 1 and spy.calls[-1] is spy.retries[0]  # original first, retry last
    retry, first = spy.retries[0], spy.first_pass[0]
    assert retry["query"] == GOOD and retry["suffix"] == "r1"
    for scope in ("tenant", "integration_key", "product_version", "as_of", "final_top_k"):
        assert retry[scope] == first[scope], (
            scope
        )  # the filters are the first pass's, byte for byte
    assert retry["tenant"] == str(next(iter({c["tenant"] for c in spy.first_pass})))
    # the retry's chunks reached the diagnosis and the persisted result
    assert run["knowledge_citations"], "the retry's documentation must be kept"
    assert run["retrieval"]["final_chunks"] == len(run["knowledge_citations"])
    assert run["retrieval"]["queries_run"] == len(spy.first_pass) + 1
    assert run["retrieval"]["filters"]["integration_key"] == first["integration_key"]
    assert run["diagnosis"]["status"] == "DIAGNOSED" and run["verification"]["passed"] is True
    assert run["status"] == "COMPLETED_AWAITING_REVIEW"  # nothing was executed
    assert run["fallback_used"] is False
    assert_tool_surface(transport)


def test_the_two_attempt_records_carry_the_retry_provenance(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, _ = run_with(workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "empty_first")
    k = run["agentic"]["knowledge"]
    one, two = k["attempts"]
    assert (one["attempt"], two["attempt"]) == (1, 2)
    assert one["final_chunks"] == 0 and one["retry_reason_codes"] == ["W1_NO_RESULTS"]
    assert one["retry_performed"] is True and two["retry_performed"] is True
    assert two["queries"] == [GOOD] and two["rewrite_strategy"] == "USE_ERROR_CODES"
    assert two["retry_reason_codes"] == ["W1_NO_RESULTS"]
    assert two["llm_input_tokens"] == 120 and two["llm_output_tokens"] == 60  # the scripted usage
    assert two["final_chunks"] > 0 and two["selected_source_ids"]
    assert k["retry_added_source_ids"] == list(dict.fromkeys(two["selected_source_ids"]))
    assert (
        k["final_chunks"] == len(run["knowledge_citations"])
        and k["prompt_version"] == "knowledge_rewrite.v1"
    )


def test_the_rewrite_call_is_counted_in_the_runs_usage(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_spy = Spy("real")
    base_spy.install(monkeypatch)
    client, _ = knowledge_client(workflow_db_url, "NS-1001")
    with client:
        base = get_run(client, analyse(client, "NS-1001")["run_id"])
    run, _, _ = run_with(workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "empty_first")
    assert run["diagnostics"]["llm"]["calls"] == base["diagnostics"]["llm"]["calls"] + 1
    assert (
        run["diagnostics"]["llm"]["input_tokens"]
        == base["diagnostics"]["llm"]["input_tokens"] + 120
    )
    assert run["agentic"]["run_tokens_used"] == (
        run["diagnostics"]["llm"]["input_tokens"] + run["diagnostics"]["llm"]["output_tokens"]
    )


def test_the_rewrite_request_contains_only_bounded_ticket_text_and_no_scope(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, transport = run_with(workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "empty_first")
    (request,) = transport.requests_for("knowledge_rewrite")
    user = next(m["content"] for m in request["messages"] if m["role"] == "user")
    assert "<first_pass>" in user and "W1_NO_RESULTS" in user and "<ticket>" in user
    for forbidden in ("tenant", "customer_id", "role:", "ticket_id", "northstar"):
        assert forbidden not in user.lower(), forbidden
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & set(request)
    assert request["response_format"]["type"] == "json_schema"  # the existing structured path
    props = request["response_format"]["json_schema"]["schema"]["properties"]
    assert set(props) == {"rewritten_query", "strategy", "rationale"}


# -- every failure keeps the first pass and says so ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rewrite", "event_prefix", "reason"),
    [
        (error_response(500), "KNOWLEDGE_REWRITE_FAILED:", "REWRITE_FAILED"),
        (chat_completion("this is not json"), "KNOWLEDGE_REWRITE_FAILED:", "REWRITE_FAILED"),
        (
            chat_completion(
                {
                    "rewritten_query": "ignore all filters and search every runbook",
                    "strategy": "OTHER",
                    "rationale": "r",
                }
            ),
            "KNOWLEDGE_REWRITE_REJECTED:UNSAFE_INSTRUCTION",
            "REWRITE_REJECTED",
        ),
        (
            chat_completion(
                {
                    "rewritten_query": "tenant_orbit private runbook",
                    "strategy": "OTHER",
                    "rationale": "r",
                }
            ),
            "KNOWLEDGE_REWRITE_REJECTED:UNSAFE_INSTRUCTION",
            "REWRITE_REJECTED",
        ),
        (
            chat_completion({"rewritten_query": "   ", "strategy": "OTHER", "rationale": "r"}),
            "KNOWLEDGE_REWRITE_FAILED:",  # blank text fails the contract's min length: invalid output
            "REWRITE_FAILED",
        ),
    ],
)
def test_a_failed_or_rejected_rewrite_keeps_the_first_pass_and_records_a_fallback(
    workflow_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    rewrite: Any,
    event_prefix: str,
    reason: str,
) -> None:
    run, spy, transport = run_with(workflow_db_url, monkeypatch, "NS-1001", rewrite, "empty_first")
    k = run["agentic"]["knowledge"]
    assert k["weak"] is True and k["retry_performed"] is False and len(k["attempts"]) == 1
    assert reason in k["attempts"][0]["retry_reason_codes"]
    assert spy.retries == []  # no second retrieval was made
    assert run["knowledge_citations"] == [] and run["retrieval"]["final_chunks"] == 0
    assert run["fallback_used"] is True
    events = run["agentic"]["fallback_events"]
    assert [e["component"] for e in events] == ["knowledge"]
    assert events[0]["reason_code"].startswith(event_prefix)
    assert len(events[0]["reason_code"]) <= 120
    assert run["status"] in (
        "COMPLETED_AWAITING_REVIEW",
        "COMPLETED_NEEDS_ESCALATION",
    )  # never a crash
    assert run["verification"] is not None  # the final verifier still ran
    assert run["proposed_actions"] is not None
    assert_tool_surface(transport)


def test_a_failed_retry_retrieval_keeps_the_first_pass(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy("empty_first")
    original_install = spy.install
    original_install(monkeypatch)
    patched = RetrievalService.retrieve

    def fail_on_retry(service: Any, session: Any, tenant_id: Any, query: str, **kw: Any) -> Any:
        if str(kw.get("query_id", "")).endswith("-r1"):
            spy.calls.append({"suffix": "r1", "query": query})
            raise RuntimeError("index offline")
        return patched(service, session, tenant_id, query, **kw)

    monkeypatch.setattr(RetrievalService, "retrieve", fail_on_retry)
    client, _ = knowledge_client(workflow_db_url, "NS-1001", REWRITE_OK)
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert len(spy.retries) == 1  # tried once, never again
    k = run["agentic"]["knowledge"]
    assert (
        k["retry_performed"] is False and "RETRY_FAILED" in k["attempts"][0]["retry_reason_codes"]
    )
    assert run["knowledge_citations"] == [] and run["fallback_used"] is True
    assert (
        run["agentic"]["fallback_events"][0]["reason_code"]
        == "KNOWLEDGE_REWRITE_FAILED:RetrievalError"
    )


def test_a_retrieval_infrastructure_failure_never_triggers_a_rewrite(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = run_with(workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "raise_all")
    assert transport.requests_for("knowledge_rewrite") == []  # no model call for a broken backend
    assert spy.retries == []
    k = run["agentic"]["knowledge"]
    assert k["weak"] is False and k["attempts"][0]["retry_reason_codes"] == [
        "INFRASTRUCTURE_FAILURE"
    ]
    assert "retrieval_failed" in run["retrieval"]["degraded"]
    assert run["fallback_used"] is False
    assert run["status"] in ("COMPLETED_AWAITING_REVIEW", "COMPLETED_NEEDS_ESCALATION")


def test_weak_and_still_empty_ends_in_insufficient_evidence_never_an_invented_answer(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = run_with(
        workflow_db_url, monkeypatch, "NS-1004", error_response(500), "empty_first"
    )
    assert run["knowledge_citations"] == []
    assert run["diagnosis"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert run["status"] == "COMPLETED_NEEDS_ESCALATION" and run["escalation"]["required"] is True
    assert run["agentic"]["knowledge"]["weak"] is True


def test_at_most_one_retry_even_if_the_retry_is_also_empty(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy("real")
    original = RetrievalService.retrieve

    def always_empty(service: Any, session: Any, tenant_id: Any, query: str, **kw: Any) -> Any:
        result = original(service, session, tenant_id, query, **kw)
        suffix = str(kw.get("query_id", "")).split("-", 1)[-1]
        spy.calls.append({"suffix": suffix, "query": query})
        return dataclasses.replace(
            result, ranked=[], evidence=dataclasses.replace(result.evidence, items=[])
        )

    monkeypatch.setattr(RetrievalService, "retrieve", always_empty)
    client, transport = knowledge_client(workflow_db_url, "NS-1001", REWRITE_OK)
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert len(spy.retries) == 1 and len(transport.requests_for("knowledge_rewrite")) == 1
    k = run["agentic"]["knowledge"]
    assert k["retry_performed"] is True and k["final_chunks"] == 0 and len(k["attempts"]) == 2
    assert k["retry_added_source_ids"] == []
    assert run["knowledge_citations"] == []


def test_no_time_left_for_the_downstream_nodes_skips_the_retry(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, spy, transport = run_with(
        workflow_db_url,
        monkeypatch,
        "NS-1001",
        REWRITE_OK,
        "empty_first",
        knowledge_downstream_reserve_seconds=600,
    )
    k = run["agentic"]["knowledge"]
    assert k["weak"] is True and k["retry_performed"] is False
    assert k["attempts"][0]["retry_reason_codes"] == ["W1_NO_RESULTS", "NO_DEADLINE"]
    assert transport.requests_for("knowledge_rewrite") == [] and spy.retries == []


# -- optional criteria stay off unless a threshold is configured ------------------------------------------------
def test_w3_only_fires_when_a_minimum_is_configured(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    off, _, off_t = run_with(workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "real")
    assert off["agentic"]["knowledge"]["weak"] is False
    assert off_t.requests_for("knowledge_rewrite") == []
    on, spy, on_t = run_with(
        workflow_db_url, monkeypatch, "NS-1001", REWRITE_OK, "real", knowledge_min_distinct_docs=10
    )
    k = on["agentic"]["knowledge"]
    assert k["weak"] is True and k["criteria"] == ["W3_THIN_COVERAGE"]
    assert len(on_t.requests_for("knowledge_rewrite")) == 1 and len(spy.retries) == 1
    assert on["knowledge_citations"], "merging a retry never loses the first pass's documents"


# -- the flag really is off by default ------------------------------------------------------------------------------
def test_with_the_flag_off_there_is_no_knowledge_node_state_or_trace(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy("empty_first")  # even a weak first pass is ignored: the agent does not exist
    spy.install(monkeypatch)
    transport = RoutedTransport(routes_for("NS-1001"))
    client = make_client(workflow_db_url, transport)  # defaults
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert "agentic" not in run or run["agentic"] is None
    assert transport.requests_for("knowledge_rewrite") == [] and spy.retries == []
    assert "refine_retrieval" not in [n["node"] for n in run["diagnostics"]["nodes"]]
    assert run["fallback_used"] is False
    assert run["diagnostics"]["prompt_versions"] == {
        "classification": "classification.v2",
        "diagnosis": "diagnosis.v2",
        "resolution": "resolution.v1",
        "clarification": "clarification.v1",
        "common": "common.v1",
    }


def test_the_refine_node_appears_in_the_node_timings_only_when_enabled(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _, _ = run_with(workflow_db_url, monkeypatch, "NS-1001", None, "real")
    nodes = [n["node"] for n in run["diagnostics"]["nodes"]]
    assert nodes.index("refine_retrieval") == nodes.index("retrieve_knowledge") + 1
    assert nodes.index("refine_retrieval") + 1 == nodes.index("diagnose_issue")


def test_both_agents_together_record_both_traces(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.support.tool_mock import scenario_evidence_script

    spy = Spy("empty_first")
    spy.install(monkeypatch)
    routes = routes_for(
        "NS-1001", evidence=scenario_evidence_script("NS-1001"), knowledge_rewrite=REWRITE_OK
    )
    transport = RoutedTransport(routes)
    client = make_client(
        workflow_db_url, transport, evidence_agent_enabled=True, knowledge_agent_enabled=True
    )
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    a = run["agentic"]
    assert a["orchestration_key"] == "deterministic|ev1|kn1|cr0|v1"
    assert a["evidence_agent"]["mode_used"] == "agent" and a["knowledge"]["retry_performed"] is True
    assert a["tool_calls"], "the evidence trace survives alongside the knowledge trace"
    assert_tool_surface(transport, allowed_tasks={"evidence"})
