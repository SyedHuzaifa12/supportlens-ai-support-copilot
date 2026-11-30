"""The four seeded scenarios through the full stack.

REAL: PostgreSQL + pgvector, the Day 1 repositories and customer-context service, the Day 2
RetrievalService (with the test embedding/reranker adapters), the LangGraph workflow, the real Groq
SDK. MOCKED: only the Groq HTTP responses (tests/support/scenario_llm.py). These are mocked-provider
results; the live-Groq results are produced separately by ``python -m app.evaluation.workflow``.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.schemas.analysis import AnalysisRunResponse
from tests.support.workflow_helpers import (
    analyse,
    db_scalar,
    get_run,
    routes_for,
    scenario_client,
)


def run_scenario(db_url: str, ref: str, **overrides: Any) -> tuple[dict[str, Any], Any]:
    client, transport = scenario_client(db_url, ref, **overrides)
    with client:
        started = analyse(client, ref)
        run = get_run(client, started["run_id"])
    return run, transport


def cited_ids(run: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    diagnosis = run["diagnosis"] or {}
    for h in diagnosis.get("hypotheses", []):
        ids |= set(h["evidence_ids"]) | set(h["contrary_evidence_ids"])
    for f in diagnosis.get("confirmed_facts", []):
        ids |= set(f["evidence_ids"])
    if run["resolution"]:
        ids |= set(run["resolution"]["cited_evidence_ids"])
    return ids


def available_ids(run: dict[str, Any]) -> set[str]:
    return {e["evidence_id"] for e in run["customer_evidence"]} | {
        c["evidence_id"] for c in run["knowledge_citations"]
    }


def sources(run: dict[str, Any]) -> list[str]:
    return [c["source_id"] for c in run["knowledge_citations"]]


# -- scenario 1: expired OAuth credential ----------------------------------------------------------------
def test_scenario_1_expired_oauth_credential(workflow_db_url: str) -> None:
    run, _ = run_scenario(workflow_db_url, "NS-1001")
    assert (
        run["status"] == "COMPLETED_AWAITING_REVIEW" and run["issue_category"] == "AUTHENTICATION"
    )
    assert run["classification"]["integration_key"] == "crm_sync"

    d = run["diagnosis"]
    assert d["status"] == "DIAGNOSED" and d["overall_confidence"] == "HIGH"
    assert "auth_expired" in d["confirmed_facts"][0]["statement"]
    customer = {e["evidence_id"]: e for e in run["customer_evidence"]}
    cited_customer = [i for i in cited_ids(run) if i in customer]
    texts = " ".join(customer[i]["excerpt"] for i in cited_customer)
    assert "auth_expired" in texts and "invalid_grant" in texts

    assert "KB-RUNBOOK-AUTH-001" in sources(
        run
    )  # the current reauthorisation runbook was retrieved
    assert any(i.startswith("kb:") for i in cited_ids(run))
    assert not (
        set(sources(run)) & {"KB-RELEASE-410", "KB-RUNBOOK-RATELIMIT-001", "KB-RELEASE-430"}
    )

    r = run["resolution"]
    assert "reauthoris" in r["resolution_summary"].lower() and r["proposed_action"] is None
    assert run["verification"]["passed"] is True and run["escalation"]["required"] is False


def test_scenario_1_a_model_that_proposes_a_retry_is_corrected_visibly(
    workflow_db_url: str,
) -> None:
    from tests.support.scenario_llm import auth_resolution

    run, _ = run_scenario(
        workflow_db_url, "NS-1001", resolution=auth_resolution(propose_retry=True)
    )
    assert run["resolution"]["proposed_action"] is None  # no retry while auth is expired
    adjustments = run["verification"]["policy_adjustments"]
    assert len(adjustments) == 1 and "schedule_sync_retry" in adjustments[0]
    assert "auth_expired" in adjustments[0] or "OAuth" in adjustments[0]
    assert run["verification"]["passed"] is True  # corrected by policy, and said so


# -- scenario 2: rate limit --------------------------------------------------------------------------------
def test_scenario_2_rate_limit(workflow_db_url: str) -> None:
    run, _ = run_scenario(workflow_db_url, "NS-1002")
    assert run["status"] == "COMPLETED_AWAITING_REVIEW" and run["issue_category"] == "RATE_LIMIT"
    d = run["diagnosis"]
    assert d["status"] == "DIAGNOSED"
    customer = {e["evidence_id"]: e["excerpt"] for e in run["customer_evidence"]}
    facts = " ".join(customer[i] for f in d["confirmed_facts"] for i in f["evidence_ids"])
    assert "http_429" in facts and "retry_after_seconds=900" in facts
    assert {"KB-RUNBOOK-RATELIMIT-002", "KB-KNOWN-ISSUE-0042"} & set(sources(run))
    assert not (set(sources(run)) & {"KB-RUNBOOK-RATELIMIT-001", "KB-RELEASE-410"})  # superseded
    assert run["context_summary"]["cooldown_ends_at"].startswith("2026-11-17T13:35")

    r = run["resolution"]
    assert "cooldown" in r["resolution_summary"].lower()
    action = r["proposed_action"]
    assert action is not None and action["action_type"] == "schedule_sync_retry"
    assert action["requires_human_approval"] is True  # a draft: nothing is executed
    params = action["parameters"]
    assert set(params) == {"customer_id", "integration_id", "reason"}


def test_scenario_2_retry_is_removed_while_the_cooldown_has_not_ended(workflow_db_url: str) -> None:
    from datetime import UTC, datetime

    from tests.support.groq_mock import RoutedTransport
    from tests.support.workflow_helpers import make_client

    transport = RoutedTransport(routes_for("NS-1002"))
    client = make_client(
        workflow_db_url, transport, clock=lambda: datetime(2026, 11, 17, 13, 30, tzinfo=UTC)
    )
    with client:
        run = get_run(client, analyse(client, "NS-1002")["run_id"])
    assert run["resolution"]["proposed_action"] is None
    assert any("cooldown" in a for a in run["verification"]["policy_adjustments"])


# -- scenario 3: field mapping -----------------------------------------------------------------------------
def test_scenario_3_field_mapping(workflow_db_url: str) -> None:
    run, _ = run_scenario(workflow_db_url, "NS-1003")
    assert run["status"] == "COMPLETED_AWAITING_REVIEW" and run["issue_category"] == "FIELD_MAPPING"
    d = run["diagnosis"]
    assert d["status"] == "DIAGNOSED" and "renewal_date" in d["summary"]
    customer = {e["evidence_id"]: e["excerpt"] for e in run["customer_evidence"]}
    cited_text = " ".join(customer[i] for i in cited_ids(run) if i in customer)
    assert "field_validation_failed" in cited_text and "renewal_date" in cited_text
    assert "KB-RUNBOOK-MAPPING-001" in sources(run)
    assert "KB-RELEASE-430" not in sources(run)  # planned locale-aware dates are not yet released
    assert any(i.startswith("kb:") for i in cited_ids(run))
    assert (
        run["resolution"]["troubleshooting_steps"] and run["resolution"]["proposed_action"] is None
    )


# -- scenario 4: insufficient evidence -----------------------------------------------------------------------
def test_scenario_4_insufficient_evidence_abstains_and_invents_nothing(
    workflow_db_url: str,
) -> None:
    run, transport = run_scenario(workflow_db_url, "NS-1004")
    assert run["status"] == "COMPLETED_NEEDS_ESCALATION"
    assert run["classification"]["issue_category"] == "UNKNOWN"
    assert run["classification"]["integration_key"] is None

    d = run["diagnosis"]
    assert d["status"] == "INSUFFICIENT_EVIDENCE" and d["overall_confidence"] == "LOW"
    assert d["hypotheses"] == [] and d["confirmed_facts"] == []
    assert d["missing_evidence"] and d["recommended_follow_up_questions"]

    # nothing about this customer's connector, events or logs was invented
    ctx = run["context_summary"]
    assert ctx["connector_status"] is None and ctx["sync_events_found"] == 0
    assert ctx["application_logs_found"] == 0
    assert {"connector_status", "sync_events", "application_logs"} <= set(ctx["missing_data"])
    kinds = {e["evidence_type"] for e in run["customer_evidence"]}
    assert (
        kinds <= {"TICKET", "CUSTOMER_RECORD"}
        and "SYNC_EVENT" not in kinds
        and "APP_LOG" not in kinds
    )

    r = run["resolution"]
    assert r["escalation_required"] is True and r["escalation_reason"]
    assert "?" in r["customer_reply_draft"]  # asks the customer useful questions
    assert r["proposed_action"]["action_type"] == "create_escalation"
    assert run["escalation"]["required"] is True

    # safe routing: the clarification drafter ran, the resolution drafter did not
    assert transport.calls.get("clarification") == 1 and "resolution" not in transport.calls


def test_scenario_4_a_model_that_diagnoses_without_records_is_repaired_then_abstains(
    workflow_db_url: str,
) -> None:
    """A confident DIAGNOSED with no customer records is rejected; the repair yields an abstention."""
    from tests.support.groq_mock import chat_completion
    from tests.support.scenario_llm import (
        _diagnosis,
        _hyp,
        evidence_in,
        insufficient_diagnosis,
        pick,
    )

    def overconfident_then_honest(body: dict[str, Any]) -> Any:
        if len(body["messages"]) <= 2:  # first attempt (system + user): confident and unsupported
            ticket = pick(evidence_in(body), prefix="TK")
            return chat_completion(
                _diagnosis(
                    "DIAGNOSED",
                    "The CRM connector credential has expired.",
                    [
                        _hyp(
                            "Expired credential",
                            "Guessing from the vague ticket text alone.",
                            ticket,
                        )
                    ],
                    [{"statement": "The connector is expired", "evidence_ids": ticket}],
                )
            )
        return insufficient_diagnosis(body)

    run, transport = run_scenario(workflow_db_url, "NS-1004", diagnosis=overconfident_then_honest)
    assert run["diagnosis"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert run["diagnostics"]["llm"]["repairs"] == 1
    feedback = transport.requests_for("diagnosis")[1]["messages"][-1]["content"]
    assert "no customer-specific records" in feedback or "confirmed_fact" in feedback


# -- properties common to all four ---------------------------------------------------------------------------
@pytest.mark.parametrize("ref", ["NS-1001", "NS-1002", "NS-1003", "NS-1004"])
def test_every_cited_id_exists_in_that_runs_evidence_registry(
    workflow_db_url: str, ref: str
) -> None:
    run, _ = run_scenario(workflow_db_url, ref)
    assert cited_ids(run) <= available_ids(run)
    assert all(
        i.startswith(
            ("ticket:", "customer:", "connector:", "sync_event:", "app_log:", "release:", "kb:")
        )
        for i in available_ids(run)
    )
    assert run["verification"]["passed"] is True and run["verification"]["issues"] == []


@pytest.mark.parametrize("ref", ["NS-1001", "NS-1002", "NS-1003", "NS-1004"])
def test_knowledge_citations_carry_day_2_scores_and_resolve_to_stored_chunks(
    workflow_db_url: str, ref: str
) -> None:
    run, _ = run_scenario(workflow_db_url, ref)
    assert run["knowledge_citations"], "documentation should be retrieved"
    for c in run["knowledge_citations"]:
        assert c["evidence_id"] == f"kb:{c['chunk_id']}"
        assert c["score_kind"] == "cross_encoder" and c["rerank_score"] is not None
        assert c["final_rank"] >= 1 and c["source_id"] and c["excerpt"]
        stored = db_scalar(
            workflow_db_url, "SELECT count(*) FROM document_chunks WHERE id = :i", i=c["chunk_id"]
        )
        assert stored == 1
    ranks = [c["final_rank"] for c in run["knowledge_citations"]]
    assert ranks == sorted(ranks) == list(range(1, len(ranks) + 1))
    r = run["retrieval"]
    # the ticket itself + (customer records -> an error-code query) + the model's planned queries;
    # NS-1004 has no records and the mocked classifier planned none, so only the ticket is searched
    assert r["queries_run"] >= (1 if ref == "NS-1004" else 3)
    assert r["final_chunks"] == len(run["knowledge_citations"])
    assert r["reranker_modes"] == ["cross_encoder"] and r["embedding_model"] == "fake-hash-embedder"


@pytest.mark.parametrize("ref", ["NS-1001", "NS-1002", "NS-1003", "NS-1004"])
def test_the_persisted_run_roundtrips_through_the_response_contract(
    workflow_db_url: str, ref: str
) -> None:
    run, _ = run_scenario(workflow_db_url, ref)
    parsed = AnalysisRunResponse.model_validate(run)
    assert parsed.status.startswith("COMPLETED") and parsed.diagnostics is not None
    d = parsed.diagnostics
    assert d.llm.calls == 3 and d.llm.input_tokens > 0 and d.model_name == "test-model-1"
    assert [n.node for n in d.nodes][:3] == [
        "validate_and_classify",
        "fetch_customer_context",
        "retrieve_knowledge",
    ]
    assert set(d.prompt_versions) >= {"classification", "diagnosis", "resolution", "clarification"}
    assert parsed.completed_at is not None and parsed.started_at is not None


@pytest.mark.parametrize("ref", ["NS-1001", "NS-1002", "NS-1003", "NS-1004"])
def test_analysis_executes_nothing_and_only_proposes_and_audits(
    workflow_db_url: str, ref: str
) -> None:
    """Day 4 contract (supersedes the Day 3 "writes no rows" rule): analysing a ticket may
    persist a *pending* proposal and its verification/proposal audit events, but never approves,
    executes or changes any customer record."""
    sync_before = db_scalar(workflow_db_url, "SELECT count(*) FROM sync_events")
    tickets_before = db_scalar(
        workflow_db_url, "SELECT count(*) FROM tickets WHERE status = 'escalated'"
    )
    run, _ = run_scenario(workflow_db_url, ref)
    assert db_scalar(workflow_db_url, "SELECT count(*) FROM sync_events") == sync_before
    assert (
        db_scalar(workflow_db_url, "SELECT count(*) FROM tickets WHERE status = 'escalated'")
        == tickets_before
    )
    decided = db_scalar(
        workflow_db_url,
        "SELECT count(*) FROM proposed_actions WHERE analysis_run_id = :r AND "
        "(approval_status <> 'pending' OR decision IS NOT NULL OR executed_at IS NOT NULL)",
        r=run["run_id"],
    )
    assert decided == 0
    kinds = set(
        rows_of(
            workflow_db_url,
            "SELECT DISTINCT event_type FROM audit_events WHERE analysis_run_id = :r",
            r=run["run_id"],
        )
    )
    assert kinds <= {
        "analysis.verification_completed",
        "analysis.verification_failed",
        "action.proposed",
        "action.approval_requested",
    }


def rows_of(url: str, sql: str, **params: object) -> list[str]:
    from sqlalchemy import create_engine, text

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return [r[0] for r in conn.execute(text(sql), params)]
    finally:
        engine.dispose()


# -- classification receives deterministic account signals --------------------------------------------------
def classification_prompt(transport: Any) -> str:
    from tests.support.scenario_llm import user_prompt

    return user_prompt(transport.requests_for("classification")[0])


@pytest.mark.parametrize(
    ("ref", "status", "codes"),
    [
        ("NS-1001", "auth_expired", ["invalid_grant"]),
        ("NS-1002", "rate_limited", ["http_429"]),
        ("NS-1003", "error", ["field_validation_failed"]),
        ("NS-1004", "unknown", []),
    ],
)
def test_the_classifier_gets_server_fetched_account_signals_and_infers_nothing_when_absent(
    workflow_db_url: str, ref: str, status: str, codes: list[str]
) -> None:
    _, transport = run_scenario(workflow_db_url, ref)
    prompt = classification_prompt(transport)
    block = prompt[prompt.index("<account_signals>") : prompt.index("</account_signals>")]
    assert f"connector_status: {status}" in block
    expected = ", ".join(codes) if codes else "none"
    assert f"recent_error_codes: {expected}" in block
    # they are hints from the customer's own records; the ticket text stays in its own section
    assert block.count("<account_signals>") == 1 and "<ticket>" not in block
