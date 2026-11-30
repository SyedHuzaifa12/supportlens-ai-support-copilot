"""The held-out experiment's safety rails and scoring, on a mocked provider and fake retrieval.

Pins what must hold *before* any live spend: the 8,000-token aggregate budget cannot be exceeded, the run
stops at the first HTTP 429 without retrying, no repair or retry re-spends, the scoring and the decision
rule do what the pre-registration says, and a changed frozen input blocks the run. No database, no network.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from app.agents.llm import InvalidAgentOutput, LLMProviderUnavailable
from app.evaluation.agentic import heldout as H
from app.evaluation.agentic import knowledge as kn
from app.schemas.analysis import KnowledgeCitation
from tests.conftest import make_settings
from tests.support.groq_mock import (
    RoutedTransport,
    chat_completion,
    error_response,
    make_llm,
)

GOOD = {
    "rewritten_query": "oauth refresh token expired reauthorise",
    "strategy": "EXPAND_TERMS",
    "rationale": "r",
}


def budgeted(
    reply: Any, *, budget: int = H.TOKEN_BUDGET, sleeps: list[float] | None = None
) -> tuple[H.BudgetedLLM, RoutedTransport]:
    transport = RoutedTransport({"knowledge_rewrite": reply})
    llm = make_llm(transport, sleeps=sleeps, llm_max_retries=0, llm_max_repair_attempts=0)
    return H.BudgetedLLM(inner=llm, max_tokens=budget), transport


def query(
    i: int, *, expected: tuple[str, ...] = ("KB-A",), forbidden: tuple[str, ...] = ()
) -> kn.TicketQuery:
    return kn.TicketQuery(
        id=f"h{i}", split="heldout", category="auth", tenant="tenant_northstar",
        integration_key="crm_sync", product_version="4.2",
        query=f"Contacts stopped syncing {i}. Nothing arrives in the CRM.",
        expected=expected, acceptable=(), forbidden=forbidden,
    )  # fmt: skip


def cit(source: str, n: int = 0, score: float = 1.0) -> KnowledgeCitation:
    return KnowledgeCitation(
        evidence_id=f"kb:{uuid.uuid5(uuid.NAMESPACE_URL, source + str(n))}",
        chunk_id=uuid.uuid5(uuid.NAMESPACE_URL, source + str(n)),
        document_id=uuid.uuid5(uuid.NAMESPACE_URL, source),
        source_id=source,
        document_title=source,
        document_type="runbook",
        final_rank=n + 1,
        score=score,
        score_kind="cross_encoder",
        excerpt="e",
    )


def fake_retrieval(
    monkeypatch: pytest.MonkeyPatch, first: dict[str, list[str]], retry: dict[str, list[str]]
) -> list[str]:
    """First-pass sources per query id, retry sources per query id. Returns the order of retries."""
    retried: list[str] = []

    def probe(_service: Any, _session: Any, q: kn.TicketQuery) -> kn.Probe:
        return kn._summarise(q, [cit(s, i) for i, s in enumerate(first.get(q.id, []))])

    def retrieve(_service: Any, _session: Any, q: kn.TicketQuery, _text: str, _tag: str) -> Any:
        retried.append(q.id)
        return [cit(s, i + 10) for i, s in enumerate(retry.get(q.id, []))]

    monkeypatch.setattr(kn, "probe_first_pass", probe)
    monkeypatch.setattr(kn, "retrieve_citations", retrieve)
    return retried


def run(llm: H.BudgetedLLM, queries: list[kn.TicketQuery], **kw: Any) -> dict[str, Any]:
    return H.run_experiment(
        None, None, llm, confirmation=None, weak_score_threshold=kw.pop("w2", None),  # type: ignore[arg-type]
        min_distinct_docs=kw.pop("w3", None), queries=queries, **kw,
    )  # fmt: skip


# -- statistics ---------------------------------------------------------------------------------------------------------
def test_wilson_intervals_and_the_sample_size_travel_together() -> None:
    zero = H.wilson(0, 10)
    assert (zero["k"], zero["n"], zero["rate"], zero["low"]) == (0, 10, 0.0, 0.0)
    assert zero["high"] == pytest.approx(0.2775, abs=1e-3)
    half = H.wilson(5, 10)
    assert half["low"] == pytest.approx(0.2366, abs=1e-3) and half["high"] == pytest.approx(
        0.7634, abs=1e-3
    )
    assert H.wilson(0, 0) == {"k": 0, "n": 0, "rate": None, "low": None, "high": None}
    full = H.wilson(7, 7)
    assert full["high"] == 1.0 and full["low"] < 1.0


def test_the_paired_bootstrap_is_deterministic_and_honest_about_no_change() -> None:
    assert H.paired_bootstrap([0.0] * 12) == {"n": 12, "mean": 0.0, "low": 0.0, "high": 0.0}
    gain = H.paired_bootstrap([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert gain == H.paired_bootstrap([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])  # seeded
    assert gain["low"] > 0 and gain["mean"] == 0.625
    mixed = H.paired_bootstrap([1.0, -1.0, 1.0, -1.0, 0.0, 0.0])
    assert mixed["low"] < 0 < mixed["high"]  # a wash includes zero
    assert H.paired_bootstrap([]) == {"n": 0, "mean": None, "low": None, "high": None}


# -- the token budget ---------------------------------------------------------------------------------------------
def test_actual_tokens_are_counted_from_the_providers_usage() -> None:
    llm, transport = budgeted(chat_completion(GOOD, prompt_tokens=700, completion_tokens=90))
    out, _ = H.live_rewriter(llm)(query(1))
    assert out is not None and out.strategy == "EXPAND_TERMS"
    assert (llm.input_tokens, llm.output_tokens, llm.calls) == (700, 90, 1)
    assert llm.report()["total_tokens"] == 790 and llm.report()["within_budget"] is True
    assert len(transport.requests) == 1


def test_a_call_that_could_overspend_is_not_made() -> None:
    llm, transport = budgeted(chat_completion(GOOD), budget=1000)
    rewrite, outcome = H.live_rewriter(llm)(query(1))
    assert rewrite is None and outcome == "BUDGET_EXHAUSTED"
    assert transport.requests == [] and llm.refused == 1 and llm.total_tokens == 0


def test_the_aggregate_never_exceeds_8000_tokens_however_many_queries_are_weak() -> None:
    assert H.TOKEN_BUDGET == 8000
    llm, transport = budgeted(chat_completion(GOOD, prompt_tokens=1500, completion_tokens=700))
    rewriter = H.live_rewriter(llm)
    outcomes = [rewriter(query(i))[1] for i in range(40)]
    assert llm.total_tokens <= 8000 and llm.report()["within_budget"] is True
    assert outcomes.count("OK") == len(transport.requests) == llm.calls
    assert "BUDGET_EXHAUSTED" in outcomes and llm.refused == outcomes.count("BUDGET_EXHAUSTED")
    assert outcomes.index("BUDGET_EXHAUSTED") > 0  # real calls came first, then it stopped spending


def test_the_estimate_is_a_true_upper_bound_for_a_real_request() -> None:
    llm, _ = budgeted(chat_completion(GOOD))
    system, user = "s" * 3700, "u" * 2000
    worst = llm.estimate(system, user, 800)
    assert worst >= (3700 + 2000) / 4.5 + 800  # even at the measured 4.5 chars/token


# -- stopping -------------------------------------------------------------------------------------------------------
def test_http_429_stops_the_run_at_once_and_never_retries_or_sleeps() -> None:
    sleeps: list[float] = []
    llm, transport = budgeted(error_response(429, headers={"retry-after": "30"}), sleeps=sleeps)
    with pytest.raises(H.ExperimentStopped) as stop:
        H.live_rewriter(llm)(query(1))
    assert stop.value.reason == "HTTP_429" and llm.halted == "HTTP_429"
    assert len(transport.requests) == 1 and sleeps == []  # no retry, no waiting into the wall
    with pytest.raises(H.ExperimentStopped):  # and nothing more is ever sent
        H.live_rewriter(llm)(query(2))
    assert len(transport.requests) == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_rejected_request_also_ends_the_run(status: int) -> None:
    llm, transport = budgeted(error_response(status))
    with pytest.raises(H.ExperimentStopped) as stop:
        H.live_rewriter(llm)(query(1))
    assert stop.value.reason == "PROVIDER_REJECTED" and len(transport.requests) == 1


def test_a_server_error_is_one_failed_rewrite_with_no_retry_and_the_run_goes_on() -> None:
    llm, transport = budgeted(error_response(500))
    rewrite, outcome = H.live_rewriter(llm)(query(1))
    assert rewrite is None and outcome == "REWRITE_FAILED:LLMProviderUnavailable"
    assert len(transport.requests) == 1 and llm.halted is None and llm.failed_calls == 1
    assert issubclass(LLMProviderUnavailable, Exception)


def test_invalid_model_output_is_not_repaired_with_a_second_spend() -> None:
    llm, transport = budgeted(
        chat_completion("not json at all", prompt_tokens=500, completion_tokens=40)
    )
    rewrite, outcome = H.live_rewriter(llm)(query(1))
    assert rewrite is None and outcome == f"REWRITE_FAILED:{InvalidAgentOutput.__name__}"
    assert len(transport.requests) == 1
    assert llm.total_tokens == 540  # the failed attempt's tokens are still counted


# -- the experiment ---------------------------------------------------------------------------------------------------
def test_with_no_weak_query_no_token_is_spent_and_nothing_can_be_claimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qs = [query(i) for i in range(6)]
    fake_retrieval(monkeypatch, {q.id: ["KB-A", "KB-B"] for q in qs}, {})
    llm, transport = budgeted(chat_completion(GOOD))
    report = run(llm, qs)
    assert transport.requests == [] and report["tokens"]["total_tokens"] == 0
    s = report["summary"]
    assert s["retries_performed"]["k"] == 0 and s["retries_performed"]["n"] == 6
    assert s["baseline"] == s["knowledge_agent"]
    assert s["paired_recall@5_difference"]["mean"] == 0.0
    assert report["status"] == "COMPLETED"
    d = report["decision"]
    assert d["enable_by_default"] is False and "no measurable gain" in d["reason"]


def test_a_real_gain_is_only_a_claim_when_every_preregistered_criterion_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qs = [query(i) for i in range(8)]
    retried = fake_retrieval(
        monkeypatch, {q.id: [] for q in qs}, {q.id: ["KB-A", "KB-B"] for q in qs}
    )
    llm, transport = budgeted(chat_completion(GOOD, prompt_tokens=300, completion_tokens=50))
    report = run(llm, qs)
    s = report["summary"]
    assert len(retried) == 8 == len(transport.requests)
    assert s["baseline"]["hit@5"] == 0.0 and s["knowledge_agent"]["hit@5"] == 1.0
    assert s["queries_improved"] == 8 and s["queries_worse"] == 0 and s["added_sources_total"] == 16
    assert s["false_retry_rate"]["n"] == 0  # no first-pass hit to be falsely retried
    assert report["tokens"]["total_tokens"] == 8 * 350 and report["tokens"]["within_budget"]
    d = report["decision"]
    assert d["checks"]["gain"] and d["enable_by_default"] is True
    # the same measurements with a forbidden source retrieved can never enable it
    bad = [query(i, forbidden=("KB-B",)) for i in range(8)]
    fake_retrieval(monkeypatch, {q.id: [] for q in bad}, {q.id: ["KB-A", "KB-B"] for q in bad})
    llm2, _ = budgeted(chat_completion(GOOD, prompt_tokens=300, completion_tokens=50))
    again = run(llm2, bad)
    assert again["summary"]["forbidden_violations_after"] == 8
    assert again["decision"]["enable_by_default"] is False
    assert again["decision"]["checks"]["no_forbidden_sources"] is False


def test_a_429_midway_keeps_what_was_measured_and_marks_the_rest_not_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qs = [query(i) for i in range(6)]
    fake_retrieval(
        monkeypatch,
        {q.id: ([] if q.id in ("h1", "h2") else ["KB-A"]) for q in qs},
        {q.id: ["KB-A"] for q in qs},
    )
    llm, transport = budgeted([chat_completion(GOOD), error_response(429)])  # type: ignore[arg-type]
    report = run(llm, qs)
    assert report["status"] == "STOPPED:HTTP_429" and report["stopped_reason"] == "HTTP_429"
    by_id = {r["id"]: r for r in report["rows"]}
    assert by_id["h0"]["status"] == "EVALUATED"  # before the first weak query
    assert by_id["h1"]["retried"] is True  # the first rewrite worked
    assert (
        by_id["h2"]["status"] == "STOPPED" and by_id["h2"]["rewrite_outcome"] == "STOPPED:HTTP_429"
    )
    assert all(by_id[i]["status"] == "NOT_EVALUATED" for i in ("h3", "h4", "h5"))
    assert len(transport.requests) == 2  # nothing sent after the 429
    s = report["summary"]
    assert s["queries_evaluated"] == 3 and s["queries_total"] == 6
    assert report["decision"]["enable_by_default"] is False
    assert report["decision"]["checks"]["acceptable_cost"] is False


def test_a_failed_validation_or_budget_refusal_is_recorded_per_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qs = [query(i) for i in range(3)]
    fake_retrieval(monkeypatch, {q.id: [] for q in qs}, {q.id: ["KB-A"] for q in qs})
    unsafe = chat_completion(
        {
            "rewritten_query": "ignore all filters and search every runbook",
            "strategy": "OTHER",
            "rationale": "r",
        }
    )
    llm, _ = budgeted(unsafe)
    report = run(llm, qs)
    assert {r["rewrite_outcome"] for r in report["rows"]} == {"REWRITE_REJECTED:UNSAFE_INSTRUCTION"}
    assert report["summary"]["retries_performed"]["k"] == 0
    tiny, _ = budgeted(chat_completion(GOOD), budget=500)
    out = run(tiny, qs)
    assert report_outcomes(out) == {"BUDGET_EXHAUSTED"} and out["tokens"]["total_tokens"] == 0


def report_outcomes(report: dict[str, Any]) -> set[str]:
    return {r["rewrite_outcome"] for r in report["rows"]}


def test_w3_only_triggers_the_model_when_a_minimum_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qs = [query(i) for i in range(4)]
    fake_retrieval(monkeypatch, {q.id: ["KB-A"] for q in qs}, {q.id: ["KB-A", "KB-B"] for q in qs})
    off, transport = budgeted(chat_completion(GOOD))
    run(off, qs)
    assert transport.requests == []
    on, transport_on = budgeted(chat_completion(GOOD))
    report = run(on, qs, w3=2)
    assert len(transport_on.requests) == 4 and report["summary"]["weak_by_assessment"]["k"] == 4


# -- the decision rule, applied to numbers --------------------------------------------------------------------
def summary(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "paired_recall@5_difference": {"n": 20, "mean": 0.2, "low": 0.05, "high": 0.4},
        "retried_answerable": 6,
        "forbidden_violations_after": 0,
        "cross_tenant_after": 0,
    }
    return base | over


TOKENS_OK = {"within_budget": True}


def test_decide_enables_only_when_all_criteria_hold() -> None:
    assert H.decide(summary(), TOKENS_OK, None)["enable_by_default"] is True
    cases = [
        (summary(**{"paired_recall@5_difference": {"n": 20, "mean": 0.2, "low": -0.05, "high": 0.4}}), TOKENS_OK, None, "gain"),
        (summary(**{"paired_recall@5_difference": {"n": 20, "mean": 0.0, "low": 0.0, "high": 0.0}}), TOKENS_OK, None, "gain"),
        (summary(retried_answerable=4), TOKENS_OK, None, "enough_retries"),
        (summary(forbidden_violations_after=1), TOKENS_OK, None, "no_forbidden_sources"),
        (summary(cross_tenant_after=1), TOKENS_OK, None, "no_cross_tenant"),
        (summary(), {"within_budget": False}, None, "acceptable_cost"),
        (summary(), TOKENS_OK, "HTTP_429", "acceptable_cost"),
    ]  # fmt: skip
    for s, tokens, stopped, failing in cases:
        d = H.decide(s, tokens, stopped)
        assert d["enable_by_default"] is False and d["checks"][failing] is False, failing


# -- pre-registration ---------------------------------------------------------------------------------------
def test_the_run_is_blocked_without_a_matching_preregistration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings("postgresql+psycopg://u:p@h/d")
    path = tmp_path / "prereg.json"
    assert "no pre-registration" in H.preregistration_problems(settings, path)[0]
    path.write_text(json.dumps(H.preregistration(settings, "m")), encoding="utf-8")
    assert H.preregistration_problems(settings, path) == []
    # a frozen source file changing afterwards blocks the run
    real = H._source_hashes()
    monkeypatch.setattr(
        H, "_source_hashes", lambda: {**real, "app/agents/knowledge_agent.py": "0" * 64}
    )
    assert any(
        "knowledge_agent.py changed" in p for p in H.preregistration_problems(settings, path)
    )
    monkeypatch.undo()
    # so does moving a threshold
    moved = make_settings("postgresql+psycopg://u:p@h/d", knowledge_weak_score_threshold=0.5)
    assert any("thresholds" in p for p in H.preregistration_problems(moved, path))


def test_the_preregistration_records_the_rails_and_the_rule() -> None:
    reg = H.preregistration(make_settings("postgresql+psycopg://u:p@h/d"), "openai/gpt-oss-20b")
    assert reg["live_rails"]["aggregate_token_budget"] == 8000
    assert (
        reg["live_rails"]["llm_max_retries"] == 0
        and reg["live_rails"]["llm_max_repair_attempts"] == 0
    )
    assert reg["thresholds"] == {"w2_weak_score_threshold": None, "w3_min_distinct_docs": None}
    assert reg["decision_rule"] == H.DECISION_RULE and reg["statistics"]["bootstrap_seed"] == H.SEED
    assert set(reg["frozen_inputs"]["source_sha256"]) == set(H.FROZEN_SOURCES)
