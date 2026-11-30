"""The Gemini fallback inside the real workflow: API -> LangGraph -> persistence.

Real PostgreSQL / repositories / Day 2 retrieval / LangGraph and both REAL SDKs; only the two HTTP
boundaries are mocked (mocked-provider tests). Groq is made unable to serve and Gemini answers
with the same scenario responders, so we can check the *whole run* completes, is attributed to
the right provider and stays as safe as a primary-only run.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.support.gemini_mock import (
    TEST_FALLBACK_MODEL,
    TEST_GOOGLE_KEY,
    GeminiRoutedTransport,
    gemini_error,
)
from tests.support.groq_mock import TEST_KEY, RoutedTransport, error_response
from tests.support.scenario_llm import SCENARIOS
from tests.support.workflow_helpers import analyse, get_run, make_client, routes_for


def routes_all(step: Any) -> dict[str, Any]:
    return dict.fromkeys(SCENARIOS["NS-1001"], step)


def fallback_client(db_url: str, groq_step: Any, ref: str = "NS-1001", **kw: Any):  # type: ignore[no-untyped-def]
    groq = RoutedTransport(routes_all(groq_step))
    gemini = GeminiRoutedTransport(RoutedTransport(routes_for(ref)))
    return make_client(db_url, groq, fallback_transport=gemini, **kw), groq, gemini


def test_run_completes_on_gemini_when_groq_is_rate_limited(workflow_db_url: str) -> None:
    client, groq, gemini = fallback_client(workflow_db_url, error_response(429, "tpm"))
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"] == "COMPLETED_AWAITING_REVIEW" and body["error"] is None
    # every model task went to Groq first (one fast 429 each), then to Gemini
    assert set(groq.calls) == set(gemini.calls) and all(n == 1 for n in groq.calls.values())
    assert run["diagnosis"] is not None and run["resolution"] is not None
    assert run["verification"]["passed"] is True  # the same verification gate applies

    d = run["diagnostics"]
    assert d["model_provider"] == "groq" and d["fallback_provider"] == "google"
    assert d["fallback_model"] == TEST_FALLBACK_MODEL
    llm = d["llm"]
    assert llm["fallback_calls"] == len(gemini.calls) and llm["fallback_calls"] >= 3
    assert set(llm["fallback_reasons"]) == {"LLMProviderRateLimited"}
    assert llm["providers_used"] == ["groq", "google"]


def test_fallback_run_is_as_safe_as_a_primary_run(workflow_db_url: str) -> None:
    client, *_ = fallback_client(workflow_db_url, error_response(503, "down"), llm_max_retries=0)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    text = str(run) + str(body)
    assert TEST_KEY not in text and TEST_GOOGLE_KEY not in text and "Traceback" not in text
    assert "tenant_id" not in run
    # citations and customer evidence are unchanged in kind: real IDs only, never aliases
    ids = [e["evidence_id"] for e in run["customer_evidence"]] + [
        c["evidence_id"] for c in run["knowledge_citations"]
    ]
    kinds = {"ticket", "customer", "connector", "sync_event", "app_log", "release", "kb"}
    assert ids and all(i.split(":")[0] in kinds for i in ids)


def test_without_a_fallback_the_same_failure_fails_the_run(workflow_db_url: str) -> None:
    groq = RoutedTransport(routes_all(error_response(429, "tpm")))
    client = make_client(workflow_db_url, groq, llm_max_retries=0)
    with client:
        body = analyse(client, "NS-1001")
    assert (
        body["status"] == "FAILED_RETRYABLE"
        and body["error"]["code"] == "LLM_PROVIDER_RATE_LIMITED"
    )


def test_both_providers_down_fails_retryably_and_is_persisted(workflow_db_url: str) -> None:
    groq = RoutedTransport(routes_all(error_response(429, "tpm")))

    class GeminiDown(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return gemini_error(503, "overloaded", "UNAVAILABLE")

    client = make_client(workflow_db_url, groq, fallback_transport=GeminiDown(), llm_max_retries=0)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"] == "FAILED_RETRYABLE" and body["error"]["retryable"] is True
    assert run["escalation"]["required"] is True
    llm = run["diagnostics"]["llm"]
    assert llm["fallback_calls"] == 1 and llm["providers_used"] == ["groq", "google"]


@pytest.mark.parametrize("status", [401, 403])
def test_a_bad_primary_key_is_never_hidden_by_the_fallback(
    workflow_db_url: str, status: int
) -> None:
    client, groq, gemini = fallback_client(workflow_db_url, error_response(status, "bad key"))
    with client:
        body = analyse(client, "NS-1001")
    assert body["status"] == "FAILED_FINAL" and body["error"]["code"] == "LLM_PROVIDER_ERROR"
    assert gemini.calls == {}  # Gemini was never asked: a credentials problem must stay visible


def test_a_healthy_primary_never_touches_the_fallback(workflow_db_url: str) -> None:
    groq = RoutedTransport(routes_for("NS-1001"))
    gemini = GeminiRoutedTransport(RoutedTransport(routes_for("NS-1001")))
    client = make_client(workflow_db_url, groq, fallback_transport=gemini)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"] == "COMPLETED_AWAITING_REVIEW" and gemini.calls == {}
    assert run["diagnostics"]["llm"]["fallback_calls"] == 0
    assert run["diagnostics"]["llm"]["providers_used"] == ["groq"]
