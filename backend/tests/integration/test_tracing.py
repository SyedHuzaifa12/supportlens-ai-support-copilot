"""Optional Langfuse tracing: off by default, redacted, and never able to break the application.

A recording fake stands in for the Langfuse client (no network, no SDK needed). The tracer, the
real workflow, the real LangGraph nodes and the real LLM adapters are exercised together.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.observability.tracing import (
    LangfuseTracer,
    NoopTracer,
    configure_tracing,
    get_tracer,
    record_generation,
    reset_tracing,
    start_node,
    tenant_ref,
    trace_run,
)
from tests.conftest import make_settings
from tests.support.groq_mock import RoutedTransport
from tests.support.workflow_helpers import analyse, make_client, routes_for

DB = "postgresql+psycopg://u:p@h/d"


# -- recording fakes of the Langfuse v3 surface we use ----------------------------------------------------
class FakeSpan:
    def __init__(
        self, calls: list[tuple[str, dict[str, Any]]], name: str, kwargs: dict[str, Any]
    ) -> None:
        self.calls, self.name = calls, name
        calls.append(("start", {**kwargs, "name": name}))

    def update(self, **kwargs: Any) -> FakeSpan:
        self.calls.append(("update", {"name": self.name, **kwargs}))
        return self

    def end(self) -> None:
        self.calls.append(("end", {"name": self.name}))

    def start_span(self, **kwargs: Any) -> FakeSpan:
        return FakeSpan(self.calls, kwargs["name"], kwargs)

    def start_generation(self, **kwargs: Any) -> FakeSpan:
        return FakeSpan(self.calls, "gen:" + kwargs["name"], kwargs)


class FakeLangfuse:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.flushed = 0
        self.shut_down = False

    def start_span(self, **kwargs: Any) -> FakeSpan:
        return FakeSpan(self.calls, kwargs["name"], kwargs)

    def flush(self) -> None:
        self.flushed += 1

    def shutdown(self) -> None:
        self.shut_down = True


class ExplodingClient:
    """Every SDK call raises: the application must not notice."""

    def start_span(self, **_: Any) -> Any:
        raise RuntimeError("langfuse is down")

    def flush(self) -> None:
        raise RuntimeError("langfuse is down")

    def shutdown(self) -> None:
        raise RuntimeError("langfuse is down")


def enabled_settings() -> Any:
    return make_settings(
        DB,
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
        langfuse_host="http://127.0.0.1:3000",
    )


@pytest.fixture(autouse=True)
def _clean_tracer() -> Any:
    reset_tracing()
    yield
    reset_tracing()


# -- configuration ---------------------------------------------------------------------------------------------
def test_tracing_is_disabled_by_default() -> None:
    assert make_settings(DB).langfuse_enabled is False
    assert isinstance(configure_tracing(make_settings(DB)), NoopTracer)
    assert get_tracer().enabled is False


def test_enabling_it_without_credentials_is_a_configuration_error() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="LANGFUSE_PUBLIC_KEY"):
        make_settings(DB, langfuse_enabled=True)


def test_a_missing_sdk_degrades_to_no_tracing_without_failing_startup() -> None:
    # the SDK is an optional dependency and is not installed in this environment
    tracer = configure_tracing(enabled_settings())
    assert isinstance(tracer, NoopTracer)


def test_a_client_that_cannot_be_built_degrades_to_no_tracing() -> None:
    def broken(_: Any) -> Any:
        raise ConnectionError("cannot reach langfuse")

    assert isinstance(configure_tracing(enabled_settings(), client_factory=broken), NoopTracer)


def test_keys_never_appear_in_the_logged_configuration() -> None:
    view = enabled_settings().public_view()
    assert "pk-lf-test" not in str(view) and "sk-lf-test" not in str(view)
    assert "langfuse_public_key" not in view and "langfuse_secret_key" not in view


# -- what is traced ----------------------------------------------------------------------------------------------
def test_a_run_node_and_generation_are_traced_with_safe_attributes_only() -> None:
    fake = FakeLangfuse()
    configure_tracing(enabled_settings(), client_factory=lambda _: fake)
    assert isinstance(get_tracer(), LangfuseTracer)
    with trace_run(run_id="run-1", ticket_id="ticket-1", tenant_id="tenant-1") as run:
        node = start_node("diagnose_issue")
        record_generation(
            task="diagnosis",
            model_provider="groq",
            model_name="openai/gpt-oss-20b",
            status="ok",
            input_tokens=120,
            output_tokens=40,
            duration_ms=12.5,
        )
        node.finish(status="ok", duration_ms=3.0, error_codes=[])
        run.set_outcome(status="COMPLETED_AWAITING_REVIEW", error_code=None)
    names = [c[1]["name"] for c in fake.calls if c[0] == "start"]
    assert names == ["analysis_run", "node:diagnose_issue", "gen:diagnosis"]
    assert [c[0] for c in fake.calls].count("end") == 3 and fake.flushed == 0
    start = next(c[1] for c in fake.calls if c[1]["name"] == "analysis_run" and c[0] == "start")
    assert start["metadata"]["tenant_ref"] == tenant_ref("tenant-1") != "tenant-1"
    assert "tenant-1" not in json.dumps(fake.calls)  # the tenant id itself is never traced
    generation = next(
        c[1] for c in fake.calls if c[1]["name"] == "gen:diagnosis" and c[0] == "start"
    )
    assert generation["model"] == "openai/gpt-oss-20b"
    assert generation["usage_details"] == {"input": 120, "output": 40}


def test_payloads_are_redacted_before_they_reach_the_sdk() -> None:
    fake = FakeLangfuse()
    configure_tracing(enabled_settings(), client_factory=lambda _: fake)
    with trace_run(run_id="r", ticket_id="t", tenant_id="x") as run:
        record_generation(
            task="classification",
            note="customer jane.doe@example.com sent Bearer abcdef0123456789abcdef",
            access_token="raw-token-value",
            input_tokens=5,
        )
        run.set_outcome(status="FAILED_FINAL", error_code="X", detail="password: hunter2hunter2")
    blob = json.dumps(fake.calls)
    for raw in (
        "jane.doe@example.com",
        "abcdef0123456789abcdef",
        "raw-token-value",
        "hunter2hunter2",
    ):
        assert raw not in blob
    assert '"input_tokens": 5' in blob  # usage counters survive


def test_nothing_is_recorded_outside_a_run() -> None:
    fake = FakeLangfuse()
    configure_tracing(enabled_settings(), client_factory=lambda _: fake)
    record_generation(task="x")
    start_node("n").finish(status="ok")
    assert fake.calls == []


# -- failure containment -----------------------------------------------------------------------------------------
def test_an_sdk_that_raises_on_every_call_never_raises_into_the_caller() -> None:
    configure_tracing(enabled_settings(), client_factory=lambda _: ExplodingClient())
    with trace_run(run_id="r", ticket_id="t", tenant_id="x") as run:
        node = start_node("n")
        record_generation(task="x", status="ok")
        node.finish(status="ok")
        run.set_outcome(status="COMPLETED_AWAITING_REVIEW")


def test_the_whole_workflow_runs_normally_when_langfuse_is_down(workflow_db_url: str) -> None:
    transport = RoutedTransport(routes_for("NS-1001"))
    client = make_client(workflow_db_url, transport)
    configure_tracing(enabled_settings(), client_factory=lambda _: ExplodingClient())
    with client:
        body = analyse(client, "NS-1001")
    assert body["status"] == "COMPLETED_AWAITING_REVIEW" and body["error"] is None


def test_a_traced_workflow_emits_a_span_per_node_and_a_generation_per_model_call(
    workflow_db_url: str,
) -> None:
    transport = RoutedTransport(routes_for("NS-1001"))
    client = make_client(workflow_db_url, transport)
    fake = FakeLangfuse()
    configure_tracing(enabled_settings(), client_factory=lambda _: fake)
    with client:
        body = analyse(client, "NS-1001")
    starts = [c[1]["name"] for c in fake.calls if c[0] == "start"]
    assert starts[0] == "analysis_run"
    nodes = [n for n in starts if n.startswith("node:")]
    assert nodes[:3] == [
        "node:validate_and_classify",
        "node:fetch_customer_context",
        "node:retrieve_knowledge",
    ]
    assert "node:finalize_analysis" in nodes
    assert sorted(n for n in starts if n.startswith("gen:")) == [
        "gen:classification",
        "gen:diagnosis",
        "gen:resolution",
    ]
    end = next(c[1] for c in fake.calls if c[0] == "update" and c[1]["name"] == "analysis_run")
    assert end["output"]["status"] == body["status"] and end["level"] == "DEFAULT"
    # nothing sensitive was attached: no prompt or ticket text, no ids of the tenant
    blob = json.dumps(fake.calls, default=str)
    assert "invalid_grant" not in blob and "CRM contact sync stopped" not in blob
    assert "tenant_northstar" not in blob
    assert fake.flushed == 0  # never a synchronous flush on the request path


def test_a_failed_run_is_traced_as_an_error(workflow_db_url: str) -> None:
    import httpx

    transport = RoutedTransport(routes_for("NS-1001", classification=httpx.ReadTimeout("slow")))
    client = make_client(workflow_db_url, transport, llm_max_retries=0)
    fake = FakeLangfuse()
    configure_tracing(enabled_settings(), client_factory=lambda _: fake)
    with client:
        analyse(client, "NS-1001")
    end = next(c[1] for c in fake.calls if c[0] == "update" and c[1]["name"] == "analysis_run")
    assert end["level"] == "ERROR" and end["output"]["error_code"] == "LLM_PROVIDER_TIMEOUT"
