"""Helpers to run the whole workflow in Supervisor mode on the mocked Groq boundary (tests only).

The real API, real database, real retrieval service (test embedder and reranker) and the real Groq SDK on a
mocked HTTP boundary; only the model's answers are scripted. ``core`` reduces a stored run to the fields that
must not depend on *how* the workers were ordered.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.support.groq_mock import RoutedTransport, chat_completion
from tests.support.knowledge_spy import GOOD, REWRITE_OK, Spy
from tests.support.workflow_helpers import analyse, get_run, make_client, routes_for

__all__ = ["GOOD", "REWRITE_OK", "Spy", "core", "route", "run_supervised", "supervised_client"]

#: The supervisor key of a default-flag supervisor run.
KEY = "supervisor|ev0|kn0|cr0|v1"
KEY_KNOWLEDGE = "supervisor|ev0|kn1|cr0|v1"


def route(worker: str, reason: str = "RETRIEVAL_WEAK") -> Any:
    """A well-formed supervisor reply."""
    return chat_completion(
        {"next_worker": worker, "reason_code": reason, "concise_reason": "scripted"}
    )


def supervised_client(
    db_url: str,
    ref: str,
    *,
    supervisor: Any = None,
    rewrite: Any = None,
    mode: str = "supervisor",
    extra_routes: dict[str, Any] | None = None,
    fallback_transport: Any = None,
    **settings: Any,
) -> tuple[Any, RoutedTransport]:
    overrides: dict[str, Any] = dict(extra_routes or {})
    if supervisor is not None:
        overrides["supervisor"] = supervisor
    if rewrite is not None:
        overrides["knowledge_rewrite"] = rewrite
    transport = RoutedTransport(routes_for(ref, **overrides))
    client = make_client(
        db_url,
        transport,
        orchestration_mode=mode,
        fallback_transport=fallback_transport,
        **settings,
    )
    return client, transport


def run_supervised(
    db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    ref: str = "NS-1001",
    *,
    supervisor: Any = None,
    rewrite: Any = None,
    retrieval: str = "real",
    mode: str = "supervisor",
    extra_routes: dict[str, Any] | None = None,
    fallback_transport: Any = None,
    **settings: Any,
) -> tuple[dict[str, Any], Spy, RoutedTransport]:
    """One analysis. ``retrieval='empty_first'`` makes every first-pass retrieval find nothing (a weak
    first pass, the only genuine choice point that exists with the current optional workers)."""
    spy = Spy(retrieval)
    spy.install(monkeypatch)
    client, transport = supervised_client(
        db_url,
        ref,
        supervisor=supervisor,
        rewrite=rewrite,
        mode=mode,
        extra_routes=extra_routes,
        fallback_transport=fallback_transport,
        **settings,
    )
    with client:
        run = get_run(client, analyse(client, ref)["run_id"])
    return run, spy, transport


def core(run: dict[str, Any]) -> dict[str, Any]:
    """What a run *concluded*, independent of volatile ids, timings and the ordering trace."""
    d = run["diagnostics"]
    retrieval = {k: v for k, v in run["retrieval"].items() if k != "latency_ms"}
    resolution = run["resolution"]
    if resolution and resolution.get("proposed_action"):  # it carries this run's own id
        action = dict(resolution["proposed_action"])
        action["parameters"] = {
            k: v for k, v in action["parameters"].items() if k != "analysis_run_id"
        }
        resolution = {**resolution, "proposed_action": action}
    return {
        "status": run["status"],
        "classification": run["classification"],
        "context_summary": run["context_summary"],
        "customer_evidence": run["customer_evidence"],
        "knowledge_citations": run["knowledge_citations"],
        "diagnosis": run["diagnosis"],
        "resolution": resolution,
        "verification": run["verification"],
        "escalation": run["escalation"],
        "retrieval": retrieval,
        "errors": run["errors"],
        "proposed_actions": sorted(
            (a["action_type"], a["risk_level"], a["approval_status"])
            for a in run.get("proposed_actions", [])
        ),
        "llm_calls": d["llm"]["calls"],
        "input_tokens": d["llm"]["input_tokens"],
        "output_tokens": d["llm"]["output_tokens"],
        "prompt_versions": d["prompt_versions"],
        "model_name": d["model_name"],
    }
