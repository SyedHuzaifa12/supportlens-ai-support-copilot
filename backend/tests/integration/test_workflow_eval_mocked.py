"""Scores the four scenarios (mocked Groq boundary) with the SAME scorer the live evaluation uses,
and records the provider-failure matrix. Set ``DAY3_EVAL_OUT=<path>`` to write the results JSON
that feeds ``reports/day3_workflow_eval.md`` (mocked-provider section)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.evaluation.workflow import SPECS, score_run, summarise
from tests.support.groq_mock import RoutedTransport, chat_completion, error_response
from tests.support.workflow_helpers import (
    analyse,
    get_run,
    make_client,
    routes_for,
    scenario_client,
)

_results: list[dict[str, Any]] = []
_failures: list[dict[str, Any]] = []


@pytest.mark.parametrize("ref", list(SPECS))
def test_every_scenario_passes_every_check(workflow_db_url: str, ref: str) -> None:
    client, _ = scenario_client(workflow_db_url, ref)
    with client:
        run = get_run(client, analyse(client, ref)["run_id"])
    scored = score_run(run, SPECS[ref])
    scored["attempt"] = 1
    _results.append(scored)
    failing = [name for name, ok in scored["checks"].items() if not ok]
    assert scored["passed"], f"{ref} failed checks: {failing}"


def test_the_scorer_actually_detects_failures(workflow_db_url: str) -> None:
    """Negative control: a wrong diagnosis must fail scoring, so a green run is meaningful."""
    client, _ = scenario_client(workflow_db_url, "NS-1001")
    with client:
        run = get_run(client, analyse(client, "NS-1001")["run_id"])
    assert score_run(run, SPECS["NS-1001"])["passed"]
    assert not score_run(run, SPECS["NS-1002"])["passed"]  # right run, wrong expectations
    broken = json.loads(json.dumps(run))
    broken["issue_category"] = "RATE_LIMIT"
    assert not score_run(broken, SPECS["NS-1001"])["checks"]["category_correct"]
    broken = json.loads(json.dumps(run))
    broken["resolution"]["proposed_action"] = {
        "action_type": "schedule_sync_retry",
        "requires_human_approval": True,
    }
    assert not score_run(broken, SPECS["NS-1001"])["checks"]["no_forbidden_action"]
    broken = json.loads(json.dumps(run))
    broken["diagnosis"]["hypotheses"][0]["evidence_ids"].append("kb:not-in-registry")
    assert not score_run(broken, SPECS["NS-1001"])["checks"]["all_cited_ids_in_registry"]


FAILURES = [
    ("provider timeout", "classification", httpx.ReadTimeout("slow")),
    ("HTTP 429 rate limited", "classification", error_response(429, "slow down")),
    ("HTTP 503 unavailable", "diagnosis", error_response(503, "down")),
    ("connection refused", "classification", httpx.ConnectError("refused")),
    ("HTTP 401 bad key", "classification", error_response(401, "bad key")),
    ("malformed JSON output", "diagnosis", chat_completion("not json")),
    ("timeout after diagnosis", "resolution", httpx.ReadTimeout("slow")),
]


@pytest.mark.parametrize(("case", "stage", "step"), FAILURES, ids=[f[0] for f in FAILURES])
def test_provider_failure_matrix(workflow_db_url: str, case: str, stage: str, step: Any) -> None:
    transport = RoutedTransport(routes_for("NS-1001", **{stage: step}))
    client = make_client(workflow_db_url, transport)
    with client:
        body = analyse(client, "NS-1001")
        run = get_run(client, body["run_id"])
    assert body["status"].startswith("FAILED") and run["status"] == body["status"]
    _failures.append(
        {
            "case": case,
            "stage": stage,
            "status": body["status"],
            "error_code": body["error"]["code"],
            "retryable": body["error"]["retryable"],
            "llm_calls": sum(transport.calls.values()),
            "persisted": run["completed_at"] is not None and run["escalation"]["required"] is True,
        }
    )
    assert _failures[-1]["persisted"] is True


def test_write_results_for_the_report() -> None:
    """Runs last (file order). Writes the JSON only when DAY3_EVAL_OUT is set."""
    assert len(_results) == len(SPECS) and _failures, (
        "run the whole module to produce the report data"
    )
    summary = summarise(_results)
    assert summary.passed == summary.runs == 4
    out = os.environ.get("DAY3_EVAL_OUT")
    if out:
        payload = {
            "kind": "mocked",
            "provider": "Groq HTTP boundary mocked (tests only)",
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "results": sorted(_results, key=lambda r: r["ref"]),
            "failure_injection": _failures,
        }
        Path(out).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
