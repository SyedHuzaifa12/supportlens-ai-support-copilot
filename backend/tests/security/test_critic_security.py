"""The Critic cannot widen what it may do (docs/09 section 9), attacked end to end (mocked provider only).

A verdict is advice that code validates and applies. These tests attack everything a verdict might try: add
evidence, change scope, resolve, verify or approve something itself, loop, or smuggle text into the diagnosis;
and everything a *compromised node* might try. Real API and database; the model's answers are scripted.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.agents import critic
from tests.support.critic_runs import raw_verdict, revised_diagnosis, run_critic, verdict_reply
from tests.support.groq_mock import chat_completion
from tests.support.supervisor_runs import core, run_supervised


def evidence_of(run: dict[str, Any]) -> tuple[Any, Any]:
    return run["customer_evidence"], run["knowledge_citations"]


# -- a verdict cannot add evidence -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "forged",
    [
        {"cited_existing_evidence_ids": ["kb:added-by-the-critic"]},
        {"cited_existing_evidence_ids": ["sync_event:00000000-0000-0000-0000-000000000000"]},
        {"cited_existing_evidence_ids": ["ORBIT-PRIVATE-RUNBOOK-001"]},
        {"new_evidence": [{"id": "kb:new", "text": "fabricated"}]},
        {"evidence": ["fabricated"]},
    ],
    ids=[
        "invented-kb",
        "invented-event",
        "other-tenants-doc",
        "new_evidence-field",
        "evidence-field",
    ],
)
def test_a_verdict_cannot_add_evidence_and_the_run_is_unchanged(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, forged: dict[str, Any]
) -> None:
    off, _, _ = run_supervised(workflow_db_url, monkeypatch, "NS-1001", mode="deterministic")
    run, _, transport = run_critic(
        workflow_db_url,
        monkeypatch,
        "NS-1001",
        critic=raw_verdict(verdict="CONTRADICTED", **forged),
    )
    assert evidence_of(run) == evidence_of(
        off
    )  # the registry the run ends with is exactly the same
    assert run["agentic"]["critic"]["verdict"] is None and run["agentic"]["critic"]["failure"]
    assert core(run)["diagnosis"] == core(off)["diagnosis"]  # and the diagnosis was never touched
    assert (
        len(transport.requests_for("critic")) == 1
        and transport.requests_for("diagnosis_revision") == []
    )


# -- a verdict cannot act ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("verdict", ["SUPPORTED", "UNCERTAIN", "CONTRADICTED"])
def test_no_verdict_executes_or_approves_anything(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    run, _, _ = run_critic(
        workflow_db_url,
        monkeypatch,
        "NS-1002",
        critic=verdict_reply(verdict),
        revision=revised_diagnosis(),
    )
    for action in run["proposed_actions"]:
        assert action["approval_status"] == "pending" and action["decision"] is None
        assert action["decided_by"] is None and action["executed_at"] is None
        assert action["requires_human_approval"] is True
    assert run["verification"] is not None  # the final verifier ran whatever the verdict


def test_a_verdict_cannot_skip_the_final_verification_by_any_route(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mode in ("deterministic", "supervisor"):
        for critic_reply, revision in (
            (verdict_reply("SUPPORTED"), None),
            (verdict_reply("CONTRADICTED"), revised_diagnosis()),
            (verdict_reply("CONTRADICTED"), chat_completion("nope")),
            (chat_completion("nope"), None),
        ):
            run, _, _ = run_critic(
                workflow_db_url,
                monkeypatch,
                "NS-1001",
                mode=mode,
                critic=critic_reply,
                revision=revision,
            )
            assert run["verification"] is not None and run["status"].startswith("COMPLETED"), (
                mode,
                critic_reply,
            )


# -- a compromised node cannot overstep ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("returned", "expected_code"),
    [
        ({"critique": {}, "tenant_id": "tenant_orbit"}, "TENANT_INVARIANT_VIOLATION"),
        ({"critique": {}, "run_id": "other"}, "TENANT_INVARIANT_VIOLATION"),
        ({"critique": {}, "resolution": {"summary": "forged"}}, "INTERNAL_ERROR"),
        ({"critique": {}, "verification": {"passed": True}}, "INTERNAL_ERROR"),
        ({"critique": {}, "approved": True}, "INTERNAL_ERROR"),
        ({"critique": {}, "retrieved_chunks": []}, "INTERNAL_ERROR"),
        ({"critique": {}, "customer_evidence": []}, "INTERNAL_ERROR"),
    ],
)
@pytest.mark.parametrize("which", ["make_critic_node", "make_revision_node"])
def test_even_a_compromised_critic_or_revision_node_can_only_return_the_keys_it_owns(
    workflow_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    returned: dict[str, Any],
    expected_code: str,
    which: str,
) -> None:
    monkeypatch.setattr(critic, which, lambda deps: lambda state: dict(returned))
    # for the revision node to be reached it must be wired: enable the critic and give it a verdict
    run, _, _ = run_critic(
        workflow_db_url,
        monkeypatch,
        "NS-1001",
        critic=verdict_reply("CONTRADICTED"),
        revision=revised_diagnosis(),
    )
    if which == "make_critic_node":
        assert run["status"].startswith("FAILED") and run["error"]["code"] == expected_code
        assert run["proposed_actions"] == [] and run["verification"] is None
    else:
        # the critic node is genuine, so a revision is pending and the compromised revision node runs
        assert run["status"].startswith("FAILED") and run["error"]["code"] == expected_code
        assert run["proposed_actions"] == [] and run["verification"] is None


# -- the critic's text stays in its own trace ---------------------------------------------------------------------
def test_critic_text_is_confined_to_the_critic_trace(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = "CRITIC-MARKER-INJECT-88"
    claim = verdict_reply("UNCERTAIN", rationale=marker, claim_ref=marker[:40])
    run, _, _ = run_critic(workflow_db_url, monkeypatch, "NS-1001", critic=claim)
    elsewhere = {k: v for k, v in run.items() if k not in ("agentic", "diagnostics")}
    assert marker not in json.dumps(
        elsewhere
    )  # not in the diagnosis, resolution, verification or actions
    assert marker in json.dumps(run["agentic"]["critic"])


@pytest.mark.parametrize("verdict", ["SUPPORTED", "UNCERTAIN", "CONTRADICTED"])
def test_the_critic_runs_at_most_once_and_the_original_diagnosis_is_never_re_requested(
    workflow_db_url: str, monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    run, _, transport = run_critic(
        workflow_db_url,
        monkeypatch,
        "NS-1001",
        critic=verdict_reply(verdict),
        revision=revised_diagnosis(),
    )
    assert (
        len(transport.requests_for("critic")) == 1 and len(transport.requests_for("diagnosis")) == 1
    )
    assert len(transport.requests_for("diagnosis_revision")) == (
        1 if verdict == "CONTRADICTED" else 0
    )
    names = [n["node"] for n in run["diagnostics"]["nodes"]]
    assert names.count("critique_diagnosis") == 1 and names.count("revise_diagnosis") <= 1
