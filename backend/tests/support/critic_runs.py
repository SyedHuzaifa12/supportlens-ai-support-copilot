"""Scripted Critic and revision replies, and a runner for the whole workflow with the Critic on (tests only).

The model's answers are scripted; everything else (API, database, retrieval, workers, grounding validator,
verifier, persistence) is real. A reply is a *callable* that reads the evidence tags the application put in
the prompt it was sent, so the ids it cites are always real aliases of that run.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.support.groq_mock import chat_completion
from tests.support.scenario_llm import SCENARIOS, evidence_in, pick
from tests.support.supervisor_runs import run_supervised

#: Make the seeded (HIGH-confidence) scenarios meet the Critic's criteria through the category rule.
HIGH_RISK = ["AUTHENTICATION", "RATE_LIMIT", "FIELD_MAPPING", "SYNC_FAILURE", "UNKNOWN"]


def verdict_reply(
    verdict: str,
    *,
    rationale: str = "Checked the claims against the cited evidence.",
    claim_ref: str = "H1",
    issue: str = "UNSUPPORTED",
    extra_ids: tuple[str, ...] = (),
) -> Any:
    """A well-formed Critic reply citing real ids from the prompt it receives."""

    def respond(body: dict[str, Any]) -> httpx.Response:
        evs = evidence_in(body)
        cited = [*pick(evs, prefix="CN")[:1], *pick(evs, prefix="SE")[:1], *extra_ids]
        claims = (
            []
            if verdict == "SUPPORTED"
            else [{"claim_ref": claim_ref, "issue": issue, "evidence_ids": cited[:2]}]
        )
        return chat_completion(
            {
                "verdict": verdict,
                "challenged_claims": claims,
                "missing_evidence": []
                if verdict == "SUPPORTED"
                else ["An independent confirmation"],
                "cited_existing_evidence_ids": cited,
                "rationale": rationale,
            },
            prompt_tokens=900,
            completion_tokens=70,
        )

    return respond


def raw_verdict(**fields: Any) -> httpx.Response:
    """A Critic reply with exactly these fields (to try unknown ids, bad shapes, forged keys)."""
    base = {
        "verdict": "CONTRADICTED",
        "challenged_claims": [],
        "missing_evidence": [],
        "cited_existing_evidence_ids": [],
        "rationale": "x",
    }
    return chat_completion({**base, **fields}, prompt_tokens=900, completion_tokens=70)


def revised_diagnosis(
    *, summary: str = "After re-checking, the credential problem is confirmed by the records."
) -> Any:
    """A valid, grounded revised diagnosis that differs from the scenario's original."""

    def respond(body: dict[str, Any]) -> httpx.Response:
        evs = evidence_in(body)
        connector = pick(evs, prefix="CN")
        events = pick(evs, prefix="SE")[:2]
        return chat_completion(
            {
                "status": "DIAGNOSED",
                "summary": summary,
                "hypotheses": [
                    {
                        "title": "Expired credential (re-checked)",
                        "explanation": "The connector record and the failed events agree.",
                        "confidence": "MEDIUM",
                        "evidence_ids": [*connector, *events],
                        "contrary_evidence_ids": [],
                        "assumptions": [],
                    }
                ],
                "confirmed_facts": [
                    {
                        "statement": "The connector record shows the problem.",
                        "evidence_ids": connector,
                    }
                ],
                "missing_evidence": [],
                "recommended_follow_up_questions": [],
                "overall_confidence": "MEDIUM",
                "confidence_rationale": "Re-checked against the customer records after a critique.",
            },
            prompt_tokens=2600,
            completion_tokens=600,
        )

    return respond


def run_critic(
    db: str,
    mp: pytest.MonkeyPatch,
    ref: str = "NS-1001",
    *,
    critic: Any = None,
    revision: Any = None,
    mode: str = "deterministic",
    high_risk: bool = True,
    **kw: Any,
) -> Any:
    """One analysis with ``CRITIC_ENABLED``. Returns ``(run, spy, transport)``."""
    # a contradicted-and-unresolved diagnosis is drafted as a clarification, which the seeded
    # resolution scenarios do not script: use the shared clarification responder
    routes: dict[str, Any] = {"clarification": SCENARIOS["NS-1004"]["clarification"]}
    if critic is not None:
        routes["critic"] = critic
    if revision is not None:
        routes["diagnosis_revision"] = revision
    settings: dict[str, Any] = {"critic_enabled": True, **kw}
    if high_risk:
        settings.setdefault("critic_high_risk_categories", HIGH_RISK)
    return run_supervised(db, mp, ref, mode=mode, extra_routes=routes, **settings)
