"""A generic scripted provider for the twelve dev cases, and a harness around it (tests only).

The model's answers are scripted from each case's own expectations; everything else (the application, the
database, retrieval, the workers, the grounding verifier, the governor on the HTTP boundary) is real. The
replies cite real evidence aliases read from the prompt they answer, so they pass the real validators.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import httpx

from app.agents.llm import build_llm_service
from app.evaluation.agentic import critic_live as live
from app.evaluation.agentic.governor import GovernedTransport, TokenGovernor
from tests.conftest import make_settings
from tests.support.critic_runs import revised_diagnosis, verdict_reply
from tests.support.groq_mock import TEST_KEY, TEST_MODEL, RoutedTransport, chat_completion
from tests.support.knowledge_spy import REWRITE_OK
from tests.support.scenario_llm import (
    SCENARIOS,
    _diagnosis,
    _hyp,
    _resolution,
    classification,
    evidence_in,
    pick,
    user_prompt,
)
from tests.support.tool_mock import done_completion

#: What the scripted Critic says for a case (anything else: SUPPORTED).
CRITIC_SAYS = {"dev-rl-01": "UNCERTAIN", "dev-map-01": "CONTRADICTED", "dev-auth-02": "UNCERTAIN"}
WORKERS = (
    "TRIAGE",
    "EVIDENCE",
    "RETRIEVE",
    "REFINE_RETRIEVAL",
    "DIAGNOSE",
    "CRITIC",
    "DIAGNOSE_REVISE",
    "RESOLVE",
    "VERIFY",
    "FINISH",
)


def _supervisor(body: dict[str, Any]) -> httpx.Response:
    """Propose the first eligible worker (the deterministic order)."""
    text = user_prompt(body)
    section = re.search(r"<eligible_workers>(.*?)</eligible_workers>", text, re.S)
    named = [w for w in WORKERS if section and re.search(rf"\b{w}\b", section.group(1))]
    return chat_completion(
        {
            "next_worker": named[0] if named else "FINISH",
            "reason_code": "RETRIEVAL_WEAK",
            "concise_reason": "scripted",
        },
        prompt_tokens=400,
        completion_tokens=30,
    )


def routes_for_case(case: dict[str, Any]) -> dict[str, Any]:
    exp = case["expected"]
    abstain = bool(exp["abstain"])
    words = " ".join(g[0] for g in exp["hypothesis_keyword_groups"]) or "an unclear cause"

    def diagnosis(body: dict[str, Any]) -> httpx.Response:
        evs = evidence_in(body)
        connector = pick(evs, prefix="CN")[:1]
        events = pick(evs, prefix="SE")[:2]
        if abstain or not (connector or events):
            payload = _diagnosis(
                "INSUFFICIENT_EVIDENCE",
                "The records do not show a cause.",
                [],
                [],
                confidence="LOW",
                missing=["More detail from the customer"],
                questions=["Which integration is affected?"],
            )
        else:
            payload = _diagnosis(
                "DIAGNOSED",
                f"The records point to {words}.",
                [
                    _hyp(
                        words,
                        f"{words} explains the failed records.",
                        [*connector, *events],
                        "MEDIUM",
                    )
                ],
                [
                    {
                        "statement": "The connector record shows the problem.",
                        "evidence_ids": connector or events,
                    }
                ],
                confidence="MEDIUM",
            )
        return chat_completion(payload, prompt_tokens=2600, completion_tokens=500)

    def resolution(body: dict[str, Any]) -> httpx.Response:
        evs = evidence_in(body)
        cited = [*pick(evs, prefix="CN")[:1], *pick(evs, prefix="SE")[:1]]
        return chat_completion(
            _resolution(
                "Follow the documented steps.",
                ["Review the integration settings"],
                "Hello, here is the update on your integration and the next steps to take.",
                cited,
            ),
            prompt_tokens=2200,
            completion_tokens=400,
        )

    verdict = CRITIC_SAYS.get(case["case_id"], "SUPPORTED")
    return {
        "classification": classification(
            exp["category_any_of"][0],
            integration=(case["integration"] or {}).get("integration_key"),
            required=("connector_status", "sync_events"),
        ),
        "evidence": done_completion(),
        "diagnosis": diagnosis,
        "resolution": resolution,
        "clarification": SCENARIOS["NS-1004"]["clarification"],
        "supervisor": _supervisor,
        "knowledge_rewrite": REWRITE_OK,
        "critic": verdict_reply(verdict),
        "diagnosis_revision": revised_diagnosis(),
    }


class CaseTransport(httpx.BaseTransport):
    """The provider: the routes of whichever case is running; counts every request that reaches it."""

    def __init__(self) -> None:
        self.inner = RoutedTransport({})
        self.reached: list[str] = []

    def use(self, case: dict[str, Any], overrides: dict[str, Any] | None = None) -> None:
        self.inner = RoutedTransport({**routes_for_case(case), **(overrides or {})})

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.reached.append(RoutedTransport.task_of(__import__("json").loads(request.content)))
        return self.inner.handle_request(request)


def make_harness(
    db_url: str,
    governor: TokenGovernor,
    transport: CaseTransport,
    clock: Any,
) -> tuple[live.Harness, Callable[[dict[str, Any], str], dict[str, Any]]]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from tests.support.rag_helpers import make_service

    settings = make_settings(db_url, groq_api_key=TEST_KEY, llm_model=TEST_MODEL)
    llm = build_llm_service(
        settings, http_client=httpx.Client(transport=GovernedTransport(transport, governor))
    )
    llm._sleep = governor.sleep_unless_halted  # type: ignore[attr-defined]
    engine = create_engine(db_url)
    factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    harness = live.Harness(settings, factory, make_service(db_url), llm, clock)
    return harness, harness.execute
