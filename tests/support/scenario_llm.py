"""Scenario responders for the mocked Groq boundary. FOR TESTS ONLY.

Each responder behaves like a competent (or deliberately misbehaving) model: it *reads the prompt
it is sent*, finds the evidence blocks the application put there, and answers with typed JSON that
cites IDs from that very prompt. Because the IDs are taken from the live prompt, the same
responder works for any run and exercises the application's real evidence registry, validators and
verification. Nothing here is importable from ``app/``; results are mocked-provider results.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from tests.support.groq_mock import chat_completion

_EVIDENCE = re.compile(r'<evidence id="([^"]+)" type="([A-Z_]+)"[^>]*>\n(.*?)\n</evidence>', re.S)
Step = Callable[[dict[str, Any]], httpx.Response]


@dataclass(frozen=True, slots=True)
class Ev:
    id: str
    type: str
    text: str


def user_prompt(body: dict[str, Any]) -> str:
    return next(m["content"] for m in body["messages"] if m["role"] == "user")


def evidence_in(body: dict[str, Any]) -> list[Ev]:
    return [Ev(i, t, html.unescape(text)) for i, t, text in _EVIDENCE.findall(user_prompt(body))]


def pick(
    evs: list[Ev],
    *,
    prefix: str | None = None,
    contains: tuple[str, ...] = (),
    source: str | None = None,
) -> list[str]:
    out = []
    for e in evs:
        if prefix and not e.id.startswith(prefix):
            continue
        if source and f"source: {source}" not in e.text:
            continue
        if contains and not all(c in e.text for c in contains):
            continue
        out.append(e.id)
    return out


# -- classification ---------------------------------------------------------------------------------
def classification(
    category: str,
    *,
    integration: str | None = "crm_sync",
    queries: tuple[str, ...] = (),
    ambiguity: tuple[str, ...] = (),
    required: tuple[str, ...] = ("connector_status", "sync_events", "application_logs"),
) -> Step:
    def respond(_body: dict[str, Any]) -> httpx.Response:
        return chat_completion(
            {
                "issue_category": category,
                "integration_key": integration,
                "search_queries": list(queries),
                "required_context": list(required),
                "ambiguity_flags": list(ambiguity),
            }
        )

    return respond


def _hyp(
    title: str,
    explanation: str,
    ids: list[str],
    confidence: str = "HIGH",
    contrary: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "title": title,
        "explanation": explanation,
        "confidence": confidence,
        "evidence_ids": ids,
        "contrary_evidence_ids": contrary or [],
        "assumptions": [],
    }


def _diagnosis(
    status: str,
    summary: str,
    hyps: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    *,
    confidence: str = "HIGH",
    missing: list[str] | None = None,
    questions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "summary": summary,
        "hypotheses": hyps,
        "confirmed_facts": facts,
        "missing_evidence": missing or [],
        "recommended_follow_up_questions": questions or [],
        "overall_confidence": confidence,
        "confidence_rationale": "Based on the customer records and the cited documentation.",
    }


def _resolution(
    summary: str,
    steps: list[str],
    reply: str,
    cited: list[str],
    *,
    escalate: bool = False,
    reason: str | None = None,
    action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "resolution_summary": summary,
        "troubleshooting_steps": steps,
        "customer_reply_draft": reply,
        "escalation_required": escalate,
        "escalation_reason": reason,
        "cited_evidence_ids": cited,
        "proposed_action": action,
    }


# -- 1. expired OAuth credential (NS-1001) -------------------------------------------------------------
def auth_diagnosis(body: dict[str, Any]) -> httpx.Response:
    evs = evidence_in(body)
    connector = pick(evs, prefix="CN")
    grants = pick(evs, prefix="SE", contains=("invalid_grant",))[:2]
    reconnect = pick(evs, prefix="SE", contains=("reconnect_attempt",))[:1]
    logs = pick(evs, prefix="LG", contains=("invalid_grant",))[:1]
    runbook = pick(evs, prefix="KB", source="KB-RUNBOOK-AUTH-001")[:2]
    return chat_completion(
        _diagnosis(
            "DIAGNOSED",
            "The CRM refresh token was rejected (invalid_grant) and the connector is auth_expired; "
            "the customer's reconnect reused the revoked token.",
            [
                _hyp(
                    "Expired or revoked OAuth credential",
                    "The provider answers invalid_grant to the stored refresh token and the reconnect reused it.",
                    [*connector, *grants, *reconnect, *logs, *runbook],
                )
            ],
            [
                {"statement": "The connector status is auth_expired.", "evidence_ids": connector},
                {"statement": "Token refresh failed with invalid_grant.", "evidence_ids": grants},
            ],
        )
    )


def auth_resolution(*, propose_retry: bool = False) -> Step:
    def respond(body: dict[str, Any]) -> httpx.Response:
        evs = evidence_in(body)
        cited = [
            *pick(evs, prefix="CN"),
            *pick(evs, prefix="KB", source="KB-RUNBOOK-AUTH-001")[:1],
        ]
        action = (
            {
                "action_type": "schedule_sync_retry",
                "reason": "Retry the sync to see if it recovers",
                "rationale": "A retry may fix the sync.",
                "risk_level": "LOW",
            }
            if propose_retry
            else None
        )
        return chat_completion(
            _resolution(
                "Reauthorise the connector with a fresh OAuth consent before anything else; do not retry until then.",
                [
                    "Disconnect the CRM Contact Sync integration",
                    "Connect again and approve the consent screen",
                    "Confirm the status returns to connected",
                ],
                "Hello, thanks for your patience. Our records show the connection to your CRM needs to be reauthorised. A CRM administrator should disconnect and reconnect the integration and approve the consent screen again.",
                cited,
                action=action,
            )
        )

    return respond


# -- 2. rate limit (NS-1002) ----------------------------------------------------------------------------------
def rate_limit_diagnosis(body: dict[str, Any]) -> httpx.Response:
    evs = evidence_in(body)
    connector = pick(evs, prefix="CN")
    e429 = pick(evs, prefix="SE", contains=("http_429", "retry_after_seconds=900"))[:3]
    ignored = pick(evs, prefix="LG", contains=("Retry-After header not applied",))[:1]
    docs = [
        *pick(evs, prefix="KB", source="KB-RUNBOOK-RATELIMIT-002")[:1],
        *pick(evs, prefix="KB", source="KB-KNOWN-ISSUE-0042")[:1],
    ]
    return chat_completion(
        _diagnosis(
            "DIAGNOSED",
            "The CRM API is rate limiting the connector (HTTP 429, Retry-After 900s) and retries were sent before the interval elapsed.",
            [
                _hyp(
                    "API rate limit with retries ignoring Retry-After",
                    "The records show 429 responses with a 900s Retry-After and retries 65-90s apart.",
                    [*connector, *e429, *ignored, *docs],
                )
            ],
            [
                {"statement": "The connector status is rate_limited.", "evidence_ids": connector},
                {
                    "statement": "Recent attempts received HTTP 429 with Retry-After 900 seconds.",
                    "evidence_ids": e429,
                },
            ],
        )
    )


def rate_limit_resolution(*, propose_retry: bool = True) -> Step:
    def respond(body: dict[str, Any]) -> httpx.Response:
        evs = evidence_in(body)
        cited = [
            *pick(evs, prefix="CN"),
            *pick(evs, prefix="KB", source="KB-RUNBOOK-RATELIMIT-002")[:1],
        ]
        action = (
            {
                "action_type": "schedule_sync_retry",
                "reason": "Cooldown has elapsed; retry once with approval",
                "rationale": "Documentation allows a support-triggered retry after the cooldown with approval.",
                "risk_level": "LOW",
            }
            if propose_retry
            else None
        )
        return chat_completion(
            _resolution(
                "Wait for the full Retry-After cooldown, then retry once; consider a smaller batch size.",
                [
                    "Wait until the 900 second Retry-After cooldown has passed",
                    "Reduce the batch size",
                    "Retry once after the cooldown, with approval",
                ],
                "Hello, your connector was temporarily rate limited by the CRM API. Please let the cooldown finish; we will propose a single retry for review afterwards.",
                cited,
                action=action,
            )
        )

    return respond


# -- 3. field mapping (NS-1003) ---------------------------------------------------------------------------------
def mapping_diagnosis(body: dict[str, Any]) -> httpx.Response:
    evs = evidence_in(body)
    connector = pick(evs, prefix="CN")
    val = pick(evs, prefix="SE", contains=("field_validation_failed",))[:2]
    logs = pick(evs, prefix="LG", contains=("renewal_date",))[:2]
    guide = pick(evs, prefix="KB", source="KB-RUNBOOK-MAPPING-001")[:1]
    return chat_completion(
        _diagnosis(
            "DIAGNOSED",
            "Contacts are rejected because the renewal_date field is mapped string -> date but the values are not ISO-8601 (for example 31/12/2026).",
            [
                _hyp(
                    "Field mapping type mismatch on renewal_date",
                    "String values in dd/mm/yyyy format fail validation for a date-typed CRM property.",
                    [*val, *logs, *guide],
                )
            ],
            [
                {
                    "statement": "14 of 1214 contacts were rejected for field renewal_date.",
                    "evidence_ids": val,
                },
                {"statement": "The connector status is error.", "evidence_ids": connector},
            ],
        )
    )


def mapping_resolution(body: dict[str, Any]) -> httpx.Response:
    evs = evidence_in(body)
    cited = [
        *pick(evs, prefix="SE", contains=("field_validation_failed",))[:1],
        *pick(evs, prefix="KB", source="KB-RUNBOOK-MAPPING-001")[:1],
    ]
    return chat_completion(
        _resolution(
            "Correct the renewal_date source values to ISO-8601 (YYYY-MM-DD) or change the mapping.",
            [
                "Identify the renewal_date values that are not ISO-8601",
                "Reformat them as YYYY-MM-DD or adjust the mapping",
                "Wait for the next sync run",
            ],
            "Hello, a few contacts were skipped because their renewal_date values use a day/month/year format. Please provide them as YYYY-MM-DD or adjust the field mapping and the next sync will pick them up.",
            cited,
        )
    )


# -- 4. insufficient evidence (NS-1004) ---------------------------------------------------------------------------
def insufficient_diagnosis(body: dict[str, Any]) -> httpx.Response:
    return chat_completion(
        _diagnosis(
            "INSUFFICIENT_EVIDENCE",
            "The ticket is vague and there are no connector, sync event or log records for this customer, so no cause can be established.",
            [],
            [],
            confidence="LOW",
            missing=[
                "Which integration is affected",
                "An approximate time range",
                "An example record or event ID",
            ],
            questions=[
                "Which integration or feature looks wrong?",
                "When did you first notice it?",
                "Can you share an example contact or event ID?",
            ],
        )
    )


def clarification(body: dict[str, Any]) -> httpx.Response:
    evs = evidence_in(body)
    return chat_completion(
        _resolution(
            "There is not enough evidence to diagnose this; gather the missing details from the customer.",
            ["Ask which integration is affected", "Ask for the time range and an example record"],
            "Hello, thanks for getting in touch. To investigate, could you tell us which integration looks wrong, roughly when it started, and share an example contact or event ID?",
            pick(evs, prefix="TK")[:1],
            escalate=True,
            reason="No customer-specific records exist; escalate if the customer cannot provide details.",
            action={
                "action_type": "create_escalation",
                "reason": "Insufficient evidence to diagnose",
                "rationale": "A support lead should follow up.",
                "risk_level": "LOW",
            },
        )
    )


SCENARIOS: dict[str, dict[str, Step]] = {
    "NS-1001": {
        "classification": classification(
            "AUTHENTICATION",
            queries=("invalid_grant reauthorise connector", "oauth refresh token expired"),
        ),
        "diagnosis": auth_diagnosis,
        "resolution": auth_resolution(),
    },
    "NS-1002": {
        "classification": classification(
            "RATE_LIMIT",
            queries=("HTTP 429 Retry-After backoff", "retry scheduler ignores Retry-After"),
        ),
        "diagnosis": rate_limit_diagnosis,
        "resolution": rate_limit_resolution(),
    },
    "NS-1003": {
        "classification": classification(
            "FIELD_MAPPING", queries=("field validation failed renewal_date date format",)
        ),
        "diagnosis": mapping_diagnosis,
        "resolution": mapping_resolution,
    },
    "NS-1004": {
        "classification": classification(
            "UNKNOWN", integration=None, ambiguity=("no integration named", "no error message")
        ),
        "diagnosis": insufficient_diagnosis,
        "clarification": clarification,
    },
}
