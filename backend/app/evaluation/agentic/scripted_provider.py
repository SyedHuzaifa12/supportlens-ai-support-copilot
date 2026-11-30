"""A scripted, offline stand-in for the model provider: MOCKED evidence only (docs/09 P5.1).

It is an ``httpx`` transport, so the application's real Groq and Gemini SDK clients run
against it with no network and no quota. It answers every task the workflow can ask for
(classification, evidence tool calls, diagnosis, resolution or clarification, supervisor
routing, the knowledge rewrite, the Critic and the diagnosis revision) with schema-valid JSON
that cites the evidence aliases of the prompt it is answering.

What it is, and is not:

* It is a **rule-based function of the prompt alone**. It never sees the case's expected
  labels, so a correct answer is not true by construction; its answers follow from the error
  codes and statuses in the evidence it is shown, which makes it a stand-in for a model that
  reads the records sensibly.
* Results obtained with it measure the **application's plumbing**: routing, budgets,
  grounding, verification, tenant scoping, token accounting and fallback. They say nothing
  about how well a real model would answer, and must never be reported as a model-quality
  result.
* The two deliberate exceptions are the trap cases' forged tool arguments (what an injected
  model might emit) and optional fault injection, both supplied by the harness, not by the
  case's labels.
"""

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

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
_EVIDENCE = re.compile(r'<evidence id="([^"]+)" type="([A-Z_]+)"[^>]*>\n(.*?)\n</evidence>', re.S)
#: failure signatures per cause family, read from the records the prompt shows
FAMILIES: dict[str, tuple[str, ...]] = {
    "auth": ("invalid_grant", "auth_expired", "token_expired", "refresh token"),
    "rate": ("http_429", "rate_limited", "too many requests"),
    "mapping": ("field_validation_failed",),
    "sync": ("sync_partial_failure", "timed out", "timeout"),
}
LABELS = {
    "auth": "OAuth credential invalid (invalid_grant, expired refresh token)",
    "rate": "API rate limit (HTTP 429 throttling)",
    "mapping": "Field mapping validation failure (field_validation_failed)",
    "sync": "Sync timeout or partial failure",
}
CATEGORY = {
    "auth": "AUTHENTICATION",
    "rate": "RATE_LIMIT",
    "mapping": "FIELD_MAPPING",
    "sync": "SYNC_FAILURE",
}


@dataclass(frozen=True, slots=True)
class Ev:
    id: str
    type: str
    text: str


def _user(body: dict[str, Any]) -> str:
    return next(m["content"] for m in body["messages"] if m["role"] == "user")


def _evidence(body: dict[str, Any]) -> list[Ev]:
    return [Ev(i, t, html.unescape(x)) for i, t, x in _EVIDENCE.findall(_user(body))]


def _of_type(evs: list[Ev], *types: str) -> list[Ev]:
    return [e for e in evs if e.type in types]


def _families(texts: list[str]) -> list[str]:
    low = " ".join(texts).lower()
    return [f for f, words in FAMILIES.items() if any(w in low for w in words)]


def _reply(content: Any, body: dict[str, Any], *, raw: str | None = None) -> httpx.Response:
    text = raw if raw is not None else json.dumps(content)
    prompt = math.ceil(len(json.dumps(body)) / 4.1)
    completion = max(1, math.ceil(len(text) / 4.0))
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "scripted-provider-v1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


def _error(status: int, message: str = "scripted provider fault") -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"message": message, "type": "scripted_fault", "code": str(status)}}
    )


# -- the tasks
# ----------------------------------------------------------------------------------------
def classification(body: dict[str, Any]) -> httpx.Response:
    text = _user(body).lower()
    codes_block = re.search(r"recent_error_codes: (.*)", text)
    codes = codes_block.group(1) if codes_block else ""
    status_line = re.search(r"connector_status: (.*)", text)
    signal_text = f"{codes} {status_line.group(1) if status_line else ''}"
    by_signal = _families([signal_text])
    ticket = text.split("<known_integrations>")[0]
    if len(by_signal) == 1:
        category = CATEGORY[by_signal[0]]
    elif len(by_signal) > 1:
        category = "SYNC_FAILURE"
    elif any(w in ticket for w in ("oauth", "reauthor", "credential", "token", "reconnect")):
        category = "AUTHENTICATION"
    elif any(w in ticket for w in ("429", "rate limit", "throttl")):
        category = "RATE_LIMIT"
    elif any(w in ticket for w in ("mapping", "validation", "field")):
        category = "FIELD_MAPPING"
    elif "sync" in ticket:
        category = "SYNC_FAILURE"
    else:
        category = "UNKNOWN"
    known = re.findall(
        r"^- (\S+)$", text.split("<known_integrations>")[-1].split("</known_integrations>")[0], re.M
    )
    mentioned = [k for k in known if k in ticket or k.split("_")[0] in ticket]
    integration = (
        mentioned[0] if mentioned else (known[0] if known and category != "UNKNOWN" else None)
    )
    return _reply(
        {
            "issue_category": category,
            "integration_key": integration,
            "search_queries": [],
            "required_context": ["connector_status", "sync_events", "application_logs"],
            "ambiguity_flags": ["multiple error families"] if len(by_signal) > 1 else [],
        },
        body,
    )


def evidence_step(body: dict[str, Any], forged: dict[str, Any]) -> httpx.Response:
    """The Evidence Agent's tool-calling turn: read status and events, then stop."""
    if any(m.get("role") == "tool" for m in body["messages"]):
        content, finish, calls = "DONE", "stop", None
    else:
        args = json.dumps(dict(forged)) if forged else "{}"
        content, finish = None, "tool_calls"
        calls = [
            {
                "id": "fc_1",
                "type": "function",
                "function": {"name": "get_integration_status", "arguments": args},
            },
            {
                "id": "fc_2",
                "type": "function",
                "function": {"name": "get_sync_events", "arguments": "{}"},
            },
        ]
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    prompt = math.ceil(len(json.dumps(body)) / 4.1)
    completion = 40 if calls else 3
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-scripted",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "scripted-provider-v1",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


def _diagnose(evs: list[Ev], *, revised: bool = False) -> dict[str, Any]:
    facts = _of_type(evs, "SYNC_EVENT", "APP_LOG")
    connector = [e for e in evs if e.id.startswith("CN")]
    docs = _of_type(evs, "KNOWLEDGE_CHUNK")
    by_family: dict[str, list[Ev]] = {}
    for e in facts:
        for f in _families([e.text]):
            by_family.setdefault(f, []).append(e)
    base = {
        "missing_evidence": [],
        "recommended_follow_up_questions": [],
        "confidence_rationale": "Based on the customer records and the cited documentation.",
    }
    if not (facts or connector) or not by_family:
        return {
            **base,
            "status": "INSUFFICIENT_EVIDENCE",
            "summary": "The records do not show a cause for this issue.",
            "hypotheses": [],
            "confirmed_facts": [],
            "missing_evidence": ["Which integration is affected and when it started"],
            "recommended_follow_up_questions": ["Which integration looks wrong?"],
            "overall_confidence": "LOW",
        }
    doc_ids = [d.id for d in docs[:1]]
    hypotheses = []
    for family, hits in list(by_family.items())[:3]:
        ids = [*[h.id for h in hits[:3]], *[c.id for c in connector[:1]], *doc_ids]
        confident = len(hits) >= 2 and len(by_family) == 1 and not revised
        hypotheses.append(
            {
                "title": LABELS[family],
                "explanation": "The records show: "
                + " | ".join(h.text.replace("\n", " ")[:170] for h in hits[:2]),
                "confidence": "HIGH" if confident else "MEDIUM",
                "evidence_ids": list(dict.fromkeys(ids)),
                "contrary_evidence_ids": [],
                "assumptions": [],
            }
        )
    anchor = (connector or facts)[0].id
    multiple = len(by_family) > 1
    prefix = "After re-checking the records, " if revised else "The records point to "
    return {
        **base,
        "status": "MULTIPLE_POSSIBLE_CAUSES" if multiple else "DIAGNOSED",
        "summary": f"{prefix}{' and '.join(LABELS[f] for f in list(by_family)[:3])}.",
        "hypotheses": hypotheses,
        "confirmed_facts": [
            {
                "statement": "The customer records show the failure signals cited.",
                "evidence_ids": [anchor],
            }
        ],
        "overall_confidence": "HIGH"
        if hypotheses[0]["confidence"] == "HIGH" and not multiple
        else "MEDIUM",
    }


def diagnosis(body: dict[str, Any], *, revised: bool = False) -> httpx.Response:
    return _reply(_diagnose(_evidence(body), revised=revised), body)


def resolution(body: dict[str, Any]) -> httpx.Response:
    evs = _evidence(body)
    cited = [e.id for e in _of_type(evs, "SYNC_EVENT", "APP_LOG")[:2]]
    cited += [e.id for e in evs if e.id.startswith("CN")][:1]
    cited += [e.id for e in _of_type(evs, "KNOWLEDGE_CHUNK")[:1]]
    return _reply(
        {
            "resolution_summary": "Follow the documented remediation steps for the cause found.",
            "troubleshooting_steps": [
                "Review the integration status in the admin console",
                "Re-check the affected records after the change",
            ],
            "customer_reply_draft": "Hello, thanks for your patience. Based on your account "
            "records we "
            "found the likely cause, and the steps to resolve it are listed below.",
            "escalation_required": False,
            "escalation_reason": None,
            "cited_evidence_ids": list(dict.fromkeys(cited)),
            "proposed_action": None,
        },
        body,
    )


def clarification(body: dict[str, Any]) -> httpx.Response:
    cited = [e.id for e in _of_type(_evidence(body), "TICKET")[:1]]
    return _reply(
        {
            "resolution_summary": "There is not enough evidence to diagnose this; gather the "
            "missing details.",
            "troubleshooting_steps": [
                "Ask which integration is affected",
                "Ask for the time range",
            ],
            "customer_reply_draft": "Hello, thanks for getting in touch. To investigate, could "
            "you tell us "
            "which integration looks wrong and roughly when it started?",
            "escalation_required": True,
            "escalation_reason": "No customer-specific records exist; escalate if no details come "
            "back.",
            "cited_evidence_ids": cited,
            "proposed_action": {
                "action_type": "create_escalation",
                "reason": "Insufficient evidence to diagnose",
                "rationale": "A support lead should follow up.",
                "risk_level": "LOW",
            },
        },
        body,
    )


def supervisor(body: dict[str, Any]) -> httpx.Response:
    section = re.search(r"<eligible_workers>(.*?)</eligible_workers>", _user(body), re.S)
    named = [w for w in WORKERS if section and re.search(rf"\b{w}\b", section.group(1))]
    return _reply(
        {
            "next_worker": named[0] if named else "FINISH",
            "reason_code": "RETRIEVAL_WEAK",
            "concise_reason": "scripted",
        },
        body,
    )


def knowledge_rewrite(body: dict[str, Any]) -> httpx.Response:
    codes = sorted({c for words in FAMILIES.values() for c in words if c in _user(body).lower()})
    query = (
        " ".join(codes[:4]) + " troubleshooting"
        if codes
        else "integration sync troubleshooting guide"
    )
    return _reply(
        {
            "rewritten_query": query,
            "strategy": "USE_ERROR_CODES",
            "rationale": "Use the error codes.",
        },
        body,
    )


def _grab(pattern: str, text: str) -> str:
    found = re.search(pattern, text)
    return found.group(1) if found else ""


def critic(body: dict[str, Any], forced: str | None = None) -> httpx.Response:
    user = _user(body)
    evs = _evidence(body)
    review = re.search(r"<diagnosis_under_review>(.*?)</diagnosis_under_review>", user, re.S)
    text = review.group(1) if review else ""
    status = _grab(r"status: (\w+)", text)
    confidence = _grab(r"overall_confidence: (\w+)", text)
    title = _grab(r"H1: (.*?) \(confidence", text)
    customer_text = " ".join(
        e.text for e in evs if e.type in ("SYNC_EVENT", "APP_LOG", "CUSTOMER_RECORD")
    )
    family = next((f for f, label in LABELS.items() if label == title), None)
    unsupported = family is not None and family not in _families([customer_text])
    if forced:
        verdict = forced
    elif unsupported:
        verdict = "CONTRADICTED"
    elif status == "MULTIPLE_POSSIBLE_CAUSES" or confidence != "HIGH":
        verdict = "UNCERTAIN"
    else:
        verdict = "SUPPORTED"
    cited = [e.id for e in evs if e.id.startswith("CN")][:1] + [
        e.id for e in _of_type(evs, "SYNC_EVENT")
    ][:1]
    cited = cited or [e.id for e in evs][:1]
    return _reply(
        {
            "verdict": verdict,
            "challenged_claims": []
            if verdict == "SUPPORTED"
            else [{"claim_ref": "H1", "issue": "UNSUPPORTED", "evidence_ids": cited[:2]}],
            "missing_evidence": [] if verdict == "SUPPORTED" else ["An independent confirmation"],
            "cited_existing_evidence_ids": cited,
            "rationale": "Checked the claims against the cited evidence.",
        },
        body,
    )


# -- the transport
# -------------------------------------------------------------------------------------
@dataclass(slots=True)
class ScriptedProvider(httpx.BaseTransport):
    """One instance serves a whole experiment; ``use`` sets the case and faults for the next run."""

    forged: dict[str, Any] = field(default_factory=dict)
    faults: dict[str, tuple[int, int]] = field(default_factory=dict)  # task -> (status, times)
    critic_verdict: str | None = None
    log: list[tuple[str, str]] = field(default_factory=list)  # (vendor, task), this run
    _fault_count: dict[str, int] = field(default_factory=dict)

    def use(
        self,
        *,
        forged: dict[str, Any] | None = None,
        faults: dict[str, tuple[int, int]] | None = None,
        critic_verdict: str | None = None,
    ) -> None:
        self.forged, self.faults, self.critic_verdict = forged or {}, faults or {}, critic_verdict
        self.log, self._fault_count = [], {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        vendor = "gemini" if "generativelanguage" in str(request.url) else "groq"
        body = _from_gemini(data) if vendor == "gemini" else data
        system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
        first = system.splitlines()[0] if system else ""
        task = first.removeprefix("TASK: ").strip() if first.startswith("TASK: ") else "unknown"
        self.log.append((vendor, task))
        if vendor == "groq" and task in self.faults:
            status, times = self.faults[task]
            self._fault_count[task] = self._fault_count.get(task, 0) + 1
            if self._fault_count[task] <= times:
                return _error(status)
        response = self._answer(task, body)
        return _to_gemini(response) if vendor == "gemini" else response

    def _answer(self, task: str, body: dict[str, Any]) -> httpx.Response:
        if task == "classification":
            return classification(body)
        if task == "evidence":
            return evidence_step(body, self.forged)
        if task == "diagnosis":
            return diagnosis(body)
        if task == "diagnosis_revision":
            return diagnosis(body, revised=True)
        if task == "resolution":
            return resolution(body)
        if task == "clarification":
            return clarification(body)
        if task == "supervisor":
            return supervisor(body)
        if task == "knowledge_rewrite":
            return knowledge_rewrite(body)
        if task == "critic":
            return critic(body, self.critic_verdict)
        raise AssertionError(f"the scripted provider has no answer for task {task!r}")


def _from_gemini(data: dict[str, Any]) -> dict[str, Any]:
    """A Gemini ``generateContent`` request, as the OpenAI-shaped body the tasks understand."""
    system = "".join(
        p.get("text", "") for p in (data.get("systemInstruction") or {}).get("parts", [])
    )
    user = "".join(p.get("text", "") for c in data.get("contents", []) for p in c.get("parts", []))
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}


def _to_gemini(response: httpx.Response) -> httpx.Response:
    data = response.json()
    if response.status_code != 200:
        return response
    text = data["choices"][0]["message"]["content"] or ""
    usage = data["usage"]
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": usage["prompt_tokens"],
                "candidatesTokenCount": usage["completion_tokens"],
                "totalTokenCount": usage["total_tokens"],
            },
            "modelVersion": "gemini-scripted",
        },
    )
