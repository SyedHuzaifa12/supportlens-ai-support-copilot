"""The Critic: one independent review of a diagnosis, and at most one revision (docs/09 section 9).

Two workers, both optional and both behind ``CRITIC_ENABLED``.

:func:`make_critic_node` reviews a diagnosis the run already has, against the evidence the run
already has. It receives the diagnosis, the evidence sections and the allowed evidence ids,
and nothing else: no tools, no retrieval. Its structured
:class:`~app.schemas.agentic.CriticVerdict` is validated by code (every cited id must be in
the registry) and then *applied by code*:

* ``SUPPORTED``: nothing changes.
* ``UNCERTAIN``: the confidence is lowered one level in code and the adjustment is recorded.
* ``CONTRADICTED``: one revision is owed. The critic's own text never enters the diagnosis.

:func:`make_revision_node` runs after ``CONTRADICTED``, once. It asks the diagnosis model
again with the critique as untrusted data and accepts the answer only if it passes the
existing evidence-grounding validator (:func:`app.agents.nodes.diagnose.evidence_problems`)
and actually differs from the contradicted diagnosis. Anything else (a skipped, failed,
unsupported or unchanged revision) turns the diagnosis into ``NEEDS_HUMAN_REVIEW`` with the
visible adjustment ``critic_contradicted_unresolved``.

There is no loop: the Critic never runs twice and its verdict is never re-requested after the
revision. The final verifier still runs after either worker. Both workers make exactly one
provider request (``single_attempt``) and never use the fallback provider, so their cost is
bounded by a check made *before* the call from the real size of the prompt
(:func:`app.agents.budgets.estimate_call_tokens`). The run budget and deadline are enforced
here, in every orchestration mode.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from app.agents.budgets import (
    RunBudget,
    estimate_call_tokens,
    fits_budget,
    tokens_used,
)
from app.agents.evidence import EvidenceRegistry
from app.agents.json_schema import provider_json_schema
from app.agents.llm import LLMError
from app.agents.nodes.common import WorkflowDeps, tenant_of
from app.agents.nodes.diagnose import MAX_OUTPUT_TOKENS as DIAGNOSIS_MAX_OUTPUT_TOKENS
from app.agents.nodes.diagnose import evidence_problems
from app.agents.nodes.retrieve import retrieval_note
from app.agents.prompting import render_critic_user, render_revision_user
from app.agents.prompts import load_critic_prompt, load_diagnosis_revision_prompt
from app.agents.state import SupportLensState
from app.core.logging import get_logger
from app.schemas.agentic import (
    CriticRevision,
    CriticSummary,
    CriticVerdict,
    FallbackEvent,
)
from app.schemas.analysis import (
    DiagnosisResult,
    KnowledgeCitation,
    RetrievalSummary,
    TicketClassification,
)
from app.schemas.context import CustomerContext, TicketSnapshot

log = get_logger(__name__)

NODE_CRITIC = "critique_diagnosis"
NODE_REVISE = "revise_diagnosis"
OWNS = frozenset({"critique", "diagnosis"})

#: The critique is short structured data; gpt-oss spends part of the cap on reasoning.
CRITIC_MAX_OUTPUT_TOKENS = 800
#: The revision is a full diagnosis, so it has the diagnosis agent's own output cap.
REVISION_MAX_OUTPUT_TOKENS = DIAGNOSIS_MAX_OUTPUT_TOKENS

CRITERIA_NOT_MET = "CRITERIA_NOT_MET"
UNRESOLVED_ADJUSTMENT = "critic_contradicted_unresolved"
REVISED_ADJUSTMENT = "critic_contradicted_diagnosis_revised"

_LOWER = {"HIGH": "MEDIUM", "MEDIUM": "LOW", "LOW": "LOW"}


# --------------------------------------------------------------------------------------------
# pure rules
# --------------------------------------------------------------------------------------------
def critic_criteria_met(
    diagnosis: Mapping[str, Any] | None, category: str | None, high_risk: frozenset[str]
) -> bool:
    """Plan section 9 gating: LOW/MEDIUM confidence, multiple causes, or a high-risk category."""
    if not diagnosis:
        return False
    status = diagnosis.get("status")
    confidence = diagnosis.get("overall_confidence")
    return bool(
        (status == "DIAGNOSED" and confidence in ("LOW", "MEDIUM"))
        or status == "MULTIPLE_POSSIBLE_CAUSES"
        or (category is not None and category in high_risk)
    )


def lower_confidence(confidence: str) -> str:
    """One level down (HIGH to MEDIUM to LOW); LOW stays LOW."""
    return _LOWER[confidence]


def critic_problems(verdict: CriticVerdict, registry: EvidenceRegistry) -> list[str]:
    """Every evidence id the critic cites must already exist in this run's registry.

    The Critic reviews evidence; it never adds any. An id outside the registry makes the whole
    verdict invalid (it is not trimmed or mapped to something real).
    """
    cited = [
        *verdict.cited_existing_evidence_ids,
        *(i for claim in verdict.challenged_claims for i in claim.evidence_ids),
    ]
    unknown = [i for i in dict.fromkeys(cited) if i not in registry]
    if not unknown:
        return []
    return [f"these evidence ids are not in <allowed_evidence_ids>: {', '.join(unknown[:4])}"]


def review_notice() -> DiagnosisResult:
    """The diagnosis a contradicted, unresolved run carries.

    Generic by design: none of the Critic's own text is copied into it."""
    return DiagnosisResult(
        status="NEEDS_HUMAN_REVIEW",
        summary=(
            "The automated diagnosis was withheld because an independent evidence check found it "
            "contradicted and a revision could not resolve it. A support engineer must review this "
            "ticket."
        ),
        missing_evidence=["An independent check contradicted the automated diagnosis"],
        overall_confidence="LOW",
        confidence_rationale=(
            "The diagnosis was contradicted by an independent evidence check, so no conclusion is "
            "presented."
        ),
    )


def revision_pending(state: SupportLensState | Mapping[str, Any]) -> bool:
    """True exactly when a ``CONTRADICTED`` verdict is waiting for its one revision."""
    raw = state.get("critique") or {}
    return (
        raw.get("consequence") == "REVISION_PENDING"
        and raw.get("revision", {}).get("outcome") is None
    )


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _event(reason: str) -> dict[str, Any]:
    return FallbackEvent(component="critic", reason_code=reason[:120]).model_dump(mode="json")


def _call_deadline(deps: WorkflowDeps, seconds: int) -> float:
    return min(deps.deadline, deps.monotonic() + seconds)


def _schema_chars(model: type[Any], aliases: Mapping[str, str]) -> int:
    return len(json.dumps(provider_json_schema(model, evidence_ids=list(aliases))))


def _run_inputs(
    state: SupportLensState,
) -> tuple[TicketSnapshot, TicketClassification, CustomerContext, list[KnowledgeCitation], str]:
    ticket = TicketSnapshot.model_validate(state["ticket"])
    classification = TicketClassification.model_validate(state["classification"])
    ctx = CustomerContext.model_validate(state["customer_context"])
    citations = [KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])]
    note = retrieval_note(RetrievalSummary.model_validate(state.get("retrieval_diagnostics", {})))
    return ticket, classification, ctx, citations, note


def _skipped(reason: str, *, event: bool) -> dict[str, Any]:
    update: dict[str, Any] = {
        "critique": CriticSummary(invoked=False, skipped_reason=reason[:60]).model_dump(mode="json")
    }
    if event:  # a budget skip is a visible fallback; "criteria not met" is just the rule at work
        update["fallback_events"] = [_event(f"CRITIC_SKIPPED:{reason}")]
    return update


# --------------------------------------------------------------------------------------------
# the Critic
# --------------------------------------------------------------------------------------------
def make_critic_node(deps: WorkflowDeps) -> Any:
    settings = deps.settings
    budget = RunBudget.from_settings(settings)
    high_risk = frozenset(settings.critic_high_risk_categories)

    def node(state: SupportLensState) -> dict[str, Any]:
        tenant_of(state, deps)
        if (state.get("critique") or {}).get("invoked"):
            return {}  # the Critic never runs twice
        diagnosis = DiagnosisResult.model_validate(state["diagnosis"])
        category = (state.get("classification") or {}).get("issue_category")
        if not critic_criteria_met(diagnosis.model_dump(), category, high_risk):
            return _skipped(CRITERIA_NOT_MET, event=False)

        used = tokens_used(state.get("llm_usage", []))
        check = budget.check(
            "CRITIC",
            tokens_used=used,
            seconds_remaining=deps.remaining(),
            steps=int(state.get("steps_taken", 0)),
        )
        if not check.ok:
            return _skipped(check.reason or "OVER_BUDGET", event=True)

        ticket, classification, ctx, citations, note = _run_inputs(state)
        registry = EvidenceRegistry.build(ticket, ctx, citations)
        aliases = registry.alias_map()
        prompt = load_critic_prompt()
        user = render_critic_user(ctx, registry, citations, note, diagnosis)
        estimate = estimate_call_tokens(
            prompt.system,
            user,
            CRITIC_MAX_OUTPUT_TOKENS,
            extra_chars=_schema_chars(CriticVerdict, aliases),
        )
        if not fits_budget(budget, tokens_used=used, estimate=estimate):
            return _skipped("REQUEST_OVER_BUDGET", event=True)

        started = time.perf_counter()
        try:
            result = deps.llm.generate_structured(
                task="critic",
                system=prompt.system,
                user=user,
                schema=CriticVerdict,
                validator=lambda parsed: critic_problems(parsed, registry),
                evidence_ids=list(aliases),
                id_aliases=aliases,
                max_output_tokens=CRITIC_MAX_OUTPUT_TOKENS,
                deadline=_call_deadline(deps, budget.reserves["CRITIC"].seconds),
                single_attempt=True,
                allow_fallback=False,
            )
        except LLMError as exc:
            log.warning("critic_failed", run_id=str(deps.run_id), error=type(exc).__name__)
            failed = CriticSummary(
                invoked=True,
                failure=f"CRITIC_FAILED:{type(exc).__name__}"[:80],
                confidence_before=diagnosis.overall_confidence,
                confidence_after=diagnosis.overall_confidence,
                consequence="NONE",
                prompt_version=prompt.version,
            )
            update: dict[str, Any] = {
                "critique": failed.model_dump(mode="json"),
                "fallback_events": [_event(f"CRITIC_FAILED:{type(exc).__name__}")],
            }
            if exc.usage is not None and (exc.usage.calls or exc.usage.input_tokens):
                update["llm_usage"] = [exc.usage.model_dump()]
                failed.input_tokens = exc.usage.input_tokens
                failed.output_tokens = exc.usage.output_tokens
                update["critique"] = failed.model_dump(mode="json")
            return update  # the diagnosis proceeds unchanged; verification still runs

        verdict: CriticVerdict = result.parsed
        summary = CriticSummary(
            invoked=True,
            verdict=verdict.verdict,
            challenged_claims=verdict.challenged_claims,
            missing_evidence=verdict.missing_evidence,
            cited_evidence_ids=verdict.cited_existing_evidence_ids,
            rationale=verdict.rationale,
            confidence_before=diagnosis.overall_confidence,
            confidence_after=diagnosis.overall_confidence,
            consequence="NONE",
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            prompt_version=prompt.version,
        )
        update = {"llm_usage": [result.usage.model_dump()]}
        if verdict.verdict == "UNCERTAIN":
            lowered = lower_confidence(diagnosis.overall_confidence)
            if lowered != diagnosis.overall_confidence:
                changed = DiagnosisResult.model_validate(
                    {**diagnosis.model_dump(mode="json"), "overall_confidence": lowered}
                )
                update["diagnosis"] = changed.model_dump(mode="json")
                update["policy_adjustments"] = [
                    "critic_uncertain: confidence lowered "
                    f"{diagnosis.overall_confidence} -> {lowered}"
                ]
                summary.confidence_after = lowered  # type: ignore[assignment]
                summary.consequence = "CONFIDENCE_LOWERED"
            else:
                update["policy_adjustments"] = ["critic_uncertain: confidence already LOW"]
        elif verdict.verdict == "CONTRADICTED":
            summary.consequence = "REVISION_PENDING"
        update["critique"] = summary.model_dump(mode="json")
        return update

    return node


# --------------------------------------------------------------------------------------------
# the one revision
# --------------------------------------------------------------------------------------------
def _unresolved(
    summary: CriticSummary, reason: str, usage: Sequence[dict[str, Any]], event: str
) -> dict[str, Any]:
    summary.revision = CriticRevision(
        attempted=summary.revision.attempted,
        outcome="UNRESOLVED",
        reason=reason[:80],
        input_tokens=summary.revision.input_tokens,
        output_tokens=summary.revision.output_tokens,
        prompt_version=summary.revision.prompt_version,
    )
    summary.consequence = "UNRESOLVED_HUMAN_REVIEW"
    summary.confidence_after = "LOW"
    update: dict[str, Any] = {
        "diagnosis": review_notice().model_dump(mode="json"),
        "critique": summary.model_dump(mode="json"),
        "policy_adjustments": [
            f"{UNRESOLVED_ADJUSTMENT}: diagnosis replaced by NEEDS_HUMAN_REVIEW ({reason})"
        ],
        "fallback_events": [_event(event)],
    }
    if usage:
        update["llm_usage"] = list(usage)
    return update


def make_revision_node(deps: WorkflowDeps) -> Any:
    settings = deps.settings
    budget = RunBudget.from_settings(settings)

    def node(state: SupportLensState) -> dict[str, Any]:
        tenant_of(state, deps)
        if not revision_pending(state):
            return {}  # one revision at most, and only after a CONTRADICTED verdict
        summary = CriticSummary.model_validate(state["critique"])
        previous = DiagnosisResult.model_validate(state["diagnosis"])

        used = tokens_used(state.get("llm_usage", []))
        check = budget.check(
            "DIAGNOSE_REVISE",
            tokens_used=used,
            seconds_remaining=deps.remaining(),
            steps=int(state.get("steps_taken", 0)),
        )
        if not check.ok:
            reason = f"SKIPPED:{check.reason}"
            return _unresolved(summary, reason, (), f"CRITIC_REVISION_{reason}")

        ticket, classification, ctx, citations, note = _run_inputs(state)
        registry = EvidenceRegistry.build(ticket, ctx, citations)
        aliases = registry.alias_map()
        prompt = load_diagnosis_revision_prompt()
        user = render_revision_user(
            ticket, classification, ctx, registry, citations, note, previous, summary
        )
        estimate = estimate_call_tokens(
            prompt.system,
            user,
            REVISION_MAX_OUTPUT_TOKENS,
            extra_chars=_schema_chars(DiagnosisResult, aliases),
        )
        if not fits_budget(budget, tokens_used=used, estimate=estimate):
            return _unresolved(
                summary,
                "SKIPPED:REQUEST_OVER_BUDGET",
                (),
                "CRITIC_REVISION_SKIPPED:REQUEST_OVER_BUDGET",
            )

        summary.revision = CriticRevision(attempted=True, prompt_version=prompt.version)
        try:
            result = deps.llm.generate_structured(
                task="diagnosis_revision",
                system=prompt.system,
                user=user,
                schema=DiagnosisResult,
                # the SAME grounding rules the first diagnosis had to pass
                validator=lambda parsed: evidence_problems(parsed, registry, ctx),
                evidence_ids=list(aliases),
                id_aliases=aliases,
                max_output_tokens=REVISION_MAX_OUTPUT_TOKENS,
                deadline=_call_deadline(deps, budget.reserves["DIAGNOSE_REVISE"].seconds),
                single_attempt=True,
                allow_fallback=False,
            )
        except LLMError as exc:
            usage = (
                [exc.usage.model_dump()]
                if exc.usage is not None and (exc.usage.calls or exc.usage.input_tokens)
                else []
            )
            if exc.usage is not None:
                summary.revision.input_tokens = exc.usage.input_tokens
                summary.revision.output_tokens = exc.usage.output_tokens
            reason = f"REVISION_FAILED:{type(exc).__name__}"
            return _unresolved(summary, reason, usage, f"CRITIC_{reason}")

        summary.revision.input_tokens = result.usage.input_tokens
        summary.revision.output_tokens = result.usage.output_tokens
        revised: DiagnosisResult = result.parsed
        usage_entry = [result.usage.model_dump()]
        if revised.model_dump() == previous.model_dump():
            return _unresolved(summary, "UNCHANGED", usage_entry, "CRITIC_REVISION_UNCHANGED")
        summary.revision = summary.revision.model_copy(update={"outcome": "REVISED"})
        summary.consequence = "REVISED"
        summary.confidence_after = revised.overall_confidence
        return {
            "diagnosis": revised.model_dump(mode="json"),
            "critique": summary.model_dump(mode="json"),
            "llm_usage": usage_entry,
            "policy_adjustments": [
                f"{REVISED_ADJUSTMENT}: the diagnosis was revised once after a critique"
            ],
        }

    return node
