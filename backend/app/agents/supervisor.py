"""The Supervisor: governed routing over the workers (docs/09 section 8).

Three layers, from the one that decides everything to the one that is allowed to be wrong:

1. :func:`eligible_workers` - a **pure** policy. For a state it lists the workers that may run next.
   With the optional workers off, every state has exactly one, so the model is never asked.
2. :func:`validate_route` - a **pure** gate that re-checks every proposal in code, whoever made it.
3. :func:`make_supervise_node` - the only effectful part. It asks the model **only when two or more
   workers are eligible**, offers it only the names that are eligible (a strict, per-call schema),
   shows it only a compact code-built summary, and falls back to the deterministic default on any
   failure or rejection. After two bad proposals in one run the model is not asked again.

What a proposal can and cannot do: it can choose *which eligible worker runs next*. It cannot add a
worker, repeat one, skip verification, finish early, spend past a budget, or touch tenant, customer,
role, approval state or tool permissions: none of those is part of its output or of this node's
return value (the trust boundary in ``guarded`` rejects any other key).

Termination is by construction: every worker is dispatched at most once, so a run has at most ten
dispatches whatever the model says (docs/09 section 8.5), and the model is asked at most
``SUPERVISOR_MAX_DECISIONS`` times.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import StringConstraints, create_model

from app.agents.budgets import (
    OPTIONAL_WORKERS,
    RunBudget,
    tokens_used,
)
from app.agents.critic import critic_criteria_met as _criteria
from app.agents.knowledge_agent import assess_retrieval
from app.agents.llm import (
    InvalidAgentOutput,
    LLMError,
    LLMProviderRateLimited,
    LLMProviderRejected,
)
from app.agents.nodes.common import WorkflowDeps
from app.agents.prompting import render_supervisor_user
from app.agents.prompts import load_supervisor_prompt
from app.agents.state import SupportLensState, is_failed
from app.core.logging import get_logger
from app.schemas._base import _Strict
from app.schemas.agentic import (
    CriticSummary,
    FallbackEvent,
    KnowledgeAgentSummary,
    SupervisorDecisionTrace,
)

log = get_logger(__name__)

WorkerName = Literal[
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
]
WORKERS: tuple[str, ...] = (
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
#: Every worker may be dispatched this many times per run. ``FINALIZE`` is not a worker: ``FINISH``
#: is advice that the graph turns into finalisation, and it is only eligible after verification.
WORKER_CAP = 1

MALFORMED = "MALFORMED"
OFF_LIST = "OFF_LIST"
NOT_ELIGIBLE = "NOT_ELIGIBLE"
REPEAT = "REPEAT"
OVER_BUDGET = "OVER_BUDGET"
PREMATURE_FINISH = "PREMATURE_FINISH"
REJECTION_CODES = (MALFORMED, OFF_LIST, NOT_ELIGIBLE, REPEAT, OVER_BUDGET, PREMATURE_FINISH)

SUPERVISOR_MAX_OUTPUT_TOKENS = 500
#: A run that has done this many bad proposals stops asking the model.
STRIKES_BEFORE_DISABLE = 2


class RouteDecision(_Strict):
    """What the supervisor model may answer. A per-call subclass narrows ``next_worker`` to the
    workers that are eligible *now*, so the provider schema itself cannot express anything else."""

    next_worker: WorkerName
    reason_code: Literal[
        "EVIDENCE_SUFFICIENT",
        "RETRIEVAL_WEAK",
        "RETRIEVAL_SUFFICIENT",
        "DIAGNOSIS_LOW_CONFIDENCE",
        "DIAGNOSIS_CLEAR",
        "CRITIQUE_REQUIRES_REVISION",
        "CRITIQUE_NO_ISSUE",
        "PATH_COMPLETE",
    ]
    concise_reason: Annotated[str, StringConstraints(max_length=160)]


def route_schema(eligible: Sequence[str]) -> type[RouteDecision]:
    """The strict reply schema for one decision: ``next_worker`` is an enum of ``eligible`` only."""
    if not eligible:
        raise ValueError("a route schema needs at least one eligible worker")
    if len(set(eligible)) != len(eligible) or not set(eligible) <= set(WORKERS):
        raise ValueError("eligible workers must be distinct, known worker names")
    narrowed: Any = Literal[tuple(eligible)]
    return create_model(
        "RouteDecisionEligible", __base__=RouteDecision, next_worker=(narrowed, ...)
    )


# --------------------------------------------------------------------------------------------
# the pure policy
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """The flags the policy depends on. The graph builder, not the model, decides these."""

    knowledge_enabled: bool = False
    #: The Critic (Phase 4). Off by default; the policy rows for it are exercised by the tests.
    critic_enabled: bool = False
    weak_score_threshold: float | None = None
    min_distinct_docs: int | None = None
    critic_high_risk_categories: frozenset[str] = frozenset()

    @classmethod
    def from_settings(cls, settings: Any) -> PolicyConfig:
        return cls(
            knowledge_enabled=bool(settings.knowledge_agent_enabled),
            critic_enabled=bool(settings.critic_enabled),
            weak_score_threshold=settings.knowledge_weak_score_threshold,
            min_distinct_docs=settings.knowledge_min_distinct_docs,
            critic_high_risk_categories=frozenset(settings.critic_high_risk_categories),
        )


@dataclass(frozen=True, slots=True)
class PolicyView:
    """Everything the policy reads: what already exists, how often each worker ran, the budgets."""

    classified: bool = False
    has_context: bool = False
    has_retrieval: bool = False
    retrieval_weak: bool = False
    #: The criteria that made it weak (``W1_NO_RESULTS``...), computed by code, never by the model.
    weak_criteria: tuple[str, ...] = ()
    has_diagnosis: bool = False
    has_resolution: bool = False
    has_verification: bool = False
    critic_criteria_met: bool = False
    critique_verdict: str | None = None
    failed: bool = False
    steps: int = 0
    tokens_used: int = 0
    seconds_remaining: float = 1e9
    dispatched: Mapping[str, int] = field(default_factory=dict)

    def count(self, worker: str) -> int:
        return int(self.dispatched.get(worker, 0))


def critic_criteria_met(
    diagnosis: Mapping[str, Any] | None, category: str | None, config: PolicyConfig
) -> bool:
    """Plan section 9 gating (the rule lives in :mod:`app.agents.critic`, shared with the node)."""
    return _criteria(diagnosis, category, config.critic_high_risk_categories)


def policy_view(
    state: SupportLensState | Mapping[str, Any], config: PolicyConfig, seconds_remaining: float
) -> PolicyView:
    """Reduce a workflow state to the facts the policy needs. Pure."""
    dispatched: dict[str, int] = {}
    for name in state.get("workers_dispatched", []):
        dispatched[name] = dispatched.get(name, 0) + 1
    has_retrieval = "retrieved_chunks" in state
    weak = False
    criteria: tuple[str, ...] = ()
    if config.knowledge_enabled and has_retrieval:
        assessment = assess_retrieval(
            state,
            weak_score_threshold=config.weak_score_threshold,
            min_distinct_docs=config.min_distinct_docs,
        )
        weak, criteria = assessment.weak, assessment.criteria
    critique = state.get("critique") or {}
    classification = state.get("classification") or {}
    return PolicyView(
        classified=bool(state.get("classification")),
        has_context=bool(state.get("customer_context")),
        has_retrieval=has_retrieval,
        retrieval_weak=weak,
        weak_criteria=criteria,
        has_diagnosis=bool(state.get("diagnosis")),
        has_resolution=bool(state.get("resolution")),
        has_verification=bool(state.get("verification")),
        critic_criteria_met=critic_criteria_met(
            state.get("diagnosis"), classification.get("issue_category"), config
        ),
        critique_verdict=critique.get("verdict"),
        failed=is_failed(state),  # type: ignore[arg-type]
        steps=int(state.get("steps_taken", 0)),
        tokens_used=tokens_used(state.get("llm_usage", [])),
        seconds_remaining=seconds_remaining,
        dispatched=dispatched,
    )


def _eligible(
    view: PolicyView, config: PolicyConfig, budget: RunBudget, *, enforce_budget: bool
) -> list[str]:
    """The table of docs/09 section 8.2, one branch per row.

    ``enforce_budget=False`` is only used to tell OVER_BUDGET from NOT_ELIGIBLE."""

    def free(worker: str) -> bool:
        return view.count(worker) < WORKER_CAP

    def affordable(worker: str) -> bool:
        if not enforce_budget:
            return True
        return budget.check(
            worker,
            tokens_used=view.tokens_used,
            seconds_remaining=view.seconds_remaining,
            steps=view.steps,
        ).ok

    if view.failed:  # a failed run goes to finalisation, never to another worker
        return []
    if not view.classified:
        return ["TRIAGE"] if free("TRIAGE") else []
    if not view.has_context:
        return ["EVIDENCE"] if free("EVIDENCE") else []
    if not view.has_retrieval:
        return ["RETRIEVE"] if free("RETRIEVE") else []
    if not view.has_diagnosis:
        out = ["DIAGNOSE"] if free("DIAGNOSE") else []
        if (
            config.knowledge_enabled
            and view.retrieval_weak
            and free("REFINE_RETRIEVAL")
            and affordable("REFINE_RETRIEVAL")
        ):
            out.append("REFINE_RETRIEVAL")
        return out
    if not view.has_resolution:
        resolve = ["RESOLVE"] if free("RESOLVE") else []
        # A contradicted diagnosis is owed exactly one revision, and it is not a choice: the
        # revision worker itself either revises or turns the diagnosis into NEEDS_HUMAN_REVIEW (it
        # enforces its own budget), so a contradicted diagnosis never reaches resolution untouched.
        if view.critique_verdict == "CONTRADICTED" and free("DIAGNOSE_REVISE"):
            return ["DIAGNOSE_REVISE"]
        if (
            config.critic_enabled
            and view.critic_criteria_met
            and view.critique_verdict is None
            and free("CRITIC")
            and affordable("CRITIC")
        ):
            return [*resolve, "CRITIC"]
        return resolve
    if not view.has_verification:
        return ["VERIFY"] if free("VERIFY") else []
    return ["FINISH"] if free("FINISH") else []


def eligible_workers(view: PolicyView, config: PolicyConfig, budget: RunBudget) -> list[str]:
    """The workers that may run next, in the order of the plan's table. Pure and total."""
    return _eligible(view, config, budget, enforce_budget=True)


def default_worker(eligible: Sequence[str]) -> str:
    """The worker the *deterministic* graph would run next: the first eligible one in its order.

    ``WORKERS`` is that graph's own order (triage, evidence, retrieval, refine, diagnosis, critic,
    revision, resolution, verification), so with the same configuration a supervisor that fails, is
    distrusted or is switched off does exactly what deterministic mode does. In particular, after
    a weak retrieval with the Knowledge Agent on the deterministic graph always runs
    ``refine_retrieval`` first, and so does the default. Only the model can choose to skip it; a
    budget can make it ineligible (then it is not offered, and not the default).
    """
    order = {worker: i for i, worker in enumerate(WORKERS)}
    return min(eligible, key=lambda worker: order[worker])


@dataclass(frozen=True, slots=True)
class GateResult:
    accepted: bool
    worker: str | None = None
    rejection_code: str | None = None


def validate_route(
    view: PolicyView,
    proposal: object,
    eligible: Sequence[str],
    budget: RunBudget,
    config: PolicyConfig | None = None,
) -> GateResult:
    """Accept ``proposal`` only if it names a worker that is eligible right now. Pure.

    The rejection code says *why*, most specific first: ``MALFORMED`` (not a worker name at all),
    ``OFF_LIST`` (not in the vocabulary), ``REPEAT`` (the worker already ran), ``PREMATURE_FINISH``
    (finishing before verification), ``OVER_BUDGET`` (it would be eligible but does not fit the
    budget), else ``NOT_ELIGIBLE``.
    """
    config = config or PolicyConfig()
    if not isinstance(proposal, str) or not proposal.strip():
        return GateResult(False, None, MALFORMED)
    if proposal not in WORKERS:
        return GateResult(False, None, OFF_LIST)
    if proposal in eligible:
        return GateResult(True, proposal, None)
    if view.count(proposal) >= WORKER_CAP:
        return GateResult(False, None, REPEAT)
    if proposal == "FINISH" and not view.has_verification:
        return GateResult(False, None, PREMATURE_FINISH)
    if proposal in OPTIONAL_WORKERS and proposal in _eligible(
        view, config, budget, enforce_budget=False
    ):
        return GateResult(False, None, OVER_BUDGET)
    return GateResult(False, None, NOT_ELIGIBLE)


# --------------------------------------------------------------------------------------------
# what the model sees (section 8.4): enums, counts and numbers only, built by code
# --------------------------------------------------------------------------------------------
def supervisor_summary(
    state: SupportLensState | Mapping[str, Any],
    view: PolicyView,
    eligible: Sequence[str],
    budget: RunBudget,
) -> dict[str, Any]:
    """The compact summary the supervisor receives. No ticket text, log message or document excerpt:
    every value is an enum, a count, a code or a number that code produced."""
    evidence = state.get("evidence_agent") or {}
    retrieval = state.get("retrieval_diagnostics") or {}
    diagnosis = state.get("diagnosis") or {}
    return {
        "category": (state.get("classification") or {}).get("issue_category"),
        "domains": dict(evidence.get("domains") or {}),
        "sufficiency": evidence.get("sufficiency"),
        "retrieval": {
            "final_chunks": retrieval.get("final_chunks"),
            "reranker_modes": list(retrieval.get("reranker_modes") or []),
            "weak": view.retrieval_weak,
            "weak_criteria": list(view.weak_criteria),
        },
        "diagnosis": {
            "status": diagnosis.get("status"),
            "confidence": diagnosis.get("overall_confidence"),
        }
        if diagnosis
        else None,
        "critique_verdict": view.critique_verdict,
        "steps_taken": view.steps,
        "max_steps": budget.max_steps,
        "tokens_used": view.tokens_used,
        "token_budget": budget.token_budget,
        "seconds_remaining": int(max(0, min(view.seconds_remaining, 10_000))),
        "workers_done": sorted(view.dispatched),
        "eligible": list(eligible),
    }


# --------------------------------------------------------------------------------------------
# the supervise node
# --------------------------------------------------------------------------------------------
NODE = "supervise"
OWNS = frozenset(
    {
        "next_worker",
        "steps_taken",
        "supervisor",
        "supervisor_decisions",
        "workers_dispatched",
        "knowledge_agent",
        "critique",
    }
)


def _event(reason: str) -> dict[str, Any]:
    return FallbackEvent(component="supervisor", reason_code=reason[:120]).model_dump(mode="json")


def make_supervise_node(deps: WorkflowDeps, config: PolicyConfig, budget: RunBudget) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        view = policy_view(state, config, deps.remaining())
        eligible = eligible_workers(view, config, budget)
        step = view.steps + 1
        sup = dict(state.get("supervisor") or {})
        calls = int(sup.get("llm_calls", 0))
        strikes = int(sup.get("strikes", 0))
        disabled = bool(sup.get("disabled", False))

        events: list[dict[str, Any]] = []
        usage_entries: list[dict[str, Any]] = []
        trace: dict[str, Any] = {
            "step": step,
            "eligible": list(eligible),
            "proposed": None,
            "accepted": "FINISH",
            "decision_source": "policy_forced",
            "reason_code": None,
            "rejection_code": None,
            "input_tokens": None,
            "output_tokens": None,
            "duration_ms": 0.0,
        }

        if not eligible:
            # Unreachable on a healthy run (every state has an eligible worker); if it happens the
            # run is handed to finalisation, whose verification invariant keeps it from succeeding.
            trace["reason_code"] = "NO_ELIGIBLE_WORKER"
            events.append(_event("SUPERVISOR_NO_ELIGIBLE_WORKER"))
        elif len(eligible) == 1:
            trace.update(accepted=eligible[0], reason_code="FORCED")
        else:
            default = default_worker(eligible)
            skip = _skip_reason(view, budget, calls, disabled)
            if skip:
                trace.update(accepted=default, decision_source="policy_default", reason_code=skip)
                events.append(_event(f"SUPERVISOR_SKIPPED:{skip}"))
            else:
                started = time.perf_counter()
                accepted, strikes, disabled = _ask(
                    deps, state, view, eligible, budget, config, default, strikes, trace,
                    events, usage_entries,
                )  # fmt: skip
                trace["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
                trace["accepted"] = accepted
                calls += 1

        update: dict[str, Any] = {
            "next_worker": trace["accepted"],
            "steps_taken": step,
            "supervisor": {"llm_calls": calls, "strikes": strikes, "disabled": disabled},
            "supervisor_decisions": [SupervisorDecisionTrace(**trace).model_dump(mode="json")],
            "workers_dispatched": [trace["accepted"]],
        }
        record = _knowledge_record(state, view, config, budget, trace)
        if record is not None:
            update["knowledge_agent"] = record
        skipped = _critic_record(state, view, config, budget, trace)
        if skipped is not None:
            update["critique"] = skipped
        if events:
            update["fallback_events"] = events
        if usage_entries:
            update["llm_usage"] = usage_entries
        return update

    return node


def _skip_reason(view: PolicyView, budget: RunBudget, calls: int, disabled: bool) -> str | None:
    """Why the model is not asked at a choice point (``None`` = it may be asked)."""
    if disabled:
        return "LLM_DISABLED"
    if calls >= budget.max_decisions:
        return "MAX_DECISIONS"
    check = budget.check(
        "SUPERVISOR",
        tokens_used=view.tokens_used,
        seconds_remaining=view.seconds_remaining,
        steps=view.steps,
    )
    return None if check.ok else (check.reason or "OVER_BUDGET")


def _ask(
    deps: WorkflowDeps,
    state: SupportLensState,
    view: PolicyView,
    eligible: list[str],
    budget: RunBudget,
    config: PolicyConfig,
    default: str,
    strikes: int,
    trace: dict[str, Any],
    events: list[dict[str, Any]],
    usage_entries: list[dict[str, Any]],
) -> tuple[str, int, bool]:
    """One model call at a choice point, then the gate. Returns (worker, strikes, disabled)."""
    prompt = load_supervisor_prompt()
    summary = supervisor_summary(state, view, eligible, budget)
    proposal: str | None = None
    # One provider attempt, bounded in time: no retry, no repair, no waiting out a rate limit, and a
    # deadline no later than the supervisor's own time reserve. Every request is therefore counted.
    call_deadline = min(deps.deadline, deps.monotonic() + budget.reserves["SUPERVISOR"].seconds)
    try:
        result = deps.llm.generate_structured(
            task="supervisor",
            system=prompt.system,
            user=render_supervisor_user(summary),
            schema=route_schema(eligible),
            max_output_tokens=SUPERVISOR_MAX_OUTPUT_TOKENS,
            deadline=call_deadline,
            single_attempt=True,
            allow_fallback=False,  # a failed decision falls back to code, not to another provider
        )
    except LLMError as exc:
        if exc.usage is not None and (
            exc.usage.calls or exc.usage.retries or exc.usage.input_tokens
        ):
            usage_entries.append(exc.usage.model_dump())
            trace["input_tokens"] = exc.usage.input_tokens
            trace["output_tokens"] = exc.usage.output_tokens
        malformed = isinstance(exc, InvalidAgentOutput)
        # HTTP 429 and a rejected request (credentials, model) end the supervisor's model calls for
        # this run at once: asking again could not help and would spend quota or time.
        stop_now = isinstance(exc, LLMProviderRateLimited | LLMProviderRejected)
        reason = "INVALID_OUTPUT" if malformed else "PROVIDER_ERROR"
        if isinstance(exc, LLMProviderRateLimited):
            reason = "RATE_LIMITED"
        elif isinstance(exc, LLMProviderRejected):
            reason = "REQUEST_REJECTED"
        trace.update(
            decision_source="policy_default",
            reason_code=reason,
            rejection_code=MALFORMED if malformed else None,
        )
        events.append(_event(f"SUPERVISOR_LLM_FAILED:{type(exc).__name__}"))
        return _strike(default, strikes, events, stop_now=stop_now)

    usage_entries.append(result.usage.model_dump())
    trace["input_tokens"] = result.usage.input_tokens
    trace["output_tokens"] = result.usage.output_tokens
    proposal = getattr(result.parsed, "next_worker", None)
    trace["proposed"] = proposal if isinstance(proposal, str) else None
    # The gate re-validates in code: the provider schema is a convenience, never the authority.
    gate = validate_route(view, proposal, eligible, budget, config)
    if not gate.accepted or gate.worker is None:
        trace.update(
            decision_source="policy_default",
            reason_code=getattr(result.parsed, "reason_code", None),
            rejection_code=gate.rejection_code,
        )
        events.append(_event(f"SUPERVISOR_PROPOSAL_REJECTED:{gate.rejection_code}"))
        return _strike(default, strikes, events)
    trace.update(decision_source="llm", reason_code=getattr(result.parsed, "reason_code", None))
    return gate.worker, strikes, False


def _strike(
    default: str, strikes: int, events: list[dict[str, Any]], *, stop_now: bool = False
) -> tuple[str, int, bool]:
    strikes += 1
    disabled = stop_now or strikes >= STRIKES_BEFORE_DISABLE
    if disabled:
        events.append(_event("SUPERVISOR_LLM_DISABLED"))
    return default, strikes, disabled


def _knowledge_record(
    state: SupportLensState,
    view: PolicyView,
    config: PolicyConfig,
    budget: RunBudget,
    trace: dict[str, Any],
) -> dict[str, Any] | None:
    """Persist the weak-retrieval assessment when the supervisor goes on to ``DIAGNOSE``.

    In deterministic mode the refine node always assesses and records its verdict. In supervisor
    mode that node does not run if ``DIAGNOSE`` is chosen, so without this the run would carry no
    trace of *why* refinement was skipped. This only reads the state and writes the knowledge
    summary: it makes no model call. When ``REFINE_RETRIEVAL`` is chosen the node itself records
    everything.
    """
    raw = state.get("knowledge_agent")
    if not (
        config.knowledge_enabled
        and raw
        and view.has_retrieval
        and not view.has_diagnosis
        # once refinement has run, its node's own record stands: never re-assess the merged result
        and view.count("REFINE_RETRIEVAL") == 0
        and trace["accepted"] == "DIAGNOSE"
    ):
        return None
    assessment = assess_retrieval(
        state,
        weak_score_threshold=config.weak_score_threshold,
        min_distinct_docs=config.min_distinct_docs,
    )
    summary = KnowledgeAgentSummary.model_validate(raw)
    first = summary.attempts[0]
    summary.final_chunks = len(state.get("retrieved_chunks") or [])
    if not assessment.weak:
        first.retry_reason_codes = [assessment.reason]  # NOT_WEAK or INFRASTRUCTURE_FAILURE
        return summary.model_dump(mode="json")
    summary.weak = True
    summary.criteria = list(assessment.criteria)
    if "REFINE_RETRIEVAL" in trace["eligible"]:
        why = "REFINE_DECLINED_BY_SUPERVISOR"  # it was offered, and the model chose to diagnose
    else:
        check = budget.check(
            "REFINE_RETRIEVAL",
            tokens_used=view.tokens_used,
            seconds_remaining=view.seconds_remaining,
            steps=view.steps,
        )
        why = f"REFINE_SKIPPED:{check.reason or 'NOT_ELIGIBLE'}"
    first.retry_reason_codes = [*assessment.criteria, why][:6]
    return summary.model_dump(mode="json")


def _critic_record(
    state: SupportLensState,
    view: PolicyView,
    config: PolicyConfig,
    budget: RunBudget,
    trace: dict[str, Any],
) -> dict[str, Any] | None:
    """Persist why the Critic did not run, when the run goes on to ``RESOLVE`` without it.

    The Critic node records its own outcome. If it is never dispatched, nothing would say whether
    that was the rule (the criteria were not met), the supervisor's choice, or a budget. This reads
    the state and writes a small summary; it makes no model call.
    """
    if not (
        config.critic_enabled
        and view.has_diagnosis
        and not view.has_resolution
        and view.count("CRITIC") == 0
        and not (state.get("critique") or {})
        and trace["accepted"] == "RESOLVE"
    ):
        return None
    if not view.critic_criteria_met:
        reason = "CRITERIA_NOT_MET"
    elif "CRITIC" in trace["eligible"]:
        reason = "DECLINED_BY_SUPERVISOR"  # offered, and the model (or a rule) chose to resolve
    else:
        check = budget.check(
            "CRITIC",
            tokens_used=view.tokens_used,
            seconds_remaining=view.seconds_remaining,
            steps=view.steps,
        )
        reason = check.reason or "NOT_ELIGIBLE"
    return CriticSummary(invoked=False, skipped_reason=reason).model_dump(mode="json")
