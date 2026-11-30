"""The Evidence Agent: a bounded, sequential, read-only tool loop that picks evidence to fetch.

What the model decides: which of the six tools to call and with which narrowing arguments. What the
model never decides: the tenant, customer, ticket or integration (all injected by the server), what
counts as evidence (only validated tool results enter the ledger; the model's own text is
discarded), how many rounds, calls, tokens or seconds it gets, and whether the safety-relevant
evidence is present.

Everything is bounded by construction (docs/09 section 4.9):

* at most ``evidence_max_rounds`` (<= 4) model requests, each answered sequentially;
* at most ``evidence_max_tool_calls`` calls in total, whatever their status;
* a token budget and a wall-clock budget, the latter capped by what the run has left minus the
  downstream reserve;
* the loop ends with *no closing request*: the model's last words are never needed.

After the loop the deterministic **evidence floor** is backfilled: whatever the proposal-time safety
rules read (connector state, recent events) is fetched by code if the model left it out. If the
model cannot be used at all (provider error, no tool support, no time), the original ``assemble()``
collection runs and the run is marked ``fallback_used``. The trace says exactly which of the two
produced what.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from app.agents.evidence_ledger import EvidenceLedger
from app.agents.llm_base import LLMError
from app.agents.nodes.common import WorkflowDeps
from app.agents.prompting import render_evidence_user
from app.agents.prompts import EVIDENCE_COMMON, EVIDENCE_VERSION, load_evidence_prompt
from app.agents.tools.context import ToolContext, ToolLimits
from app.agents.tools.executor import ToolExecutor, ToolOutcome
from app.agents.tools.registry import tool_schemas
from app.core.logging import get_logger
from app.schemas.agentic import (
    EvidenceAgentSummary,
    ExecutionMode,
    FallbackEvent,
    ToolCallTrace,
    ToolStatus,
)
from app.schemas.analysis import LLMUsage, TicketClassification
from app.schemas.context import CustomerContext, TicketSnapshot
from app.services.customer_context_service import RELEASE_LOOKBACK_DAYS, CustomerContextService

log = get_logger(__name__)

#: Per-request cap on the model's output (reasoning included): a tool call is a few dozen tokens.
STEP_MAX_OUTPUT_TOKENS = 600
#: Calls past the call cap that are still recorded individually (the rest are only counted).
MAX_RECORDED_OVERFLOW = 4
MAX_ECHOED_ARGUMENT_CHARS = 2000

TOOL_DOMAIN = {
    "get_integration_status": "connector_status",
    "get_sync_events": "sync_events",
    "get_credential_state": "credential_state",
    "get_rate_limit_state": "rate_limit_state",
    "search_application_logs": "application_logs",
    "find_related_tickets": "related_tickets",
}
FLOOR_TOOL = {
    "connector_status": "get_integration_status",
    "sync_events": "get_sync_events",
    "application_logs": "search_application_logs",
}


class EvidenceUnavailableError(Exception):
    """A floor domain could not be read even deterministically: no safe diagnosis is possible."""


@dataclass(slots=True)
class EvidenceAgentOutcome:
    context: CustomerContext
    summary: EvidenceAgentSummary
    traces: list[ToolCallTrace]
    usage: LLMUsage
    fallback_events: list[FallbackEvent] = field(default_factory=list)

    @property
    def fallback_used(self) -> bool:
        return bool(self.fallback_events)


def _add_usage(total: LLMUsage, part: LLMUsage) -> None:
    total.calls += part.calls
    total.input_tokens += part.input_tokens
    total.output_tokens += part.output_tokens
    total.total_latency_ms = round(total.total_latency_ms + part.total_latency_ms, 2)
    total.retries += part.retries
    total.repairs += part.repairs
    total.fallback_calls += part.fallback_calls
    total.fallback_reasons.extend(part.fallback_reasons)
    for provider in part.providers_used:
        if provider not in total.providers_used:
            total.providers_used.append(provider)


def _echo_arguments(arguments: str) -> str:
    return arguments if len(arguments) <= MAX_ECHOED_ARGUMENT_CHARS else "{}"


def run_evidence_agent(
    *,
    deps: WorkflowDeps,
    tenant: Any,
    ticket: TicketSnapshot,
    classification: TicketClassification,
) -> EvidenceAgentOutcome:
    s = deps.settings
    started = time.perf_counter()
    now = deps.clock()
    key = classification.integration_key
    category = classification.issue_category
    limits = ToolLimits(
        max_result_chars=s.evidence_max_result_chars,
        tool_timeout_seconds=s.evidence_tool_timeout_seconds,
    )
    ctx = ToolContext(
        tenant_id=tenant,
        customer_id=ticket.customer_id,
        ticket_id=ticket.ticket_id,
        integration_key=key,
        now=now,
        run_id=deps.run_id,
        limits=limits,
    )
    executor = ToolExecutor(deps.session_factory, limits)
    ledger = EvidenceLedger()
    traces: list[ToolCallTrace] = []
    fallback_events: list[FallbackEvent] = []
    usage = LLMUsage()

    # 1. always-on deterministic context: never model-selectable. A database error propagates and
    # the
    #    node reports it exactly as it does for the original collection.
    with deps.session_factory() as session:
        service = CustomerContextService(session)
        profile = service.get_customer_profile(tenant, ticket.customer_id)
        ledger.set_profile(profile)
        if key is not None:
            ledger.set_releases(
                service.get_recent_release_events(key, now - timedelta(days=RELEASE_LOOKBACK_DAYS))
            )

    # 2. the model loop (when it can run at all)
    llm = deps.llm
    stop = "MODEL_DONE"
    requests_used = 0
    fallback_reason: str | None = None
    agent_budget = min(
        s.evidence_agent_deadline_seconds, deps.remaining() - s.evidence_downstream_reserve_seconds
    )
    if not getattr(llm, "supports_native_tools", False):
        stop, fallback_reason = "NOT_SUPPORTED", "NOT_SUPPORTED"
    elif agent_budget <= 0:
        stop, fallback_reason = "NO_DEADLINE", "NO_DEADLINE"
    else:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": load_evidence_prompt().system},
            {
                "role": "user",
                "content": render_evidence_user(
                    ticket,
                    classification,
                    profile.plan if profile else None,
                    profile.product_version if profile else None,
                    key,
                ),
            },
        ]
        tools = tool_schemas()
        absolute_deadline = deps.monotonic() + agent_budget
        tokens = 0
        calls_total = 0
        while True:
            if requests_used >= s.evidence_max_rounds:
                stop = "MAX_ROUNDS"
                break
            if calls_total >= s.evidence_max_tool_calls:
                stop = "MAX_CALLS"
                break
            if tokens >= s.evidence_max_tokens:
                stop = "TOKEN_BUDGET"
                break
            if deps.monotonic() >= absolute_deadline:
                stop = "DEADLINE"
                break
            try:
                step = llm.chat_with_tools(  # type: ignore[attr-defined]
                    task="evidence",
                    messages=messages,
                    tools=tools,
                    deadline=absolute_deadline,
                    max_output_tokens=STEP_MAX_OUTPUT_TOKENS,
                )
            except LLMError as exc:
                if exc.usage is not None:
                    _add_usage(usage, exc.usage)
                stop = "PROVIDER_ERROR"
                fallback_reason = f"PROVIDER_ERROR:{type(exc).__name__}"
                break
            requests_used += 1
            _add_usage(usage, step.usage)
            tokens += step.usage.input_tokens + step.usage.output_tokens
            if not step.tool_calls:
                stop = "MODEL_DONE"  # the model's own text is discarded: only tool results count
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": _echo_arguments(c.arguments_json),
                            },
                        }
                        for c in step.tool_calls
                    ],
                }
            )
            overflow = 0
            for call in step.tool_calls:
                if calls_total >= s.evidence_max_tool_calls:
                    overflow += 1
                    if overflow <= MAX_RECORDED_OVERFLOW:
                        outcome = executor.skip(
                            call.name, round_index=requests_used, call_id=call.id, reason="CALL_CAP"
                        )
                        _record(outcome, step.usage, traces, ledger=None)
                    continue
                calls_total += 1
                outcome = executor.execute(
                    ctx,
                    call.name,
                    call.arguments_json,
                    round_index=requests_used,
                    call_id=call.id,
                )
                _record(outcome, step.usage, traces, ledger=ledger)
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": outcome.model_content}
                )

    # 3. the evidence floor, or the full deterministic fallback
    results_from_model = any(
        t.status is ToolStatus.SUCCEEDED and t.execution_mode is ExecutionMode.MODEL_SELECTED
        for t in traces
    )
    full_fallback = fallback_reason is not None and (
        stop in ("NOT_SUPPORTED", "NO_DEADLINE") or not results_from_model
    )
    floor_backfilled: list[str] = []
    if full_fallback:
        assert fallback_reason is not None
        final = _assemble_fallback(deps, tenant, ticket, key, now, ledger, traces)
        fallback_events.append(
            FallbackEvent(component="evidence", reason_code=fallback_reason[:120])
        )
        mode_used, calling_mode = "fallback", "deterministic_fallback"
    else:
        if (
            fallback_reason is not None
        ):  # the provider failed mid-loop; keep what the model already got
            fallback_events.append(
                FallbackEvent(component="evidence", reason_code=f"{fallback_reason}:PARTIAL"[:120])
            )
        for domain in ledger.pending_floor(category, key):
            outcome = executor.execute_trusted(
                ctx,
                FLOOR_TOOL[domain],
                {},
                call_id=f"floor-{len(floor_backfilled) + 1}",
                mode=ExecutionMode.DETERMINISTIC_FLOOR,
            )
            _record(outcome, None, traces, ledger=ledger, failed_domain=domain)
            floor_backfilled.append(domain)
        failed_floor = [
            d
            for d in ledger.pending_floor(category, key)
            if ledger.state(d).value == "QUERY_FAILED"
        ]
        if failed_floor:
            raise EvidenceUnavailableError(",".join(failed_floor))
        final = ledger.build_context(key)
        mode_used, calling_mode = "agent", "native_groq_function_calling"

    summary = EvidenceAgentSummary(
        mode_used=mode_used,
        tool_calling_mode=calling_mode,
        requests_used=requests_used,
        tool_calls_total=len(traces),
        model_selected_calls=sum(
            1 for t in traces if t.execution_mode is ExecutionMode.MODEL_SELECTED
        ),
        blocked_total=sum(1 for t in traces if t.status is ToolStatus.BLOCKED),
        skipped_total=sum(1 for t in traces if t.status is ToolStatus.SKIPPED),
        failed_total=sum(1 for t in traces if t.status is ToolStatus.FAILED),
        scope_override_attempts=sum(1 for t in traces if t.reason_code == "FORBIDDEN_ARGUMENT"),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        stop_reason=stop,
        domains=ledger.states(),
        floor_backfilled=floor_backfilled,
        sufficiency=ledger.sufficiency(category, key),
        prompt_version=f"{EVIDENCE_VERSION}+{EVIDENCE_COMMON}",
    )
    if requests_used:
        usage.providers_used = list(dict.fromkeys([*usage.providers_used, llm.provider]))  # type: ignore[attr-defined]
    log.info(
        "evidence_agent_done",
        run_id=str(deps.run_id),
        mode=mode_used,
        stop_reason=stop,
        requests=requests_used,
        calls=len(traces),
        blocked=summary.blocked_total,
        floor_backfilled=floor_backfilled,
        fallback=bool(fallback_events),
        tokens=usage.input_tokens + usage.output_tokens,
    )
    return EvidenceAgentOutcome(
        context=final,
        summary=summary,
        traces=traces,
        usage=usage,
        fallback_events=fallback_events,
    )


def _record(
    outcome: ToolOutcome,
    step_usage: LLMUsage | None,
    traces: list[ToolCallTrace],
    *,
    ledger: EvidenceLedger | None,
    failed_domain: str | None = None,
) -> None:
    """Add one outcome to the trace and, if it succeeded, its validated payload to the ledger."""
    trace = outcome.trace
    if step_usage is not None:
        trace = trace.model_copy(
            update={
                "round_input_tokens": step_usage.input_tokens,
                "round_output_tokens": step_usage.output_tokens,
            }
        )
    traces.append(trace)
    if ledger is None:
        return
    if trace.status is ToolStatus.SUCCEEDED and outcome.payload is not None:
        ledger.absorb(outcome.payload)
    elif trace.status is ToolStatus.FAILED:
        domain = failed_domain or TOOL_DOMAIN.get(trace.tool_name)
        if domain is not None:
            ledger.absorb_failure(domain)


def _assemble_fallback(
    deps: WorkflowDeps,
    tenant: Any,
    ticket: TicketSnapshot,
    key: str | None,
    now: Any,
    ledger: EvidenceLedger,
    traces: list[ToolCallTrace],
) -> CustomerContext:
    """The original deterministic collection, used when the model cannot be relied on at all."""
    t0 = time.perf_counter()
    with deps.session_factory() as session:
        context = CustomerContextService(session).assemble(tenant, ticket, key, now)
    ledger.ingest_context(context)
    evidence_ids = [
        *([f"connector:{context.connector.integration_id}"] if context.connector else []),
        *(f"sync_event:{e.event_id}" for e in context.sync_events),
        *(f"app_log:{entry.log_id}" for entry in context.application_logs),
    ][:12]
    count = (
        (1 if context.profile else 0)
        + (1 if context.connector else 0)
        + len(context.sync_events)
        + len(context.application_logs)
        + len(context.related_tickets)
        + len(context.release_events)
    )
    traces.append(
        ToolCallTrace(
            call_id="fallback-1",
            tool_name="assemble_context",
            round_index=0,
            status=ToolStatus.SUCCEEDED,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            result_count=count,
            evidence_ids=evidence_ids,
            execution_mode=ExecutionMode.DETERMINISTIC_FALLBACK,
        )
    )
    return context
