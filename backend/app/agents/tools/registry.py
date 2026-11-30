"""The fixed registry of the six model-selectable, read-only tools.

There is no dynamic registration: the mapping below *is* the complete tool surface of the Evidence
Agent, and a test pins its keys. Every handler reads through :class:`CustomerContextService` (so the
tenant-scoped repositories and masking rules apply) and receives only a server-built
:class:`ToolContext` and validated arguments. No handler writes, and none issues raw SQL.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel

from app.agents.tools.context import ToolContext
from app.agents.tools.contracts import (
    ERROR_CODE_PATTERN,
    MAX_LIST,
    ApplicationLogsResult,
    CredentialStateResult,
    FindRelatedTicketsArgs,
    GetCredentialStateArgs,
    GetIntegrationStatusArgs,
    GetRateLimitStateArgs,
    GetSyncEventsArgs,
    IntegrationStatusResult,
    LogSummary,
    RateLimitStateResult,
    RelatedTicketsResult,
    SearchApplicationLogsArgs,
    SyncEventsResult,
    SyncEventSummary,
    TicketSummary,
    ToolPayload,
)
from app.services.customer_context_service import CustomerContextService

Handler = Callable[[ToolContext, Any, CustomerContextService], ToolPayload]

MAX_WINDOW_HOURS = 720
MAX_RELATED = 3


def _stamp(value: datetime | None) -> str | None:
    return value.strftime("%Y-%m-%dT%H:%MZ") if value else None


def _since(ctx: ToolContext, window_hours: int | None) -> datetime | None:
    return None if window_hours is None else ctx.now - timedelta(hours=window_hours)


def _integration_key(ctx: ToolContext) -> str:
    # The executor never calls an integration-scoped handler without a key; this keeps mypy honest
    # and fails closed if that guarantee were ever broken.
    if ctx.integration_key is None:
        raise ValueError("integration scope required")
    return ctx.integration_key


# --------------------------------------------------------------------------------------------
# handlers
# --------------------------------------------------------------------------------------------
def _get_integration_status(
    ctx: ToolContext, args: GetIntegrationStatusArgs, svc: CustomerContextService
) -> ToolPayload:
    key = _integration_key(ctx)
    c = svc.get_connector_status(ctx.tenant_id, ctx.customer_id, key)
    result = IntegrationStatusResult(
        found=c is not None,
        integration_key=key,
        status=c.status if c else None,
        last_success_at=_stamp(c.last_success_at) if c else None,
        last_attempt_at=_stamp(c.last_attempt_at) if c else None,
        sync_interval_minutes=c.config.sync_interval_minutes if c else None,
        batch_size=c.config.batch_size if c else None,
    )
    return ToolPayload(
        domain="connector_status",
        count=1 if c else 0,
        filtered=False,
        result=result,
        evidence_ids=[f"connector:{c.integration_id}"] if c else [],
        connector=c,
    )


def _get_sync_events(
    ctx: ToolContext, args: GetSyncEventsArgs, svc: CustomerContextService
) -> ToolPayload:
    events = svc.get_recent_sync_events(
        ctx.tenant_id,
        ctx.customer_id,
        _integration_key(ctx),
        args.limit,
        error_code=args.error_code,
        since=_since(ctx, args.window_hours),
    )
    ordered = sorted(events, key=lambda e: e.occurred_at)
    result = SyncEventsResult(
        returned=len(ordered),
        events=[
            SyncEventSummary(
                type=e.event_type,
                outcome=e.outcome,
                at=_stamp(e.occurred_at) or "",
                error_code=e.error_code,
                message=e.message,
                http_status=e.details.http_status,
                retry_after_seconds=e.details.retry_after_seconds,
                attempt=e.details.attempt,
                rejected_count=e.details.rejected_count,
                total_count=e.details.total_count,
                field=e.details.field,
            )
            for e in ordered
        ],
    )
    return ToolPayload(
        domain="sync_events",
        count=len(events),
        filtered=bool(
            args.error_code is not None or args.window_hours is not None or args.limit < MAX_LIST
        ),
        result=result,
        evidence_ids=[f"sync_event:{e.event_id}" for e in ordered],
        events=list(events),
    )


def _get_credential_state(
    ctx: ToolContext, args: GetCredentialStateArgs, svc: CustomerContextService
) -> ToolPayload:
    ev = svc.get_credential_state(ctx.tenant_id, ctx.customer_id, _integration_key(ctx))
    view = ev.view
    return ToolPayload(
        domain="credential_state",
        count=0 if view.state == "UNKNOWN" else 1,
        filtered=False,
        result=CredentialStateResult(state=view.state, signals=list(view.signals)),
        evidence_ids=list(view.evidence_ids),
        connector=ev.connector,
        events=ev.events,
        logs=ev.logs,
    )


def _get_rate_limit_state(
    ctx: ToolContext, args: GetRateLimitStateArgs, svc: CustomerContextService
) -> ToolPayload:
    ev = svc.get_rate_limit_state(
        ctx.tenant_id,
        ctx.customer_id,
        _integration_key(ctx),
        ctx.now,
        since=_since(ctx, args.window_hours),
    )
    v = ev.view
    return ToolPayload(
        domain="rate_limit_state",
        count=0 if v.state == "UNKNOWN" else 1,
        filtered=False,
        result=RateLimitStateResult(
            state=v.state,
            rate_limited_events=v.rate_limited_events,
            max_retry_after_seconds=v.max_retry_after_seconds,
            cooldown_ends_at=_stamp(v.cooldown_ends_at),
        ),
        evidence_ids=list(v.evidence_ids),
        events=ev.events,
    )


def _search_application_logs(
    ctx: ToolContext, args: SearchApplicationLogsArgs, svc: CustomerContextService
) -> ToolPayload:
    logs = svc.get_recent_application_logs(
        ctx.tenant_id,
        ctx.customer_id,
        _integration_key(ctx),
        args.limit,
        error_code=args.error_code,
        severity=args.severity,
        since=_since(ctx, args.window_hours),
    )
    ordered = sorted(logs, key=lambda entry: entry.occurred_at)
    result = ApplicationLogsResult(
        returned=len(ordered),
        logs=[
            LogSummary(
                severity=entry.severity,
                at=_stamp(entry.occurred_at) or "",
                message=entry.message,
                error_code=entry.error_code,
                component=entry.component,
            )
            for entry in ordered
        ],
    )
    return ToolPayload(
        domain="application_logs",
        count=len(logs),
        filtered=bool(
            args.error_code is not None
            or args.severity is not None
            or args.window_hours is not None
            or args.limit < MAX_LIST
        ),
        result=result,
        evidence_ids=[f"app_log:{entry.log_id}" for entry in ordered],
        logs=list(logs),
    )


def _find_related_tickets(
    ctx: ToolContext, args: FindRelatedTicketsArgs, svc: CustomerContextService
) -> ToolPayload:
    related = svc.get_related_tickets(
        ctx.tenant_id,
        ctx.customer_id,
        ctx.integration_key if args.same_integration else None,
        args.limit,
        exclude_ticket_id=ctx.ticket_id,  # the current ticket is excluded by the server-injected id
    )
    result = RelatedTicketsResult(
        returned=len(related),
        tickets=[
            TicketSummary(
                ref=t.ticket_ref,
                subject=t.subject,
                status=t.status,
                priority=t.priority,
                created_at=_stamp(t.created_at) or "",
            )
            for t in related
        ],
    )
    return ToolPayload(
        domain="related_tickets",
        count=len(related),
        filtered=args.limit < MAX_RELATED,
        result=result,
        evidence_ids=[f"ticket:{t.ticket_id}" for t in related],
        related=list(related),
    )


# --------------------------------------------------------------------------------------------
# the registry
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    parameters: dict[
        str, Any
    ]  # the JSON Schema shown to the model (hand-written, kept in sync by a test)
    handler: Handler
    requires_integration: bool
    clamps: dict[str, tuple[int, int]]


def _params(**properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "additionalProperties": False}


_ERROR_CODE = {
    "type": "string",
    "pattern": ERROR_CODE_PATTERN,
    "description": "Exact error code to filter by, for example invalid_grant or http_429.",
}
_WINDOW = {
    "type": "integer",
    "minimum": 1,
    "maximum": MAX_WINDOW_HOURS,
    "description": "Only records from the last N hours (default: no time limit).",
}
_LIMIT = {
    "type": "integer",
    "minimum": 1,
    "maximum": MAX_LIST,
    "description": "Most records to return.",
}

TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            name="get_integration_status",
            description="Current health and configuration of the customer's integration connector.",
            args_model=GetIntegrationStatusArgs,
            parameters=_params(),
            handler=_get_integration_status,
            requires_integration=True,
            clamps={},
        ),
        ToolSpec(
            name="get_sync_events",
            description="Recent sync events of the integration, optionally filtered.",
            args_model=GetSyncEventsArgs,
            parameters=_params(error_code=_ERROR_CODE, window_hours=_WINDOW, limit=_LIMIT),
            handler=_get_sync_events,
            requires_integration=True,
            clamps={"limit": (1, MAX_LIST), "window_hours": (1, MAX_WINDOW_HOURS)},
        ),
        ToolSpec(
            name="get_credential_state",
            description="Whether the integration credential looks expired or rejected.",
            args_model=GetCredentialStateArgs,
            parameters=_params(),
            handler=_get_credential_state,
            requires_integration=True,
            clamps={},
        ),
        ToolSpec(
            name="get_rate_limit_state",
            description="Whether the integration is in a rate-limit cooldown, or unknown.",
            args_model=GetRateLimitStateArgs,
            parameters=_params(window_hours=_WINDOW),
            handler=_get_rate_limit_state,
            requires_integration=True,
            clamps={"window_hours": (1, MAX_WINDOW_HOURS)},
        ),
        ToolSpec(
            name="search_application_logs",
            description="Recent application log lines of the integration, optionally filtered.",
            args_model=SearchApplicationLogsArgs,
            parameters=_params(
                error_code=_ERROR_CODE,
                severity={"type": "string", "enum": ["debug", "info", "warn", "error"]},
                window_hours=_WINDOW,
                limit=_LIMIT,
            ),
            handler=_search_application_logs,
            requires_integration=True,
            clamps={"limit": (1, MAX_LIST), "window_hours": (1, MAX_WINDOW_HOURS)},
        ),
        ToolSpec(
            name="find_related_tickets",
            description="Earlier tickets of the same customer (never the current ticket).",
            args_model=FindRelatedTicketsArgs,
            parameters=_params(
                same_integration={
                    "type": "boolean",
                    "description": "Only tickets about the same integration (default true).",
                },
                limit={"type": "integer", "minimum": 1, "maximum": MAX_RELATED},
            ),
            handler=_find_related_tickets,
            requires_integration=False,
            clamps={"limit": (1, MAX_RELATED)},
        ),
    )
}


def tool_schemas() -> list[dict[str, Any]]:
    """The ``tools`` parameter sent to the provider: the six function definitions, nothing else."""
    return [
        {
            "type": "function",
            "function": {"name": s.name, "description": s.description, "parameters": s.parameters},
        }
        for s in TOOLS.values()
    ]
