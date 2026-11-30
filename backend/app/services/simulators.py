"""Simulated action execution: local database effects only, never an external call.

Each simulator performs exactly one idempotent local operation and returns a *safe summary* (ids
and flags, no records, no secrets). They are keyed by the closed allowlist in
:mod:`app.safety.actions`; there is no dispatch on a model-supplied name, no HTTP, no shell, no
SQL text. ``external_calls`` is always ``0`` and every result carries ``simulated: true``.

Idempotency here is layered:

1. the caller (:class:`~app.services.action_service.ActionService`) executes an action only from
   the ``pending`` state, under a row lock, so a repeated or concurrent approval never reaches a
   simulator twice;
2. the database backs it up: ``uq_sync_events_retry_scheduled_action`` allows one simulated
   ``retry_scheduled`` event per action, so even a bug that called the simulator twice could not
   append a second event; the retry simulator then reports the existing one;
3. escalation is a state transition (``ticket.status = 'escalated'``): doing it again is a no-op
   reported as ``already_escalated``.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.enums import ActionType, SyncOutcome, TicketStatus
from app.core.sanitize import safe_excerpt
from app.db.models import ProposedAction, SyncEvent
from app.db.repositories import IntegrationRepository, SyncEventRepository, TicketRepository
from app.schemas.analysis import CreateEscalationParams, ScheduleSyncRetryParams

RETRY_EVENT_TYPE = "retry_scheduled"


class SimulationError(Exception):
    """An expected, safe-to-report failure (the message is shown to the reviewer)."""


def escalation_reference(action_id: uuid.UUID) -> str:
    return f"ESC-{str(action_id)[:8].upper()}"


def simulate_schedule_sync_retry(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    action: ProposedAction,
    params: ScheduleSyncRetryParams,
    actor_id: uuid.UUID,
    now: datetime,
) -> dict[str, Any]:
    integration = IntegrationRepository(session, tenant_id).get(params.integration_id)
    if integration is None or integration.customer_id != params.customer_id:
        raise SimulationError("The integration does not belong to this tenant's customer.")
    event = SyncEvent(
        id=uuid.uuid4(),
        tenant_id=tenant_id,
        customer_id=integration.customer_id,
        integration_id=integration.id,
        event_type=RETRY_EVENT_TYPE,
        outcome=SyncOutcome.PENDING.value,
        message="Simulated sync retry scheduled; no external system was contacted.",
        occurred_at=now,
        metadata_={
            "simulated": True,
            "action_id": str(action.id),
            "analysis_run_id": str(action.analysis_run_id),
            "approved_by": str(actor_id),
            "reason": safe_excerpt(params.reason, 200),
        },
    )
    try:
        with session.begin_nested():
            SyncEventRepository(session, tenant_id).add(event)
            session.flush()
    except IntegrityError:
        # the database already holds the one allowed event for this action: report it
        existing = session.execute(
            select(SyncEvent.id).where(
                SyncEvent.tenant_id == tenant_id,
                SyncEvent.event_type == RETRY_EVENT_TYPE,
                SyncEvent.metadata_["action_id"].astext == str(action.id),
            )
        ).scalar_one_or_none()
        return {
            "simulated": True,
            "effect": "retry_already_scheduled",
            "sync_event_id": str(existing) if existing else None,
            "integration_key": integration.integration_key,
            "external_calls": 0,
        }
    return {
        "simulated": True,
        "effect": RETRY_EVENT_TYPE,
        "sync_event_id": str(event.id),
        "integration_key": integration.integration_key,
        "external_calls": 0,
    }


def simulate_create_escalation(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    action: ProposedAction,
    params: CreateEscalationParams,
    actor_id: uuid.UUID,
    now: datetime,
) -> dict[str, Any]:
    ticket = TicketRepository(session, tenant_id).get(params.ticket_id)
    if ticket is None:
        raise SimulationError("The ticket does not exist for this tenant.")
    reference = escalation_reference(action.id)
    if ticket.status == TicketStatus.ESCALATED.value:
        effect = "already_escalated"
    elif ticket.status == TicketStatus.RESOLVED.value:
        raise SimulationError("A resolved ticket cannot be escalated.")
    else:
        ticket.status = TicketStatus.ESCALATED.value
        session.flush()
        effect = "escalated"
    return {
        "simulated": True,
        "effect": effect,
        "escalation_reference": reference,
        "ticket_ref": ticket.ticket_ref,
        "escalated_by": str(actor_id),
        "external_calls": 0,
    }


def simulate(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    action: ProposedAction,
    params: ScheduleSyncRetryParams | CreateEscalationParams,
    actor_id: uuid.UUID,
    now: datetime,
) -> dict[str, Any]:
    """Execute the allowlisted simulator for ``action`` (closed dispatch on the enum)."""
    if action.action_type == ActionType.SCHEDULE_SYNC_RETRY.value and isinstance(
        params, ScheduleSyncRetryParams
    ):
        return simulate_schedule_sync_retry(
            session, tenant_id=tenant_id, action=action, params=params, actor_id=actor_id, now=now
        )
    if action.action_type == ActionType.CREATE_ESCALATION.value and isinstance(
        params, CreateEscalationParams
    ):
        return simulate_create_escalation(
            session, tenant_id=tenant_id, action=action, params=params, actor_id=actor_id, now=now
        )
    raise SimulationError("No simulator exists for this action.")  # unreachable via the allowlist
