"""Human review of proposed actions, and the run's audit trail.

``POST /api/v1/runs/{run_id}/actions/{action_id}/decision`` approves or rejects a proposed action.
The body carries a decision, a reason and (or the ``Idempotency-Key`` header carries) the
idempotency key; ``tenant_id``, ``role``, ``approved`` or ``executed`` in the body is a 422. The
actor, tenant and role come only from the server-resolved identity. Approval executes the
allowlisted *simulator* in the same transaction; nothing external is ever contacted.

Responses: 200 decided (or ``idempotent_replay=true`` for a repeated request), 401/403 identity or
role, 404 run/action not found for this tenant (cross-tenant looks the same), 409 already
processed / run not reviewable / precondition failed / verification failed / key conflict, 422
validation, allowlist or missing key, 503 audit trail unavailable.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Header
from pydantic import TypeAdapter, ValidationError

from app.api.dependencies import ActionServiceDep
from app.core.exceptions import AppError, ErrorCode
from app.schemas.actions import (
    ActionDecisionRequest,
    ActionDecisionResponse,
    AuditTrailResponse,
    IdempotencyKey,
    ProposedActionsResponse,
)
from app.schemas.common import ErrorResponse

router = APIRouter(prefix="/api/v1", tags=["actions"])

_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}
_KEY = TypeAdapter(IdempotencyKey)


class IdempotencyKeyError(AppError):
    status_code = 422
    code = ErrorCode.VALIDATION_ERROR


def resolve_idempotency_key(body_key: str | None, header_key: str | None) -> str:
    """The key from the body and/or the header: at least one, valid, and equal if both."""
    candidates = [k for k in (body_key, header_key) if k]
    if not candidates:
        raise IdempotencyKeyError(
            "An idempotency key is required (body field idempotency_key or Idempotency-Key header)."
        )
    try:
        keys = {_KEY.validate_python(k) for k in candidates}
    except ValidationError:
        raise IdempotencyKeyError(
            "The idempotency key must be 8-100 characters of letters, digits, '.', '_', ':' or '-'."
        ) from None
    if len(keys) > 1:
        raise IdempotencyKeyError("The body and header idempotency keys do not match.")
    return keys.pop()


@router.get(
    "/runs/{run_id}/actions",
    response_model=ProposedActionsResponse,
    responses=_ERRORS,
    summary="List a run's proposed actions",
)
def list_actions(run_id: uuid.UUID, service: ActionServiceDep) -> ProposedActionsResponse:
    return service.list_actions(run_id)


@router.post(
    "/runs/{run_id}/actions/{action_id}/decision",
    response_model=ActionDecisionResponse,
    responses={
        **_ERRORS,
        409: {"model": ErrorResponse, "description": "ACTION_ALREADY_PROCESSED and similar"},
        422: {"model": ErrorResponse, "description": "validation or allowlist failure"},
        503: {"model": ErrorResponse, "description": "AUDIT_WRITE_FAILED"},
    },
    summary="Approve or reject a proposed action",
)
def decide_action(
    run_id: uuid.UUID,
    action_id: uuid.UUID,
    body: ActionDecisionRequest,
    service: ActionServiceDep,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> ActionDecisionResponse:
    key = resolve_idempotency_key(body.idempotency_key, idempotency_key)
    return service.decide(run_id, action_id, body, key)


@router.get(
    "/runs/{run_id}/audit",
    response_model=AuditTrailResponse,
    responses=_ERRORS,
    summary="The run's append-only audit trail",
)
def audit_trail(run_id: uuid.UUID, service: ActionServiceDep) -> AuditTrailResponse:
    return service.audit_trail(run_id)
