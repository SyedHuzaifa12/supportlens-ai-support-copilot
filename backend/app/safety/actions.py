"""Action allowlist, action-specific parameter schemas and the role policy.

The allowlist is a closed set: ``ActionType`` is mirrored by a database CHECK constraint
(``ck_proposed_actions_action_type_allowlisted``), so an action type that is not listed here cannot
even be stored. Parameters are validated by an action-specific Pydantic model with
``extra="forbid"``: an unknown field, a client-chosen ``tenant_id`` or an extra "execute" flag is a
validation error, never silently ignored.

There is deliberately no registry of callables here: execution lives in
:mod:`app.services.simulators`, keyed by the same closed set, and each simulator touches only the
local database. Nothing here can name a URL, a shell command or SQL.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.enums import ActionType, Role, values
from app.core.exceptions import ActionNotAllowedError
from app.schemas.actions import IDEMPOTENCY_KEY_PATTERN, IdempotencyKey
from app.schemas.analysis import CreateEscalationParams, ScheduleSyncRetryParams

__all__ = ["IDEMPOTENCY_KEY_PATTERN", "IdempotencyKey"]  # re-exported for services

ALLOWED_ACTION_TYPES: frozenset[str] = frozenset(values(ActionType))

PARAMETER_MODELS: dict[str, type[BaseModel]] = {
    ActionType.SCHEDULE_SYNC_RETRY.value: ScheduleSyncRetryParams,
    ActionType.CREATE_ESCALATION.value: CreateEscalationParams,
}

#: Who may *approve* an action, by its risk level (rejecting is open to any support role).
#: ``support_admin`` inherits every ``support_agent`` capability (see ``RequestContext``).
APPROVAL_ROLE_BY_RISK: dict[str, Role] = {
    "low": Role.SUPPORT_AGENT,
    "medium": Role.SUPPORT_AGENT,
    "high": Role.SUPPORT_ADMIN,
}


def is_allowed(action_type: str) -> bool:
    return action_type in ALLOWED_ACTION_TYPES and action_type in PARAMETER_MODELS


def validate_action(action_type: str, raw_parameters: Mapping[str, Any]) -> BaseModel:
    """Parameters as their action-specific model, or :class:`ActionNotAllowedError`.

    The error message never echoes submitted values.
    """
    if not is_allowed(action_type):
        raise ActionNotAllowedError("This action type is not on the allowlist.")
    try:
        return PARAMETER_MODELS[action_type].model_validate(dict(raw_parameters))
    except ValidationError as exc:
        fields = ", ".join(sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()}))
        raise ActionNotAllowedError(
            f"The action's parameters are invalid or unsafe ({fields or 'schema'})."
        ) from None


def canonical_parameters(params: BaseModel) -> dict[str, Any]:
    return params.model_dump(mode="json")


def proposal_idempotency_key(
    tenant_id: uuid.UUID, run_id: uuid.UUID, action_type: str, params: BaseModel
) -> str:
    """Deterministic key of the *logical* operation: the same run proposing the same action with
    the same parameters maps to the same key, so the unique index makes a duplicate row
    impossible. Tenant and run are part of the key, so keys cannot collide across tenants."""
    canonical = json.dumps(canonical_parameters(params), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{tenant_id}|{run_id}|{action_type}|{canonical}".encode()).hexdigest()
    return f"{run_id}:{action_type}:{digest[:32]}"


def key_fingerprint(key: str) -> str:
    """Short, non-reversible fingerprint of a client key, for audit payloads and logs."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def required_approval_role(risk_level: str) -> Role:
    # an unknown risk level is treated as the most restrictive one
    return APPROVAL_ROLE_BY_RISK.get(risk_level.lower(), Role.SUPPORT_ADMIN)
