"""API contracts for proposed actions, approval decisions and the audit trail.

``ActionDecisionRequest`` is the only client input to an approval. It is ``extra="forbid"``:
``tenant_id``, ``role``, ``approved``, ``executed`` or any execution flag in the body is a 422.
The actor, tenant and role always come from the server-resolved identity.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

#: Client-generated, opaque, boring characters only (stored, and echoed only as a hash).
IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{8,100}$")
IdempotencyKey = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=8, max_length=100, pattern=r"^[A-Za-z0-9._:-]+$"
    ),
]

DecisionReason = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=5, max_length=500)
]


class ActionDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    reason: DecisionReason
    #: May instead be sent as the ``Idempotency-Key`` header; if both are given they must match.
    idempotency_key: IdempotencyKey | None = None


class ProposedActionView(BaseModel):
    action_id: uuid.UUID
    run_id: uuid.UUID
    action_type: str
    parameters: dict[str, Any]
    rationale: str
    risk_level: str
    approval_status: str
    #: Always true: nothing executes without an explicit, server-verified approval.
    requires_human_approval: Literal[True] = True
    verification: dict[str, Any] | None = None
    created_at: datetime
    decision: str | None = None
    decided_by: uuid.UUID | None = None
    decided_at: datetime | None = None
    decision_reason: str | None = None
    executed_at: datetime | None = None
    #: Safe summary of the *simulated* effect; nothing external was contacted.
    execution_result: dict[str, Any] | None = None


class ActionDecisionResponse(BaseModel):
    action: ProposedActionView
    #: True when this request repeated an earlier one (same key and decision): the stored result is
    #: returned and no side effect happened.
    idempotent_replay: bool = False


class ProposedActionsResponse(BaseModel):
    run_id: uuid.UUID
    actions: list[ProposedActionView] = Field(default_factory=list)


class AuditEventView(BaseModel):
    event_id: uuid.UUID
    event_type: str
    actor_user_id: uuid.UUID | None = None
    run_id: uuid.UUID | None = None
    action_id: uuid.UUID | None = None
    created_at: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class AuditTrailResponse(BaseModel):
    run_id: uuid.UUID
    events: list[AuditEventView] = Field(default_factory=list)
