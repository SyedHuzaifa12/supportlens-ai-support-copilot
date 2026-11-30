"""Append-only audit trail.

Every event is written through :meth:`AuditService.append`, which

* masks and bounds the payload (secrets and PII patterns never reach ``audit_events``; reasons are
  free text typed by a reviewer, so they are masked and truncated too);
* flushes immediately, so a failing audit write raises :class:`~app.core.exceptions.AuditWriteError`
  *before* the caller goes on to execute anything (docs/03 section 9: "audit write failure: do not
  execute the action");
* has no update or delete counterpart. The database also rejects UPDATE/DELETE/TRUNCATE on the
  table with triggers (migration 0001), so the guarantee does not rest on this module alone.
"""

from __future__ import annotations

import json
import uuid
from enum import StrEnum
from typing import Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import AuditWriteError
from app.core.logging import get_logger
from app.db.models import AuditEvent
from app.db.repositories import AuditEventRepository
from app.safety.redaction import get_redactor

log = get_logger(__name__)

MAX_PAYLOAD_CHARS = 4000


class AuditEventType(StrEnum):
    VERIFICATION_COMPLETED = "analysis.verification_completed"
    VERIFICATION_FAILED = "analysis.verification_failed"
    ACTION_PROPOSED = "action.proposed"
    APPROVAL_REQUESTED = "action.approval_requested"
    ACTION_APPROVED = "action.approved"
    ACTION_REJECTED = "action.rejected"
    EXECUTION_STARTED = "action.execution_started"
    EXECUTION_SUCCEEDED = "action.execution_succeeded"
    EXECUTION_FAILED = "action.execution_failed"
    APPROVAL_BLOCKED = "action.approval_blocked"
    DUPLICATE_REQUEST = "action.duplicate_request"
    DECISION_CONFLICT = "action.decision_conflict"
    TOOL_CALL_BLOCKED = "analysis.tool_call_blocked"
    # Phase 5: organization, membership, content, integration and data-lifecycle events
    ORGANIZATION_CREATED = "organization.created"
    ORGANIZATION_UPDATED = "organization.updated"
    ORGANIZATION_EXPORTED = "organization.exported"
    MEMBER_INVITED = "membership.invited"
    INVITATION_REVOKED = "membership.invitation_revoked"
    MEMBER_JOINED = "membership.joined"
    MEMBER_ROLE_CHANGED = "membership.role_changed"
    MEMBER_STATUS_CHANGED = "membership.status_changed"
    MEMBER_REMOVED = "membership.removed"
    TICKET_CREATED = "ticket.created"
    TICKETS_IMPORTED = "ticket.imported"
    TICKET_UPDATED = "ticket.updated"
    TICKET_DELETED = "ticket.deleted"
    DOCUMENT_UPLOADED = "document.uploaded"
    DOCUMENT_DELETED = "document.deleted"
    ANALYSIS_QUEUED = "analysis.queued"
    ANALYSIS_CANCEL_REQUESTED = "analysis.cancel_requested"
    INTEGRATION_CONNECT_STARTED = "integration.connect_started"
    INTEGRATION_CONNECTED = "integration.connected"
    INTEGRATION_DISCONNECTED = "integration.disconnected"
    INTEGRATION_SYNC_REQUESTED = "integration.sync_requested"
    INTEGRATION_WEBHOOK_SECRET_SET = "integration.webhook_secret_set"  # noqa: S105 - event name
    INTEGRATION_NOTE_REQUESTED = "integration.note_requested"
    INTEGRATION_NOTE_SUCCEEDED = "integration.note_succeeded"
    INTEGRATION_NOTE_FAILED = "integration.note_failed"


def bounded_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Masked copy of ``payload``; if it is still too large it is replaced by a marker."""
    masked = get_redactor().redact(payload)
    if len(json.dumps(masked, default=str)) > MAX_PAYLOAD_CHARS:
        return {"truncated": True, "keys": sorted(str(k) for k in masked)[:20]}
    return dict(masked)


class AuditService:
    def __init__(self, session: Session, tenant_id: uuid.UUID) -> None:
        self._session = session
        self._tenant_id = tenant_id
        self._repo = AuditEventRepository(session, tenant_id)

    def append(
        self,
        event_type: AuditEventType,
        *,
        actor_user_id: uuid.UUID | None,
        run_id: uuid.UUID | None = None,
        action_id: uuid.UUID | None = None,
        payload: dict[str, Any] | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            id=uuid.uuid4(),
            tenant_id=self._tenant_id,
            actor_user_id=actor_user_id,
            analysis_run_id=run_id,
            action_id=action_id,
            event_type=event_type.value,
            event_payload=bounded_payload(payload or {}),
        )
        try:
            # a savepoint keeps a failed insert from poisoning the caller's whole transaction
            with self._session.begin_nested():
                self._repo.append(event)
                self._session.flush()
        except SQLAlchemyError as exc:
            log.error("audit_write_failed", event_type=event_type.value, error=type(exc).__name__)
            raise AuditWriteError() from exc
        return event
