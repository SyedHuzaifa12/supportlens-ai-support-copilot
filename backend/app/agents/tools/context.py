"""The execution context a tool runs with. It is built by the server and never by the model.

``tenant_id``, ``customer_id``, ``ticket_id`` and ``integration_key`` come from the authenticated
request (``deps.tenant_id``), the database-backed ``TicketSnapshot`` and the *validated*
classification. The tool argument schemas contain none of these fields, so the model has no way to
supply or change them.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class ToolLimits:
    max_result_chars: int
    tool_timeout_seconds: int


@dataclass(frozen=True, slots=True)
class ToolContext:
    tenant_id: uuid.UUID
    customer_id: uuid.UUID
    ticket_id: uuid.UUID
    integration_key: str | None
    now: datetime
    run_id: uuid.UUID
    limits: ToolLimits
