"""Ticket API schemas.

Only fields intended for the support engineer's screen are exposed: ``tenant_id`` and other
internal identifiers beyond the ticket/customer references are deliberately omitted.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import (
    CustomerStatus,
    IntegrationStatus,
    SyncOutcome,
    TicketPriority,
    TicketStatus,
)


class _FromAttributes(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class TicketSummary(_FromAttributes):
    id: uuid.UUID
    ticket_ref: str
    subject: str
    customer_name: str
    customer_ref: str
    integration_key: str | None
    priority: TicketPriority
    status: TicketStatus
    created_at: datetime


class TicketList(BaseModel):
    items: list[TicketSummary]
    limit: int
    offset: int


class CustomerSummary(_FromAttributes):
    id: uuid.UUID
    external_ref: str
    name: str
    plan: str
    product_version: str | None
    status: CustomerStatus


class ConnectorSummary(_FromAttributes):
    integration_key: str
    display_name: str
    status: IntegrationStatus
    last_success_at: datetime | None
    last_attempt_at: datetime | None


class SyncEventSummary(_FromAttributes):
    id: uuid.UUID
    event_type: str
    outcome: SyncOutcome
    error_code: str | None
    message: str | None
    occurred_at: datetime


class TicketDetail(_FromAttributes):
    id: uuid.UUID
    ticket_ref: str
    subject: str
    message: str
    integration_key: str | None
    priority: TicketPriority
    status: TicketStatus
    created_at: datetime
    customer: CustomerSummary
    connectors: list[ConnectorSummary] = Field(default_factory=list)
    recent_sync_events: list[SyncEventSummary] = Field(default_factory=list)
    #: Phase 5: where the ticket came from (``seed`` | ``manual`` | ``csv`` | ``zendesk``).
    source: str = "seed"
