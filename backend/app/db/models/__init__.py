"""Import every model so that ``Base.metadata`` is complete (needed by Alembic and tests)."""

from app.db.models.analysis import AnalysisRun, AuditEvent, ProposedAction
from app.db.models.connections import (
    IntegrationConnection,
    IntegrationWrite,
    OAuthState,
    WebhookDelivery,
)
from app.db.models.customers import Customer, Integration
from app.db.models.jobs import BackgroundJob, RunEvent, WorkerHeartbeat
from app.db.models.knowledge import DocumentChunk, DocumentObject, KnowledgeDocument
from app.db.models.saas import (
    Invitation,
    Membership,
    Organization,
    OrganizationDeletion,
    UserAccount,
)
from app.db.models.telemetry import ApplicationLog, ReleaseEvent, SyncEvent
from app.db.models.tenancy import DemoUser, Tenant
from app.db.models.tickets import Ticket, TicketMessage
from app.db.models.usage import RateLimitCounter, UsageRecord

__all__ = [
    "AnalysisRun",
    "ApplicationLog",
    "AuditEvent",
    "BackgroundJob",
    "Customer",
    "DemoUser",
    "DocumentChunk",
    "DocumentObject",
    "Integration",
    "IntegrationConnection",
    "IntegrationWrite",
    "Invitation",
    "KnowledgeDocument",
    "Membership",
    "OAuthState",
    "Organization",
    "OrganizationDeletion",
    "ProposedAction",
    "RateLimitCounter",
    "ReleaseEvent",
    "RunEvent",
    "SyncEvent",
    "Tenant",
    "Ticket",
    "TicketMessage",
    "UsageRecord",
    "UserAccount",
    "WebhookDelivery",
    "WorkerHeartbeat",
]
