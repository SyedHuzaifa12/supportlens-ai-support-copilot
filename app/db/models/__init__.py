"""Import every model so that ``Base.metadata`` is complete (needed by Alembic and tests)."""

from app.db.models.analysis import AnalysisRun, AuditEvent, ProposedAction
from app.db.models.customers import Customer, Integration
from app.db.models.knowledge import DocumentChunk, KnowledgeDocument
from app.db.models.telemetry import ApplicationLog, ReleaseEvent, SyncEvent
from app.db.models.tenancy import DemoUser, Tenant
from app.db.models.tickets import Ticket

__all__ = [
    "AnalysisRun",
    "ApplicationLog",
    "AuditEvent",
    "Customer",
    "DemoUser",
    "DocumentChunk",
    "Integration",
    "KnowledgeDocument",
    "ProposedAction",
    "ReleaseEvent",
    "SyncEvent",
    "Tenant",
    "Ticket",
]
