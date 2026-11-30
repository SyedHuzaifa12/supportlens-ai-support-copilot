"""Closed vocabularies shared by models, schemas and services.

Values mirror docs/03_TECHNICAL_SPECIFICATION.md section 3. The database stores them as
``varchar`` guarded by CHECK constraints (see the initial migration), which avoids the
operational pain of altering native PostgreSQL enum types.
"""

from __future__ import annotations

from enum import StrEnum


class Role(StrEnum):
    SUPPORT_AGENT = "support_agent"
    SUPPORT_ADMIN = "support_admin"


class CustomerStatus(StrEnum):
    ACTIVE = "active"
    TRIAL = "trial"
    SUSPENDED = "suspended"
    CHURNED = "churned"


class IntegrationStatus(StrEnum):
    CONNECTED = "connected"
    AUTH_EXPIRED = "auth_expired"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"


class SyncOutcome(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    PENDING = "pending"


class LogSeverity(StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class TicketPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class Visibility(StrEnum):
    GLOBAL = "global"
    TENANT = "tenant"


class DocumentType(StrEnum):
    RUNBOOK = "runbook"
    POLICY = "policy"
    RELEASE_NOTE = "release_note"
    KNOWN_ISSUE = "known_issue"
    FAQ = "faq"


class DocumentStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class IngestionStatus(StrEnum):
    PENDING = "pending"  # registered (e.g. by the seed) or uploaded and queued; not chunked yet
    PROCESSING = "processing"  # an ingestion job is chunking/embedding it right now
    INGESTED = "ingested"
    FAILED = "failed"  # never successfully ingested; see ingestion_error
    SKIPPED_DUPLICATE = "skipped_duplicate"  # identical content already ingested under another id


class RunStatus(StrEnum):
    """Analysis run lifecycle. Kept separate from approval state (architecture 6)."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED_AWAITING_REVIEW = "COMPLETED_AWAITING_REVIEW"
    COMPLETED_NEEDS_ESCALATION = "COMPLETED_NEEDS_ESCALATION"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    FAILED_FINAL = "FAILED_FINAL"


class ActionType(StrEnum):
    """The hard-coded allowlist of simulated actions. Nothing else may ever execute."""

    SCHEDULE_SYNC_RETRY = "schedule_sync_retry"
    CREATE_ESCALATION = "create_escalation"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    FAILED = "failed"


def values(enum_cls: type[StrEnum]) -> list[str]:
    """Return the raw string values of an enum, in declaration order."""
    return [member.value for member in enum_cls]


# --------------------------------------------------------------------------------------------
# Phase 5 (SaaS MVP): organizations, memberships, tenant-owned content, jobs, integrations
# --------------------------------------------------------------------------------------------
class OrgRole(StrEnum):
    """Organization roles (docs/18 B-2). Capabilities live in :mod:`app.core.permissions`."""

    OWNER = "owner"
    ADMIN = "admin"
    AGENT = "agent"
    VIEWER = "viewer"


class MembershipStatus(StrEnum):
    ACTIVE = "active"
    DISABLED = "disabled"


class OrganizationKind(StrEnum):
    #: Synthetic demo tenants (seeded). Global synthetic documents are visible only here.
    DEMO = "demo"
    #: A real customer workspace created by a signed-in user.
    CUSTOMER = "customer"


class OrganizationStatus(StrEnum):
    ACTIVE = "active"
    SUSPENDED = "suspended"


class AccountStatus(StrEnum):
    ACTIVE = "active"
    #: Tombstone: personal data removed, row kept so tenant audit history stays referentially
    #: intact.
    DELETED = "deleted"


class TicketSource(StrEnum):
    SEED = "seed"
    MANUAL = "manual"
    CSV = "csv"
    ZENDESK = "zendesk"


class MessageAuthor(StrEnum):
    CUSTOMER = "customer"
    AGENT = "agent"
    SYSTEM = "system"


class JobKind(StrEnum):
    ANALYSIS = "analysis"
    DOCUMENT_INGEST = "document_ingest"
    ZENDESK_SYNC = "zendesk_sync"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"  # permanent failure (not retried)
    DEAD = "dead"  # retryable failure that exhausted its attempts
    CANCELLED = "cancelled"


class ConnectionStatus(StrEnum):
    PENDING = "pending"  # OAuth started, not completed
    CONNECTED = "connected"
    ERROR = "error"  # last call failed (e.g. revoked token); needs attention
    DISCONNECTED = "disconnected"  # credentials wiped


class UsageKind(StrEnum):
    ANALYSIS = "analysis"
    LLM_TOKENS = "llm_tokens"
    EMBEDDING = "embedding"
    INTEGRATION_SYNC = "integration_sync"


class TokenSource(StrEnum):
    PROVIDER_REPORTED = "provider_reported"
    UNAVAILABLE = "unavailable"
    NOT_APPLICABLE = "not_applicable"


class IntegrationWriteStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    #: The provider call's outcome is unknown (timeout after send). Never retried automatically.
    UNKNOWN = "unknown"
