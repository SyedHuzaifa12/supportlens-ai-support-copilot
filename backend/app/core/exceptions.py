"""Stable application error codes and the exceptions that carry them.

API handlers translate :class:`AppError` into a consistent payload::

    {"error": {"code": "TICKET_NOT_FOUND", "message": "...", "request_id": "..."}}

Messages are user-safe by construction; stack traces and internals only go to server logs.
"""

from __future__ import annotations

from enum import StrEnum


class ErrorCode(StrEnum):
    # Documented in docs/03_TECHNICAL_SPECIFICATION.md section 14
    TICKET_NOT_FOUND = "TICKET_NOT_FOUND"
    TENANT_ACCESS_DENIED = "TENANT_ACCESS_DENIED"
    CUSTOMER_CONTEXT_UNAVAILABLE = "CUSTOMER_CONTEXT_UNAVAILABLE"
    KNOWLEDGE_RETRIEVAL_FAILED = "KNOWLEDGE_RETRIEVAL_FAILED"
    LLM_PROVIDER_TIMEOUT = "LLM_PROVIDER_TIMEOUT"
    INVALID_AGENT_OUTPUT = "INVALID_AGENT_OUTPUT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    ACTION_NOT_ALLOWED = "ACTION_NOT_ALLOWED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    ACTION_ALREADY_PROCESSED = "ACTION_ALREADY_PROCESSED"
    AUDIT_WRITE_FAILED = "AUDIT_WRITE_FAILED"
    # Day 3 (analysis workflow)
    LLM_NOT_CONFIGURED = "LLM_NOT_CONFIGURED"
    LLM_PROVIDER_ERROR = "LLM_PROVIDER_ERROR"
    LLM_PROVIDER_RATE_LIMITED = "LLM_PROVIDER_RATE_LIMITED"
    WORKFLOW_TIMEOUT = "WORKFLOW_TIMEOUT"
    EVIDENCE_VERIFICATION_FAILED = "EVIDENCE_VERIFICATION_FAILED"
    TENANT_INVARIANT_VIOLATION = "TENANT_INVARIANT_VIOLATION"
    RUN_NOT_FOUND = "RUN_NOT_FOUND"
    ANALYSIS_IN_PROGRESS = "ANALYSIS_IN_PROGRESS"
    RUN_ABANDONED = "RUN_ABANDONED"
    # Day 4 (approval, simulated execution, audit)
    ACTION_NOT_FOUND = "ACTION_NOT_FOUND"
    RUN_NOT_REVIEWABLE = "RUN_NOT_REVIEWABLE"
    ACTION_PRECONDITION_FAILED = "ACTION_PRECONDITION_FAILED"
    IDEMPOTENCY_KEY_CONFLICT = "IDEMPOTENCY_KEY_CONFLICT"
    # Cross-cutting codes added for the API layer
    UNAUTHENTICATED = "UNAUTHENTICATED"
    FORBIDDEN = "FORBIDDEN"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    NOT_FOUND = "NOT_FOUND"
    NOT_READY = "NOT_READY"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    # Public demo release (docs/19_SECURITY_AND_TENANT_ISOLATION.md)
    DEMO_READ_ONLY = "DEMO_READ_ONLY"
    RATE_LIMITED = "RATE_LIMITED"
    AUTH_PROVIDER_UNAVAILABLE = "AUTH_PROVIDER_UNAVAILABLE"
    # Phase 5 (SaaS MVP)
    ORGANIZATION_ACCESS_DENIED = "ORGANIZATION_ACCESS_DENIED"
    PERMANENT_ACCOUNT_REQUIRED = "PERMANENT_ACCOUNT_REQUIRED"
    ACCOUNT_DELETED = "ACCOUNT_DELETED"
    LAST_OWNER = "LAST_OWNER"
    CONFLICT = "CONFLICT"
    INVITATION_INVALID = "INVITATION_INVALID"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    PROVIDER_BUDGET_EXHAUSTED = "PROVIDER_BUDGET_EXHAUSTED"
    ANALYSIS_DISABLED = "ANALYSIS_DISABLED"
    RUN_CANCELLED = "RUN_CANCELLED"
    AUTHORIZATION_REVOKED = "AUTHORIZATION_REVOKED"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    UPLOAD_REJECTED = "UPLOAD_REJECTED"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    INTEGRATION_NOT_CONFIGURED = "INTEGRATION_NOT_CONFIGURED"
    INTEGRATION_NOT_FOUND = "INTEGRATION_NOT_FOUND"
    INTEGRATION_ERROR = "INTEGRATION_ERROR"
    OAUTH_STATE_INVALID = "OAUTH_STATE_INVALID"
    WEBHOOK_SIGNATURE_INVALID = "WEBHOOK_SIGNATURE_INVALID"


class AppError(Exception):
    """Base class for errors that are safe to show to API clients."""

    status_code: int = 400
    code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        #: Extra response headers (e.g. ``WWW-Authenticate``, ``Retry-After``); never secrets.
        self.headers = dict(headers or {})


class UnauthenticatedError(AppError):
    status_code = 401
    code = ErrorCode.UNAUTHENTICATED

    def __init__(self, message: str, *, code: ErrorCode | None = None) -> None:
        super().__init__(message, code=code, headers={"WWW-Authenticate": "Bearer"})


class ForbiddenError(AppError):
    status_code = 403
    code = ErrorCode.FORBIDDEN


class DemoReadOnlyError(ForbiddenError):
    """A public demo visitor attempted a write (analysis start or action decision)."""

    code = ErrorCode.DEMO_READ_ONLY


class RateLimitedError(AppError):
    status_code = 429
    code = ErrorCode.RATE_LIMITED

    def __init__(self, message: str, *, retry_after_seconds: int) -> None:
        super().__init__(message, headers={"Retry-After": str(max(1, retry_after_seconds))})


class AuthProviderUnavailableError(AppError):
    """The token could not be checked: signing keys could not be fetched (fail closed)."""

    status_code = 503
    code = ErrorCode.AUTH_PROVIDER_UNAVAILABLE


class NotFoundError(AppError):
    """Also used for cross-tenant lookups, so existence of other tenants' records is not leaked."""

    status_code = 404
    code = ErrorCode.NOT_FOUND


class TicketNotFoundError(NotFoundError):
    code = ErrorCode.TICKET_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Ticket not found.")


class RunNotFoundError(NotFoundError):
    code = ErrorCode.RUN_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Analysis run not found.")


class LLMNotConfiguredError(AppError):
    """Live analysis was requested but no usable Groq key/model is configured.

    Never answered with canned or mocked output: the caller is told, safely, what is missing.
    """

    status_code = 503
    code = ErrorCode.LLM_NOT_CONFIGURED

    def __init__(self, detail: str = "The LLM provider is not configured.") -> None:
        super().__init__(f"Live analysis is unavailable: {detail}")


class AnalysisInProgressError(AppError):
    status_code = 409
    code = ErrorCode.ANALYSIS_IN_PROGRESS

    def __init__(self) -> None:
        super().__init__("An analysis of this ticket is already running.")


class ActionNotFoundError(NotFoundError):
    """Also what an action of another tenant (or of a different run) looks like."""

    code = ErrorCode.ACTION_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Proposed action not found.")


class ActionNotAllowedError(AppError):
    """The action type is not on the allowlist, or its parameters are not acceptable."""

    status_code = 422
    code = ErrorCode.ACTION_NOT_ALLOWED


class ActionAlreadyProcessedError(AppError):
    """The action was already approved, rejected or executed (a safe conflict, no side effect)."""

    status_code = 409
    code = ErrorCode.ACTION_ALREADY_PROCESSED


class RunNotReviewableError(AppError):
    status_code = 409
    code = ErrorCode.RUN_NOT_REVIEWABLE

    def __init__(self) -> None:
        super().__init__("This analysis run is not in a state that permits review.")


class ActionPreconditionError(AppError):
    """The action no longer satisfies its policy against *current* customer/integration state."""

    status_code = 409
    code = ErrorCode.ACTION_PRECONDITION_FAILED


class VerificationRequiredError(AppError):
    status_code = 409
    code = ErrorCode.EVIDENCE_VERIFICATION_FAILED

    def __init__(self) -> None:
        super().__init__("This action did not pass evidence verification and cannot be approved.")


class IdempotencyConflictError(AppError):
    status_code = 409
    code = ErrorCode.IDEMPOTENCY_KEY_CONFLICT

    def __init__(self) -> None:
        super().__init__("This idempotency key was already used for a different decision.")


class AuditWriteError(AppError):
    """Audit could not be written: nothing is executed (docs/03 section 9)."""

    status_code = 503
    code = ErrorCode.AUDIT_WRITE_FAILED

    def __init__(self) -> None:
        super().__init__(
            "The audit trail could not be written, so the operation was not performed."
        )


class TenantMismatchError(Exception):
    """Programming error: an entity for tenant B was handed to a repository scoped to tenant A.

    Deliberately *not* an :class:`AppError` - it must never be reachable by a well-behaved
    caller, so it surfaces as a 500 and an alert rather than a polite client error.
    """


# --------------------------------------------------------------------------------------------
# Phase 5 (SaaS MVP)
# --------------------------------------------------------------------------------------------
class ConflictError(AppError):
    status_code = 409
    code = ErrorCode.CONFLICT


class LastOwnerError(ConflictError):
    code = ErrorCode.LAST_OWNER

    def __init__(self) -> None:
        super().__init__(
            "This change would leave the organization without an active owner. "
            "Make another member an owner first."
        )


class OrganizationAccessDeniedError(ForbiddenError):
    """The selected organization is not one where the caller has an active membership (or it does
    not exist - deliberately indistinguishable)."""

    code = ErrorCode.ORGANIZATION_ACCESS_DENIED

    def __init__(self) -> None:
        super().__init__("You do not have access to that organization.")


class PermanentAccountRequiredError(ForbiddenError):
    code = ErrorCode.PERMANENT_ACCOUNT_REQUIRED

    def __init__(self) -> None:
        super().__init__("Sign in with a permanent account to use workspaces.")


class InvitationInvalidError(NotFoundError):
    """Unknown, expired, revoked, used, or addressed to another email - all look the same."""

    code = ErrorCode.INVITATION_INVALID

    def __init__(self) -> None:
        super().__init__("This invitation is not valid. Ask an admin for a new one.")


class QuotaExceededError(AppError):
    status_code = 429
    code = ErrorCode.QUOTA_EXCEEDED

    def __init__(self, message: str, *, retry_after_seconds: int) -> None:
        super().__init__(message, headers={"Retry-After": str(max(1, retry_after_seconds))})
        self.retry_after_seconds = max(1, retry_after_seconds)


class ProviderBudgetExhaustedError(AppError):
    """Global emergency circuit breaker: the service-wide model budget is spent."""

    status_code = 503
    code = ErrorCode.PROVIDER_BUDGET_EXHAUSTED


class AnalysisDisabledError(AppError):
    status_code = 503
    code = ErrorCode.ANALYSIS_DISABLED


class JobNotFoundError(NotFoundError):
    code = ErrorCode.JOB_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Job not found.")


class DocumentNotFoundError(NotFoundError):
    code = ErrorCode.DOCUMENT_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Document not found.")


class UploadRejectedError(AppError):
    status_code = 422
    code = ErrorCode.UPLOAD_REJECTED


class PayloadTooLargeError(AppError):
    status_code = 413
    code = ErrorCode.PAYLOAD_TOO_LARGE


class IntegrationNotConfiguredError(AppError):
    status_code = 503
    code = ErrorCode.INTEGRATION_NOT_CONFIGURED


class IntegrationNotFoundError(NotFoundError):
    code = ErrorCode.INTEGRATION_NOT_FOUND

    def __init__(self) -> None:
        super().__init__("Integration connection not found.")


class IntegrationError(AppError):
    """A provider call failed; the message is sanitised (never a token or a raw provider body)."""

    status_code = 502
    code = ErrorCode.INTEGRATION_ERROR


class OAuthStateInvalidError(AppError):
    status_code = 400
    code = ErrorCode.OAUTH_STATE_INVALID

    def __init__(self) -> None:
        super().__init__(
            "The connection request expired or is not valid. Start the connection again."
        )


class WebhookSignatureError(UnauthenticatedError):
    code = ErrorCode.WEBHOOK_SIGNATURE_INVALID
