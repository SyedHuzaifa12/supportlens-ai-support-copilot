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
    # Cross-cutting codes added for the API layer
    UNAUTHENTICATED = "UNAUTHENTICATED"
    FORBIDDEN = "FORBIDDEN"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    NOT_FOUND = "NOT_FOUND"
    NOT_READY = "NOT_READY"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class AppError(Exception):
    """Base class for errors that are safe to show to API clients."""

    status_code: int = 400
    code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(self, message: str, *, code: ErrorCode | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class UnauthenticatedError(AppError):
    status_code = 401
    code = ErrorCode.UNAUTHENTICATED


class ForbiddenError(AppError):
    status_code = 403
    code = ErrorCode.FORBIDDEN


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


class TenantMismatchError(Exception):
    """Programming error: an entity for tenant B was handed to a repository scoped to tenant A.

    Deliberately *not* an :class:`AppError` - it must never be reachable by a well-behaved
    caller, so it surfaces as a 500 and an alert rather than a polite client error.
    """
