"""Shared API schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.core.exceptions import ErrorCode


class ErrorBody(BaseModel):
    code: ErrorCode
    message: str
    request_id: str | None = None
    # Only present for VALIDATION_ERROR: field locations and messages (never submitted values).
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Every non-2xx response from the API has this shape."""

    error: ErrorBody
