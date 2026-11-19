"""Health and readiness schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "supportlens"


class ReadinessCheck(BaseModel):
    name: str
    status: Literal["ok", "failed", "skipped"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    service: str = "supportlens"
    checks: list[ReadinessCheck]
