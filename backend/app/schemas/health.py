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


class QueueStatus(BaseModel):
    """Informational (never fails readiness: the API can run while the worker is being deployed).
    Counts only - no tenant data, no configuration."""

    workers_alive: int
    queued: int
    running: int
    dead_last_24h: int
    oldest_queued_seconds: float | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    service: str = "supportlens"
    checks: list[ReadinessCheck]
    queue: QueueStatus | None = None
