"""Shared node plumbing: dependencies, the trust-boundary wrapper and error helpers."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.agents.llm import LLMError, LLMService
from app.agents.state import (
    IMMUTABLE_KEYS,
    STATUS_FAILED_FINAL,
    STATUS_FAILED_RETRYABLE,
    SupportLensState,
    is_failed,
)
from app.core.config import Settings
from app.core.exceptions import ErrorCode
from app.core.logging import get_logger
from app.observability.tracing import start_node
from app.rag.pipeline import RetrievalService
from app.schemas.analysis import NodeTiming, WorkflowError

log = get_logger(__name__)

#: Keys any node may return in addition to the ones it owns.
COMMON_KEYS = frozenset(
    {
        "errors",
        "node_timings",
        "llm_usage",
        "policy_adjustments",
        "workflow_status",
        "tool_calls",
        "fallback_events",
    }
)


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """What the finalize node hands to persistence."""

    status: str
    issue_category: str | None
    result: dict[str, Any]
    error_code: str | None


@dataclass(frozen=True, slots=True)
class WorkflowDeps:
    """Everything nodes need, injected. Nodes never create SDK clients or sessions themselves."""

    settings: Settings
    tenant_id: uuid.UUID  # the server-resolved tenant; mirrored in state and cross-checked
    run_id: uuid.UUID
    ticket_id: uuid.UUID
    session_factory: sessionmaker[Session]
    llm: LLMService
    retrieval: RetrievalService
    finish_run: Callable[[RunOutcome], None]
    clock: Callable[[], datetime]
    monotonic: Callable[[], float]
    deadline: float  # monotonic timestamp after which the run is over
    #: Called after every node with (node, status, duration_ms, terminal). Phase 5 uses it to
    #: persist
    #: real progress events and to stop a cancelled run *between* nodes (an in-flight provider call
    #: is never interrupted). It may raise :class:`RunCancelled`; any other error is logged and
    #: ignored.
    on_node_finished: Callable[[str, str, float, bool], None] | None = None

    def remaining(self) -> float:
        return self.deadline - self.monotonic()


class RunCancelled(Exception):
    """A cancellation was requested for this run; raised between nodes, never mid-call."""


class TenantInvariantViolation(Exception):
    """A node tried to change, or the state no longer matches, the server-injected tenant."""


class NodeContractViolation(Exception):
    """A node returned fields it does not own."""


class FatalNodeError(Exception):
    """Raised by a node to stop the workflow with a typed, persisted failure."""

    def __init__(self, code: ErrorCode | str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = message
        self.retryable = retryable


def make_error(
    code: ErrorCode | str, node: str, message: str, *, retryable: bool = False
) -> dict[str, Any]:
    return WorkflowError(
        code=str(code), node=node, message=message[:400], retryable=retryable
    ).model_dump(mode="json")


def fatal_update(
    code: ErrorCode | str, node: str, message: str, *, retryable: bool = False
) -> dict[str, Any]:
    return {
        "workflow_status": STATUS_FAILED_RETRYABLE if retryable else STATUS_FAILED_FINAL,
        "errors": [make_error(code, node, message, retryable=retryable)],
    }


def llm_failure_update(exc: LLMError, node: str) -> dict[str, Any]:
    update = fatal_update(exc.code, node, exc.message, retryable=exc.retryable)
    if exc.usage is not None and (exc.usage.calls or exc.usage.retries or exc.usage.fallback_calls):
        update["llm_usage"] = [exc.usage.model_dump()]  # a failed call still cost tokens/retries
    return update


def tenant_of(state: SupportLensState, deps: WorkflowDeps) -> uuid.UUID:
    """The tenant for DB calls: the server-injected one, verified against the state."""
    if state.get("tenant_id") != str(deps.tenant_id):
        raise TenantInvariantViolation("state tenant does not match the server-injected tenant")
    return deps.tenant_id


def guarded(
    name: str,
    owns: frozenset[str],
    fn: Callable[[SupportLensState], dict[str, Any]],
    deps: WorkflowDeps,
    *,
    terminal: bool = False,
) -> Callable[[SupportLensState], dict[str, Any]]:
    """Wrap a node with the trust boundary, the time budget, logging and error containment.

    * Refuses to run (fails the workflow) if the state's tenant is not the injected one.
    * Rejects any returned key outside ``owns`` + the append-only keys; an attempt to return
      ``tenant_id`` / ``run_id`` / ``ticket_id`` / ``started_at`` is a tenant-invariant violation.
    * Fails the run with ``WORKFLOW_TIMEOUT`` if the time budget is already spent (a ``terminal``
      node - the one that persists the outcome - always runs, so a timed-out run is still stored).
    * Turns unexpected exceptions into a typed ``INTERNAL_ERROR`` failure (class name only, never
      the message, which could contain record content).
    """
    allowed = owns | COMMON_KEYS

    def wrapper(state: SupportLensState) -> dict[str, Any]:
        started = time.perf_counter()
        node_trace = start_node(name)
        status = "ok"
        update: dict[str, Any]
        try:
            if state.get("tenant_id") != str(deps.tenant_id):
                raise TenantInvariantViolation("tenant changed before this node ran")
            if not terminal and deps.remaining() <= 0:
                raise FatalNodeError(
                    ErrorCode.WORKFLOW_TIMEOUT,
                    "The analysis time budget was exhausted.",
                    retryable=True,
                )
            update = fn(state)
            illegal = set(update) - allowed
            if illegal & IMMUTABLE_KEYS:
                raise TenantInvariantViolation(
                    f"node tried to set {sorted(illegal & IMMUTABLE_KEYS)}"
                )
            if illegal:
                raise NodeContractViolation(
                    f"node returned fields it does not own: {sorted(illegal)}"
                )
            if update.get("errors") and not is_failed(update):  # type: ignore[arg-type]
                status = "degraded"
        except FatalNodeError as exc:
            update = fatal_update(exc.code, name, exc.message, retryable=exc.retryable)
            status = "failed"
        except TenantInvariantViolation as exc:
            log.error("tenant_invariant_violation", node_name=name, run_id=str(deps.run_id))
            update = fatal_update(ErrorCode.TENANT_INVARIANT_VIOLATION, name, str(exc))
            status = "failed"
        except NodeContractViolation as exc:
            log.error("node_contract_violation", node_name=name, run_id=str(deps.run_id))
            update = fatal_update(ErrorCode.INTERNAL_ERROR, name, str(exc))
            status = "failed"
        except Exception as exc:
            log.error(
                "node_unexpected_error",
                node_name=name,
                run_id=str(deps.run_id),
                error_class=type(exc).__name__,
            )
            update = fatal_update(
                ErrorCode.INTERNAL_ERROR, name, f"Unexpected {type(exc).__name__} in {name}."
            )
            status = "failed"

        if is_failed(update):  # type: ignore[arg-type]
            status = "failed"
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        update["node_timings"] = [
            *update.get("node_timings", []),
            NodeTiming(node=name, status=status, duration_ms=duration_ms).model_dump(mode="json"),
        ]
        node_trace.finish(
            status=status,
            duration_ms=duration_ms,
            error_codes=[e["code"] for e in update.get("errors", [])],
        )
        log.info(
            "workflow_node",
            node_name=name,
            run_id=str(deps.run_id),
            ticket_id=str(deps.ticket_id),
            status=status,
            duration_ms=duration_ms,
            error_codes=[e["code"] for e in update.get("errors", [])],
        )
        if deps.on_node_finished is not None:
            try:
                deps.on_node_finished(name, status, duration_ms, terminal)
            except RunCancelled:
                raise
            except Exception as exc:  # progress reporting must never break a run
                log.warning(
                    "node_progress_not_recorded", node_name=name, error_class=type(exc).__name__
                )
        return update

    wrapper.__name__ = name
    return wrapper
