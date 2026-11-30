"""Optional Langfuse tracing behind ``LANGFUSE_ENABLED`` (disabled by default).

Design rules:

* **Never break the product.** Every tracing call is wrapped; a missing SDK, bad credentials,
  an unreachable host or an exception inside the SDK degrades to "no tracing" (logged once at
  warning level) and never reaches the request, the workflow or startup.
* **Redacted before capture.** Every attribute passes through :mod:`app.safety.redaction` before it
  is handed to the SDK, *and* the SDK's own ``mask`` hook is set to the same redactor. Prompts,
  ticket text and customer records are never attached: only identifiers, node names, durations,
  model ids, token counts and safe status/error codes.
* **Tenant-safe.** The tenant appears only as a short one-way hash (``tenant_ref``).
* **Server-side only.** Keys come from the backend environment; ``Settings.public_view()`` never
  includes them and nothing here is reachable from the frontend.
* **Optional dependency.** The ``langfuse`` package is not part of the default lock files (it
  brings its own dependency tree); install ``requirements/observability.lock`` to enable it.

The tracer is process-wide (:func:`configure_tracing`, called from ``create_app``); the current run
is carried in a context variable so the LangGraph node wrapper and the LLM adapters can emit spans
without any change to their signatures.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

from app.core.config import Settings
from app.core.logging import get_logger
from app.safety.redaction import get_redactor

log = get_logger(__name__)


class Tracer(Protocol):
    enabled: bool

    def start_run(self, attributes: dict[str, Any]) -> Any: ...
    def end_run(self, run: Any, attributes: dict[str, Any]) -> None: ...
    def start_node(self, run: Any, name: str) -> Any: ...
    def end_node(self, node: Any, attributes: dict[str, Any]) -> None: ...
    def record_generation(self, run: Any, attributes: dict[str, Any]) -> None: ...
    def shutdown(self) -> None: ...


class NoopTracer:
    """The default: does nothing and costs nothing."""

    enabled = False

    def start_run(self, attributes: dict[str, Any]) -> Any:
        return None

    def end_run(self, run: Any, attributes: dict[str, Any]) -> None:
        return None

    def start_node(self, run: Any, name: str) -> Any:
        return None

    def end_node(self, node: Any, attributes: dict[str, Any]) -> None:
        return None

    def record_generation(self, run: Any, attributes: dict[str, Any]) -> None:
        return None

    def shutdown(self) -> None:
        return None


def tenant_ref(tenant_id: object) -> str:
    """A short one-way reference to a tenant (traces never carry the tenant id itself)."""
    return hashlib.sha256(f"tenant:{tenant_id}".encode()).hexdigest()[:12]


def _redacted(attributes: dict[str, Any]) -> dict[str, Any]:
    return dict(get_redactor().redact(attributes))


class LangfuseTracer:
    """Adapter over a Langfuse v3 client (injected, so tests use a recording fake)."""

    enabled = True

    def __init__(self, client: Any) -> None:
        self._client = client

    def start_run(self, attributes: dict[str, Any]) -> Any:
        span = self._client.start_span(name="analysis_run", metadata=_redacted(attributes))
        return span

    def end_run(self, run: Any, attributes: dict[str, Any]) -> None:
        if run is None:
            return
        failed = bool(attributes.get("error_code"))
        run.update(output=_redacted(attributes), level="ERROR" if failed else "DEFAULT")
        run.end()
        # No synchronous flush here: the SDK exports in the background, and a flush would block the
        # request for the export timeout whenever Langfuse is unreachable. ``shutdown`` flushes.

    def start_node(self, run: Any, name: str) -> Any:
        return None if run is None else run.start_span(name=f"node:{name}")

    def end_node(self, node: Any, attributes: dict[str, Any]) -> None:
        if node is None:
            return
        status = attributes.get("status")
        node.update(
            metadata=_redacted(attributes),
            level="ERROR"
            if status == "failed"
            else ("WARNING" if status == "degraded" else "DEFAULT"),
        )
        node.end()

    def record_generation(self, run: Any, attributes: dict[str, Any]) -> None:
        if run is None:
            return
        safe = _redacted(attributes)
        generation = run.start_generation(
            name=str(safe.pop("task", "llm_call")),
            model=safe.get("model_name"),
            usage_details={
                "input": int(safe.get("input_tokens", 0)),
                "output": int(safe.get("output_tokens", 0)),
            },
            metadata=safe,
            level="ERROR" if safe.get("status") not in (None, "ok") else "DEFAULT",
        )
        generation.end()

    def shutdown(self) -> None:
        self._client.shutdown()


# --------------------------------------------------------------------------------------------
# process-wide tracer and fail-safe dispatch
# --------------------------------------------------------------------------------------------
_tracer: Tracer = NoopTracer()
_current_run: ContextVar[tuple[Tracer, Any] | None] = ContextVar(
    "supportlens_trace_run", default=None
)
_warned: set[str] = set()


def _warn_once(kind: str, error: BaseException) -> None:
    if kind in _warned:
        return
    _warned.add(kind)
    log.warning("tracing_degraded", kind=kind, error_class=type(error).__name__)


def _safe(kind: str, fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception as exc:  # tracing must never break the primary path
        _warn_once(kind, exc)
        return None


def get_tracer() -> Tracer:
    return _tracer


def reset_tracing() -> None:
    """Back to the no-op tracer (tests, shutdown)."""
    global _tracer
    _tracer = NoopTracer()
    _warned.clear()


def configure_tracing(
    settings: Settings, *, client_factory: Callable[[Settings], Any] | None = None
) -> Tracer:
    """Install the tracer for ``settings``. Disabled, missing SDK or any failure -> no-op tracer."""
    global _tracer
    _tracer = NoopTracer()
    if not settings.langfuse_enabled:
        return _tracer
    try:
        factory = client_factory or _default_client_factory
        _tracer = LangfuseTracer(factory(settings))
        log.info("tracing_enabled", backend="langfuse", host=settings.langfuse_host)
    except Exception as exc:  # ImportError (SDK not installed), bad config, network, ...
        _tracer = NoopTracer()
        log.warning("tracing_unavailable", reason=type(exc).__name__)
    return _tracer


def _default_client_factory(settings: Settings) -> Any:
    from langfuse import Langfuse  # optional dependency: ImportError is handled by the caller

    redactor_mask = lambda *, data, **_: get_redactor().redact(data)  # noqa: E731
    assert settings.langfuse_public_key and settings.langfuse_secret_key  # noqa: S101 - validated
    return Langfuse(
        public_key=settings.langfuse_public_key.get_secret_value(),
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        host=settings.langfuse_host,
        mask=redactor_mask,
        timeout=5,
    )


@contextmanager
def trace_run(*, run_id: object, ticket_id: object, tenant_id: object) -> Iterator[RunTrace]:
    """Trace one analysis run. Always yields a usable handle (a no-op one when disabled)."""
    tracer = _tracer
    attributes = {
        "run_id": str(run_id),
        "ticket_id": str(ticket_id),
        "tenant_ref": tenant_ref(tenant_id),
    }
    run = _safe("start_run", lambda: tracer.start_run(attributes)) if tracer.enabled else None
    handle = RunTrace(tracer, run, attributes)
    token = _current_run.set((tracer, run) if tracer.enabled else None)
    try:
        yield handle
    finally:
        _current_run.reset(token)
        handle.close()


class RunTrace:
    def __init__(self, tracer: Tracer, run: Any, attributes: dict[str, Any]) -> None:
        self._tracer, self._run, self._attributes = tracer, run, attributes
        self._summary: dict[str, Any] = {}
        self._closed = False

    def set_outcome(self, **summary: Any) -> None:
        self._summary.update(summary)

    def close(self) -> None:
        if self._closed or not self._tracer.enabled:
            return
        self._closed = True
        _safe(
            "end_run",
            lambda: self._tracer.end_run(self._run, {**self._attributes, **self._summary}),
        )


class NodeTrace:
    def __init__(self, tracer: Tracer | None, node: Any) -> None:
        self._tracer, self._node = tracer, node

    def finish(self, **attributes: Any) -> None:
        if self._tracer is not None:
            tracer = self._tracer
            _safe("end_node", lambda: tracer.end_node(self._node, attributes))


def start_node(name: str) -> NodeTrace:
    current = _current_run.get()
    if current is None:
        return NodeTrace(None, None)
    tracer, run = current
    node = _safe("start_node", lambda: tracer.start_node(run, name))
    return NodeTrace(tracer, node)


def record_generation(**attributes: Any) -> None:
    current = _current_run.get()
    if current is None:
        return
    tracer, run = current
    _safe("record_generation", lambda: tracer.record_generation(run, attributes))


def monotonic_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
