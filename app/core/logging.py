"""Structured JSON logging with request/run correlation.

Uses structlog on top of the standard library so that uvicorn / SQLAlchemy / Alembic records
are emitted in the same JSON shape. Correlation IDs (``request_id``, later ``run_id``,
``ticket_id``, ``node_name``) are bound through contextvars.

Observability must never break the product: every processor here is defensive.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping, MutableMapping
from typing import Any

import structlog

SERVICE_NAME = "supportlens"

# Key names whose *values* must never reach a log line (spec 15: never log keys/tokens/secrets).
# "token" is matched only as a *singular* trailing word (access_token, refresh_token, token) so
# that usage counters such as input_tokens / output_tokens / chunk_size_tokens stay visible.
_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|secret|passw(or)?d|authorization|credential|cookie|bearer|private[_-]?key"
    r"|(^|[_-])token$)",
    re.IGNORECASE,
)
REDACTED = "[REDACTED]"


def redact_sensitive(value: Any, _depth: int = 0) -> Any:
    """Return ``value`` with the contents of sensitive-looking keys replaced.

    Applies recursively to mappings and lists, bounded in depth so a cyclic or enormous
    structure cannot stall logging. Free-text PII/secret *pattern* masking is Day 4.
    """
    if _depth > 6:
        return REDACTED
    if isinstance(value, Mapping):
        return {
            k: (REDACTED if _SENSITIVE_KEY.search(str(k)) else redact_sensitive(v, _depth + 1))
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact_sensitive(v, _depth + 1) for v in value]
    return value


def _redaction_processor(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    redacted = redact_sensitive(dict(event_dict))
    event_dict.clear()
    event_dict.update(redacted)
    return event_dict


def _add_service(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    event_dict.setdefault("service", SERVICE_NAME)
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog + stdlib logging for JSON output on stdout. Safe to call twice."""
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        _add_service,
        structlog.processors.StackInfoRenderer(),
        _redaction_processor,
    ]
    structlog.configure(
        processors=[
            *shared,
            structlog.processors.format_exc_info,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # uvicorn installs its own handlers; route them through ours instead.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
    # Per-request SQL echo is noisy and may contain parameters.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.stdlib.get_logger(name)
