"""Error-monitoring hook (docs/18 F-2).

``report_exception`` is called for unhandled API errors and crashed jobs. It always emits a
structured ``alert`` log line (no request body, no exception message - only the class and a
component), which a log drain can alert on. If ``SENTRY_DSN`` is set *and* the optional
``sentry_sdk`` package is installed, the exception is also sent to Sentry with PII sending disabled.
Neither is required for the service to run; ``sentry_sdk`` is deliberately not in the default locks.
"""

from __future__ import annotations

import contextlib
import importlib
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)
_sentry: Any = None


def configure_error_reporting(settings: Settings, *, component: str) -> str:
    """Returns ``sentry`` / ``log_only`` (what the startup log and the runbook report)."""
    global _sentry
    _sentry = None
    if settings.sentry_dsn is None:
        return "log_only"
    try:
        sdk = importlib.import_module("sentry_sdk")
    except ImportError:
        log.warning("sentry_sdk_not_installed", component=component)
        return "log_only"
    sdk.init(
        dsn=settings.sentry_dsn.get_secret_value(),
        environment=settings.app_env,
        send_default_pii=False,
        traces_sample_rate=0.0,
    )
    _sentry = sdk
    return "sentry"


def report_exception(exc: BaseException, *, component: str, **context: str) -> None:
    log.error("alert", component=component, error_class=type(exc).__name__, **context)
    if _sentry is not None:
        with contextlib.suppress(Exception):  # monitoring must never break the caller
            _sentry.capture_exception(exc)
