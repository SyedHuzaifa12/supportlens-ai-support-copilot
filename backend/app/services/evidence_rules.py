"""Pure evidence rules shared by the proposal-time policy and the Evidence Agent's derived tools.

One definition of "the credential is expired" and "when does the cooldown end" is used by the
resolution policy (``retry_block_reason``), by ``CustomerContextService.assemble`` and by the
``get_credential_state`` / ``get_rate_limit_state`` tools, so they can never disagree.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from app.schemas.context import (
    ApplicationLogView,
    ConnectorStatus,
    CredentialStateView,
    CustomerContext,
    RateLimitStateView,
    SyncEventView,
)

_Row = SyncEventView | ApplicationLogView


def _row_id(row: _Row) -> str:
    return (
        f"sync_event:{row.event_id}" if isinstance(row, SyncEventView) else f"app_log:{row.log_id}"
    )


def credential_is_expired(ctx: CustomerContext) -> bool:
    """Structured evidence says the OAuth credential is expired or was rejected."""
    if ctx.connector and ctx.connector.status == "auth_expired":
        return True
    rows: list[_Row] = [*ctx.sync_events, *ctx.application_logs]
    return any(r.error_code == "invalid_grant" for r in rows)


def cooldown_end(events: Sequence[SyncEventView]) -> datetime | None:
    """End of the latest rate-limit cooldown the *records* state (retry-after + event time)."""
    stated = [
        e.occurred_at + timedelta(seconds=e.details.retry_after_seconds)
        for e in events
        if e.details.retry_after_seconds
    ]
    return max(stated) if stated else None


def derive_credential_state(
    connector: ConnectorStatus | None,
    events: Sequence[SyncEventView],
    logs: Sequence[ApplicationLogView],
) -> CredentialStateView:
    rows: list[_Row] = [*events, *logs]
    rejected = [r for r in rows if r.error_code == "invalid_grant"]
    signals: list = []
    evidence: list[str] = []
    if connector is not None and connector.status == "auth_expired":
        signals.append("connector_status_auth_expired")
        evidence.append(f"connector:{connector.integration_id}")
    if rejected:
        signals.append("error_code_invalid_grant")
        evidence.extend(_row_id(r) for r in rejected)
    if signals:
        return CredentialStateView(
            state="EXPIRED_OR_REJECTED", signals=signals, evidence_ids=evidence[:12]
        )
    if connector is not None or events:
        return CredentialStateView(state="NO_AUTH_ERRORS_OBSERVED")
    return CredentialStateView(state="UNKNOWN")


def derive_rate_limit_state(events: Sequence[SyncEventView], now: datetime) -> RateLimitStateView:
    if not events:
        return RateLimitStateView(state="UNKNOWN")
    signalling = [e for e in events if e.error_code == "http_429" or e.details.retry_after_seconds]
    ends = cooldown_end(events)
    max_retry = max((e.details.retry_after_seconds or 0 for e in events), default=0) or None
    ids = [f"sync_event:{e.event_id}" for e in signalling][:12]
    if ends is None:
        # a 429 without any Retry-After leaves the cooldown undeterminable: say UNKNOWN, never "no
        # signals"
        state = "UNKNOWN" if signalling else "NO_RATE_LIMIT_SIGNALS"
        return RateLimitStateView(
            state=state, rate_limited_events=len(signalling), evidence_ids=ids
        )
    return RateLimitStateView(
        state="COOLDOWN_ACTIVE" if ends > now else "COOLDOWN_ENDED",
        rate_limited_events=len(signalling),
        max_retry_after_seconds=max_retry,
        cooldown_ends_at=ends,
        evidence_ids=ids,
    )
