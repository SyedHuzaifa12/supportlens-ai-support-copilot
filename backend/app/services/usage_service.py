"""Usage metering, plan quotas and the global emergency budget (docs/18 E-2, F-1).

Metering
    When a run finishes, one ``analysis`` record and (if the model was called) one
    ``llm_tokens`` record are appended in the *same transaction* as the run's result, from
    ``result.diagnostics.llm`` - exactly the counts the provider reported. If a run crashed
    before a result existed, the tokens record says ``token_source='unavailable'`` with NULL
    counts: nothing is estimated. ``usage_records`` is append-only in the database.

Quotas (server-side; nothing the client sends can change them)
    Checked *before* any costly work, inside a transaction holding a per-tenant advisory lock,
    so two concurrent requests at the boundary cannot both pass: daily analyses, daily provider
    tokens and concurrent jobs per plan (``PLAN_LIMITS``). Exceeding one is
    ``429 QUOTA_EXCEEDED`` with ``Retry-After`` = seconds until the next UTC day (or a short
    retry for concurrency).

Before each LLM call
    :class:`QuotaGuardedLLM` re-reads the tenant's persisted tokens for today, adds what this
    run has spent so far, and refuses the call (non-retryable ``QUOTA_EXCEEDED``) when the daily
    budget or the global budget is exhausted - so no provider call is made once a budget is gone.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from app.agents.llm_base import LLMError, LLMService, StructuredResult, ToolStep
from app.core.config import Settings
from app.core.enums import TokenSource, UsageKind
from app.core.exceptions import ErrorCode, ProviderBudgetExhaustedError, QuotaExceededError
from app.core.logging import get_logger
from app.db.models import UsageRecord
from app.db.repositories.platform import global_tokens_since
from app.db.repositories.saas import (
    BackgroundJobRepository,
    MembershipRepository,
    OrganizationRepository,
    UploadedDocumentRepository,
    UsageRecordRepository,
)
from app.schemas.saas import UsageKindTotal, UsageResponse

log = get_logger(__name__)


def day_start(now: datetime | None = None) -> datetime:
    now = now or datetime.now(UTC)
    return now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def seconds_until_reset(now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    return max(1, int((day_start(now) + timedelta(days=1) - now).total_seconds()))


def plan_limits(settings: Settings, plan: str | None) -> dict[str, int]:
    limits = settings.plan_limits
    return dict(limits.get(plan or "trial", limits["trial"]))


class UsageBudgetExhausted(LLMError):
    """Raised instead of calling the provider when a budget is spent (never retried)."""

    code = ErrorCode.QUOTA_EXCEEDED
    retryable = False


# ------------------------------------------------------------------------------------------
# metering
# ------------------------------------------------------------------------------------------
def record_run_usage(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    run_id: uuid.UUID,
    user_account_id: uuid.UUID | None,
    result: dict[str, Any] | None,
    job_id: uuid.UUID | None = None,
) -> None:
    """Append the usage of one finished run (call inside the run-finishing transaction)."""
    repo = UsageRecordRepository(session, tenant_id)
    diagnostics = (result or {}).get("diagnostics") or {}
    llm = diagnostics.get("llm") or {}
    providers = [p for p in llm.get("providers_used") or [] if isinstance(p, str)]
    provider = (
        (",".join(providers) or diagnostics.get("model_provider") or None) if result else None
    )
    model = diagnostics.get("model_name") if result else None
    repo.append(
        UsageRecord(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            kind=UsageKind.ANALYSIS.value,
            quantity=1,
            token_source=TokenSource.NOT_APPLICABLE.value,
            provider=provider[:40] if provider else None,
            model=(model or None) and str(model)[:120],
            run_id=run_id,
            job_id=job_id,
            user_account_id=user_account_id,
            details={"outcome_known": result is not None},
        )
    )
    calls = int(llm.get("calls") or 0) if result else 0
    if result is None:
        repo.append(
            UsageRecord(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                kind=UsageKind.LLM_TOKENS.value,
                quantity=0,
                token_source=TokenSource.UNAVAILABLE.value,
                run_id=run_id,
                job_id=job_id,
                user_account_id=user_account_id,
                details={"reason": "run ended without a persisted result"},
            )
        )
    elif calls > 0:
        repo.append(
            UsageRecord(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                kind=UsageKind.LLM_TOKENS.value,
                quantity=calls,
                input_tokens=int(llm.get("input_tokens") or 0),
                output_tokens=int(llm.get("output_tokens") or 0),
                token_source=TokenSource.PROVIDER_REPORTED.value,
                provider=provider[:40] if provider else None,
                model=(model or None) and str(model)[:120],
                run_id=run_id,
                job_id=job_id,
                user_account_id=user_account_id,
                details={
                    "retries": int(llm.get("retries") or 0),
                    "fallback_calls": int(llm.get("fallback_calls") or 0),
                },
            )
        )


def record_usage(
    session: Session,
    *,
    tenant_id: uuid.UUID,
    kind: UsageKind,
    quantity: int,
    user_account_id: uuid.UUID | None = None,
    job_id: uuid.UUID | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Non-model usage (embeddings, integration sync) - counts of work units, no tokens."""
    UsageRecordRepository(session, tenant_id).append(
        UsageRecord(
            id=uuid.uuid4(),
            tenant_id=tenant_id,
            kind=kind.value,
            quantity=max(0, quantity),
            token_source=TokenSource.NOT_APPLICABLE.value,
            job_id=job_id,
            user_account_id=user_account_id,
            details=details or {},
        )
    )


# ------------------------------------------------------------------------------------------
# enforcement
# ------------------------------------------------------------------------------------------
class QuotaService:
    def __init__(self, session: Session, settings: Settings, tenant_id: uuid.UUID) -> None:
        self._session = session
        self._settings = settings
        self._tenant = tenant_id

    def lock(self) -> None:
        """Serialise quota decisions of this tenant until the transaction ends."""
        self._session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"),
            {"k": f"quota:{self._tenant}"},
        )

    def limits(self) -> tuple[str, dict[str, int]]:
        org = OrganizationRepository(self._session, self._tenant).current()
        plan = org.plan if org else "trial"
        return plan, plan_limits(self._settings, plan)

    def check_global_budget(self) -> None:
        budget = self._settings.llm_global_daily_token_budget
        if budget and global_tokens_since(self._session, day_start()) >= budget:
            raise ProviderBudgetExhaustedError(
                "Analyses are paused service-wide because today's model budget is used up."
            )

    def check_analysis(self) -> None:
        """Call with :meth:`lock` held, before creating the run/job."""
        self.check_global_budget()
        _plan, limits = self.limits()
        since = day_start()
        jobs = BackgroundJobRepository(self._session, self._tenant)
        if jobs.count_analysis_since(since) >= limits.get("daily_analyses", 0):
            raise QuotaExceededError(
                "Your workspace has used today's analyses for its plan.",
                retry_after_seconds=seconds_until_reset(),
            )
        used = UsageRecordRepository(self._session, self._tenant).tokens_since(since)
        if used >= limits.get("daily_tokens", 0):
            raise QuotaExceededError(
                "Your workspace has used today's model token budget.",
                retry_after_seconds=seconds_until_reset(),
            )
        if jobs.count_active() >= limits.get("max_concurrent_jobs", 1):
            raise QuotaExceededError(
                "Your workspace already has the maximum number of analyses in progress.",
                retry_after_seconds=30,
            )

    def check_upload(self, size_bytes: int) -> None:
        _plan, limits = self.limits()
        count, stored = UploadedDocumentRepository(self._session, self._tenant).usage()
        if count + 1 > limits.get("max_documents", 0) or stored + size_bytes > limits.get(
            "max_storage_bytes", 0
        ):
            raise QuotaExceededError(
                "Your workspace has reached its document storage limit for its plan.",
                retry_after_seconds=86_400,
            )

    def report(self) -> UsageResponse:
        plan, limits = self.limits()
        since = day_start()
        usage = UsageRecordRepository(self._session, self._tenant)
        jobs = BackgroundJobRepository(self._session, self._tenant)
        docs, stored = UploadedDocumentRepository(self._session, self._tenant).usage()
        return UsageResponse(
            plan=plan,
            period_start=since,
            resets_at=since + timedelta(days=1),
            limits=limits,
            used={
                "daily_analyses": jobs.count_analysis_since(since),
                "daily_tokens": usage.tokens_since(since),
                "max_concurrent_jobs": jobs.count_active(),
                "max_documents": docs,
                "max_storage_bytes": stored,
                "max_members": MembershipRepository(self._session, self._tenant).active_count(),
            },
            today_by_kind=[
                UsageKindTotal(kind=k, records=n, quantity=q, input_tokens=i, output_tokens=o)
                for k, n, q, i, o in usage.summary_since(since)
            ],
        )


class QuotaGuardedLLM:
    """Wraps the run's LLM so *every* provider call is preceded by a persisted-budget check."""

    def __init__(
        self,
        inner: LLMService,
        *,
        session_factory: sessionmaker[Session],
        settings: Settings,
        tenant_id: uuid.UUID,
        enforce_tenant_budget: bool,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._inner = inner
        self._factory = session_factory
        self._settings = settings
        self._tenant = tenant_id
        self._enforce_tenant = enforce_tenant_budget
        self._clock = clock
        #: tokens this run has spent so far (not yet persisted as usage)
        self.spent_tokens = 0
        self.refused_calls = 0

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def structured_mode(self) -> str:
        return self._inner.structured_mode

    def list_models(self) -> list[dict[str, Any]]:
        return self._inner.list_models()

    def _check(self) -> None:
        since = day_start(self._clock())
        with self._factory() as session:
            budget = self._settings.llm_global_daily_token_budget
            if budget and global_tokens_since(session, since) + self.spent_tokens >= budget:
                self.refused_calls += 1
                raise UsageBudgetExhausted("The service-wide model budget for today is used up.")
            if not self._enforce_tenant:
                return
            org = OrganizationRepository(session, self._tenant).current()
            limit = plan_limits(self._settings, org.plan if org else "trial").get("daily_tokens", 0)
            used = UsageRecordRepository(session, self._tenant).tokens_since(since)
        if used + self.spent_tokens >= limit:
            self.refused_calls += 1
            raise UsageBudgetExhausted("Your workspace has used today's model token budget.")

    def generate_structured(self, **kwargs: Any) -> StructuredResult[Any]:
        self._check()
        result = self._inner.generate_structured(**kwargs)
        self.spent_tokens += result.usage.input_tokens + result.usage.output_tokens
        return result

    def chat_with_tools(self, **kwargs: Any) -> ToolStep:
        self._check()
        step: ToolStep = self._inner.chat_with_tools(**kwargs)  # type: ignore[attr-defined]
        self.spent_tokens += step.usage.input_tokens + step.usage.output_tokens
        return step

    def __getattr__(self, name: str) -> Any:  # fallback_provider, fallback_model, ...
        return getattr(self._inner, name)
