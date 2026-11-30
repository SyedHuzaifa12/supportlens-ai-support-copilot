"""Explicit, logged fallback between two LLM providers.

``FallbackLLMService(primary, fallback)`` is an :class:`~app.agents.llm_base.LLMService`: the
workflow cannot tell it from a single provider. For every request it asks the primary first and
hands over to the fallback **only** when the primary raised an error marked ``fallback_eligible``
(timeout, rate limit, outage, request too large).

What never falls back, because switching provider would hide a real problem or change meaning:

* bad/expired credentials, an unknown model, invalid requests (``LLMProviderRejected``) - the
  operator must see and fix those;
* ``InvalidAgentOutput`` - the primary already spent its repair attempts; a second model is not
  a second chance to bypass validation. (The fallback's output is validated identically.)

Each hand-over is logged (``llm_fallback_engaged``: reason class, both models; no prompt text) and
recorded in the run's diagnostics (``llm.fallback_calls``, ``fallback_reasons``, ``providers_used``)
so a reviewer can see which provider answered. The shared ``deadline`` still bounds the pair: the
fallback gets only the time the primary left.
"""

from __future__ import annotations

from typing import Any

from app.agents.llm_base import (
    LLMError,
    SemanticValidator,
    StructuredLLM,
    StructuredResult,
    T,
)
from app.core.logging import get_logger
from app.schemas.analysis import LLMUsage

log = get_logger(__name__)


def _merge(primary: LLMUsage, secondary: LLMUsage, reason: str, providers: list[str]) -> LLMUsage:
    """Combined accounting for one logical request that touched both providers."""
    return LLMUsage(
        calls=primary.calls + secondary.calls,
        input_tokens=primary.input_tokens + secondary.input_tokens,
        output_tokens=primary.output_tokens + secondary.output_tokens,
        total_latency_ms=round(primary.total_latency_ms + secondary.total_latency_ms, 2),
        repairs=primary.repairs + secondary.repairs,
        retries=primary.retries + secondary.retries,
        fallback_calls=1,
        fallback_reasons=[reason],
        providers_used=providers,
    )


class FallbackLLMService:
    def __init__(self, primary: StructuredLLM, fallback: StructuredLLM) -> None:
        self._primary = primary
        self._fallback = fallback
        # Waiting out a 429 on the primary only burns the time budget when a fallback is ready.
        primary.fail_fast_on_rate_limit = True

    # -- LLMService ---------------------------------------------------------------------------
    @property
    def model(self) -> str:
        return self._primary.model

    @property
    def structured_mode(self) -> str:
        return self._primary.structured_mode

    @property
    def provider(self) -> str:
        return self._primary.provider

    @property
    def fallback_provider(self) -> str:
        return self._fallback.provider

    @property
    def fallback_model(self) -> str:
        return self._fallback.model

    @property
    def supports_native_tools(self) -> bool:
        return bool(getattr(self._primary, "supports_native_tools", False))

    def chat_with_tools(self, **kwargs: Any) -> Any:
        """Native tool calling is served by the primary provider ONLY.

        The fallback provider is never used for the tool loop: a primary failure raises, the
        Evidence
        Agent falls back to the deterministic collection, and no tool result is sent to a second
        provider.
        (A 429 raises at once, because the primary is configured to hand rate limits over.)
        """
        return self._primary.chat_with_tools(**kwargs)

    def list_models(self) -> list[dict[str, Any]]:
        return self._primary.list_models()

    def list_fallback_models(self) -> list[dict[str, Any]]:
        return self._fallback.list_models()

    # ------------------------------------------------------------------------------------------
    def generate_structured(
        self,
        *,
        task: str,
        system: str,
        user: str,
        schema: type[T],
        validator: SemanticValidator | None = None,
        evidence_ids: list[str] | None = None,
        id_aliases: dict[str, str] | None = None,
        max_output_tokens: int | None = None,
        deadline: float | None = None,
        temperature: float | None = None,
        single_attempt: bool = False,
        allow_fallback: bool = True,
    ) -> StructuredResult[T]:
        request: dict[str, Any] = {
            "task": task,
            "system": system,
            "user": user,
            "schema": schema,
            "validator": validator,
            "evidence_ids": evidence_ids,
            "id_aliases": id_aliases,
            "max_output_tokens": max_output_tokens,
            "deadline": deadline,
            "temperature": temperature,
            "single_attempt": single_attempt,
        }
        try:
            result = self._primary.generate_structured(**request)
        except LLMError as primary_error:
            if not allow_fallback or not primary_error.fallback_eligible:
                raise  # no hand-over allowed, or not an error a fallback may take
            reason = type(primary_error).__name__
            log.warning(
                "llm_fallback_engaged",
                task=task,
                reason=reason,
                primary_provider=self._primary.provider,
                primary_model=self._primary.model,
                fallback_provider=self._fallback.provider,
                fallback_model=self._fallback.model,
            )
            return self._run_fallback(request, primary_error, reason)
        result.usage.providers_used = [self._primary.provider]
        return result

    def _run_fallback(
        self, request: dict[str, Any], primary_error: LLMError, reason: str
    ) -> StructuredResult[Any]:
        spent = primary_error.usage or LLMUsage()
        both = [self._primary.provider, self._fallback.provider]
        try:
            result: StructuredResult[Any] = self._fallback.generate_structured(**request)
        except LLMError as fallback_error:
            # Both providers failed: report the fallback's error (the last word), keep the cost
            # of both, and log that the primary's failure was what started it.
            log.error(
                "llm_fallback_failed",
                task=request["task"],
                primary_reason=reason,
                fallback_error=type(fallback_error).__name__,
                fallback_provider=self._fallback.provider,
            )
            fallback_error.usage = _merge(spent, fallback_error.usage or LLMUsage(), reason, both)
            raise
        result.usage = _merge(spent, result.usage, reason, both)
        return result
