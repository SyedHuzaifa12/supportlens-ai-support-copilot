"""LLM adapters' public surface: the Groq adapter (primary) and the factory for the runtime client.

Graph nodes receive an :class:`~app.agents.llm_base.LLMService` and never touch an SDK, so tests can
exercise the real SDK request/response handling against an ``httpx.MockTransport`` (the HTTP
boundary) while the application runtime always talks to the real provider APIs. There is
intentionally no fake provider class: if the primary provider is not configured,
:func:`build_llm_service` raises :class:`~app.core.exceptions.LLMNotConfiguredError` and live
analysis is refused.

Groq is the primary provider. Google Gemini can be configured as an explicit **fallback**
(``LLM_FALLBACK_PROVIDER=google``): it takes over a request only when the primary could not serve
it (timeout, rate limit, outage, request too large) and never for bad credentials or invalid
output. See :mod:`app.agents.llm_fallback`.

The retry/repair/deadline policy is shared by every provider (:mod:`app.agents.llm_base`); this
module only knows how to make one Groq request and how to classify Groq's errors.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import groq
import httpx

from app.agents.llm_base import (
    InvalidAgentOutput,
    LLMError,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderTimeout,
    LLMProviderUnavailable,
    LLMRequestTooLarge,
    LLMService,
    SemanticValidator,
    StructuredLLM,
    StructuredResult,
    ToolCallRequest,
    ToolStep,
    _ModeUnsupported,
    _Repairable,
    _Transient,
)
from app.core.config import Settings
from app.core.exceptions import LLMNotConfiguredError
from app.core.logging import get_logger
from app.core.sanitize import safe_excerpt
from app.schemas.analysis import LLMUsage

log = get_logger(__name__)

__all__ = [
    "PROVIDER",
    "GroqLLMService",
    "InvalidAgentOutput",
    "LLMError",
    "LLMProviderRateLimited",
    "LLMProviderRejected",
    "LLMProviderTimeout",
    "LLMProviderUnavailable",
    "LLMRequestTooLarge",
    "LLMService",
    "SemanticValidator",
    "StructuredResult",
    "build_groq_service",
    "build_llm_service",
    "provider_error_facts",
    "provider_error_suffix",
]

PROVIDER = "groq"
_STRUCTURED_MODE_ERROR = re.compile(r"json_schema|response[_ ]format|structured|schema", re.I)
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
_ORG_ID = re.compile(r"org_[A-Za-z0-9]+")
_VALIDATION_DETAIL = re.compile(r"Error: (.+?)(?:['\"],\s*['\"]type['\"]|$)", re.S)


def _validation_detail(text: str) -> str:
    """The provider's own schema-violation message (JSON-pointer paths and rule names such as
    ``maxItems: got 15, want 12``), which tells the model exactly what to fix. The generated
    content itself is not part of this message; it is masked and truncated anyway."""
    match = _VALIDATION_DETAIL.search(text)
    return safe_excerpt(match.group(1) if match else "it did not match the schema", 300)


def provider_error_facts(exc: groq.APIStatusError) -> tuple[int | None, str | None, str | None]:
    """HTTP status plus the provider's short error ``code`` / ``type`` (allowlisted characters
    only, so it is safe to show to operators; the free-text message is never exposed)."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else {}
    code = err.get("code") if isinstance(err, dict) else None
    kind = err.get("type") if isinstance(err, dict) else None

    def safe(value: object) -> str | None:
        return value if isinstance(value, str) and _SAFE_TOKEN.match(value) else None

    return status, safe(code), safe(kind)


def provider_error_suffix(exc: groq.APIStatusError) -> str:
    status, code, kind = provider_error_facts(exc)
    parts = [f"HTTP {status}" if status else "", code or "", kind if kind and kind != code else ""]
    text = ", ".join(p for p in parts if p)
    return f" ({text})" if text else ""


class GroqLLMService(StructuredLLM):
    provider = PROVIDER
    supports_native_tools = True

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        key = settings.groq_api_key.get_secret_value().strip() if settings.groq_api_key else ""
        if not key:
            raise LLMNotConfiguredError("GROQ_API_KEY is not set.")
        if not settings.llm_model.strip():
            raise LLMNotConfiguredError("LLM_MODEL is not set.")
        super().__init__(settings, settings.llm_model.strip(), sleep=sleep, clock=clock)
        # SDK retries are disabled: the shared base class owns the retry policy so it can be
        # bounded, logged and tested.
        self._client = groq.Groq(api_key=key, max_retries=0, http_client=http_client)

    def list_models(self) -> list[dict[str, Any]]:
        """Models visible to the configured key (for the smoke command and diagnostics)."""
        try:
            data = self._client.models.list().data
        except groq.GroqError as exc:
            raise LLMProviderUnavailable("Could not list the provider's models.") from exc
        return [
            {"id": m.id, "context_window": getattr(m, "context_window", None)}
            for m in sorted(data, key=lambda item: item.id)
        ]

    # ----------------------------------------------------------------------------------------
    def _call(
        self,
        messages: list[dict[str, str]],
        provider_schema: dict[str, Any],
        timeout: float,
        usage: LLMUsage,
        max_output_tokens: int | None = None,
    ) -> tuple[str, str | None]:
        s = self._settings
        cap = min(s.llm_max_output_tokens, max_output_tokens or s.llm_max_output_tokens)
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": s.llm_temperature,
            "max_completion_tokens": cap,
            "timeout": timeout,
        }
        if s.llm_reasoning_effort:
            kwargs["reasoning_effort"] = s.llm_reasoning_effort
        if self._mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "analysis_output",
                    "strict": True,
                    "schema": provider_schema,
                },
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}

        started = self._clock()
        with self._provider_errors(structured=True):
            response = self._client.chat.completions.create(**kwargs)

        usage.calls += 1
        usage.total_latency_ms += round((self._clock() - started) * 1000, 2)
        if response.usage is not None:
            usage.input_tokens += int(response.usage.prompt_tokens or 0)
            usage.output_tokens += int(response.usage.completion_tokens or 0)
        if not response.choices:
            raise _Repairable("the provider returned no choices")
        choice = response.choices[0]
        return (choice.message.content or ""), choice.finish_reason

    @contextmanager
    def _provider_errors(self, *, structured: bool) -> Iterator[None]:
        """Map Groq SDK errors onto the typed errors, for both request paths.

        ``structured=False`` (the tool path) has no repair and no JSON-mode downgrade: a 400 there
        is a
        plain rejection.
        """
        try:
            try:
                yield
            except groq.APIStatusError as exc:
                self._log_provider_error(exc)
                raise
        except groq.APITimeoutError as exc:
            raise _Transient(LLMProviderTimeout("The LLM provider timed out.")) from exc
        except groq.APIConnectionError as exc:
            raise _Transient(LLMProviderUnavailable("Could not reach the LLM provider.")) from exc
        except groq.RateLimitError as exc:
            raise _Transient(
                LLMProviderRateLimited(
                    f"The LLM provider rate-limited the request{provider_error_suffix(exc)}."
                ),
                self._retry_after(exc),
            ) from exc
        except groq.InternalServerError as exc:
            raise _Transient(
                LLMProviderUnavailable(
                    f"The LLM provider had an internal error{provider_error_suffix(exc)}."
                )
            ) from exc
        except groq.BadRequestError as exc:
            text = str(getattr(exc, "message", "") or exc)
            if structured and (
                "json_validate_failed" in text or "failed to generate json" in text.lower()
            ):
                raise _Repairable(
                    f"the provider rejected the generated JSON ({_validation_detail(text)})"
                ) from exc
            if structured and _STRUCTURED_MODE_ERROR.search(text):
                raise _ModeUnsupported() from exc
            raise LLMProviderRejected(
                f"The LLM provider rejected the request{provider_error_suffix(exc)}."
            ) from exc
        except groq.AuthenticationError as exc:
            raise LLMProviderRejected(
                "The LLM provider rejected the configured credentials."
            ) from exc
        except groq.PermissionDeniedError as exc:
            raise LLMProviderRejected("The configured key may not use this model.") from exc
        except groq.NotFoundError as exc:
            raise LLMProviderRejected("The configured model was not found.") from exc
        except groq.APIStatusError as exc:
            if exc.status_code >= 500:
                raise _Transient(
                    LLMProviderUnavailable(
                        f"The LLM provider is unavailable{provider_error_suffix(exc)}."
                    )
                ) from exc
            if exc.status_code == 413:
                raise LLMRequestTooLarge(
                    "The request is too large for the model's token limits"
                    f"{provider_error_suffix(exc)}."
                ) from exc
            raise LLMProviderRejected(
                f"The LLM provider rejected the request{provider_error_suffix(exc)}."
            ) from exc

    def _chat_tools_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float,
        usage: LLMUsage,
        max_output_tokens: int | None = None,
    ) -> ToolStep:
        """One native function-calling request: ``tools`` + ``tool_choice="auto"``, never a
        ``response_format`` (the provider rejects the combination, verified live), sequential
        calls."""
        s = self._settings
        cap = min(s.llm_max_output_tokens, max_output_tokens or s.llm_max_output_tokens)
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": s.llm_temperature,
            "max_completion_tokens": cap,
            "timeout": timeout,
        }
        if s.llm_reasoning_effort:
            kwargs["reasoning_effort"] = s.llm_reasoning_effort
        started = self._clock()
        with self._provider_errors(structured=False):
            response = self._client.chat.completions.create(**kwargs)
        usage.calls += 1
        usage.total_latency_ms += round((self._clock() - started) * 1000, 2)
        if response.usage is not None:
            usage.input_tokens += int(response.usage.prompt_tokens or 0)
            usage.output_tokens += int(response.usage.completion_tokens or 0)
        if not response.choices:
            raise InvalidAgentOutput("The provider returned no choices.")
        choice = response.choices[0]
        message = choice.message
        calls = [
            ToolCallRequest(
                id=str(c.id),
                name=str(c.function.name),
                arguments_json=str(c.function.arguments or ""),
            )
            for c in (message.tool_calls or [])
        ]
        return ToolStep(
            content=message.content,
            tool_calls=calls,
            finish_reason=choice.finish_reason,
            usage=usage,
            model=self._model,
            provider=self.provider,
            reasoning_present=bool(getattr(message, "reasoning", None)),
        )

    @staticmethod
    def _retry_after(exc: groq.RateLimitError) -> float | None:
        raw = exc.response.headers.get("retry-after") if exc.response is not None else None
        try:
            return float(raw) if raw is not None else None
        except ValueError:
            return None

    def _log_provider_error(self, exc: groq.APIStatusError) -> None:
        """Operator diagnostics: status, short code/type and the provider's message with any
        organisation id removed. The message is for server logs only; it is never returned to
        API clients and never persisted."""
        status, code, kind = provider_error_facts(exc)
        message = str(getattr(exc, "message", "") or "")
        log.warning(
            "llm_provider_error",
            model_provider=PROVIDER,
            model_name=self._model,
            status_code=status,
            error_code=code,
            error_type=kind,
            detail=_ORG_ID.sub("org_...", " ".join(message.split()))[:300],
        )


def build_groq_service(
    settings: Settings, *, http_client: httpx.Client | None = None
) -> GroqLLMService:
    """The primary (Groq) client alone, without any fallback."""
    if settings.llm_provider != "groq":  # defence in depth: Settings already rejects others
        raise LLMNotConfiguredError(f"unsupported provider {settings.llm_provider!r}")
    return GroqLLMService(settings, http_client=http_client)


def build_llm_service(
    settings: Settings,
    *,
    http_client: httpx.Client | None = None,
    fallback_http_client: httpx.Client | None = None,
) -> LLMService:
    """The single factory for the runtime LLM client.

    Returns the Groq client, wrapped with the Gemini fallback when ``LLM_FALLBACK_PROVIDER`` is
    set. Raises :class:`LLMNotConfiguredError` when the primary key/model is missing or the
    configured fallback is incomplete (a half-configured fallback must not silently disappear).
    The ``*http_client`` arguments exist for the *test boundary only* (``httpx.MockTransport``
    clients); production code never passes them.
    """
    primary = build_groq_service(settings, http_client=http_client)
    if not settings.llm_fallback_provider:
        return primary
    from app.agents.llm_fallback import FallbackLLMService
    from app.agents.llm_gemini import GeminiLLMService

    fallback = GeminiLLMService(settings, http_client=fallback_http_client)
    return FallbackLLMService(primary, fallback)
