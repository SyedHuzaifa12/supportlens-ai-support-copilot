"""Groq chat-completions adapter: the *only* place an SDK client is created.

Graph nodes receive a :class:`GroqLLMService` and never touch the SDK, so tests can exercise the
real SDK request/response handling against an ``httpx.MockTransport`` (the HTTP boundary) while
the application runtime always talks to the real Groq API. There is intentionally no fake or
alternative provider class: if Groq is not configured, :func:`build_llm_service` raises
:class:`~app.core.exceptions.LLMNotConfiguredError` and live analysis is refused.

Reliability contract (all bounds come from settings):

* **Transient** failures (timeout, connection error, 429, 5xx) are retried up to
  ``LLM_MAX_RETRIES`` times with capped exponential backoff, honouring ``Retry-After`` only when it
  fits in the remaining time budget. Then a typed, *retryable* error is raised.
* **Repairable** failures (truncated/invalid JSON, schema violations, semantic-validator
  rejections) get up to ``LLM_MAX_REPAIR_ATTEMPTS`` follow-ups that show the model what was wrong.
  Then :class:`InvalidAgentOutput` is raised (not retryable).
* Authentication, permission, unknown-model and other 4xx errors are never retried.
* A hard ``deadline`` (monotonic timestamp) bounds the whole call, including backoff sleeps.

Structured output: ``auto`` asks for strict JSON Schema first and, only if the model rejects that
mode, falls back to JSON Object mode with the schema spelled out in the prompt. In every mode the
response is validated with Pydantic before it is returned.

Logs carry task, model, mode, attempt, duration, token counts and error class. Prompts, ticket
text and credentials are never logged.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import groq
import httpx
from pydantic import BaseModel, ValidationError

from app.agents.json_schema import provider_json_schema, translate_evidence_ids
from app.core.config import Settings
from app.core.exceptions import ErrorCode, LLMNotConfiguredError
from app.core.logging import get_logger
from app.core.sanitize import safe_excerpt
from app.schemas.analysis import LLMUsage

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

PROVIDER = "groq"
_MAX_BACKOFF_SECONDS = 4.0
_MAX_RETRY_AFTER_SECONDS = 45.0
_MAX_FEEDBACK_CHARS = 1500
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


# --------------------------------------------------------------------------------------------
# Errors (user-safe messages; never include prompts, request bodies or credentials)
# --------------------------------------------------------------------------------------------
class LLMError(Exception):
    code: ErrorCode = ErrorCode.LLM_PROVIDER_ERROR
    retryable: bool = False

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
        #: Tokens/latency spent before the failure (set by ``generate_structured``).
        self.usage: LLMUsage | None = None


class LLMProviderTimeout(LLMError):
    code = ErrorCode.LLM_PROVIDER_TIMEOUT
    retryable = True


class LLMProviderRateLimited(LLMError):
    code = ErrorCode.LLM_PROVIDER_RATE_LIMITED
    retryable = True


class LLMProviderUnavailable(LLMError):
    """5xx or connection failure after bounded retries."""

    code = ErrorCode.LLM_PROVIDER_ERROR
    retryable = True


class LLMProviderRejected(LLMError):
    """Authentication, permission, unknown model, invalid request: retrying cannot help."""

    code = ErrorCode.LLM_PROVIDER_ERROR
    retryable = False


class InvalidAgentOutput(LLMError):
    code = ErrorCode.INVALID_AGENT_OUTPUT
    retryable = False


@dataclass(slots=True)
class StructuredResult(Generic[T]):  # noqa: UP046 - 3.11-compatible generic
    parsed: T
    usage: LLMUsage
    mode: str
    model: str
    problems_seen: list[str] = field(default_factory=list)


SemanticValidator = Callable[[Any], list[str]]


class _Transient(Exception):
    def __init__(self, error: LLMError, retry_after: float | None = None) -> None:
        super().__init__(error.message)
        self.error = error
        self.retry_after = retry_after


class _Repairable(Exception):
    pass


class _ModeUnsupported(Exception):
    pass


class GroqLLMService:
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
        self._settings = settings
        self._model = settings.llm_model.strip()
        # SDK retries are disabled: this class owns the retry policy so it can be bounded,
        # logged and tested.
        self._client = groq.Groq(api_key=key, max_retries=0, http_client=http_client)
        self._sleep = sleep
        self._clock = clock
        configured = settings.llm_structured_output_mode
        self._mode = "json_schema" if configured == "auto" else configured

    @property
    def model(self) -> str:
        return self._model

    @property
    def structured_mode(self) -> str:
        """The mode currently in effect (``auto`` may downgrade to ``json_object``)."""
        return self._mode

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
    ) -> StructuredResult[T]:
        """Call Groq and return a *validated* ``schema`` instance, or raise an :class:`LLMError`.

        ``evidence_ids`` are the values the model may cite (they become an ``enum`` in the provider
        schema). When ``id_aliases`` (alias -> canonical ID) is given, ``evidence_ids`` are the
        short aliases shown to the model and every evidence-ID field of the reply is translated
        back to canonical IDs *before* validation, so everything downstream only sees real IDs.
        ``max_output_tokens`` can only lower the configured cap (providers count the cap against
        per-minute token budgets).
        """
        s = self._settings
        usage = LLMUsage()
        provider_schema = provider_json_schema(schema, evidence_ids=evidence_ids)
        messages: list[dict[str, str]] = []
        transient_failures = 0
        repairs = 0
        mode_switched = False
        problems_seen: list[str] = []

        def build_messages() -> list[dict[str, str]]:
            sys_text = system
            if self._mode == "json_object":
                sys_text += (
                    "\n\nRespond with ONE JSON object and nothing else. It must conform to this "
                    "JSON Schema:\n" + json.dumps(provider_schema, separators=(",", ":"))
                )
            return [{"role": "system", "content": sys_text}, *messages]

        messages.append({"role": "user", "content": user})

        try:
            while True:
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    raise LLMProviderTimeout("The analysis time budget was exhausted.")
                timeout = float(s.llm_timeout_seconds)
                if remaining is not None:
                    timeout = max(1.0, min(timeout, remaining))

                started = self._clock()
                status = "ok"
                try:
                    content, finish_reason = self._call(
                        build_messages(), provider_schema, timeout, usage, max_output_tokens
                    )
                    parsed = self._parse(content, finish_reason, schema, id_aliases)
                    if validator is not None:
                        problems = validator(parsed)
                        if problems:
                            raise _Repairable("; ".join(problems))
                    self._log(task, status, started, usage, transient_failures, repairs)
                    usage.retries, usage.repairs = transient_failures, repairs
                    return StructuredResult(parsed, usage, self._mode, self._model, problems_seen)

                except _Transient as exc:
                    status = type(exc.error).__name__
                    self._log(task, status, started, usage, transient_failures, repairs)
                    if transient_failures >= s.llm_max_retries:
                        usage.retries, usage.repairs = transient_failures, repairs
                        raise exc.error from None
                    transient_failures += 1
                    self._backoff(transient_failures, exc.retry_after, deadline)

                except _Repairable as exc:
                    status = "invalid_output"
                    problem = str(exc)[:_MAX_FEEDBACK_CHARS]
                    problems_seen.append(problem)
                    # field paths / rule messages only (values are never echoed); masked anyway
                    log.warning(
                        "llm_output_rejected",
                        task=task,
                        model_name=self._model,
                        problem=safe_excerpt(problem, 300),
                    )
                    self._log(task, status, started, usage, transient_failures, repairs)
                    if repairs >= s.llm_max_repair_attempts:
                        usage.retries, usage.repairs = transient_failures, repairs
                        raise InvalidAgentOutput(
                            "The model did not return valid structured output "
                            f"after {repairs + 1} attempt(s)."
                        ) from None
                    repairs += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous reply was rejected: "
                                f"{problem}\n"
                                "Return corrected JSON only, following the schema exactly."
                            ),
                        }
                    )

                except _ModeUnsupported:
                    if mode_switched or s.llm_structured_output_mode != "auto":
                        raise LLMProviderRejected(
                            f"The model does not support {self._mode} structured output."
                        ) from None
                    mode_switched = True
                    log.warning(
                        "structured_output_fallback", task=task, model=self._model, to="json_object"
                    )
                    self._mode = "json_object"
        except LLMError as exc:
            exc.usage = usage  # tokens/latency spent before the failure still count
            raise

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
        try:
            try:
                response = self._client.chat.completions.create(**kwargs)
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
            if "json_validate_failed" in text or "failed to generate json" in text.lower():
                raise _Repairable(
                    f"the provider rejected the generated JSON ({_validation_detail(text)})"
                ) from exc
            if _STRUCTURED_MODE_ERROR.search(text):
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
                raise LLMProviderRejected(
                    "The request is too large for the model's token limits"
                    f"{provider_error_suffix(exc)}."
                ) from exc
            raise LLMProviderRejected(
                f"The LLM provider rejected the request{provider_error_suffix(exc)}."
            ) from exc

        usage.calls += 1
        usage.total_latency_ms += round((self._clock() - started) * 1000, 2)
        if response.usage is not None:
            usage.input_tokens += int(response.usage.prompt_tokens or 0)
            usage.output_tokens += int(response.usage.completion_tokens or 0)
        if not response.choices:
            raise _Repairable("the provider returned no choices")
        choice = response.choices[0]
        return (choice.message.content or ""), choice.finish_reason

    @staticmethod
    def _parse(
        content: str,
        finish_reason: str | None,
        schema: type[T],
        id_aliases: dict[str, str] | None = None,
    ) -> T:
        if finish_reason == "length":
            raise _Repairable("the output was cut off; answer more concisely")
        if not content.strip():
            raise _Repairable("the reply was empty")
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise _Repairable(f"the reply was not valid JSON ({exc.msg})") from exc
        if id_aliases:
            data = translate_evidence_ids(data, id_aliases)
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            # Field paths and messages only: never echo submitted values back into a prompt.
            details = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:8]
            )
            raise _Repairable(f"schema validation failed: {details}") from exc

    # ----------------------------------------------------------------------------------------
    def _remaining(self, deadline: float | None) -> float | None:
        return None if deadline is None else deadline - self._clock()

    @staticmethod
    def _retry_after(exc: groq.RateLimitError) -> float | None:
        raw = exc.response.headers.get("retry-after") if exc.response is not None else None
        try:
            return float(raw) if raw is not None else None
        except ValueError:
            return None

    def _backoff(self, attempt: int, retry_after: float | None, deadline: float | None) -> None:
        delay = min(_MAX_BACKOFF_SECONDS, 0.5 * (2 ** (attempt - 1)))
        if retry_after is not None:
            delay = max(delay, min(retry_after, _MAX_RETRY_AFTER_SECONDS))
        remaining = self._remaining(deadline)
        if remaining is not None and delay >= remaining:
            raise LLMProviderTimeout("The analysis time budget was exhausted while waiting.")
        self._sleep(delay)

    def _log_provider_error(self, exc: groq.APIStatusError) -> None:
        """Operator diagnostics: status, short code/type and the provider's message with any
        organisation id removed. The message is for server logs only; it is never returned to
        API clients and never persisted."""
        status, code, kind = provider_error_facts(exc)
        message = str(getattr(exc, "message", "") or "")
        log.warning(
            "llm_provider_error",
            model_name=self._model,
            status_code=status,
            error_code=code,
            error_type=kind,
            detail=_ORG_ID.sub("org_...", " ".join(message.split()))[:300],
        )

    def _log(
        self,
        task: str,
        status: str,
        started: float,
        usage: LLMUsage,
        retries: int,
        repairs: int,
    ) -> None:
        log.info(
            "llm_call",
            task=task,
            model_provider=PROVIDER,
            model_name=self._model,
            structured_mode=self._mode,
            status=status,
            duration_ms=round((self._clock() - started) * 1000, 2),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            retries=retries,
            repairs=repairs,
        )


def build_llm_service(
    settings: Settings, *, http_client: httpx.Client | None = None
) -> GroqLLMService:
    """The single factory for the runtime LLM client.

    Raises :class:`LLMNotConfiguredError` when the Groq key or model is missing. ``http_client``
    exists for the *test boundary only* (an ``httpx.MockTransport`` client); production code
    never passes it.
    """
    if settings.llm_provider != "groq":  # defence in depth: Settings already rejects others
        raise LLMNotConfiguredError(f"unsupported provider {settings.llm_provider!r}")
    return GroqLLMService(settings, http_client=http_client)
