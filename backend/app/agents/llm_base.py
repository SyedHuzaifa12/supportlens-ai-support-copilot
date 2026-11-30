"""Provider-independent core of the structured-output LLM adapters.

Both adapters (Groq, and the optional Gemini fallback) share this class, so they behave
identically: the same retry/repair/deadline policy, the same alias translation, the same
validation, the same logging. A subclass only implements how one request is made
(:meth:`StructuredLLM._call`) and how its provider's errors map onto the typed errors below.

Reliability contract (all bounds come from settings):

* **Transient** failures (timeout, connection error, 429, 5xx) are retried up to
  ``LLM_MAX_RETRIES`` times with capped exponential backoff, honouring ``Retry-After`` (capped at
  ``MAX_RETRY_AFTER_SECONDS``) only when it fits in the remaining time budget. Then a typed,
  *retryable* error is raised. (When a fallback provider is configured, a 429 on the primary is
  handed over immediately instead.)
* **Repairable** failures (truncated/invalid JSON, schema violations, semantic-validator
  rejections) get up to ``LLM_MAX_REPAIR_ATTEMPTS`` follow-ups that show the model what was wrong.
  Then :class:`InvalidAgentOutput` is raised (not retryable, never a reason to switch provider).
* Authentication, permission, unknown-model and other 4xx errors are never retried.
* A hard ``deadline`` (monotonic timestamp) bounds the whole call, including backoff sleeps.

Logs carry task, provider, model, mode, attempt, duration, token counts and error class. Prompts,
ticket text and credentials are never logged.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from app.agents.json_schema import provider_json_schema, translate_evidence_ids
from app.core.config import Settings
from app.core.exceptions import ErrorCode
from app.core.logging import get_logger
from app.core.sanitize import safe_excerpt
from app.observability.tracing import record_generation
from app.safety.redaction import get_redactor
from app.schemas.analysis import LLMUsage

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

MAX_BACKOFF_SECONDS = 4.0
#: Longest ``Retry-After`` that is waited for (longer values are capped to this).
MAX_RETRY_AFTER_SECONDS = 45.0
MAX_FEEDBACK_CHARS = 1500


# --------------------------------------------------------------------------------------------
# Errors (user-safe messages; never include prompts, request bodies or credentials)
# --------------------------------------------------------------------------------------------
class LLMError(Exception):
    code: ErrorCode = ErrorCode.LLM_PROVIDER_ERROR
    retryable: bool = False
    #: True only for "the provider could not serve this request right now" failures. These are the
    #: only errors a configured fallback provider may take over. Bad credentials, invalid model
    #: output and policy failures are never eligible: they must stay visible.
    fallback_eligible: bool = False

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
        #: Tokens/latency spent before the failure (set by ``generate_structured``).
        self.usage: LLMUsage | None = None


class LLMProviderTimeout(LLMError):
    code = ErrorCode.LLM_PROVIDER_TIMEOUT
    retryable = True
    fallback_eligible = True


class LLMProviderRateLimited(LLMError):
    code = ErrorCode.LLM_PROVIDER_RATE_LIMITED
    retryable = True
    fallback_eligible = True


class LLMProviderUnavailable(LLMError):
    """5xx or connection failure after bounded retries."""

    code = ErrorCode.LLM_PROVIDER_ERROR
    retryable = True
    fallback_eligible = True


class LLMProviderRejected(LLMError):
    """Authentication, permission, unknown model, invalid request: retrying cannot help."""

    code = ErrorCode.LLM_PROVIDER_ERROR
    retryable = False


class LLMRequestTooLarge(LLMProviderRejected):
    """The request exceeds this provider/tier's token limits (HTTP 413). Retrying the same
    request cannot help, but another provider may accept it."""

    fallback_eligible = True


class InvalidAgentOutput(LLMError):
    code = ErrorCode.INVALID_AGENT_OUTPUT
    retryable = False


@dataclass(slots=True)
class StructuredResult(Generic[T]):  # noqa: UP046 - 3.11-compatible generic
    parsed: T
    usage: LLMUsage
    mode: str
    model: str
    provider: str = "groq"
    problems_seen: list[str] = field(default_factory=list)


SemanticValidator = Callable[[Any], list[str]]


@dataclass(slots=True)
class ToolCallRequest:
    """One function call the model asked for. Nothing here is trusted: the executor validates it."""

    id: str
    name: str
    arguments_json: str


@dataclass(slots=True)
class ToolStep:
    """One model request/response of a native function-calling conversation."""

    content: str | None  # the model's own text: informational only, never used as evidence
    tool_calls: list[ToolCallRequest]
    finish_reason: str | None
    usage: LLMUsage
    model: str
    provider: str
    mode: str = "native_groq_function_calling"
    reasoning_present: bool = False  # only the fact is kept, never the text


class LLMService(Protocol):
    """What the workflow needs from an LLM client (a single provider or a fallback wrapper)."""

    @property
    def model(self) -> str: ...

    @property
    def structured_mode(self) -> str: ...

    def list_models(self) -> list[dict[str, Any]]: ...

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
    ) -> StructuredResult[T]: ...


class _Transient(Exception):
    def __init__(self, error: LLMError, retry_after: float | None = None) -> None:
        super().__init__(error.message)
        self.error = error
        self.retry_after = retry_after


class _Repairable(Exception):
    pass


class _ModeUnsupported(Exception):
    pass


class StructuredLLM:
    """Base class: subclasses set ``provider`` and implement ``_call`` and ``list_models``."""

    provider = "unset"
    #: Set by the fallback wrapper on its primary: a 429 is handed over without waiting.
    fail_fast_on_rate_limit = False
    #: True only for an adapter that implements native function calling (Groq). Gemini does not, by
    #: design: the Evidence Agent's tool loop never runs on, or hands over to, a second provider.
    supports_native_tools = False

    def __init__(
        self,
        settings: Settings,
        model: str,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._model = model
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

    # -- to be provided by the provider adapter ----------------------------------------------
    def list_models(self) -> list[dict[str, Any]]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _call(
        self,
        messages: list[dict[str, str]],
        provider_schema: dict[str, Any],
        timeout: float,
        usage: LLMUsage,
        max_output_tokens: int | None = None,
    ) -> tuple[str, str | None]:  # pragma: no cover - abstract
        raise NotImplementedError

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
        single_attempt: bool = False,
        allow_fallback: bool = True,
    ) -> StructuredResult[T]:
        """Return a *validated* ``schema`` instance, or raise an :class:`LLMError`.

        ``evidence_ids`` are the values the model may cite (they become an ``enum`` in the provider
        schema). When ``id_aliases`` (alias -> canonical ID) is given, ``evidence_ids`` are the
        short aliases shown to the model and every evidence-ID field of the reply is translated
        back to canonical IDs *before* validation, so everything downstream only sees real IDs.
        ``max_output_tokens`` can only lower the configured cap (providers count the cap against
        per-minute token budgets).

        ``single_attempt=True`` makes the call exactly one provider request: no transient retry
        (so no back-off sleep and no re-send after HTTP 429), no repair round, and no switch of
        structured-output mode. A caller that must account for every request (the Supervisor)
        uses it; the default keeps the configured retries and repairs.

        ``allow_fallback=False`` forbids handing this one call to a second provider. A single
        provider has nothing to hand over to, so it ignores the flag; the fallback wrapper
        honours it. The Supervisor, the Critic and the revision use it: a failed decision
        falls back to deterministic code, never to another provider.
        """
        s = self._settings
        max_retries = 0 if single_attempt else s.llm_max_retries
        max_repairs = 0 if single_attempt else s.llm_max_repair_attempts
        usage = LLMUsage()
        # Boundary rule: nothing leaves this process unmasked. Every adapter goes through here, so
        # a new provider cannot forget it. Only category counts are logged, never the values.
        redactor = get_redactor()
        masked_system = redactor.redact_text(system)
        masked_user = redactor.redact_text(user)
        system, user = masked_system.text, masked_user.text
        masked_counts: dict[str, int] = {}
        for result in (masked_system, masked_user):
            for category, n in result.counts.items():
                masked_counts[category] = masked_counts.get(category, 0) + n
        if masked_counts:
            log.info(
                "llm_prompt_redacted",
                task=task,
                model_provider=self.provider,
                redactions=masked_counts,
            )
        provider_schema = provider_json_schema(schema, evidence_ids=evidence_ids)
        call_started = self._clock()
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
                    self._trace(task, "ok", call_started, usage)
                    return StructuredResult(
                        parsed, usage, self._mode, self._model, self.provider, problems_seen
                    )

                except _Transient as exc:
                    status = type(exc.error).__name__
                    self._log(task, status, started, usage, transient_failures, repairs)
                    # With a fallback configured, waiting out a rate limit on the primary is
                    # pointless: hand over immediately instead of burning the time budget.
                    hand_over = self.fail_fast_on_rate_limit and isinstance(
                        exc.error, LLMProviderRateLimited
                    )
                    if transient_failures >= max_retries or hand_over:
                        usage.retries, usage.repairs = transient_failures, repairs
                        raise exc.error from None
                    transient_failures += 1
                    self._backoff(transient_failures, exc.retry_after, deadline)

                except _Repairable as exc:
                    status = "invalid_output"
                    problem = redactor.mask(str(exc)[:MAX_FEEDBACK_CHARS])
                    problems_seen.append(problem)
                    # field paths / rule messages only (values are never echoed); masked anyway
                    log.warning(
                        "llm_output_rejected",
                        task=task,
                        model_provider=self.provider,
                        model_name=self._model,
                        problem=safe_excerpt(problem, 300),
                    )
                    self._log(task, status, started, usage, transient_failures, repairs)
                    if repairs >= max_repairs:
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
                    if single_attempt or mode_switched or s.llm_structured_output_mode != "auto":
                        raise LLMProviderRejected(
                            f"The model does not support {self._mode} structured output."
                        ) from None
                    mode_switched = True
                    log.warning(
                        "structured_output_fallback",
                        task=task,
                        model_provider=self.provider,
                        model=self._model,
                        to="json_object",
                    )
                    self._mode = "json_object"
        except LLMError as exc:
            exc.usage = usage  # tokens/latency spent before the failure still count
            self._trace(task, type(exc).__name__, call_started, usage)
            raise

    # ----------------------------------------------------------------------------------------
    # native function calling (a separate path from structured output; the two are never combined)
    # ----------------------------------------------------------------------------------------
    def _chat_tools_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float,
        usage: LLMUsage,
        max_output_tokens: int | None = None,
    ) -> ToolStep:  # pragma: no cover - abstract
        raise NotImplementedError

    def chat_with_tools(
        self,
        *,
        task: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        deadline: float | None = None,
        max_output_tokens: int | None = None,
    ) -> ToolStep:
        """One request of a function-calling conversation, with the shared retry/deadline policy.

        Transient failures are retried with the same bounded backoff as structured calls. There is
        no
        repair loop: a malformed *tool call* is the executor's business, not a reason to ask again.
        Every outbound string is masked first (the boundary rule that holds for every adapter).
        """
        if not self.supports_native_tools:
            raise LLMProviderRejected("This provider does not support native tool calling.")
        s = self._settings
        usage = LLMUsage()
        redactor = get_redactor()
        masked: list[dict[str, Any]] = []
        for message in messages:
            copy = dict(message)
            if isinstance(copy.get("content"), str):
                copy["content"] = redactor.redact_text(copy["content"]).text
            masked.append(copy)
        call_started = self._clock()
        transient_failures = 0
        try:
            while True:
                remaining = self._remaining(deadline)
                if remaining is not None and remaining <= 0:
                    raise LLMProviderTimeout("The analysis time budget was exhausted.")
                timeout = float(s.llm_timeout_seconds)
                if remaining is not None:
                    timeout = max(1.0, min(timeout, remaining))
                started = self._clock()
                try:
                    step = self._chat_tools_call(masked, tools, timeout, usage, max_output_tokens)
                    usage.retries = transient_failures
                    self._log(task, "ok", started, usage, transient_failures, 0)
                    self._trace(task, "ok", call_started, usage)
                    step.usage = usage
                    return step
                except _Transient as exc:
                    self._log(task, type(exc.error).__name__, started, usage, transient_failures, 0)
                    hand_over = self.fail_fast_on_rate_limit and isinstance(
                        exc.error, LLMProviderRateLimited
                    )
                    if transient_failures >= s.llm_max_retries or hand_over:
                        usage.retries = transient_failures
                        raise exc.error from None
                    transient_failures += 1
                    self._backoff(transient_failures, exc.retry_after, deadline)
        except LLMError as exc:
            exc.usage = usage
            self._trace(task, type(exc).__name__, call_started, usage)
            raise

    # ----------------------------------------------------------------------------------------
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

    def _trace(self, task: str, status: str, started: float, usage: LLMUsage) -> None:
        """One observation per logical request (no prompt, no output text)."""
        record_generation(
            task=task,
            model_provider=self.provider,
            model_name=self._model,
            structured_mode=self._mode,
            status=status,
            duration_ms=round((self._clock() - started) * 1000, 2),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            retries=usage.retries,
            repairs=usage.repairs,
        )

    def _remaining(self, deadline: float | None) -> float | None:
        return None if deadline is None else deadline - self._clock()

    def _backoff(self, attempt: int, retry_after: float | None, deadline: float | None) -> None:
        delay = min(MAX_BACKOFF_SECONDS, 0.5 * (2 ** (attempt - 1)))
        if retry_after is not None:
            delay = max(delay, min(retry_after, MAX_RETRY_AFTER_SECONDS))
        remaining = self._remaining(deadline)
        if remaining is not None and delay >= remaining:
            raise LLMProviderTimeout("The analysis time budget was exhausted while waiting.")
        self._sleep(delay)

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
            model_provider=self.provider,
            model_name=self._model,
            structured_mode=self._mode,
            status=status,
            duration_ms=round((self._clock() - started) * 1000, 2),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            retries=retries,
            repairs=repairs,
        )
