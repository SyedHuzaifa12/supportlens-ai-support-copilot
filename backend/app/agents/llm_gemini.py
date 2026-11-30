"""Google Gemini adapter (the optional fallback provider).

Same contract as the Groq adapter: it inherits the retry/repair/deadline policy and validation
from :class:`~app.agents.llm_base.StructuredLLM` and only knows how to make one Gemini request
and how to classify Gemini's errors. The SDK's own retries are disabled (``attempts=1``) so the
shared policy stays bounded and observable.

Structured output uses ``response_mime_type="application/json"`` plus ``response_json_schema``
(the same provider schema Groq gets, evidence-ID enums included). The result is still validated
with Pydantic, so a model that ignores the schema is repaired or rejected exactly like Groq's.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.agents.llm_base import (
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderTimeout,
    LLMProviderUnavailable,
    LLMRequestTooLarge,
    StructuredLLM,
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

PROVIDER = "google"
_SCHEMA_ERROR = re.compile(r"response_?(json_)?schema|response_mime_type|json mode|schema", re.I)
_KEY_ERROR = re.compile(r"api key|api_key|credential|permission|unauthenticated", re.I)
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
_RETRY_DELAY = re.compile(r"^(\d+(?:\.\d+)?)s$")
#: Finish reasons that mean "the reply was cut off" (repairable, like Groq's ``length``).
_TRUNCATED = {"MAX_TOKENS"}


def api_error_suffix(exc: genai_errors.APIError) -> str:
    """HTTP status and Google's short status word (allowlisted characters; never the message)."""
    status = getattr(exc, "status", None)
    status = status if isinstance(status, str) and _SAFE_TOKEN.match(status) else None
    parts = [f"HTTP {exc.code}" if getattr(exc, "code", None) else "", status or ""]
    text = ", ".join(p for p in parts if p)
    return f" ({text})" if text else ""


def _retry_delay(exc: genai_errors.APIError) -> float | None:
    """Seconds from a 429's ``RetryInfo`` detail (``"retryDelay": "34s"``), else the header."""
    details = getattr(exc, "details", None)
    entries = details.get("error", {}).get("details", []) if isinstance(details, dict) else []
    for entry in entries if isinstance(entries, list) else []:
        raw = entry.get("retryDelay") if isinstance(entry, dict) else None
        match = _RETRY_DELAY.match(raw) if isinstance(raw, str) else None
        if match:
            return float(match.group(1))
    response = getattr(exc, "response", None)
    header = getattr(response, "headers", {}).get("retry-after") if response is not None else None
    try:
        return float(header) if header is not None else None
    except ValueError:
        return None


class GeminiLLMService(StructuredLLM):
    provider = PROVIDER

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        key = settings.google_api_key.get_secret_value().strip() if settings.google_api_key else ""
        if not key:
            raise LLMNotConfiguredError("GOOGLE_API_KEY is not set.")
        model = settings.llm_fallback_model.strip()
        if not model:
            raise LLMNotConfiguredError("LLM_FALLBACK_MODEL is not set.")
        super().__init__(settings, model, sleep=sleep, clock=clock)
        self._client = genai.Client(
            api_key=key,
            http_options=genai_types.HttpOptions(
                httpx_client=http_client,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
                timeout=int(settings.llm_timeout_seconds * 1000),
            ),
        )

    def list_models(self) -> list[dict[str, Any]]:
        try:
            models = list(self._client.models.list())
        except (genai_errors.APIError, httpx.HTTPError) as exc:
            raise LLMProviderUnavailable("Could not list the fallback provider's models.") from exc
        out = [
            {"id": (m.name or "").removeprefix("models/"), "context_window": m.input_token_limit}
            for m in models
            if "generateContent" in (m.supported_actions or [])
        ]
        return sorted(out, key=lambda item: str(item["id"]))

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
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        # Repair feedback arrives as further user turns; one content with several parts keeps
        # the turn structure valid for Gemini.
        parts = [genai_types.Part(text=m["content"]) for m in messages if m["role"] == "user"]
        config = genai_types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=s.llm_temperature,
            max_output_tokens=cap,
            response_mime_type="application/json",
            http_options=genai_types.HttpOptions(timeout=max(1000, int(timeout * 1000))),
        )
        if self._mode == "json_schema":
            config.response_json_schema = provider_schema

        started = self._clock()
        try:
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=[genai_types.Content(role="user", parts=parts)],
                    config=config,
                )
            except genai_errors.APIError as exc:
                self._log_provider_error(exc)
                raise
        except httpx.TimeoutException as exc:
            raise _Transient(LLMProviderTimeout("The fallback LLM provider timed out.")) from exc
        except httpx.HTTPError as exc:
            raise _Transient(
                LLMProviderUnavailable("Could not reach the fallback LLM provider.")
            ) from exc
        except genai_errors.APIError as exc:
            raise self._classify(exc) from exc

        usage.calls += 1
        usage.total_latency_ms += round((self._clock() - started) * 1000, 2)
        meta = response.usage_metadata
        if meta is not None:
            usage.input_tokens += int(meta.prompt_token_count or 0)
            # thinking tokens are billed and count against the output cap
            usage.output_tokens += int(meta.candidates_token_count or 0) + int(
                meta.thoughts_token_count or 0
            )
        if not response.candidates:
            reason = getattr(response.prompt_feedback, "block_reason", None)
            raise _Repairable(
                "the provider returned no candidates"
                + (f" (blocked: {getattr(reason, 'name', reason)})" if reason else "")
            )
        candidate = response.candidates[0]
        finish = getattr(candidate.finish_reason, "name", None) or str(candidate.finish_reason)
        text = ""
        if candidate.content is not None and candidate.content.parts:
            text = "".join(
                p.text
                for p in candidate.content.parts
                if p.text and not getattr(p, "thought", False)
            )
        return text, ("length" if finish in _TRUNCATED else finish)

    def _classify(self, exc: genai_errors.APIError) -> Exception:
        """Map a Gemini API error onto the typed errors (``_Transient`` ones are retried)."""
        code = int(getattr(exc, "code", 0) or 0)
        message = str(getattr(exc, "message", "") or "")
        suffix = api_error_suffix(exc)
        if code == 429:
            return _Transient(
                LLMProviderRateLimited(
                    f"The fallback LLM provider rate-limited the request{suffix}."
                ),
                _retry_delay(exc),
            )
        if code == 408:
            return _Transient(LLMProviderTimeout("The fallback LLM provider timed out."))
        if code >= 500:
            return _Transient(
                LLMProviderUnavailable(f"The fallback LLM provider is unavailable{suffix}.")
            )
        if code == 413:
            return LLMRequestTooLarge(
                f"The request is too large for the fallback model's token limits{suffix}."
            )
        if code in (401, 403) or (code == 400 and _KEY_ERROR.search(message)):
            return LLMProviderRejected("The fallback LLM provider rejected the credentials.")
        if code == 404:
            return LLMProviderRejected("The configured fallback model was not found.")
        if code == 400 and _SCHEMA_ERROR.search(message):
            return _ModeUnsupported()
        return LLMProviderRejected(f"The fallback LLM provider rejected the request{suffix}.")

    def _log_provider_error(self, exc: genai_errors.APIError) -> None:
        log.warning(
            "llm_provider_error",
            model_provider=PROVIDER,
            model_name=self._model,
            status_code=getattr(exc, "code", None),
            error_type=api_error_suffix(exc).strip(" ()") or None,
            detail=safe_excerpt(" ".join(str(getattr(exc, "message", "") or "").split()), 300),
        )
