"""PII and secret masking for every boundary that leaves the trusted database.

One deterministic, **irreversible** redactor is used at three boundaries:

* **LLM**: every prompt (system, user and repair feedback) is masked inside the shared provider
  base class before it is sent to Groq or Gemini, so no adapter can forget to do it;
* **logs**: the structlog pipeline masks every string value and every sensitive-looking key;
* **traces / audit**: Langfuse payloads and audit-event payloads pass through the same service.

The original evidence stays in the tenant-scoped database and is referenced by internal evidence
IDs; the model is never asked to reproduce a masked value. There is no plaintext-to-token mapping
(nothing can be un-masked), by design for this MVP.

What is masked (category -> placeholder):

======================  =====================  =============================================
category                placeholder            examples
======================  =====================  =============================================
``authorization``       ``[REDACTED]``         ``Authorization: Basic dXNlcjpwYXNz``
``bearer``              ``[REDACTED]``         ``Bearer abc123def456...``
``jwt``                 ``[REDACTED]``         ``eyJhbGciOi...``
``api_key``             ``[REDACTED]``         ``gsk_...``, ``sk-...``, ``AIza...``, ``ghp_...``
``credential_field``    ``[REDACTED]``         ``access_token=...``, ``"client_secret": "..."``
``password_field``      ``[REDACTED]``         ``password: hunter2``
``opaque_blob``         ``[REDACTED]``         40+ character base64/hex-looking strings
``email``               ``[REDACTED_EMAIL]``   ``jane.doe@example.com``
``phone``               ``[REDACTED_PHONE]``   ``+1 (415) 555-0100``, ``415-555-0100``
``custom``              ``[REDACTED]``         anything matched by ``REDACTION_EXTRA_PATTERNS``
======================  =====================  =============================================

Deliberately **not** masked: error codes (``invalid_grant``, ``http_429``), integration keys,
timestamps, UUIDs/evidence IDs, version numbers and usage counters (``input_tokens``,
``output_tokens``, ``chunk_size_tokens``, ``tenant_id``).

Limits: this is pattern matching. It is a best-effort safeguard, **not** a guarantee that every
form of PII or credential is detected (names, postal addresses, free-text account numbers and
novel token formats are not recognised unless configured).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_PHONE = "[REDACTED_PHONE]"
MAX_DEPTH = 8

# Value quoting for ``key = value`` / ``"key": "value"`` forms.
_ASSIGN = r"""["']?\s*[=:]\s*["']?[^\s"',;})\]]+"""

# Ordered: the most specific patterns first so a token is counted once under its own category.
_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "authorization",
        re.compile(
            r"\bauthorization\b[\"']?\s*[=:]\s*[\"']?(?:bearer|basic|token)?\s*[^\s\"',;]+", re.I
        ),
        REDACTED,
    ),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.I), REDACTED),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"),
        REDACTED,
    ),
    (
        "api_key",
        re.compile(
            r"\b(?:gsk|sk|pk|rk|xox[baprs]|ghp|gho|ghs|glpat)[_-][A-Za-z0-9_-]{12,}"
            r"|\bAIza[A-Za-z0-9_-]{30,}"
            r"|\bAKIA[A-Z0-9]{16}\b"
        ),
        REDACTED,
    ),
    (
        "credential_field",
        re.compile(
            r"\b(?:access|refresh|id|auth|oauth|api|client|session|bearer|private)[_-]?"
            r"(?:token|key|secret)\b" + _ASSIGN,
            re.I,
        ),
        REDACTED,
    ),
    (
        # A bare ``token=...`` / ``token: ...``. The value must look like a token (8+ token
        # characters, at least one digit) so prose such as "token: expired" is left alone.
        "credential_field",
        re.compile(
            r"(?<![A-Za-z0-9_])token(?![A-Za-z0-9_])[\"']?\s*[=:]\s*[\"']?(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{8,}",
            re.I,
        ),
        REDACTED,
    ),
    (
        "password_field",
        re.compile(r"\b(?:password|passwd|pwd|passphrase|secret)\b" + _ASSIGN, re.I),
        REDACTED,
    ),
    ("opaque_blob", re.compile(r"\b[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9])"), REDACTED),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
        REDACTED_EMAIL,
    ),
    (
        "phone",
        # Only forms that cannot be mistaken for timestamps, versions, counters or IDs:
        #   +<country> followed by 8-12 digits with separators, or NANP 3-3-4 with separators.
        re.compile(
            r"(?<![\w.:/-])(?:\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)|\d{1,4})(?:[\s.-]\d{2,4}){2,4}"
            r"|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4})(?![\w-])"
        ),
        REDACTED_PHONE,
    ),
)

# Mapping keys whose value is never shown, whatever it looks like. ``token`` counts only as a
# singular trailing word so ``input_tokens`` / ``output_tokens`` / ``chunk_size_tokens`` survive.
_DEFAULT_KEY_PATTERN = (
    r"(api[_-]?key|secret|passw(or)?d|passphrase|authorization|credential|cookie|bearer"
    r"|private[_-]?key|(^|[_-])token$)"
)


@dataclass(frozen=True, slots=True)
class RedactionResult:
    text: str
    #: How many substrings were masked, per category. Counts only, never the matched values.
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redacted(self) -> bool:
        return bool(self.counts)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


class RedactionService:
    """Deterministic masking. Instances are immutable and thread-safe."""

    def __init__(
        self,
        *,
        extra_patterns: Iterable[str] = (),
        extra_sensitive_fields: Iterable[str] = (),
    ) -> None:
        custom = tuple(("custom", re.compile(p), REDACTED) for p in extra_patterns if p.strip())
        self._rules = (*_RULES, *custom)
        fields = [re.escape(f.strip()) for f in extra_sensitive_fields if f.strip()]
        key_pattern = _DEFAULT_KEY_PATTERN
        if fields:
            key_pattern = f"({key_pattern}|^({'|'.join(fields)})$)"
        self._sensitive_key = re.compile(key_pattern, re.I)

    # -- text -------------------------------------------------------------------------------
    def redact_text(self, text: str) -> RedactionResult:
        counts: dict[str, int] = {}
        out = text
        for category, pattern, placeholder in self._rules:
            out, n = pattern.subn(placeholder, out)
            if n:
                counts[category] = counts.get(category, 0) + n
        return RedactionResult(out, counts)

    def mask(self, text: str) -> str:
        return self.redact_text(text).text

    def contains_sensitive(self, text: str) -> bool:
        return self.redact_text(text).redacted

    # -- structures -------------------------------------------------------------------------
    def is_sensitive_key(self, key: object) -> bool:
        return bool(self._sensitive_key.search(str(key)))

    def redact(self, value: Any, _depth: int = 0) -> Any:
        """A masked deep copy of ``value`` (mappings, lists, tuples and strings)."""
        if _depth > MAX_DEPTH:
            return REDACTED
        if isinstance(value, str):
            return self.mask(value)
        if isinstance(value, Mapping):
            return {
                k: (REDACTED if self.is_sensitive_key(k) else self.redact(v, _depth + 1))
                for k, v in value.items()
            }
        if isinstance(value, list | tuple | set | frozenset):
            return [self.redact(v, _depth + 1) for v in value]
        return value


@lru_cache(maxsize=1)
def _default() -> RedactionService:
    return RedactionService()


_configured: RedactionService | None = None


def configure_redaction(
    *, extra_patterns: Iterable[str] = (), extra_sensitive_fields: Iterable[str] = ()
) -> RedactionService:
    """Install the process-wide redactor (called once at startup from settings)."""
    global _configured
    _configured = RedactionService(
        extra_patterns=tuple(extra_patterns), extra_sensitive_fields=tuple(extra_sensitive_fields)
    )
    return _configured


def get_redactor() -> RedactionService:
    return _configured or _default()


def reset_redaction() -> None:
    """Back to the built-in defaults (tests)."""
    global _configured
    _configured = None
