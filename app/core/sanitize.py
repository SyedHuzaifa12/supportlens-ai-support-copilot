"""Minimal, deterministic text safety for evidence excerpts and prompts (Day 3).

This is **not** the Day 4 PII/secret masking framework. It exists so that nothing that looks like
a credential can leave the database inside an evidence excerpt or a prompt: bearer/OAuth/JWT/API
tokens, ``key=value`` secrets and long opaque blobs are replaced with ``[REDACTED]`` and e-mail
addresses with ``[REDACTED_EMAIL]``. It never touches ordinary diagnostic vocabulary such as
``invalid_grant``, ``http_429`` or ISO/locale dates.
"""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"

_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.I),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"),  # JWT
    re.compile(r"\b(?:gsk|sk|pk|rk|xox[baprs])[_-][A-Za-z0-9_-]{12,}"),  # provider API keys
    re.compile(
        r"\b(?:access|refresh|id|auth|api|client)[_-]?(?:token|key|secret)\b\s*[=:]\s*\S+", re.I
    ),
    re.compile(r"\b(?:password|passwd|pwd|secret)\b\s*[=:]\s*\S+", re.I),
    re.compile(r"\b[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9])"),  # long opaque blob
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_WHITESPACE = re.compile(r"\s+")


def mask_secrets(text: str) -> str:
    """Replace credential-looking substrings and e-mail addresses."""
    out = text
    for pattern in _PATTERNS:
        out = pattern.sub(REDACTED, out)
    return _EMAIL.sub(REDACTED_EMAIL, out)


def bounded(text: str | None, limit: int) -> str:
    """Collapse whitespace and truncate to ``limit`` characters (ellipsis included)."""
    if not text:
        return ""
    collapsed = _WHITESPACE.sub(" ", text).strip()
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 1)].rstrip() + "…"


def safe_excerpt(text: str | None, limit: int = 300) -> str:
    """Masked first, then bounded, so a secret cut in half by truncation cannot slip through."""
    return bounded(mask_secrets(text or ""), limit)


def contains_secret_pattern(text: str) -> bool:
    return mask_secrets(text) != text
