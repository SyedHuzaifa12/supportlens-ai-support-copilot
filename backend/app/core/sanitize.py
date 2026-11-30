"""Text safety helpers for evidence excerpts and prompts.

Masking is delegated to :mod:`app.safety.redaction` (the Day 4 service), so excerpts, prompts,
logs and traces all use one set of rules: credentials and e-mail addresses become ``[REDACTED]`` /
``[REDACTED_EMAIL]``, unambiguous phone numbers ``[REDACTED_PHONE]``. Ordinary diagnostic
vocabulary such as ``invalid_grant``, ``http_429`` or ISO/locale dates is never touched.
"""

from __future__ import annotations

import re

from app.safety.redaction import REDACTED, REDACTED_EMAIL, get_redactor

__all__ = [
    "REDACTED",
    "REDACTED_EMAIL",
    "bounded",
    "contains_secret_pattern",
    "mask_secrets",
    "safe_excerpt",
]

_WHITESPACE = re.compile(r"\s+")


def mask_secrets(text: str) -> str:
    """Replace credential-looking substrings, e-mail addresses and unambiguous phone numbers."""
    return get_redactor().mask(text)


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
