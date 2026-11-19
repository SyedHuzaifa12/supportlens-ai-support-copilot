"""Content hashing shared by the seeder (Day 1) and document ingestion (Day 2).

Both must agree on normalisation, otherwise the same document would hash differently
depending on which path registered it and de-duplication would silently fail.
"""

from __future__ import annotations

import hashlib


def normalise_text(text: str) -> str:
    """Normalise line endings and trailing whitespace without altering content semantics."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip() + "\n"


def sha256_text(text: str) -> str:
    """SHA-256 hex digest (64 chars) of the normalised text."""
    return hashlib.sha256(normalise_text(text).encode("utf-8")).hexdigest()
