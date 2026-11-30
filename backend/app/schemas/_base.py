"""Shared base for strict contracts.

Moved out of ``analysis.py`` so ``agentic.py`` can use it without an import cycle;
``analysis.py`` re-exports it under the same name.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    """Base for every contract: unknown fields are errors, strings are trimmed."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
