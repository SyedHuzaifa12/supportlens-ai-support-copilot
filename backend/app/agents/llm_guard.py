"""A thin LLM handle that makes every structured call a single, accounted provider attempt.

Used where a worker's call must fit a token reserve that was proven for *one* request: the Knowledge
Agent's rewrite when it runs under the Supervisor. The wrapped worker is untouched; it simply cannot
retry or repair, so its worst case is one request. A failure is the worker's own, already-handled
fallback (it keeps the first-pass result), never a second spend.
"""

from __future__ import annotations

from typing import Any

from app.agents.llm_base import LLMService, StructuredResult


class SingleAttemptLLM:
    """Forwards ``generate_structured`` as a single attempt (and, if asked, with no handover)."""

    def __init__(self, inner: LLMService, *, allow_fallback: bool = True) -> None:
        self._inner = inner
        self._allow_fallback = allow_fallback

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def structured_mode(self) -> str:
        return self._inner.structured_mode

    def list_models(self) -> list[dict[str, Any]]:
        return self._inner.list_models()

    def generate_structured(self, **kwargs: Any) -> StructuredResult[Any]:
        kwargs["single_attempt"] = True
        if not self._allow_fallback:
            kwargs["allow_fallback"] = False
        return self._inner.generate_structured(**kwargs)

    def __getattr__(self, name: str) -> Any:  # fallback_provider, fallback_model, ...
        return getattr(self._inner, name)
