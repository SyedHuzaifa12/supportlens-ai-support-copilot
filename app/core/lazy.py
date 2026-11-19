"""A tiny thread-safe lazy singleton (used for the LLM client and the retrieval service)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class LazyProvider(Generic[T]):  # noqa: UP046 - 3.11-compatible generic
    """Builds a value on first use and caches it. A failing factory is *not* cached, so a
    configuration fix takes effect without a restart and the error is reported each time."""

    def __init__(self, factory: Callable[[], T], *, preset: T | None = None) -> None:
        self._factory = factory
        self._value: T | None = preset
        self._lock = threading.Lock()

    def __call__(self) -> T:
        if self._value is not None:
            return self._value
        with self._lock:
            if self._value is None:
                self._value = self._factory()
            return self._value
