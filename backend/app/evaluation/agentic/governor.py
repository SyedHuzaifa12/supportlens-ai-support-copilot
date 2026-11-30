"""A hard token ceiling, TPM pacing and stop-on-429, enforced at the HTTP boundary (P4.3).

Why the HTTP boundary. The application makes provider requests in many places (the structured
calls with their transient retries and repair rounds, the Evidence Agent's tool-calling
requests, the Supervisor, the Critic and its revision). Counting at any higher level would
miss the retries and repairs that happen *inside* one logical call. Every one of them,
whatever it is for, passes through ``httpx`` to the provider, so this transport sees every
request, every retry, every repair and every provider attempt:

* **Hard ceiling.** Before a request is sent its worst case (the prompt at a pessimistic 2.4
  characters per token, plus the request's own ``max_completion_tokens``) is added to the
  tokens already spent and to every request still in flight. If that would pass the ceiling
  the request is *not sent* and the experiment halts. A request that raised (a timeout, a
  dropped connection) is charged its worst-case prompt, because the provider may have billed
  it. After each response the *actual* usage it reports is added.
* **TPM pacing.** The sliding 60-second window is counted from actual usage. A new request
  waits until the window plus the request's own footprint (realistic prompt estimate +
  ``max_completion_tokens``, which is what providers reserve) fits the per-minute limit.
* **Stop at once.** The first HTTP 429, whether per-minute or per-day, halts the experiment;
  so does a refused credential or model (401/403/404) and an exceeded ceiling. After a halt no
  request is sent: the transport raises :class:`ExperimentStopped`, whose sleep hook
  (:meth:`sleep_unless_halted`) lets the adapter's own back-off abort instead of waiting.

It never records a prompt, a completion or a credential: a request is logged by its task
label, its token counts, its latency and its outcome.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

CEILING_TOKENS = 400_000
TPM_LIMIT = 8_000
#: Pessimistic characters per token, for the *ceiling* (the live-measured ratio is about 4.5).
PESSIMISTIC_CHARS_PER_TOKEN = 2.4
#: Where the pacing estimate starts, before any response has taught it the real ratio.
INITIAL_PACING_RATIO = 3.2
WINDOW_SECONDS = 60.0
#: A request stays in the window this much longer than the provider's minute (clock skew between
#: our stamp and theirs, and the time a request spends in flight).
WINDOW_MARGIN_SECONDS = 2.0
#: The pacing reservation of a request: (prompt + max_completion_tokens) plus this margin.
RESERVATION_MARGIN = 0.10
RESERVATION_FLAT_TOKENS = 150
#: Statuses of a request the provider refused before generating anything: no tokens were billed.
UNBILLED_STATUSES = frozenset({401, 403, 404, 429})
#: A refusal of the credential or the model: every later request would fail the same way.
REJECTED_STATUSES = frozenset({401, 403, 404})
DEFAULT_MAX_OUTPUT = (
    4_096  # when a request names no output cap, assume this (never below the truth)
)


class ExperimentStopped(Exception):  # noqa: N818 - a control-flow signal, not an error class
    """The experiment must end now (HTTP 429, ceiling, or an exceeded ceiling after the fact)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class RequestRecord:
    """One provider request, with no prompt and no completion."""

    label: str
    task: str
    status: str  # HTTP status as text, or EXCEPTION:<class>
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    charged_tokens: int = 0
    latency_ms: float = 0.0
    paced_wait_s: float = 0.0
    worst_case_tokens: int = 0
    max_output: int = 0


@dataclass(slots=True)
class TokenGovernor:
    """The state and the rules; :class:`GovernedTransport` applies them to each request."""

    ceiling: int = CEILING_TOKENS
    tpm_limit: int = TPM_LIMIT
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    used_tokens: int = 0  # actual usage reported by responses, plus charges for failed sends
    in_flight_worst: int = 0
    halted: str | None = None
    label: str = "-"
    paced_seconds_total: float = 0.0
    http_errors: int = 0
    records: list[RequestRecord] = field(default_factory=list)
    _window: deque[tuple[float, int]] = field(default_factory=deque)
    _ratio: float = INITIAL_PACING_RATIO
    _ratio_samples: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # -- estimates --------------------
    @staticmethod
    def max_output(body: dict[str, Any]) -> int:
        for key in ("max_completion_tokens", "max_tokens"):
            value = body.get(key)
            if isinstance(value, int) and value > 0:
                return value
        return DEFAULT_MAX_OUTPUT

    @staticmethod
    def task_of(body: dict[str, Any]) -> str:
        for message in body.get("messages") or []:
            if message.get("role") == "system" and isinstance(message.get("content"), str):
                first = message["content"].splitlines()[0] if message["content"] else ""
                if first.startswith("TASK: "):
                    return first.removeprefix("TASK: ").strip()[:40]
        return "unknown"

    def worst_case(self, chars: int, max_output: int) -> int:
        """An upper bound on one request: the prompt (pessimistic) plus its whole output cap."""
        return math.ceil(chars / PESSIMISTIC_CHARS_PER_TOKEN) + max_output

    def footprint(self, chars: int, max_output: int) -> int:
        """The pacing reservation of one request. A provider admits a request against its minute
        on the prompt *plus* ``max_completion_tokens`` (what it may generate), so both are counted,
        plus a safety margin, instead of the usage a finished request happened to report."""
        raw = math.ceil(chars / self._ratio) + max_output
        return math.ceil(raw * (1 + RESERVATION_MARGIN)) + RESERVATION_FLAT_TOKENS

    @property
    def pacing_ratio(self) -> float:
        return self._ratio

    # -- the rules --------------------
    def window_tokens(self, now: float) -> int:
        while self._window and now - self._window[0][0] >= WINDOW_SECONDS + WINDOW_MARGIN_SECONDS:
            self._window.popleft()
        return sum(tokens for _, tokens in self._window)

    def halt(self, reason: str) -> None:
        if self.halted is None:
            self.halted = reason

    def admit(self, chars: int, max_output: int) -> tuple[int, float]:
        """Decide whether a request may be sent now; wait for the TPM window if it must. Returns
        ``(worst_case_reserved, seconds_waited)`` or raises :class:`ExperimentStopped`."""
        with self._lock:
            if self.halted:
                raise ExperimentStopped(self.halted)
            worst = self.worst_case(chars, max_output)
            if self.used_tokens + self.in_flight_worst + worst > self.ceiling:
                self.halt("TOKEN_CEILING")
                raise ExperimentStopped("TOKEN_CEILING")  # not sent: the ceiling cannot be exceeded
            self.in_flight_worst += worst
        waited = 0.0
        need = self.footprint(chars, max_output)
        while True:
            now = self.clock()
            in_window = self.window_tokens(now)
            if in_window == 0 or in_window + need <= self.tpm_limit:
                break
            # wait until the oldest request leaves the window, then look again
            delay = max(
                0.05, WINDOW_SECONDS + WINDOW_MARGIN_SECONDS - (now - self._window[0][0]) + 0.05
            )
            self.sleep(delay)
            waited += delay
            if self.halted:
                with self._lock:
                    self.in_flight_worst -= worst
                raise ExperimentStopped(self.halted)
        self.paced_seconds_total += waited
        return worst, waited

    def settle(
        self,
        worst: int,
        record: RequestRecord,
        *,
        chars: int,
        usage: dict[str, Any] | None,
        status: int | None,
        error: str | None,
    ) -> None:
        with self._lock:
            self.in_flight_worst -= worst
            if usage is not None:
                prompt = int(usage.get("prompt_tokens") or 0)
                completion = int(usage.get("completion_tokens") or 0)
                total = int(usage.get("total_tokens") or (prompt + completion))
                record.prompt_tokens, record.completion_tokens, record.total_tokens = (
                    prompt,
                    completion,
                    total,
                )
                record.charged_tokens = total
                if (
                    prompt > 0 and chars > 0
                ):  # teach the pacing estimate the real ratio (kept conservative)
                    sample = chars / prompt
                    self._ratio_samples += 1
                    weight = 1.0 / self._ratio_samples
                    self._ratio = max(
                        2.4, min(5.0, (1 - weight) * self._ratio + weight * sample * 0.9)
                    )
            elif status in UNBILLED_STATUSES:
                record.charged_tokens = 0  # refused before generation: nothing was billed
            else:
                # No usage block: a failed generation (HTTP 400 json_validate_failed), a 5xx, a
                # timeout or a dropped connection. The provider may have generated up to the
                # output cap, so the worst case is charged, never zero.
                record.charged_tokens = worst
            self.used_tokens += record.charged_tokens
            reserved = (
                0 if status in UNBILLED_STATUSES else self.footprint(chars, record.max_output)
            )
            self._window.append((self.clock(), max(record.charged_tokens, reserved)))
            if status is not None and status >= 400:
                self.http_errors += 1
            if status == 429:
                self.halt("HTTP_429")
            elif status in REJECTED_STATUSES:  # credentials or model refused: nothing can succeed
                self.halt("REQUEST_REJECTED")
            elif self.used_tokens > self.ceiling:
                self.halt(
                    "TOKEN_CEILING_EXCEEDED"
                )  # cannot happen if the estimates hold; detected anyway
            elif self.http_errors > 15:
                self.halt("TOO_MANY_HTTP_ERRORS")
            self.records.append(record)

    def drain(self) -> float:
        """Wait until the sliding window is empty, so a run starts with the whole minute available.

        Without it the pacing a run meets depends on how heavy the previous run was, which would
        make the two arms of a pair unequal. Returns the seconds waited; raises once halted."""
        waited = 0.0
        while True:
            if self.halted:
                raise ExperimentStopped(self.halted)
            now = self.clock()
            if self.window_tokens(now) == 0:
                break
            delay = max(
                0.05, WINDOW_SECONDS + WINDOW_MARGIN_SECONDS - (now - self._window[0][0]) + 0.05
            )
            self.sleep(delay)
            waited += delay
        self.paced_seconds_total += waited
        return waited

    # -- hooks --------------------
    def sleep_unless_halted(self, seconds: float) -> None:
        """The adapter's back-off sleep: it never waits once the experiment has halted."""
        if self.halted:
            raise ExperimentStopped(self.halted)
        self.sleep(seconds)

    # -- reporting --------------------
    def summary(self) -> dict[str, Any]:
        by_task: dict[str, dict[str, int]] = {}
        for r in self.records:
            t = by_task.setdefault(r.task, {"requests": 0, "tokens": 0})
            t["requests"] += 1
            t["tokens"] += r.charged_tokens
        return {
            "ceiling_tokens": self.ceiling,
            "tokens_used": self.used_tokens,
            "within_ceiling": self.used_tokens <= self.ceiling,
            "tpm_limit": self.tpm_limit,
            "provider_requests": len(self.records),
            "http_errors": self.http_errors,
            "halted": self.halted,
            "pacing_wait_seconds": round(self.paced_seconds_total, 1),
            "by_task": dict(sorted(by_task.items())),
            "pacing_ratio_chars_per_token": round(self._ratio, 2),
        }


class GovernedTransport(httpx.BaseTransport):
    """Wraps the real transport: every request the application makes passes through here."""

    def __init__(self, inner: httpx.BaseTransport, governor: TokenGovernor) -> None:
        self._inner = inner
        self.governor = governor

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        g = self.governor
        content = request.read()
        try:
            body = json.loads(content)
        except ValueError:
            body = {}
        chars = len(content)
        max_output = g.max_output(body if isinstance(body, dict) else {})
        record = RequestRecord(
            label=g.label, task=g.task_of(body) if isinstance(body, dict) else "unknown", status="0"
        )
        worst, waited = g.admit(chars, max_output)
        record.worst_case_tokens, record.paced_wait_s = worst, waited
        record.max_output = max_output
        started = g.clock()
        try:
            response = self._inner.handle_request(request)
            response.read()
        except Exception as exc:
            record.latency_ms = round((g.clock() - started) * 1000, 1)
            record.status = f"EXCEPTION:{type(exc).__name__}"
            g.settle(worst, record, chars=chars, usage=None, status=None, error=type(exc).__name__)
            raise
        record.latency_ms = round((g.clock() - started) * 1000, 1)
        record.status = str(response.status_code)
        usage = None
        try:
            data = json.loads(response.content)
            if isinstance(data, dict) and isinstance(data.get("usage"), dict):
                usage = data["usage"]
        except ValueError:
            pass
        g.settle(worst, record, chars=chars, usage=usage, status=response.status_code, error=None)
        return response

    def close(self) -> None:
        self._inner.close()
