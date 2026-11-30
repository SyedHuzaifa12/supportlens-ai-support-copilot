"""The demo-run precompute command: refusals and stop rules (no provider, no database)."""

from __future__ import annotations

import uuid

import pytest

from app.core.exceptions import LLMNotConfiguredError
from app.ops import demo_runs
from app.ops.demo_runs import run_tickets

IDS = {ref: uuid.uuid4() for ref in ("NS-1001", "NS-1002", "NS-1003", "NS-1004")}


def test_refuses_without_the_confirmation_phrase(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo_runs.main([]) == 2
    assert demo_runs.main(["--confirm-live", "yes"]) == 2
    assert "LIVE LLM calls" in capsys.readouterr().err


def test_refuses_when_no_model_is_configured(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h:5432/db")
    demo_runs.get_settings.cache_clear()
    try:
        assert demo_runs.main(["--confirm-live", demo_runs.CONFIRM_TOKEN]) == 2
    finally:
        demo_runs.get_settings.cache_clear()
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_one_attempt_per_ticket_and_pauses_only_between_new_runs() -> None:
    calls: list[uuid.UUID] = []
    sleeps: list[float] = []

    def analyse(tid: uuid.UUID) -> tuple[uuid.UUID, str, bool, str | None]:
        calls.append(tid)
        reused = tid == IDS["NS-1002"]
        return uuid.uuid4(), "COMPLETED_AWAITING_REVIEW", reused, None

    out = run_tickets(
        list(IDS), IDS.get, analyse, pause_seconds=70, sleep=sleeps.append, emit=lambda _: None
    )
    assert calls == list(IDS.values())  # exactly one call each, in order
    assert [o.status for o in out] == ["COMPLETED_AWAITING_REVIEW"] * 4
    assert sleeps == [70, 70]  # after NS-1001 and NS-1003; not after the reused run or the last


def test_stops_at_the_first_provider_rate_limit() -> None:
    calls: list[uuid.UUID] = []

    def analyse(tid: uuid.UUID) -> tuple[uuid.UUID, str, bool, str | None]:
        calls.append(tid)
        return uuid.uuid4(), "FAILED_RETRYABLE", False, "LLM_PROVIDER_RATE_LIMITED"

    out = run_tickets(list(IDS), IDS.get, analyse, sleep=lambda _: None, emit=lambda _: None)
    assert len(calls) == 1 and len(out) == 1


def test_stops_when_the_provider_is_not_configured() -> None:
    def analyse(tid: uuid.UUID) -> tuple[uuid.UUID, str, bool, str | None]:
        raise LLMNotConfiguredError("no key")

    out = run_tickets(list(IDS), IDS.get, analyse, emit=lambda _: None)
    assert [o.status for o in out] == ["REFUSED"]


def test_unknown_tickets_are_skipped_without_a_call() -> None:
    def analyse(tid: uuid.UUID) -> tuple[uuid.UUID, str, bool, str | None]:
        raise AssertionError("must not be called")

    out = run_tickets(["NS-9999"], lambda _: None, analyse, emit=lambda _: None)
    assert out[0].status == "TICKET_NOT_FOUND"
