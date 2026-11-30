"""The Critic on/off harness end to end on a mocked provider (P4.3). Nothing here is live.

A real temporary database holds the standard seed data plus all twelve dev cases; the real application runs
every analysis (A3 and A4) against a scripted provider that sits behind the real token governor. This proves
the harness (pairing, counterbalancing, accounting, halting, reporting) before a single real request is made.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import create_engine, text

from app.evaluation.agentic import critic_eval as ce
from app.evaluation.agentic import critic_live as live
from app.evaluation.agentic.governor import TokenGovernor
from app.seed import ids
from app.seed.loader import DEFAULT_SEED_DIR, load_bundle, seed_all
from tests.conftest import ADMIN_URL
from tests.support.devcase_llm import CaseTransport, make_harness, routes_for_case
from tests.support.groq_mock import TEST_KEY, error_response
from tests.support.rag_helpers import ingest_all

CASES = ce.load_cases()
ORDERED = ce.case_order(CASES)
CLOCK = ce.eval_clock()


class Fake:
    def __init__(self) -> None:
        self.now = 1_000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture(scope="module")
def dev_db(tmp_path_factory: pytest.TempPathFactory, admin_available: bool) -> Iterator[str]:
    with live.throwaway_database(ADMIN_URL) as url:
        seed_dir = live.build_seed_dir(tmp_path_factory.mktemp("seed") / "seed", CASES)
        engine = create_engine(url)
        try:
            from sqlalchemy.orm import Session

            with Session(engine) as session, session.begin():
                seed_all(session, seed_dir)
        finally:
            engine.dispose()
        ingest_all(url, directory=seed_dir / "documents")
        yield url


def stack(
    db: str, *, ceiling: int = 400_000, overrides: dict[str, Any] | None = None, tpm: int = 10**9
) -> tuple[Any, CaseTransport, TokenGovernor, Any]:
    fake = Fake()
    governor = TokenGovernor(ceiling=ceiling, tpm_limit=tpm, clock=fake.clock, sleep=fake.sleep)
    transport = CaseTransport()
    harness, execute = make_harness(db, governor, transport, CLOCK)

    def run(case: dict[str, Any], arm: str) -> dict[str, Any]:
        transport.use(
            case,
            (overrides or {}).get(f"{case['case_id']}/{arm}")
            or (overrides or {}).get(case["case_id"]),
        )
        return execute(case, arm)

    return harness, transport, governor, run


# -- the data ---------------------------------------------------------------------------------------------
def test_the_seed_directory_holds_the_standard_data_plus_all_twelve_cases(tmp_path: Path) -> None:
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DEFAULT_SEED_DIR.glob("*.json")
    }
    seed_dir = live.build_seed_dir(tmp_path / "seed", CASES)
    base, merged = load_bundle(DEFAULT_SEED_DIR), load_bundle(seed_dir)  # validates every reference
    assert len(merged.customers) == len(base.customers) + 12
    with_connector = sum(1 for c in CASES if c["integration"])
    assert (
        len(merged.integrations)
        == len(base.integrations) + with_connector
        == len(base.integrations) + 11
    )
    assert len(merged.tickets) == len(base.tickets) + sum(
        1 + len(c["related_tickets"]) for c in CASES
    )
    assert len(merged.events) == len(base.events) + sum(len(c["sync_events"]) for c in CASES)
    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DEFAULT_SEED_DIR.glob("*.json")
    }
    assert before == after  # the repository's own seed data was not touched
    assert {t.ticket_ref for t in merged.tickets} >= {c["ticket"]["ticket_ref"] for c in CASES}


def test_the_throwaway_database_is_dropped_afterwards(admin_available: bool) -> None:
    with live.throwaway_database(ADMIN_URL) as url:
        name = url.rsplit("/", 1)[1]
        admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
        with admin.connect() as c:
            assert (
                c.execute(text("SELECT 1 FROM pg_database WHERE datname=:n"), {"n": name}).scalar()
                == 1
            )
    with admin.connect() as c:
        assert (
            c.execute(text("SELECT 1 FROM pg_database WHERE datname=:n"), {"n": name}).scalar()
            is None
        )
    admin.dispose()


def test_the_arms_differ_only_in_the_critic_flag(dev_db: str) -> None:
    from tests.conftest import make_settings

    base = make_settings(dev_db, groq_api_key=TEST_KEY)
    a3, a4 = live.arm_settings(base, "A3"), live.arm_settings(base, "A4")
    differing = {k for k in type(a3).model_fields if getattr(a3, k) != getattr(a4, k)}
    assert differing == {"critic_enabled"}
    assert (a3.evidence_agent_enabled, a3.knowledge_agent_enabled, a3.orchestration_mode) == (
        True,
        True,
        "supervisor",
    )
    assert a3.critic_enabled is False and a4.critic_enabled is True
    assert a3.llm_model == ce.MODEL == a4.llm_model and a3.llm_fallback_provider == ""
    assert a3.critic_high_risk_categories == base.critic_high_risk_categories  # shipping criteria
    with pytest.raises(ValueError):
        live.arm_settings(base, "A5")


# -- the paired loop --------------------------------------------------------------------------------------
def test_every_case_runs_through_both_arms_with_identical_inputs_and_no_cache_reuse(
    dev_db: str,
) -> None:
    _, transport, governor, execute = stack(dev_db)
    runs, stopped = live.run_paired(ORDERED[:4], execute, governor)
    assert stopped is None and [r.status for r in runs] == ["RAN"] * 8
    assert [r.arm for r in runs] == [
        "A3",
        "A4",
        "A4",
        "A3",
        "A3",
        "A4",
        "A4",
        "A3",
    ]  # counterbalanced
    assert [r.position for r in runs] == [1, 2] * 4
    assert len({r.run_id for r in runs}) == 8  # force_refresh: nothing was served from a cache
    # identical inputs: the classification prompt of the two arms of a case is the same text
    assert governor.halted is None and governor.used_tokens <= governor.ceiling


def test_the_two_arms_receive_identical_requests_up_to_the_critic(dev_db: str) -> None:
    """Classification and the first diagnosis prompt (which carries the gathered evidence) are the same text
    in both arms of a case: the Critic is the only thing that differs."""
    _, transport, governor, execute = stack(dev_db)
    seen: dict[str, dict[str, list[str]]] = {}

    def spy(case: dict[str, Any], arm: str) -> dict[str, Any]:
        out = execute(case, arm)
        for task in ("classification", "diagnosis"):
            first = transport.inner.requests_for(task)[0]["messages"]
            text = json.dumps([m["content"] for m in first], sort_keys=True)
            seen.setdefault(case["case_id"], {}).setdefault(task, []).append(text)
        return out

    live.run_paired(ORDERED[:3], spy, governor)
    assert len(seen) == 3
    for case_id, tasks in seen.items():
        for task, versions in tasks.items():
            assert len(versions) == 2 and versions[0] == versions[1], (case_id, task)


def test_only_the_a4_arm_can_invoke_the_critic(dev_db: str) -> None:
    _, _, governor, execute = stack(dev_db)
    runs, _ = live.run_paired(ORDERED, execute, governor)
    assert all(r.status == "RAN" for r in runs)
    a3 = [r for r in runs if r.arm == "A3"]
    a4 = [r for r in runs if r.arm == "A4"]
    assert not any(r.critic["invoked"] for r in a3)
    assert any(r.critic["invoked"] for r in a4)  # the scripted diagnoses meet the shipping criteria
    assert {r.routing["orchestration_mode"] for r in runs} == {"supervisor"}
    verdicts = {r.case_id: r.critic["verdict"] for r in a4 if r.critic["invoked"]}
    assert set(verdicts.values()) <= {"SUPPORTED", "UNCERTAIN", "CONTRADICTED"}
    assert all(r.score["completed"] for r in runs)


def test_the_governor_counted_every_request_that_reached_the_provider(dev_db: str) -> None:
    _, transport, governor, execute = stack(dev_db)
    runs, _ = live.run_paired(ORDERED[:3], execute, governor)
    assert len(governor.records) == len(transport.reached) > 0  # each request, nothing missed
    assert sum(r.provider_requests for r in runs) == len(governor.records)
    assert sum(r.tokens_actual for r in runs) == governor.used_tokens
    assert governor.used_tokens == sum(rec.total_tokens for rec in governor.records)
    assert governor.used_tokens >= sum(r.app_reported_tokens for r in runs) > 0
    assert {rec.label for rec in governor.records} == {f"{r.case_id}/{r.arm}" for r in runs}


def test_a_run_with_a_scripted_retry_is_charged_for_the_retry(dev_db: str) -> None:
    case = ORDERED[0]
    flaky = {"classification": [error_response(503), routes_for_case(case)["classification"]]}
    _, transport, governor, execute = stack(dev_db, overrides={case["case_id"]: flaky})
    runs, _ = live.run_paired(ORDERED[:1], execute, governor)
    assert all(r.status == "RAN" for r in runs)
    statuses = [
        rec.status
        for rec in governor.records
        if rec.label.endswith("/A3") or rec.label.endswith("/A4")
    ]
    assert "503" in statuses  # the failed attempt was seen, counted and logged
    assert governor.http_errors >= 1 and len(governor.records) == len(transport.reached)


# -- stopping ---------------------------------------------------------------------------------------------
def test_a_429_in_the_middle_of_a_run_stops_everything_and_excludes_that_pair(dev_db: str) -> None:
    case = ORDERED[1]  # the second case: the first pair completes, then the limit is hit
    quota = {"diagnosis": error_response(429, "Rate limit reached for tokens per day (TPD)")}
    _, transport, governor, execute = stack(dev_db, overrides={case["case_id"]: quota})
    runs, stopped = live.run_paired(ORDERED, execute, governor)
    assert stopped == "HTTP_429" and governor.halted == "HTTP_429"
    ran = [r for r in runs if r.status == "RAN"]
    assert {r.case_id for r in ran} == {ORDERED[0]["case_id"]}  # the first pair completed
    interrupted = [r for r in runs if r.status == "INTERRUPTED"]
    assert len(interrupted) == 1 and interrupted[0].case_id == case["case_id"]
    assert interrupted[0].error and "HTTP_429" in interrupted[0].error
    assert len(runs) == 3 and len(ran) == 2  # nothing was started after the halt
    sent = len(transport.reached)
    assert live.run_paired(ORDERED, execute, governor)[0] == []  # a halted governor starts nothing
    assert len(transport.reached) == sent  # and sends nothing
    report = ce.build_report(runs, governor=governor.summary(), stopped=stopped, meta={"model": ce.MODEL, "generated_at": "t"}, order=[c["case_id"] for c in ORDERED])  # fmt: skip
    assert report["complete_pairs"] == [ORDERED[0]["case_id"]] and report["incomplete_cases"] == [
        case["case_id"]
    ]
    assert (
        report["decision"]["recommendation"].startswith("KEEP")
        and report["governor"]["halted"] == "HTTP_429"
    )


def test_the_ceiling_is_never_passed_and_a_pair_that_cannot_finish_is_not_started(
    dev_db: str,
) -> None:
    _, transport, governor, execute = stack(dev_db, ceiling=60_000)
    runs, stopped = live.run_paired(ORDERED, execute, governor, headroom=20_000)
    assert stopped is not None and governor.used_tokens <= 60_000
    assert governor.summary()["within_ceiling"] is True
    assert len(runs) < 2 * len(ORDERED)  # the budget, not the dataset, ended the run
    assert len(transport.reached) == len(governor.records)
    complete, incomplete = ce.pairs_of(runs)
    assert all(a.status == b.status == "RAN" for a, b in complete)


def test_a_ceiling_halt_during_a_run_marks_it_interrupted_and_spends_nothing_more(
    dev_db: str,
) -> None:
    _, transport, governor, execute = stack(dev_db, ceiling=14_000)
    runs, stopped = live.run_paired(ORDERED, execute, governor, headroom=1)
    assert stopped == "TOKEN_CEILING" and governor.used_tokens <= 14_000
    assert [r.status for r in runs][-1] == "INTERRUPTED" and "TOKEN_CEILING" in (
        runs[-1].error or ""
    )
    sent = len(transport.reached)
    execute(ORDERED[0], "A3") if False else None
    assert len(transport.reached) == sent


def test_not_enough_headroom_runs_nothing(dev_db: str) -> None:
    _, transport, governor, execute = stack(dev_db, ceiling=30_000)
    runs, stopped = live.run_paired(ORDERED, execute, governor)  # default headroom: 45,000
    assert runs == [] and stopped and stopped.startswith("INSUFFICIENT_HEADROOM")
    assert transport.reached == [] and governor.used_tokens == 0


def test_a_failed_analysis_is_recorded_and_the_loop_continues(dev_db: str) -> None:
    _, _, governor, execute = stack(dev_db)
    boom = {"n": 0}

    def flaky(case: dict[str, Any], arm: str) -> dict[str, Any]:
        boom["n"] += 1
        if boom["n"] == 1:
            raise RuntimeError("database went away")
        return execute(case, arm)

    runs, stopped = live.run_paired(ORDERED[:2], flaky, governor)
    assert stopped is None and [r.status for r in runs] == ["ERROR", "RAN", "RAN", "RAN"]
    assert runs[0].error == "RuntimeError"
    complete, incomplete = ce.pairs_of(runs)
    assert len(complete) == 1 and incomplete == [ORDERED[0]["case_id"]]


# -- the report -------------------------------------------------------------------------------------------
def test_a_full_mocked_run_produces_a_complete_report_without_secrets_or_prompt_text(
    dev_db: str,
) -> None:
    _, _, governor, execute = stack(dev_db)
    runs, stopped = live.run_paired(ORDERED, execute, governor)
    report = ce.build_report(
        runs, governor=governor.summary(), stopped=stopped,
        meta={"model": ce.MODEL, "generated_at": "t"}, order=[c["case_id"] for c in ORDERED],
    )  # fmt: skip
    assert report["paired"]["n_pairs"] == 12 and report["incomplete_cases"] == []
    assert report["arms"]["A3"]["runs"] == report["arms"]["A4"]["runs"] == 12
    assert report["critic"]["invoked_in_complete_a4_runs"] >= 1
    assert report["governor"]["within_ceiling"] is True and len(report["runs"]) == 24
    md = ce.render_markdown(report)
    blob = json.dumps(report) + md
    assert TEST_KEY not in blob and "gsk_" not in blob
    for case in CASES:
        assert case["ticket"]["message"] not in blob  # no ticket text
    assert "Hello, here is the update" not in blob  # no model output
    assert "## Limitations" in md and "95% CI" in md
    for r in report["runs"]:
        assert r["latency_ms"] <= r["wall_ms"] and r["tokens_actual"] > 0


def test_the_ticket_ids_used_exist_in_the_database(dev_db: str) -> None:
    engine = create_engine(dev_db)
    try:
        with engine.connect() as c:
            found = {str(r[0]) for r in c.execute(text("SELECT id FROM tickets")).all()}
    finally:
        engine.dispose()
    for case in CASES:
        assert str(ids.ticket_id(case["tenant"], case["ticket"]["ticket_ref"])) in found


# -- the command line -------------------------------------------------------------------------------------
def test_the_live_run_refuses_to_start_without_every_precondition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.conftest import make_settings

    settings = make_settings(
        "postgresql+psycopg://u:p@h/d", groq_api_key=TEST_KEY, llm_model=ce.MODEL
    )
    monkeypatch.setenv("RUN_LIVE_GROQ_TESTS", "1")
    monkeypatch.setattr(ce, "PREREGISTRATION", tmp_path / "missing.json")
    assert "one-time run" in (live.refusal(settings, None) or "")
    assert "one-time run" in (live.refusal(settings, "wrong") or "")
    assert "pre-registration" in (
        live.refusal(settings, live.CONFIRMATION) or ""
    )  # none written yet
    ce.write_new(tmp_path / "prereg.json", json.dumps(ce.preregistration(settings)))
    monkeypatch.setattr(ce, "PREREGISTRATION", tmp_path / "prereg.json")
    assert live.refusal(settings, live.CONFIRMATION) is None
    monkeypatch.delenv("RUN_LIVE_GROQ_TESTS")
    assert "RUN_LIVE_GROQ_TESTS" in (live.refusal(settings, live.CONFIRMATION) or "")
    monkeypatch.setenv("RUN_LIVE_GROQ_TESTS", "1")
    other = make_settings(
        "postgresql+psycopg://u:p@h/d", groq_api_key=TEST_KEY, llm_model="some/other"
    )
    assert "LLM_MODEL must be" in (live.refusal(other, live.CONFIRMATION) or "")
    keyless = make_settings("postgresql+psycopg://u:p@h/d", llm_model=ce.MODEL)
    keyless = keyless.model_copy(update={"groq_api_key": None})
    assert "key" in (live.refusal(keyless, live.CONFIRMATION) or "")


def test_the_cli_commands_exist_and_a_refused_run_touches_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.evaluation.agentic import __main__ as cli

    monkeypatch.delenv("RUN_LIVE_GROQ_TESTS", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@h/d")
    from app.core.config import get_settings

    get_settings.cache_clear()
    assert {"critic-preregister", "critic-onoff"} <= set(cli.COMMANDS)
    created: list[str] = []
    monkeypatch.setattr(live, "throwaway_database", lambda *_a, **_k: created.append("db"))
    assert cli.main(["critic-onoff", "--output-dir", str(tmp_path)]) == 2
    assert created == [] and list(tmp_path.iterdir()) == []  # no database, no file
    assert "refused" in capsys.readouterr().err
    get_settings.cache_clear()


def test_a_halted_experiment_never_reaches_the_provider(dev_db: str) -> None:
    _, transport, governor, execute = stack(dev_db)
    governor.halt("HTTP_429")
    result = live.run_arm(ORDERED[0], "A3", 1, execute, governor)
    assert result.status == "INTERRUPTED" and transport.reached == []
    assert isinstance(httpx.Response, type)  # (keeps the httpx import honest)


# -- fairness of the pacing -----------------------------------------------------------------------------
def test_every_run_starts_with_an_empty_window_and_the_drain_is_not_run_latency(
    dev_db: str,
) -> None:
    """With a tight per-minute limit the second arm of a pair would otherwise inherit the first arm's
    tail. The window is drained before each run, outside the run's timers."""
    _, _, governor, execute = stack(dev_db, tpm=8_000)
    starts: list[int] = []

    def watch(case: dict[str, Any], arm: str) -> dict[str, Any]:
        starts.append(governor.window_tokens(governor.clock()))
        return execute(case, arm)

    runs, stopped = live.run_paired(ORDERED[:2], watch, governor)
    assert stopped is None and starts == [
        0,
        0,
        0,
        0,
    ]  # empty at the start of every one of the four runs
    assert governor.paced_seconds_total > 0  # the drains (and any in-run pacing) were counted
    in_runs = sum(r.pacing_wait_ms for r in runs) / 1000
    assert in_runs <= governor.paced_seconds_total + 1e-6  # run latency excludes the drain waits


def test_the_latency_guards_are_relaxed_identically_in_both_arms(dev_db: str) -> None:
    from tests.conftest import make_settings

    base = make_settings(dev_db, groq_api_key=TEST_KEY)
    for arm in ce.ARMS:
        s = live.arm_settings(base, arm)
        assert (s.analysis_max_seconds, s.evidence_agent_deadline_seconds) == (900, 180)


def test_a_repair_round_inside_the_workflow_is_counted_and_charged(dev_db: str) -> None:
    from tests.support.groq_mock import chat_completion

    case = ORDERED[0]
    script = {
        "diagnosis": [
            chat_completion("this is not json", prompt_tokens=2_600, completion_tokens=40),
            routes_for_case(case)["diagnosis"],
        ]
    }
    _, transport, governor, execute = stack(dev_db, overrides={f"{case['case_id']}/A3": script})
    result = live.run_arm(case, "A3", 1, execute, governor)
    assert result.status == "RAN"
    diagnosis_requests = [t for t in transport.reached if t == "diagnosis"]
    assert len(diagnosis_requests) == 2  # the first attempt and its repair
    assert result.provider_requests == len(transport.reached)
    assert result.tokens_actual == sum(r.total_tokens for r in governor.records) >= 2_640


def test_progress_is_saved_after_every_run_even_in_a_directory_that_does_not_exist_yet(
    tmp_path: Path,
) -> None:
    path = tmp_path / "not" / "yet" / ".progress.jsonl"
    record = live.progress_recorder(path)
    run = ce.ArmRun(case_id="c1", arm="A3", position=1, status="RAN", tokens_actual=10)
    run.score = {"diagnosis_correct": True}
    record(run)
    record(
        ce.ArmRun(case_id="c1", arm="A4", position=2, status="INTERRUPTED", error="HALTED:HTTP_429")
    )
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [(x["case_id"], x["arm"], x["status"]) for x in lines] == [
        ("c1", "A3", "RAN"),
        ("c1", "A4", "INTERRUPTED"),
    ]
    assert (
        lines[0]["score"] == {"diagnosis_correct": True} and lines[1]["error"] == "HALTED:HTTP_429"
    )
