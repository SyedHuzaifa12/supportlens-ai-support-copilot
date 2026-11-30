"""P3.1: run budgets (tokens, time, steps) and the finalisation invariant (docs/09 sections 8.5, 8.6).

Rule under test (X8): a budget can degrade the upgrade, never the safety path. Optional workers are skipped
when they do not fit; mandatory ones never are. And a run can never end as a success without verification.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from app.agents.budgets import (
    DEFAULT_RESERVES,
    MANDATORY_WORKERS,
    NO_DEADLINE,
    OPTIONAL_WORKERS,
    OVER_BUDGET,
    STEP_CAP,
    Reserve,
    RunBudget,
    recursion_limit,
    tokens_used,
)
from app.agents.nodes.finalize import VERIFICATION_SKIPPED, build_result
from app.agents.supervisor import WORKERS
from tests.conftest import make_settings
from tests.unit.test_workflow_units import deps, full_state

URL = "postgresql+psycopg://u:p@h/d"
PLENTY = {"tokens_used": 0, "seconds_remaining": 1000.0, "steps": 0}


# -- the two groups partition the workers ------------------------------------------------------------------------
def test_every_worker_is_exactly_one_of_mandatory_or_optional() -> None:
    assert set(WORKERS) <= MANDATORY_WORKERS | OPTIONAL_WORKERS
    assert not MANDATORY_WORKERS & OPTIONAL_WORKERS
    assert OPTIONAL_WORKERS - {"SUPERVISOR"} == {"REFINE_RETRIEVAL", "CRITIC", "DIAGNOSE_REVISE"}
    assert {"TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"} == (
        MANDATORY_WORKERS
    )


def test_every_optional_worker_has_a_reserve_and_no_mandatory_one_does() -> None:
    assert set(DEFAULT_RESERVES) == OPTIONAL_WORKERS
    assert not set(DEFAULT_RESERVES) & MANDATORY_WORKERS
    assert DEFAULT_RESERVES["REFINE_RETRIEVAL"].seconds == 55  # the plan's table
    assert DEFAULT_RESERVES["SUPERVISOR"].seconds == 50
    assert DEFAULT_RESERVES["CRITIC"].seconds == 45


# -- mandatory workers are never skipped -----------------------------------------------------------------------
@pytest.mark.parametrize("worker", sorted(MANDATORY_WORKERS))
@pytest.mark.parametrize(
    "limits",
    [
        {"tokens_used": 10**9, "seconds_remaining": -5.0, "steps": 10**6},  # everything exhausted
        {"tokens_used": 45_000, "seconds_remaining": 0.0, "steps": 12},
        {"tokens_used": 0, "seconds_remaining": 1e9, "steps": 0},
    ],
)
def test_a_mandatory_worker_is_never_stopped_by_any_budget(
    worker: str, limits: dict[str, Any]
) -> None:
    check = RunBudget().check(worker, **limits)
    assert check.ok is True and check.reason is None


# -- optional workers need tokens, seconds and a free step -------------------------------------------------------
@pytest.mark.parametrize("worker", sorted(OPTIONAL_WORKERS))
def test_an_optional_worker_runs_when_everything_fits(worker: str) -> None:
    assert RunBudget().check(worker, **PLENTY).ok is True


@pytest.mark.parametrize("worker", sorted(OPTIONAL_WORKERS))
def test_the_token_reserve_boundary_is_inclusive(worker: str) -> None:
    budget = RunBudget(token_budget=10_000)
    reserve = DEFAULT_RESERVES[worker].tokens
    fits = budget.check(worker, tokens_used=10_000 - reserve, seconds_remaining=999, steps=0)
    over = budget.check(worker, tokens_used=10_000 - reserve + 1, seconds_remaining=999, steps=0)
    assert fits.ok is True
    assert over.ok is False and over.reason == OVER_BUDGET


@pytest.mark.parametrize("worker", sorted(OPTIONAL_WORKERS))
def test_the_seconds_reserve_boundary_is_inclusive(worker: str) -> None:
    seconds = DEFAULT_RESERVES[worker].seconds
    budget = RunBudget()
    assert budget.check(worker, tokens_used=0, seconds_remaining=seconds, steps=0).ok is True
    short = budget.check(worker, tokens_used=0, seconds_remaining=seconds - 0.01, steps=0)
    assert short.ok is False and short.reason == NO_DEADLINE


@pytest.mark.parametrize("worker", sorted(OPTIONAL_WORKERS))
def test_the_step_cap_stops_optional_workers_only(worker: str) -> None:
    budget = RunBudget(max_steps=12)
    assert budget.check(worker, tokens_used=0, seconds_remaining=999, steps=11).ok is True
    capped = budget.check(worker, tokens_used=0, seconds_remaining=999, steps=12)
    assert capped.ok is False and capped.reason == STEP_CAP


def test_the_first_failing_test_names_the_reason() -> None:
    budget = RunBudget(token_budget=5000, max_steps=3)
    every = {"tokens_used": 4999, "seconds_remaining": 0.0, "steps": 3}
    assert budget.check("REFINE_RETRIEVAL", **every).reason == STEP_CAP  # steps first
    assert budget.check("REFINE_RETRIEVAL", **{**every, "steps": 0}).reason == OVER_BUDGET
    assert (
        budget.check("REFINE_RETRIEVAL", tokens_used=0, seconds_remaining=0.0, steps=0).reason
        == NO_DEADLINE
    )


def test_an_optional_worker_without_a_reserve_is_never_allowed() -> None:
    budget = RunBudget(reserves={})
    assert budget.check("REFINE_RETRIEVAL", **PLENTY).ok is False
    assert budget.check("DIAGNOSE", tokens_used=10**9, seconds_remaining=-1, steps=99).ok is True


def test_custom_reserves_are_honoured() -> None:
    budget = RunBudget(token_budget=100, reserves={"CRITIC": Reserve(tokens=50, seconds=1)})
    assert budget.check("CRITIC", tokens_used=50, seconds_remaining=1, steps=0).ok is True
    assert budget.check("CRITIC", tokens_used=51, seconds_remaining=1, steps=0).ok is False


# -- accounting -------------------------------------------------------------------------------------------------------
def test_tokens_used_sums_input_and_output_of_every_call_including_repairs() -> None:
    entries = [
        {"calls": 1, "input_tokens": 1000, "output_tokens": 200},
        {"calls": 2, "input_tokens": 3000, "output_tokens": 400, "repairs": 1},
        {"input_tokens": 5},
        {},
    ]
    assert tokens_used(entries) == 4605
    assert tokens_used([]) == 0


def test_the_recursion_limit_is_computed_from_the_step_cap() -> None:
    assert recursion_limit(12) == 44  # 2 * (12 + 8) + 4
    assert recursion_limit(14) == 48 and recursion_limit(8) == 36
    assert all(recursion_limit(n + 1) == recursion_limit(n) + 2 for n in range(8, 14))
    # two supersteps per worker, ten workers at most, plus headroom: always enough
    assert all(recursion_limit(n) > 2 * len(WORKERS) + 2 for n in range(8, 15))


def test_the_budget_is_built_from_the_settings_and_the_defaults_match_the_plan() -> None:
    s = make_settings(URL)
    b = RunBudget.from_settings(s)
    assert (b.token_budget, b.max_steps, b.max_decisions) == (45_000, 12, 4)
    assert RunBudget() == b
    custom = make_settings(
        URL, run_token_budget=9_000, max_worker_steps=10, supervisor_max_decisions=2
    )
    assert RunBudget.from_settings(custom) == RunBudget(9_000, 10, 2)


def test_every_supervisor_default_is_the_baseline() -> None:
    s = make_settings(URL)
    assert s.orchestration_mode == "deterministic"
    assert s.knowledge_agent_enabled is False and s.evidence_agent_enabled is False
    assert s.critic_enabled is False and s.critic_high_risk_categories == []  # the Critic: off


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("run_token_budget", 4_999),
        ("run_token_budget", 200_001),
        ("max_worker_steps", 7),
        ("max_worker_steps", 15),  # the ceiling is 14
        ("supervisor_max_decisions", -1),
        ("supervisor_max_decisions", 7),  # the ceiling is 6
        ("orchestration_mode", "autonomous"),
    ],
)
def test_the_supervisor_settings_are_bounded(field: str, bad: object) -> None:
    with pytest.raises(ValidationError):
        make_settings(URL, **{field: bad})


# -- the finalisation invariant (P3.1) -----------------------------------------------------------------------------
def test_a_run_without_verification_never_succeeds() -> None:
    state = full_state()
    state.pop("verification")
    result, status, error = build_result(state, deps(), 1.0)
    assert status == "FAILED_FINAL" and error == "INTERNAL_ERROR"
    assert [e.code for e in result.errors][-1] == "INTERNAL_ERROR"
    assert result.errors[-1].message.startswith("VERIFICATION_SKIPPED")
    assert result.errors[-1].retryable is False
    assert result.escalation.required is True  # a failed run is escalated, never review-ready
    assert VERIFICATION_SKIPPED.startswith("VERIFICATION_SKIPPED")


def test_a_run_with_verification_is_unchanged() -> None:
    result, status, error = build_result(full_state(), deps(), 1.0)
    assert status == "COMPLETED_AWAITING_REVIEW" and error is None and result.errors == []


def test_an_already_failed_run_keeps_its_own_status_and_error() -> None:
    state = full_state(
        workflow_status="FAILED_RETRYABLE",
        errors=[
            {
                "code": "LLM_PROVIDER_TIMEOUT",
                "node": "diagnose_issue",
                "message": "t",
                "retryable": True,
            }
        ],
    )
    state.pop("verification")
    _, status, error = build_result(state, deps(), 1.0)
    assert status == "FAILED_RETRYABLE" and error == "LLM_PROVIDER_TIMEOUT"  # no second, fake error


@pytest.mark.parametrize("missing", ["resolution", "diagnosis"])
def test_verification_is_required_even_when_other_stages_are_missing(missing: str) -> None:
    state = full_state()
    state.pop("verification")
    state.pop(missing)
    _, status, error = build_result(state, deps(), 1.0)
    assert status == "FAILED_FINAL" and error == "INTERNAL_ERROR"


def test_the_skipped_verification_run_cannot_reach_the_proposal_path() -> None:
    from app.core.enums import RunStatus
    from app.services.analysis_service import COMPLETED_STATUSES

    assert (
        RunStatus.FAILED_FINAL.value not in COMPLETED_STATUSES
    )  # proposals persist only on completion
