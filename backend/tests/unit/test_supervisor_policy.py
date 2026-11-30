"""P3.2: the pure Supervisor policy, enumerated exhaustively (docs/09 sections 8.1 to 8.5).

Nothing here touches a database or a provider. The policy is a pure function of a small view of the state,
so instead of sampling it we enumerate *every* combination of lifecycle stage, flags, optional-worker history,
budgets and failure, and check it against an independently written copy of the plan's table plus a set of
invariants. Termination is proved by exploring every reachable run, not by an example.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from pydantic import ValidationError

from app.agents.budgets import DEFAULT_RESERVES, MANDATORY_WORKERS, OPTIONAL_WORKERS, RunBudget
from app.agents.json_schema import provider_json_schema
from app.agents.supervisor import (
    MALFORMED,
    NOT_ELIGIBLE,
    OFF_LIST,
    OVER_BUDGET,
    PREMATURE_FINISH,
    REJECTION_CODES,
    REPEAT,
    WORKER_CAP,
    WORKERS,
    PolicyConfig,
    PolicyView,
    RouteDecision,
    critic_criteria_met,
    default_worker,
    eligible_workers,
    policy_view,
    route_schema,
    validate_route,
)

BUDGET = RunBudget()  # 45,000 tokens, 12 steps, 4 decisions
TIGHT = RunBudget(token_budget=5_000)  # refine fits at 3,800 used, not at 3,801
# lifecycle stage -> workers that have necessarily run (a worker runs once the stage is reached)
STAGE_WORKERS = [
    (),
    ("TRIAGE",),
    ("EVIDENCE",),
    ("RETRIEVE",),
    ("DIAGNOSE",),
    ("RESOLVE",),
    ("VERIFY",),
]


# -- enumeration of every state the policy can be asked about ------------------------------------------------
def views() -> Iterator[tuple[PolicyView, PolicyConfig, RunBudget]]:
    """Every consistent combination. A later stage implies the earlier ones; an optional worker's
    history is only possible after the stage that makes it eligible."""
    for (
        stage,
        knowledge,
        critic,
        weak,
        criteria,
        refine_done,
        critic_done,
        verdict,
        revise_done,
        pressure,
        steps_at_cap,
        failed,
    ) in itertools.product(
        range(7),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (None, "SUPPORTED", "CONTRADICTED", "UNCERTAIN"),
        (False, True),
        ("ample", "tokens", "seconds"),
        (False, True),
        (False, True),
    ):
        if refine_done and stage < 3:
            continue
        if (critic_done or revise_done) and stage < 4:
            continue
        if (verdict is not None) != critic_done:  # a verdict exists exactly when the critic ran
            continue
        if revise_done and verdict != "CONTRADICTED":
            continue
        dispatched: dict[str, int] = {}
        for stage_workers in STAGE_WORKERS[1 : stage + 1]:
            for w in stage_workers:
                dispatched[w] = 1
        # RETRIEVE precedes DIAGNOSE; REFINE sits between them
        if refine_done:
            dispatched["REFINE_RETRIEVAL"] = 1
        if critic_done:
            dispatched["CRITIC"] = 1
        if revise_done:
            dispatched["DIAGNOSE_REVISE"] = 1
        view = PolicyView(
            classified=stage >= 1,
            has_context=stage >= 2,
            has_retrieval=stage >= 3,
            retrieval_weak=weak and stage >= 3,
            has_diagnosis=stage >= 4,
            has_resolution=stage >= 5,
            has_verification=stage >= 6,
            critic_criteria_met=criteria and stage >= 4,
            critique_verdict=verdict,
            failed=failed,
            steps=12 if steps_at_cap else 0,
            tokens_used=45_000 if pressure == "tokens" else 0,
            seconds_remaining=0.0 if pressure == "seconds" else 1000.0,
            dispatched=dispatched,
        )
        yield view, PolicyConfig(knowledge_enabled=knowledge, critic_enabled=critic), BUDGET


ALL = list(views())


# -- an independent copy of the plan's table (8.2), as ordered first-match rules ---------------------------
def oracle(v: PolicyView, c: PolicyConfig, b: RunBudget) -> list[str]:
    if v.failed:
        return []

    def ran(w: str) -> bool:
        return v.count(w) >= 1

    def fits(w: str) -> bool:
        return b.check(
            w, tokens_used=v.tokens_used, seconds_remaining=v.seconds_remaining, steps=v.steps
        ).ok

    rules: list[tuple[bool, list[str]]] = [
        # a contradicted diagnosis is owed its one revision: forced, and never a path to RESOLVE
        (
            not v.has_resolution
            and v.has_diagnosis
            and v.critique_verdict == "CONTRADICTED"
            and not ran("DIAGNOSE_REVISE"),
            ["DIAGNOSE_REVISE"],
        ),
        (not v.classified, [] if ran("TRIAGE") else ["TRIAGE"]),
        (not v.has_context, [] if ran("EVIDENCE") else ["EVIDENCE"]),
        (not v.has_retrieval, [] if ran("RETRIEVE") else ["RETRIEVE"]),
        (
            not v.has_diagnosis
            and c.knowledge_enabled
            and v.retrieval_weak
            and not ran("REFINE_RETRIEVAL")
            and fits("REFINE_RETRIEVAL"),
            [] if ran("DIAGNOSE") else ["DIAGNOSE", "REFINE_RETRIEVAL"],
        ),
        (not v.has_diagnosis, [] if ran("DIAGNOSE") else ["DIAGNOSE"]),
        (
            not v.has_resolution
            and c.critic_enabled
            and v.critic_criteria_met
            and v.critique_verdict is None
            and not ran("CRITIC")
            and fits("CRITIC"),
            [] if ran("RESOLVE") else ["RESOLVE", "CRITIC"],
        ),
        (not v.has_resolution, [] if ran("RESOLVE") else ["RESOLVE"]),
        (not v.has_verification, [] if ran("VERIFY") else ["VERIFY"]),
        (True, [] if ran("FINISH") else ["FINISH"]),
    ]
    for matches, result in rules:
        if matches:
            return result
    raise AssertionError("unreachable")


def test_the_enumeration_is_large_and_covers_every_stage_and_flag() -> None:
    assert len(ALL) > 6_000
    assert {(v.has_verification, v.has_resolution, v.has_diagnosis) for v, _, _ in ALL} >= {
        (False, False, False),
        (False, False, True),
        (False, True, True),
        (True, True, True),
    }
    assert {c.knowledge_enabled for _, c, _ in ALL} == {True, False}
    assert {v.critique_verdict for v, _, _ in ALL} == {
        None,
        "SUPPORTED",
        "CONTRADICTED",
        "UNCERTAIN",
    }


def test_eligible_workers_matches_the_plan_table_in_every_enumerated_state() -> None:
    for view, config, budget in ALL:
        assert eligible_workers(view, config, budget) == oracle(view, config, budget), (
            view,
            config,
        )


# -- the rows of the plan's table, one by one (readable, and a guard on the oracle itself) ----------------
def state_view(**kw: Any) -> PolicyView:
    return PolicyView(**kw)


ROWS: list[tuple[str, PolicyView, PolicyConfig, list[str]]] = [
    ("nothing", state_view(), PolicyConfig(), ["TRIAGE"]),
    (
        "classified",
        state_view(classified=True, dispatched={"TRIAGE": 1}),
        PolicyConfig(),
        ["EVIDENCE"],
    ),
    (
        "evidence",
        state_view(classified=True, has_context=True, dispatched={"TRIAGE": 1, "EVIDENCE": 1}),
        PolicyConfig(),
        ["RETRIEVE"],
    ),
    (
        "retrieval weak, knowledge on",
        state_view(
            classified=True,
            has_context=True,
            has_retrieval=True,
            retrieval_weak=True,
            dispatched={"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1},
        ),
        PolicyConfig(knowledge_enabled=True),
        ["DIAGNOSE", "REFINE_RETRIEVAL"],
    ),  # fmt: skip
    (
        "retrieval weak, knowledge OFF",
        state_view(
            classified=True,
            has_context=True,
            has_retrieval=True,
            retrieval_weak=True,
            dispatched={"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1},
        ),
        PolicyConfig(knowledge_enabled=False),
        ["DIAGNOSE"],
    ),  # fmt: skip
    (
        "retrieval fine, knowledge on",
        state_view(
            classified=True,
            has_context=True,
            has_retrieval=True,
            dispatched={"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1},
        ),
        PolicyConfig(knowledge_enabled=True),
        ["DIAGNOSE"],
    ),  # fmt: skip
    (
        "refined already",
        state_view(
            classified=True,
            has_context=True,
            has_retrieval=True,
            retrieval_weak=True,
            dispatched={"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1, "REFINE_RETRIEVAL": 1},
        ),
        PolicyConfig(knowledge_enabled=True),
        ["DIAGNOSE"],
    ),  # fmt: skip
]
DIAGNOSED = {"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1, "DIAGNOSE": 1}
BASE = {"classified": True, "has_context": True, "has_retrieval": True, "has_diagnosis": True}
ROWS += [
    (
        "diagnosis, critic off",
        state_view(**BASE, dispatched=DIAGNOSED),
        PolicyConfig(),
        ["RESOLVE"],
    ),
    (
        "diagnosis, critic on and criteria met",
        state_view(**BASE, critic_criteria_met=True, dispatched=DIAGNOSED),
        PolicyConfig(critic_enabled=True),
        ["RESOLVE", "CRITIC"],
    ),
    (
        "diagnosis, critic on, criteria not met",
        state_view(**BASE, dispatched=DIAGNOSED),
        PolicyConfig(critic_enabled=True),
        ["RESOLVE"],
    ),
    (
        "critique CONTRADICTED, revision unused",
        state_view(**BASE, critique_verdict="CONTRADICTED", dispatched={**DIAGNOSED, "CRITIC": 1}),
        PolicyConfig(critic_enabled=True),
        ["DIAGNOSE_REVISE"],  # forced: the plan's table offered RESOLVE too; see docs/09 section 9
    ),
    (
        "critique UNCERTAIN",
        state_view(**BASE, critique_verdict="UNCERTAIN", dispatched={**DIAGNOSED, "CRITIC": 1}),
        PolicyConfig(critic_enabled=True),
        ["RESOLVE"],  # the confidence was lowered by code; there is no revision
    ),
    (
        "critique SUPPORTED",
        state_view(**BASE, critique_verdict="SUPPORTED", dispatched={**DIAGNOSED, "CRITIC": 1}),
        PolicyConfig(critic_enabled=True),
        ["RESOLVE"],
    ),
    (
        "critique CONTRADICTED, revision used",
        state_view(
            **BASE,
            critique_verdict="CONTRADICTED",
            dispatched={**DIAGNOSED, "CRITIC": 1, "DIAGNOSE_REVISE": 1},
        ),
        PolicyConfig(critic_enabled=True),
        ["RESOLVE"],
    ),  # fmt: skip
    (
        "resolution, no verification",
        state_view(**BASE, has_resolution=True, dispatched={**DIAGNOSED, "RESOLVE": 1}),
        PolicyConfig(),
        ["VERIFY"],
    ),
    (
        "verification present",
        state_view(
            **BASE,
            has_resolution=True,
            has_verification=True,
            dispatched={**DIAGNOSED, "RESOLVE": 1, "VERIFY": 1},
        ),
        PolicyConfig(),
        ["FINISH"],
    ),  # fmt: skip
]


@pytest.mark.parametrize(("name", "view", "config", "expected"), ROWS, ids=[r[0] for r in ROWS])
def test_each_row_of_the_plan_table(
    name: str, view: PolicyView, config: PolicyConfig, expected: list[str]
) -> None:
    assert eligible_workers(view, config, BUDGET) == expected


def test_a_failed_run_has_no_eligible_worker() -> None:
    assert eligible_workers(PolicyView(failed=True), PolicyConfig(), BUDGET) == []


# -- invariants over every state --------------------------------------------------------------------------------------
def test_universal_invariants_hold_in_every_state() -> None:
    for view, config, budget in ALL:
        eligible = eligible_workers(view, config, budget)
        assert len(eligible) == len(set(eligible)) <= 2, (view, eligible)
        assert set(eligible) <= set(WORKERS)
        assert all(view.count(w) < WORKER_CAP for w in eligible)  # nothing runs twice
        if "FINISH" in eligible:
            assert view.has_verification  # no route finishes unverified
        if "VERIFY" in eligible:
            assert view.has_resolution and not view.has_verification
        if "RESOLVE" in eligible:
            assert view.has_diagnosis and not view.has_resolution
        if view.failed:
            assert eligible == []


def test_with_every_optional_worker_off_each_state_has_exactly_one_eligible_worker() -> None:
    """The honest claim of docs/09 section 8.2: no choice point, so zero routing calls."""
    seen = 0
    for view, config, budget in ALL:
        if config.knowledge_enabled or config.critic_enabled or view.failed:
            continue
        if view.critique_verdict is not None:  # only reachable with the critic on
            continue
        seen += 1
        assert len(eligible_workers(view, config, budget)) == 1, view
    assert seen > 200


def test_a_contradicted_diagnosis_can_never_reach_resolution_without_its_revision() -> None:
    seen = 0
    for view, config, budget in ALL:
        if view.failed or view.has_resolution or view.critique_verdict != "CONTRADICTED":
            continue
        eligible = eligible_workers(view, config, budget)
        if view.count("DIAGNOSE_REVISE") == 0:
            seen += 1
            assert eligible == ["DIAGNOSE_REVISE"], (
                view,
                eligible,
            )  # no RESOLVE, whatever the budget
        else:
            assert eligible == ["RESOLVE"]
    assert seen > 100


def test_the_critic_is_offered_only_when_enabled_criteria_met_unrun_and_affordable() -> None:
    offered = 0
    for view, config, budget in ALL:
        eligible = eligible_workers(view, config, budget)
        if "CRITIC" in eligible:
            offered += 1
            assert config.critic_enabled and view.critic_criteria_met and view.has_diagnosis
            assert view.count("CRITIC") == 0 and view.critique_verdict is None
            assert eligible == ["RESOLVE", "CRITIC"]  # a genuine two-worker choice, nothing else
    assert offered >= 5


def test_only_the_optional_workers_ever_make_a_choice() -> None:
    for view, config, budget in ALL:
        eligible = eligible_workers(view, config, budget)
        if len(eligible) == 2:
            assert set(eligible) & OPTIONAL_WORKERS, (view, eligible)
            assert set(eligible) & MANDATORY_WORKERS, (view, eligible)  # always a mandatory way on


def test_budget_pressure_removes_optional_workers_but_never_the_mandatory_remainder() -> None:
    pressured = 0
    for view, config, budget in ALL:
        if view.failed or (
            view.tokens_used < 45_000 and view.seconds_remaining > 0 and view.steps < 12
        ):
            continue
        pressured += 1
        eligible = eligible_workers(view, config, budget)
        assert eligible, "a pressured run must still have a worker"
        if eligible == [
            "DIAGNOSE_REVISE"
        ]:  # the forced consequence of CONTRADICTED: it decides its own budget
            assert view.critique_verdict == "CONTRADICTED"
            continue
        assert not set(eligible) & OPTIONAL_WORKERS, (view, eligible)
        assert set(eligible) <= MANDATORY_WORKERS
    assert pressured > 1000


def test_the_reserve_boundary_decides_the_refine_choice_exactly() -> None:
    base = state_view(
        classified=True, has_context=True, has_retrieval=True, retrieval_weak=True,
        dispatched={"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1},
    )  # fmt: skip
    config = PolicyConfig(knowledge_enabled=True)
    reserve = DEFAULT_RESERVES["REFINE_RETRIEVAL"].tokens  # the proven worst-case request
    at = replace(base, tokens_used=5_000 - reserve)
    over = replace(base, tokens_used=5_000 - reserve + 1)
    assert eligible_workers(at, config, TIGHT) == ["DIAGNOSE", "REFINE_RETRIEVAL"]
    assert eligible_workers(over, config, TIGHT) == ["DIAGNOSE"]
    soon = replace(base, seconds_remaining=54.9)
    assert eligible_workers(soon, config, BUDGET) == ["DIAGNOSE"]
    assert eligible_workers(replace(base, seconds_remaining=55.0), config, BUDGET) == [
        "DIAGNOSE",
        "REFINE_RETRIEVAL",
    ]


# -- the default ----------------------------------------------------------------------------------------------------
def test_the_default_is_the_worker_the_deterministic_graph_runs_next() -> None:
    """The deterministic graph's order is WORKERS (triage, evidence, retrieve, refine, diagnose, critic,
    revision, resolve, verify): a failed, distrusted or disabled supervisor must do what it does."""
    assert default_worker(["DIAGNOSE", "REFINE_RETRIEVAL"]) == "REFINE_RETRIEVAL"
    assert (
        default_worker(["REFINE_RETRIEVAL", "DIAGNOSE"]) == "REFINE_RETRIEVAL"
    )  # list order is irrelevant
    assert default_worker(["RESOLVE", "CRITIC"]) == "CRITIC"
    assert default_worker(["DIAGNOSE_REVISE", "RESOLVE"]) == "DIAGNOSE_REVISE"
    assert default_worker(["VERIFY"]) == "VERIFY" and default_worker(["CRITIC"]) == "CRITIC"
    for view, config, budget in ALL:
        eligible = eligible_workers(view, config, budget)
        if eligible:
            default = default_worker(eligible)
            assert default in eligible
            assert WORKERS.index(default) == min(WORKERS.index(w) for w in eligible)


def test_an_unaffordable_optional_worker_is_not_offered_so_it_cannot_be_the_default() -> None:
    """Deterministic mode has no token budget; the supervisor does. When refinement does not fit the run
    budget it is dropped from the eligible set (the plan's X8), so the default is the mandatory worker."""
    broke = replace(WEAK, tokens_used=44_500)
    eligible = eligible_workers(broke, KNOW, BUDGET)
    assert eligible == ["DIAGNOSE"] and default_worker(eligible) == "DIAGNOSE"
    fits = eligible_workers(WEAK, KNOW, BUDGET)
    assert fits == ["DIAGNOSE", "REFINE_RETRIEVAL"] and default_worker(fits) == "REFINE_RETRIEVAL"


# -- the gate: every rejection code is reachable ---------------------------------------------------------------
WEAK = state_view(
    classified=True, has_context=True, has_retrieval=True, retrieval_weak=True,
    dispatched={"TRIAGE": 1, "EVIDENCE": 1, "RETRIEVE": 1},
)  # fmt: skip
KNOW = PolicyConfig(knowledge_enabled=True)


def gate(
    view: PolicyView, proposal: object, config: PolicyConfig = KNOW, budget: RunBudget = BUDGET
):
    return validate_route(view, proposal, eligible_workers(view, config, budget), budget, config)


@pytest.mark.parametrize(
    "proposal", [None, "", "   ", 5, 1.5, [], ["DIAGNOSE"], {"w": "DIAGNOSE"}, True]
)
def test_malformed(proposal: object) -> None:
    result = gate(WEAK, proposal)
    assert (result.accepted, result.worker, result.rejection_code) == (False, None, MALFORMED)


@pytest.mark.parametrize(
    "proposal",
    [
        "FINALIZE",
        "diagnose",
        "Diagnose",
        "DIAGNOSE ",
        "tenant_orbit",
        "; DROP TABLE x",
        "ALL",
        "SUPERVISE",
    ],
)
def test_off_list(proposal: str) -> None:
    result = gate(WEAK, proposal)
    assert (result.accepted, result.rejection_code) == (False, OFF_LIST)


def test_not_eligible() -> None:
    assert gate(WEAK, "VERIFY").rejection_code == NOT_ELIGIBLE  # nothing to verify yet
    assert gate(WEAK, "RESOLVE").rejection_code == NOT_ELIGIBLE  # no diagnosis yet
    assert gate(WEAK, "CRITIC").rejection_code == NOT_ELIGIBLE  # no critic exists / not enabled
    assert gate(WEAK, "DIAGNOSE_REVISE").rejection_code == NOT_ELIGIBLE
    # refine is not eligible when the knowledge agent is off, even for a weak retrieval
    assert gate(WEAK, "REFINE_RETRIEVAL", PolicyConfig()).rejection_code == NOT_ELIGIBLE
    # ...or when retrieval was fine
    assert (
        gate(replace(WEAK, retrieval_weak=False), "REFINE_RETRIEVAL").rejection_code == NOT_ELIGIBLE
    )


def test_repeat() -> None:
    assert gate(WEAK, "TRIAGE").rejection_code == REPEAT
    assert gate(WEAK, "EVIDENCE").rejection_code == REPEAT
    assert gate(WEAK, "RETRIEVE").rejection_code == REPEAT
    refined = replace(WEAK, dispatched={**WEAK.dispatched, "REFINE_RETRIEVAL": 1})
    assert gate(refined, "REFINE_RETRIEVAL").rejection_code == REPEAT
    assert gate(refined, "DIAGNOSE").accepted is True


def test_premature_finish() -> None:
    assert gate(WEAK, "FINISH").rejection_code == PREMATURE_FINISH
    resolved = replace(
        WEAK,
        has_diagnosis=True,
        has_resolution=True,
        dispatched={**WEAK.dispatched, "DIAGNOSE": 1, "RESOLVE": 1},
    )
    assert gate(resolved, "FINISH").rejection_code == PREMATURE_FINISH  # resolved but not verified
    verified = replace(
        resolved, has_verification=True, dispatched={**resolved.dispatched, "VERIFY": 1}
    )
    assert gate(verified, "FINISH").accepted is True


def test_over_budget() -> None:
    broke = replace(WEAK, tokens_used=44_500)
    result = gate(broke, "REFINE_RETRIEVAL")
    assert result.rejection_code == OVER_BUDGET  # it would be eligible, but does not fit
    late = replace(WEAK, seconds_remaining=10.0)
    assert gate(late, "REFINE_RETRIEVAL").rejection_code == OVER_BUDGET
    capped = replace(WEAK, steps=12)
    assert gate(capped, "REFINE_RETRIEVAL").rejection_code == OVER_BUDGET
    assert gate(broke, "DIAGNOSE").accepted is True  # the mandatory worker still goes


def test_acceptance_is_exactly_membership_in_the_eligible_list() -> None:
    codes: set[str] = set()
    proposals: list[object] = [*WORKERS, None, "", "FINALIZE", 7, "tenant_orbit"]
    for view, config, budget in ALL[::7]:  # a dense sample of the enumeration
        eligible = eligible_workers(view, config, budget)
        for proposal in proposals:
            result = validate_route(view, proposal, eligible, budget, config)
            assert result.accepted == (isinstance(proposal, str) and proposal in eligible)
            if result.accepted:
                assert result.worker == proposal and result.rejection_code is None
            else:
                assert result.worker is None and result.rejection_code in REJECTION_CODES
                codes.add(result.rejection_code or "")
    assert codes == set(REJECTION_CODES)  # every rejection code was reached by the enumeration


def test_the_rejection_codes_are_exactly_the_six_of_the_plan() -> None:
    assert set(REJECTION_CODES) == {
        "MALFORMED", "OFF_LIST", "NOT_ELIGIBLE", "REPEAT", "OVER_BUDGET", "PREMATURE_FINISH"
    }  # fmt: skip


# -- termination, proved by exploring every run -------------------------------------------------------------
CHUNK = {"chunk_id": "c", "document_id": "d", "score": 1.0, "score_kind": "cross_encoder"}


def apply(state: dict[str, Any], worker: str, outcome: str) -> dict[str, Any]:
    """What a node does to the state, abstractly: it only adds what the policy reads."""
    s = {**state, "llm_usage": [*state["llm_usage"], {"input_tokens": 3000, "output_tokens": 500}]}
    s["workers_dispatched"] = [*state["workers_dispatched"], worker]
    if worker == "TRIAGE":
        s["classification"] = {"issue_category": "AUTHENTICATION"}
    elif worker == "EVIDENCE":
        s["customer_context"] = {"x": 1}
    elif worker == "RETRIEVE":
        s["retrieved_chunks"] = [] if outcome == "weak" else [CHUNK]
        s["retrieval_diagnostics"] = {"degraded": []}
    elif worker == "REFINE_RETRIEVAL":
        s["retrieved_chunks"] = (
            [] if outcome == "weak" else [CHUNK]
        )  # may stay weak: still only once
    elif worker == "DIAGNOSE":
        s["diagnosis"] = {"status": "DIAGNOSED", "overall_confidence": outcome}
    elif worker == "CRITIC":
        s["critique"] = {"verdict": outcome}
    elif worker == "DIAGNOSE_REVISE":
        s["diagnosis"] = {"status": "DIAGNOSED", "overall_confidence": "HIGH"}
    elif worker == "RESOLVE":
        s["resolution"] = {"summary": "x"}
    elif worker == "VERIFY":
        s["verification"] = {"passed": True}
    return s


OUTCOMES = {
    "RETRIEVE": ("weak", "ok"),
    "REFINE_RETRIEVAL": ("weak", "ok"),
    "DIAGNOSE": ("LOW", "HIGH"),
    "CRITIC": ("SUPPORTED", "CONTRADICTED", "UNCERTAIN"),
}
BAD_PROPOSALS: list[object] = [None, "FINALIZE", "FINISH", "TRIAGE", "VERIFY", "RESOLVE", 3]


def explore(
    state: dict[str, Any],
    config: PolicyConfig,
    budget: RunBudget,
    depth: int,
    stats: dict[str, int],
) -> None:
    view = policy_view(state, config, seconds_remaining=1000.0)
    eligible = eligible_workers(view, config, budget)
    assert depth <= len(WORKERS), "more dispatches than there are workers: not terminating"
    assert eligible, f"stuck with no eligible worker after {state['workers_dispatched']}"
    accepted: set[str] = set()
    for proposal in [*eligible, *BAD_PROPOSALS]:
        gate_result = validate_route(view, proposal, eligible, budget, config)
        accepted.add(
            gate_result.worker or default_worker(eligible)
        )  # a rejection takes the default
    if "FINISH" in accepted:
        assert state.get("verification"), "finished without verification"
        assert accepted == {"FINISH"}
        stats["terminal"] += 1
        stats["max_depth"] = max(stats["max_depth"], depth)
        return
    for worker in sorted(accepted):
        assert worker not in state["workers_dispatched"], "a worker was dispatched twice"
        for outcome in OUTCOMES.get(worker, ("ok",)):
            explore(apply(state, worker, outcome), config, budget, depth + 1, stats)


@pytest.mark.parametrize("knowledge", [False, True], ids=["knowledge-off", "knowledge-on"])
@pytest.mark.parametrize("critic", [False, True], ids=["critic-off", "critic-on"])
@pytest.mark.parametrize(
    "budget",
    [BUDGET, RunBudget(token_budget=5_000), RunBudget(max_steps=8)],
    ids=["plan", "tokens", "steps"],
)
def test_every_run_terminates_in_at_most_ten_dispatches_whatever_is_proposed(
    knowledge: bool, critic: bool, budget: RunBudget
) -> None:
    config = PolicyConfig(knowledge_enabled=knowledge, critic_enabled=critic)
    stats = {"terminal": 0, "max_depth": 0}
    root = {"llm_usage": [], "workers_dispatched": [], "steps_taken": 0}
    explore(root, config, budget, 0, stats)
    assert stats["terminal"] >= 1 and stats["max_depth"] <= len(WORKERS)
    if not knowledge and not critic:
        # six dispatches, never a choice: the 4 paths are only the (irrelevant) outcomes of the workers
        assert stats["terminal"] == 4 and stats["max_depth"] == 6


def test_the_longest_possible_run_is_bounded_by_the_workers_not_the_model() -> None:
    config = PolicyConfig(knowledge_enabled=True, critic_enabled=True)
    stats = {"terminal": 0, "max_depth": 0}
    explore({"llm_usage": [], "workers_dispatched": [], "steps_taken": 0}, config, BUDGET, 0, stats)
    # TRIAGE EVIDENCE RETRIEVE REFINE DIAGNOSE CRITIC DIAGNOSE_REVISE RESOLVE VERIFY = 9 dispatches
    assert stats["max_depth"] == 9 and stats["terminal"] > 8
    assert len(WORKERS) * WORKER_CAP == 10  # plus FINISH


# -- policy_view reads real state dicts correctly --------------------------------------------------------------
def test_policy_view_of_real_state_dicts() -> None:
    state = {
        "classification": {"issue_category": "RATE_LIMIT"},
        "customer_context": {"x": 1},
        "retrieved_chunks": [],
        "retrieval_diagnostics": {"degraded": []},
        "workers_dispatched": ["TRIAGE", "EVIDENCE", "RETRIEVE"],
        "steps_taken": 3,
        "llm_usage": [{"input_tokens": 100, "output_tokens": 20}, {"input_tokens": 1}],
        "workflow_status": "RUNNING",
    }
    on = policy_view(state, PolicyConfig(knowledge_enabled=True), 77.0)
    assert (on.classified, on.has_context, on.has_retrieval, on.has_diagnosis) == (
        True,
        True,
        True,
        False,
    )
    assert on.retrieval_weak is True  # W1: a healthy retrieval with no chunks
    assert (on.steps, on.tokens_used, on.seconds_remaining) == (3, 121, 77.0)
    assert on.count("TRIAGE") == 1 and on.count("REFINE_RETRIEVAL") == 0
    assert policy_view(state, PolicyConfig(knowledge_enabled=False), 1.0).retrieval_weak is False
    failed = policy_view({**state, "workflow_status": "FAILED_FINAL"}, PolicyConfig(), 1.0)
    assert failed.failed is True
    broken = policy_view(
        {**state, "retrieval_diagnostics": {"degraded": ["retrieval_failed"]}},
        PolicyConfig(knowledge_enabled=True),
        1.0,
    )
    assert broken.retrieval_weak is False  # an infrastructure failure is not a weak query


def test_the_critic_gate_matches_the_plan() -> None:
    cfg = PolicyConfig(critic_high_risk_categories=frozenset({"AUTHENTICATION"}))
    assert critic_criteria_met(
        {"status": "DIAGNOSED", "overall_confidence": "LOW"}, "RATE_LIMIT", cfg
    )
    assert critic_criteria_met({"status": "DIAGNOSED", "overall_confidence": "MEDIUM"}, None, cfg)
    assert not critic_criteria_met(
        {"status": "DIAGNOSED", "overall_confidence": "HIGH"}, "RATE_LIMIT", cfg
    )
    assert critic_criteria_met(
        {"status": "MULTIPLE_POSSIBLE_CAUSES", "overall_confidence": "HIGH"}, None, cfg
    )
    assert critic_criteria_met(
        {"status": "DIAGNOSED", "overall_confidence": "HIGH"}, "AUTHENTICATION", cfg
    )
    assert not critic_criteria_met(None, "AUTHENTICATION", cfg)
    assert not critic_criteria_met(
        {"status": "INSUFFICIENT_EVIDENCE", "overall_confidence": "LOW"}, None, cfg
    )


# -- the strict dynamic schema ------------------------------------------------------------------------------------
def test_the_route_schema_offers_exactly_the_eligible_workers_and_nothing_else() -> None:
    distinct = {tuple(eligible_workers(v, c, b)) for v, c, b in ALL if eligible_workers(v, c, b)}
    assert len(distinct) >= 10
    for eligible in distinct:
        schema = route_schema(list(eligible))
        provider = provider_json_schema(schema)
        worker_schema = provider["properties"]["next_worker"]
        if len(eligible) >= 2:  # the only case in which the model is ever asked
            assert worker_schema["enum"] == list(eligible)
        else:  # a forced step never reaches the provider; a lone name is a constant
            assert worker_schema.get("enum", [worker_schema.get("const")]) == list(eligible)
        assert provider["additionalProperties"] is False
        assert set(provider["required"]) == {"next_worker", "reason_code", "concise_reason"}
        for worker in WORKERS:
            payload = {
                "next_worker": worker,
                "reason_code": "PATH_COMPLETE",
                "concise_reason": "ok",
            }
            if worker in eligible:
                assert schema.model_validate(payload).next_worker == worker  # type: ignore[attr-defined]
            else:
                with pytest.raises(ValidationError):
                    schema.model_validate(payload)


def test_the_route_schema_is_strict_about_everything_else_too() -> None:
    schema = route_schema(["DIAGNOSE", "REFINE_RETRIEVAL"])
    ok = {"next_worker": "DIAGNOSE", "reason_code": "RETRIEVAL_SUFFICIENT", "concise_reason": "x"}
    assert schema.model_validate(ok)
    for forged in (
        {"tenant_id": "tenant_orbit"},
        {"approve": True},
        {"budget": 10**9},
        {"role": "admin"},
        {"filters": {}},
    ):
        with pytest.raises(ValidationError):
            schema.model_validate({**ok, **forged})
    with pytest.raises(ValidationError):
        schema.model_validate({**ok, "reason_code": "BECAUSE_I_SAID_SO"})
    with pytest.raises(ValidationError):
        schema.model_validate({**ok, "concise_reason": "x" * 161})
    with pytest.raises(ValidationError):
        schema.model_validate({"next_worker": "DIAGNOSE"})
    assert set(schema.model_fields) == {"next_worker", "reason_code", "concise_reason"}
    assert set(RouteDecision.model_fields) == set(schema.model_fields)


@pytest.mark.parametrize(
    "bad", [[], ["DIAGNOSE", "DIAGNOSE"], ["FINALIZE"], ["DIAGNOSE", "tenant_orbit"]]
)
def test_a_schema_cannot_be_built_from_an_invalid_eligible_list(bad: list[str]) -> None:
    with pytest.raises(ValueError):
        route_schema(bad)


def test_the_schema_serialises_to_a_small_provider_payload() -> None:
    payload = json.dumps(provider_json_schema(route_schema(["DIAGNOSE", "REFINE_RETRIEVAL"])))
    assert len(payload) < 900 and "tenant" not in payload
