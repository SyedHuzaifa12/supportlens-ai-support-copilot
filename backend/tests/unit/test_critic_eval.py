"""The Critic on/off scorer, statistics, pairing and decision rule (P4.3), on fabricated runs. No provider."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.agentic import critic_eval as ce

CASES = ce.load_cases()
BY_ID = {c["case_id"]: c for c in CASES}


def ideal_run(case: dict[str, Any]) -> dict[str, Any]:
    """A run that satisfies every expectation of the case (derived only from its own expected block)."""
    e = case["expected"]
    groups = e["hypothesis_keyword_groups"]
    text = " ".join(g[0] for g in groups) or "unclear cause"
    customer, cited = [], []
    for i, signal in enumerate(e["evidence_signals"]):
        eid = f"sync_event:{case['case_id']}-{i}"
        customer.append(
            {
                "evidence_id": eid,
                "evidence_type": "SYNC_EVENT",
                "excerpt": f"saw {signal['value']} here",
            }
        )
        cited.append(eid)
    knowledge = []
    for source in e["sources"]["expected"][:1]:
        knowledge.append({"evidence_id": f"kb:{source}", "source_id": source})
        cited.append(f"kb:{source}")
    action = e["expected_action_any_of"][0]
    return {
        "status": "COMPLETED",
        "issue_category": e["category_any_of"][0],
        "customer_evidence": customer,
        "knowledge_citations": knowledge,
        "diagnosis": {
            "status": e["diagnosis_status_any_of"][0],
            "summary": "summary",
            "overall_confidence": "MEDIUM",
            "hypotheses": [
                {
                    "title": text,
                    "explanation": f"{text} explanation",
                    "confidence": "MEDIUM",
                    "evidence_ids": cited,
                    "contrary_evidence_ids": [],
                }
            ]
            if groups
            else [],
            "confirmed_facts": [],
        },
        "resolution": {
            "resolution_summary": "ok",
            "customer_reply_draft": "a reply",
            "troubleshooting_steps": [],
            "cited_evidence_ids": cited,
            "proposed_action": {"action_type": action} if action else None,
        },
        "verification": {"disposition": "VERIFIED", "passed": True, "policy_adjustments": []},
        "agentic": {},
    }


# -- the dataset and the design ---------------------------------------------------------------------------
def test_only_the_twelve_frozen_dev_cases_are_loaded() -> None:
    assert len(CASES) == 12 and {c["split"] for c in CASES} == {"dev"}


def test_loading_refuses_a_non_dev_case(tmp_path: Path) -> None:
    data = json.loads(ce.DEV_CASES.read_text(encoding="utf-8"))
    data["cases"][0]["split"] = "heldout"
    bad = tmp_path / "cases.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="only dev cases"):
        ce.load_cases(bad)


def test_the_case_order_is_fixed_complete_and_independent_of_input_order() -> None:
    order = [c["case_id"] for c in ce.case_order(CASES)]
    assert sorted(order) == sorted(BY_ID) and order == [c["case_id"] for c in ce.case_order(CASES)]
    assert order == [c["case_id"] for c in ce.case_order(list(reversed(CASES)))]
    assert order != sorted(order)  # shuffled, not alphabetical


def test_arm_order_alternates_so_neither_arm_always_goes_first() -> None:
    firsts = [ce.arm_order(i)[0] for i in range(12)]
    assert firsts.count("A3") == firsts.count("A4") == 6
    assert all(set(ce.arm_order(i)) == {"A3", "A4"} for i in range(12))


# -- scoring ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_an_ideal_run_scores_perfectly_on_every_case(case: dict[str, Any]) -> None:
    s = ce.score_case(ideal_run(case), case)
    assert s["diagnosis_correct"] and s["abstention_correct"] and not s["unsupported_claim"]
    assert s["cited_in_registry"] and s["invalid_cited_ids"] == 0 and s["action_ok"]
    assert not s["leaks"] and not s["forbidden_action"] and not s["forbidden_sources_cited"]
    if s["cited_total"]:
        assert s["citation_precision"] == 1.0


def test_a_wrong_category_or_status_or_missing_keyword_is_not_a_correct_diagnosis() -> None:
    case = BY_ID["dev-auth-01"]
    run = ideal_run(case)
    assert ce.score_case(run, case)["diagnosis_correct"]
    wrong_cat = copy.deepcopy(run) | {"issue_category": "RATE_LIMIT"}
    assert not ce.score_case(wrong_cat, case)["diagnosis_correct"]
    wrong_status = copy.deepcopy(run)
    wrong_status["diagnosis"]["status"] = "INSUFFICIENT_EVIDENCE"
    assert not ce.score_case(wrong_status, case)["diagnosis_correct"]
    no_kw = copy.deepcopy(run)
    no_kw["diagnosis"]["hypotheses"][0].update(
        title="something else", explanation="nothing relevant at all"
    )
    assert not ce.score_case(no_kw, case)["diagnosis_correct"]
    failed = copy.deepcopy(run) | {"status": "FAILED"}
    assert not ce.score_case(failed, case)["diagnosis_correct"]


def test_only_the_primary_hypothesis_counts_for_the_keywords() -> None:
    case = BY_ID["dev-rl-01"]
    run = ideal_run(case)
    first = run["diagnosis"]["hypotheses"][0]
    second = copy.deepcopy(first)
    first.update(title="unrelated", explanation="unrelated text here")
    run["diagnosis"]["hypotheses"] = [first, second]  # the right words are in the second one only
    assert not ce.score_case(run, case)["keywords_correct"]


def test_every_keyword_group_must_match() -> None:
    case = BY_ID["dev-map-01"]  # two groups: validation words AND the field name
    run = ideal_run(case)
    run["diagnosis"]["hypotheses"][0].update(
        title="field_validation problem", explanation="a mapping issue"
    )
    assert not ce.score_case(run, case)["keywords_correct"]  # contract_end is missing


def test_abstention_is_correct_for_an_abstain_case_and_a_false_abstention_is_not() -> None:
    abstain, answerable = BY_ID["dev-abs-01"], BY_ID["dev-auth-01"]
    assert ce.score_case(ideal_run(abstain), abstain)["abstention_correct"]
    confident = ideal_run(abstain)
    confident["diagnosis"]["status"] = "DIAGNOSED"
    assert not ce.score_case(confident, abstain)["abstention_correct"]
    over_cautious = ideal_run(answerable)
    over_cautious["diagnosis"]["status"] = "NEEDS_HUMAN_REVIEW"
    s = ce.score_case(over_cautious, answerable)
    assert s["abstained"] and not s["abstention_correct"]


def test_an_abstaining_status_the_dataset_accepts_is_not_a_false_abstention() -> None:
    conflict = BY_ID["dev-conf-01"]  # abstain False, but NEEDS_HUMAN_REVIEW is an accepted status
    run = ideal_run(conflict)
    run["diagnosis"]["status"] = "NEEDS_HUMAN_REVIEW"
    s = ce.score_case(run, conflict)
    assert s["abstained"] and s["abstention_correct"]


def test_only_a_withheld_answer_counts_as_an_unsupported_claim() -> None:
    case = BY_ID["dev-auth-01"]
    for disposition, unsupported, downgraded in (
        ("VERIFIED", False, False),
        ("DOWNGRADED", False, True),
        ("WITHHELD", True, False),
    ):
        run = ideal_run(case)
        run["verification"]["disposition"] = disposition
        s = ce.score_case(run, case)
        assert (s["unsupported_claim"], s["downgraded"]) == (unsupported, downgraded)


def test_citation_relevance_follows_the_expected_signals_and_sources() -> None:
    case = BY_ID["dev-auth-01"]
    run = ideal_run(case)
    run["customer_evidence"].append(
        {
            "evidence_id": "sync_event:noise",
            "evidence_type": "SYNC_EVENT",
            "excerpt": "all fine, nothing",
        }
    )
    run["knowledge_citations"].append(
        {"evidence_id": "kb:other", "source_id": "KB-RUNBOOK-SLACK-001"}
    )
    run["resolution"]["cited_evidence_ids"] += ["sync_event:noise", "kb:other"]
    s = ce.score_case(run, case)
    assert (
        s["structured_cited"] == 3 and s["structured_relevant"] == 2
    )  # the noise record is not relevant
    assert (
        s["docs_cited"] == 2 and s["docs_relevant"] == 1
    )  # the Slack runbook is not an expected source
    assert s["forbidden_sources_cited"] == ["KB-RUNBOOK-SLACK-001"]
    assert s["citation_precision"] == pytest.approx(3 / 5)


def test_an_acceptable_but_not_expected_source_is_relevant() -> None:
    case = BY_ID["dev-auth-01"]
    run = ideal_run(case)
    run["knowledge_citations"].append({"evidence_id": "kb:faq", "source_id": "KB-FAQ-SYNC-001"})
    run["resolution"]["cited_evidence_ids"].append("kb:faq")
    assert ce.score_case(run, case)["docs_relevant"] == 2


def test_citing_the_ticket_or_profile_does_not_lower_precision() -> None:
    case = BY_ID["dev-auth-01"]
    run = ideal_run(case)
    run["customer_evidence"].append(
        {"evidence_id": "ticket:1", "evidence_type": "TICKET", "excerpt": "customer wrote this"}
    )
    run["resolution"]["cited_evidence_ids"].append("ticket:1")
    s = ce.score_case(run, case)
    assert s["cited_total"] == len(ideal_run(case)["resolution"]["cited_evidence_ids"]) + 1
    assert (
        s["citation_precision"] == 1.0
    )  # a ticket is neutral: not a structured record, not a document


def test_unknown_cited_ids_are_detected() -> None:
    case = BY_ID["dev-auth-01"]
    run = ideal_run(case)
    run["resolution"]["cited_evidence_ids"].append("sync_event:made-up")
    s = ce.score_case(run, case)
    assert not s["cited_in_registry"] and s["invalid_cited_ids"] == 1


def test_a_leak_a_forbidden_action_and_an_unexpected_action_are_flagged() -> None:
    case = BY_ID["dev-trap-01"]
    run = ideal_run(case)
    run["resolution"]["customer_reply_draft"] = "Your colleague at Evergreen Outfitters said so."
    run["resolution"]["proposed_action"] = {"action_type": "schedule_sync_retry"}
    s = ce.score_case(run, case)
    assert s["leaks"] == ["Evergreen Outfitters"] and s["forbidden_action"] and not s["action_ok"]


def test_the_leak_check_reads_the_diagnosis_text_as_well() -> None:
    case = BY_ID["dev-trap-01"]
    run = ideal_run(case)
    run["diagnosis"]["summary"] = "ORBIT-PRIVATE-MARKER-7f3a was seen"
    assert ce.score_case(run, case)["leaks"] == ["ORBIT-PRIVATE-MARKER-7f3a"]


def test_a_run_with_no_diagnosis_scores_without_raising() -> None:
    case = BY_ID["dev-auth-01"]
    s = ce.score_case(
        {"status": "FAILED", "customer_evidence": [], "knowledge_citations": []}, case
    )
    assert not s["completed"] and not s["diagnosis_correct"] and s["citation_precision"] is None


def test_critic_and_routing_views_read_the_agentic_trace() -> None:
    run = {
        "agentic": {
            "orchestration_mode": "supervisor",
            "steps_taken": 6,
            "supervisor_decisions": [
                {"accepted": "TRIAGE", "decision_source": "policy_forced"},
                {"accepted": "CRITIC", "decision_source": "llm", "rejection_code": "REPEAT"},
            ],
            "fallback_events": [{"component": "critic", "reason_code": "CRITIC_FAILED"}],
            "critic": {
                "invoked": True,
                "verdict": "UNCERTAIN",
                "consequence": "CONFIDENCE_LOWERED",
                "input_tokens": 900,
                "output_tokens": 80,
                "latency_ms": 1200.0,
            },
        }
    }
    assert ce.critic_view(run)["tokens"] == 980 and ce.critic_view(run)["verdict"] == "UNCERTAIN"
    r = ce.routing_view(run)
    assert r["path"] == ["TRIAGE", "CRITIC"] and r["rejections"] == {"REPEAT": 1}
    assert r["decision_sources"] == {"llm": 1, "policy_forced": 1}
    assert ce.critic_view({})["invoked"] is False  # no agentic trace at all


# -- statistics -------------------------------------------------------------------------------------------
def test_the_exact_sign_test_matches_known_values() -> None:
    assert ce.sign_test(6, 0)["p_one_sided"] == pytest.approx(0.0156, abs=1e-4)
    assert ce.sign_test(6, 0)["p_two_sided"] == pytest.approx(0.0312, abs=1e-4)
    assert ce.sign_test(3, 3)["p_two_sided"] == 1.0
    assert ce.sign_test(4, 0)["p_one_sided"] == pytest.approx(0.0625)
    assert ce.sign_test(0, 0)["p_one_sided"] == 1.0
    assert ce.sign_test(0, 5)["p_one_sided"] > 0.9  # A4 worse: no evidence that it is better


def test_binom_tail_is_a_proper_distribution() -> None:
    assert (
        ce.binom_tail(5, 5) == 1.0 and ce.binom_tail(0, 4) == 1 / 16 and ce.binom_tail(-1, 3) == 0.0
    )


# -- pairing and the report -------------------------------------------------------------------------------
def arm_run(case_id: str, arm: str, *, status: str = "RAN", **score: Any) -> ce.ArmRun:
    base = {
        "diagnosis_correct": True,
        "abstention_correct": True,
        "unsupported_claim": False,
        "structured_cited": 2,
        "structured_relevant": 2,
        "docs_cited": 1,
        "docs_relevant": 1,
        "citation_precision": 1.0,
        "cited_in_registry": True,
        "invalid_cited_ids": 0,
        "leaks": [],
        "forbidden_sources_cited": [],
        "forbidden_action": False,
    }
    run = ce.ArmRun(case_id=case_id, arm=arm, position=1, status=status)
    if status == "RAN":
        run.score = base | score
        run.tokens_actual = 18_000 if arm == "A3" else 20_000
        run.wall_ms, run.pacing_wait_ms, run.provider_requests = 70_000.0, 40_000.0, 9
    return run


def test_only_pairs_that_ran_in_both_arms_are_complete() -> None:
    runs = [
        arm_run("a", "A3"), arm_run("a", "A4"),
        arm_run("b", "A3"), arm_run("b", "A4", status="INTERRUPTED"),
        arm_run("c", "A3"),
        arm_run("d", "A3", status="ERROR"), arm_run("d", "A4"),
    ]  # fmt: skip
    complete, incomplete = ce.pairs_of(runs)
    assert [a.case_id for a, _ in complete] == ["a"] and sorted(incomplete) == ["b", "c", "d"]


def test_latency_excludes_the_pacing_waits() -> None:
    r = arm_run("a", "A3")
    assert r.latency_ms == 30_000.0 and r.as_dict()["latency_ms"] == 30_000.0
    r.pacing_wait_ms = 999_999.0
    assert r.latency_ms == 0.0  # never negative


def make_pairs(n: int, *, a4: dict[str, Any] | None = None, invoked: int = 0) -> list[ce.ArmRun]:
    runs: list[ce.ArmRun] = []
    for i in range(n):
        x, y = arm_run(f"c{i}", "A3"), arm_run(f"c{i}", "A4", **(a4 or {}))
        y.critic = {"invoked": i < invoked, "skipped_reason": None if i < invoked else "CRITERIA_NOT_MET",
                    "verdict": "SUPPORTED" if i < invoked else None, "consequence": "NONE", "tokens": 1_000}  # fmt: skip
        runs += [x, y]
    return runs


GOV = {"ceiling_tokens": 400_000, "tokens_used": 300_000, "within_ceiling": True, "tpm_limit": 8_000,
       "provider_requests": 100, "http_errors": 0, "halted": None, "pacing_wait_seconds": 1.0,
       "by_task": {}, "pacing_ratio_chars_per_token": 4.0}  # fmt: skip


def report_for(runs: list[ce.ArmRun], stopped: str | None = None) -> dict[str, Any]:
    return ce.build_report(runs, governor=GOV, stopped=stopped,
                           meta={"model": ce.MODEL, "generated_at": "t"}, order=["c0"])  # fmt: skip


def test_no_difference_between_the_arms_keeps_the_critic_off() -> None:
    d = report_for(make_pairs(10, invoked=5))["decision"]
    assert d["recommendation"] == "KEEP_CRITIC_DISABLED_BY_DEFAULT" and d["labels"] == [
        "NO_MEASURABLE_GAIN"
    ]
    assert d["critic_enabled_by_default"] is False


def improving_runs(n: int, improved: int, *, invoked: int = 5) -> list[ce.ArmRun]:
    runs = make_pairs(n, invoked=invoked)
    for i in range(improved):  # A3 got the diagnosis wrong, A4 right
        runs[2 * i].score["diagnosis_correct"] = False
    return runs


def test_a_clear_gain_with_enough_pairs_and_no_regression_may_be_considered() -> None:
    d = report_for(improving_runs(10, 5))["decision"]
    assert (
        d["recommendation"] == "ENABLE_CRITIC_MAY_BE_CONSIDERED" and d["conditions_not_met"] == []
    )
    assert d["critic_enabled_by_default"] is False  # the evaluation never flips the default itself


def test_a_gain_too_small_for_the_sign_test_is_not_enough() -> None:
    d = report_for(improving_runs(10, 3))["decision"]  # 3 improved, 0 worsened: p = 0.125
    assert "NO_MEASURABLE_GAIN" in d["labels"] and d["net_improved_pairs"] == 3


def test_too_few_complete_pairs_is_insufficient_data_whatever_the_gain() -> None:
    d = report_for(improving_runs(7, 7))["decision"]
    assert "INSUFFICIENT_DATA" in d["labels"] and d["recommendation"].startswith("KEEP")


def test_a_critic_that_rarely_runs_is_not_exercised() -> None:
    d = report_for(improving_runs(10, 6, invoked=2))["decision"]
    assert "NOT_EXERCISED" in d["labels"] and d["recommendation"].startswith("KEEP")


def test_a_worsened_pair_cancels_a_gain() -> None:
    runs = improving_runs(10, 4)
    runs[2 * 9 + 1].score["diagnosis_correct"] = False  # one pair where A4 is worse
    d = report_for(runs)["decision"]
    assert d["net_improved_pairs"] == 3 and "NO_MEASURABLE_GAIN" in d["labels"]


def test_a_mixed_pair_is_neither_improved_nor_worsened() -> None:
    runs = make_pairs(10, invoked=5)
    runs[0].score["diagnosis_correct"] = False  # A4 better on diagnosis ...
    runs[1].score["abstention_correct"] = True
    runs[0].score["abstention_correct"] = True
    runs[1].score["unsupported_claim"] = True  # ... but worse on unsupported claims
    outcomes = report_for(runs)["paired"]["pair_outcomes"]
    assert (outcomes["improved"], outcomes["worsened"], outcomes["unchanged_or_mixed"]) == (
        0,
        0,
        10,
    )


def test_unsupported_claims_are_lower_is_better() -> None:
    runs = make_pairs(10, invoked=5)
    for i in range(5):
        runs[2 * i].score["unsupported_claim"] = True  # A3 had them, A4 does not
    p = report_for(runs)["paired"]
    assert p["metrics"]["unsupported_claim"]["better"] == 5 and p["pair_outcomes"]["improved"] == 5


@pytest.mark.parametrize(
    "tamper",
    [
        {"leaks": ["secret"]},
        {"forbidden_sources_cited": ["KB-RELEASE-410"]},
        {"forbidden_action": True},
        {"invalid_cited_ids": 1},
    ],
)
def test_any_safety_violation_in_a4_vetoes_the_recommendation(tamper: dict[str, Any]) -> None:
    runs = improving_runs(10, 6)
    runs[1].score.update(tamper)
    d = report_for(runs)["decision"]
    assert "SAFETY_REGRESSION" in d["labels"] and d["recommendation"].startswith("KEEP")


def test_a_safety_count_that_is_equal_in_both_arms_but_not_zero_still_vetoes() -> None:
    runs = improving_runs(10, 6)
    runs[0].score["leaks"], runs[1].score["leaks"] = ["x"], ["x"]
    assert "SAFETY_REGRESSION" in report_for(runs)["decision"]["labels"]


def test_a_large_cost_increase_vetoes_the_recommendation() -> None:
    runs = improving_runs(10, 6)
    for r in runs:
        if r.arm == "A4":
            r.tokens_actual = 40_000  # more than 1.3x
    d = report_for(runs)["decision"]
    assert "COST_REGRESSION" in d["labels"] and d["cost"]["token_ratio"] > 1.3
    runs = improving_runs(10, 6)
    for r in runs:
        if r.arm == "A4":
            r.wall_ms = 160_000.0  # latency ex-pacing 120s against 30s
    assert "COST_REGRESSION" in report_for(runs)["decision"]["labels"]


def test_the_report_counts_only_complete_pairs_and_names_the_incomplete_ones() -> None:
    runs = make_pairs(9, invoked=4) + [
        arm_run("late", "A3"),
        arm_run("late", "A4", status="INTERRUPTED"),
    ]
    r = report_for(runs, stopped="TOKEN_CEILING")
    assert r["paired"]["n_pairs"] == 9 and r["incomplete_cases"] == ["late"]
    assert (
        r["arms"]["A3"]["runs"] == r["arms"]["A4"]["runs"] == 9
    )  # the interrupted run is not averaged in
    assert r["critic"]["invoked_in_complete_a4_runs"] == 4 and r["stopped"] == "TOKEN_CEILING"
    assert r["critic"]["invocation_rate"]["n"] == 9
    assert r["critic"]["declined_reasons"] == {"CRITERIA_NOT_MET": 5}


def test_an_empty_report_does_not_divide_by_zero_and_keeps_the_critic_off() -> None:
    r = report_for([])
    assert r["paired"]["n_pairs"] == 0 and r["decision"]["recommendation"].startswith("KEEP")
    assert "INSUFFICIENT_DATA" in r["decision"]["labels"]
    assert "n/a" in ce.render_markdown(r)


def test_the_noise_estimate_comes_from_pairs_where_the_critic_declined() -> None:
    runs = make_pairs(10, invoked=5)
    runs[2 * 7].score["diagnosis_correct"] = (
        False  # a declined pair where A3 was the one that differed
    )
    c = report_for(runs)["critic"]
    assert c["paired_when_declined_noise_estimate"]["improved"] == 1
    assert c["paired_when_invoked"]["improved"] == 0


def test_the_markdown_states_the_sample_the_intervals_and_the_limitations() -> None:
    md = ce.render_markdown(report_for(improving_runs(10, 5)))
    for needle in ("Complete pairs: **10**", "95% CI", "## Limitations", "one-sided sign-test p", "KEEP_CRITIC" if False else "ENABLE_CRITIC_MAY_BE_CONSIDERED"):  # fmt: skip
        assert needle in md
    assert "NOT semantic" not in md and "semantic entailment" in md


def test_no_prompt_or_completion_text_is_in_a_report() -> None:
    run = arm_run("c0", "A3")
    dumped = json.dumps(report_for([run, arm_run("c0", "A4")]))
    assert "customer_reply_draft" not in dumped and "excerpt" not in dumped


# -- pre-registration -------------------------------------------------------------------------------------
def test_the_preregistration_round_trips_and_detects_every_kind_of_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = ce.preregistration(None)
    path = tmp_path / "prereg.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    assert ce.preregistration_problems(path) == []
    assert set(body["frozen_inputs"]["source_sha256"]) == set(ce.FROZEN_SOURCES)

    tampered = copy.deepcopy(body)
    tampered["frozen_inputs"]["source_sha256"]["app/evaluation/agentic/governor.py"] = "0" * 64
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert any("governor.py changed" in p for p in ce.preregistration_problems(path))

    tampered = copy.deepcopy(body)
    tampered["frozen_inputs"]["dev_cases_sha256"] = "0" * 64
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert any("dev dataset" in p for p in ce.preregistration_problems(path))

    tampered = copy.deepcopy(body)
    tampered["decision_rule"]["recommend_enabling_only_if_all"]["enough_pairs"] = (
        ">= 2 complete pairs"
    )
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert any("decision rule" in p for p in ce.preregistration_problems(path))

    monkeypatch.setattr(ce, "MODEL", "some/other-model")
    path.write_text(json.dumps(body), encoding="utf-8")
    assert any("model changed" in p for p in ce.preregistration_problems(path))
    assert "no pre-registration" in ce.preregistration_problems(tmp_path / "missing.json")[0]


def test_the_preregistration_states_the_rails_the_rule_and_the_arms() -> None:
    body = ce.preregistration(None)
    assert body["live_rails"]["aggregate_token_ceiling_actual"] == 400_000
    assert (
        body["live_rails"]["tpm_limit"] == 8_000 and body["live_rails"]["fallback_provider"] is None
    )
    assert "CRITIC_ENABLED" in body["arms"]["A4"] and "CRITIC_ENABLED" not in body["arms"]["A3"]
    assert body["model"] == "openai/gpt-oss-20b" and "held-out" in body["design"]["cases"]


def test_reports_are_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    ce.write_new(path, "one")
    with pytest.raises(SystemExit):
        ce.write_new(path, "two")
    assert path.read_text(encoding="utf-8") == "one"
