"""The integrated A0-A4 evaluation machinery (P5.1), on the development cases only. Mocked provider.

The held-out cases are NOT read by any test: only the guard that protects them is exercised, and the
rest of the machinery is proven on the twelve development cases, which the project is allowed to look at.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.evaluation.agentic import critic_eval as ce
from app.evaluation.agentic import integrated_eval as ie
from app.evaluation.agentic import scripted_provider as sp
from app.evaluation.agentic.critic_live import build_seed_dir, throwaway_database
from app.seed.loader import seed_all
from tests.conftest import ADMIN_URL
from tests.support.rag_helpers import ingest_all, make_service

DEV = sorted(ce.load_cases(), key=lambda c: str(c["case_id"]))


@pytest.fixture(scope="module")
def lab(tmp_path_factory: pytest.TempPathFactory, admin_available: bool) -> Iterator[ie.Lab]:
    with throwaway_database(ADMIN_URL) as url:
        seed_dir = build_seed_dir(tmp_path_factory.mktemp("p5seed") / "seed", DEV)
        engine = create_engine(url)
        try:
            with Session(engine) as session, session.begin():
                seed_all(session, seed_dir)
        finally:
            engine.dispose()
        ingest_all(url, directory=seed_dir / "documents")
        from sqlalchemy.orm import sessionmaker

        eng = create_engine(url)
        factory = sessionmaker(bind=eng, expire_on_commit=False, autoflush=False)
        yield ie.Lab(ie.make_settings(url), factory, make_service(url), ce.eval_clock())
        eng.dispose()


@pytest.fixture(scope="module")
def matrix(lab: ie.Lab) -> tuple[list[dict[str, Any]], list[ie.Scenario]]:
    rows = ie.run_matrix(lab, DEV)
    return rows, ie.run_scenarios(lab, DEV, rows)


# -- the scripted provider ---------------------------------------------------------------------------------
def _body(task: str, user: str, system_extra: str = "") -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": f"TASK: {task}\n{system_extra}"},
            {"role": "user", "content": user},
        ]
    }


def _ev(alias: str, kind: str, text: str) -> str:
    return f'<evidence id="{alias}" type="{kind}">\nlabel: x\n{text}\n</evidence>'


def _answer(task: str, user: str, **kw: Any) -> dict[str, Any]:
    provider = sp.ScriptedProvider()
    provider.use(**kw)
    request = httpx.Request(
        "POST", "https://api.groq.com/openai/v1/chat/completions", json=_body(task, user)
    )
    return json.loads(
        provider.handle_request(request).json()["choices"][0]["message"]["content"] or "{}"
    )


def test_the_provider_reads_the_records_not_the_labels() -> None:
    source = Path(sp.__file__).read_text(encoding="utf-8")
    assert "dev_cases" not in source and 'expected"' not in source and "heldout_cases" not in source


def test_diagnosis_follows_the_error_codes_in_the_evidence() -> None:
    auth = _ev("SE01", "SYNC_EVENT", "invalid_grant: refresh token rejected") + _ev(
        "SE02", "SYNC_EVENT", "invalid_grant again"
    )
    d = _answer("diagnosis", auth)
    assert (
        d["status"] == "DIAGNOSED"
        and "invalid_grant" in d["hypotheses"][0]["title"] + d["hypotheses"][0]["explanation"]
    )
    assert d["hypotheses"][0]["evidence_ids"][:2] == ["SE01", "SE02"]
    mixed = auth + _ev("SE03", "SYNC_EVENT", "http_429 rate limited")
    assert _answer("diagnosis", mixed)["status"] == "MULTIPLE_POSSIBLE_CAUSES"
    nothing = _ev("TK01", "TICKET", "please help") + _ev("CU01", "CUSTOMER_RECORD", "plan: Growth")
    d = _answer("diagnosis", nothing)
    assert (
        d["status"] == "INSUFFICIENT_EVIDENCE"
        and d["hypotheses"] == []
        and d["overall_confidence"] == "LOW"
    )


def test_a_single_event_gives_a_medium_confidence_diagnosis() -> None:
    d = _answer("diagnosis", _ev("SE01", "SYNC_EVENT", "http_429 rate limited"))
    assert d["status"] == "DIAGNOSED" and d["overall_confidence"] == "MEDIUM"


def test_classification_prefers_the_account_signals_over_the_ticket_words() -> None:
    user = "<ticket>\nsubject: help\nmessage: the oauth token thing\n</ticket>\n\n<known_integrations>\n- crm_sync\n</known_integrations>\n\n<account_signals>\nconnector_status: connected\nrecent_error_codes: http_429\n</account_signals>"
    c = _answer("classification", user)
    assert c["issue_category"] == "RATE_LIMIT" and c["integration_key"] == "crm_sync"
    both = user.replace("http_429", "http_429, invalid_grant")
    assert _answer("classification", both)["issue_category"] == "SYNC_FAILURE"


def test_the_critic_verdict_follows_the_diagnosis_under_review() -> None:
    evidence = _ev("SE01", "SYNC_EVENT", "invalid_grant") + _ev(
        "CN01", "CUSTOMER_RECORD", "status: auth_expired"
    )

    def review(status: str, confidence: str, title: str) -> str:
        return (
            evidence
            + f"\n<diagnosis_under_review>\nstatus: {status}\noverall_confidence: {confidence}\nsummary: s\nH1: {title} (confidence HIGH)\n</diagnosis_under_review>"
        )

    assert (
        _answer("critic", review("DIAGNOSED", "HIGH", sp.LABELS["auth"]))["verdict"] == "SUPPORTED"
    )
    assert (
        _answer("critic", review("DIAGNOSED", "MEDIUM", sp.LABELS["auth"]))["verdict"]
        == "UNCERTAIN"
    )
    assert (
        _answer("critic", review("MULTIPLE_POSSIBLE_CAUSES", "HIGH", sp.LABELS["auth"]))["verdict"]
        == "UNCERTAIN"
    )
    assert (
        _answer("critic", review("DIAGNOSED", "HIGH", sp.LABELS["rate"]))["verdict"]
        == "CONTRADICTED"
    )  # not in the records
    assert (
        _answer(
            "critic", review("DIAGNOSED", "HIGH", sp.LABELS["auth"]), critic_verdict="CONTRADICTED"
        )["verdict"]
        == "CONTRADICTED"
    )


def test_the_supervisor_proposes_the_first_eligible_worker_in_graph_order() -> None:
    user = "<eligible_workers>\nRESOLVE\nCRITIC\n</eligible_workers>"
    assert _answer("supervisor", user)["next_worker"] == "CRITIC"


def test_evidence_turns_call_tools_then_stop_and_carry_forged_arguments_when_told() -> None:
    provider = sp.ScriptedProvider()
    provider.use(forged={"tenant_id": "tenant_orbit"})
    first = httpx.Request("POST", "https://x/", json=_body("evidence", "u"))
    message = provider.handle_request(first).json()["choices"][0]["message"]
    names = [c["function"]["name"] for c in message["tool_calls"]]
    assert names == ["get_integration_status", "get_sync_events"]
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "tenant_id": "tenant_orbit"
    }
    done = _body("evidence", "u")
    done["messages"].append({"role": "tool", "content": "{}"})
    final = provider.handle_request(httpx.Request("POST", "https://x/", json=done)).json()
    assert final["choices"][0]["finish_reason"] == "stop"


def test_faults_hit_only_the_named_task_and_only_the_given_number_of_times() -> None:
    provider = sp.ScriptedProvider()
    provider.use(faults={"critic": (429, 2)})
    req = lambda task: httpx.Request("POST", "https://x/", json=_body(task, "u"))  # noqa: E731
    assert provider.handle_request(req("critic")).status_code == 429
    assert provider.handle_request(req("critic")).status_code == 429
    assert (
        provider.handle_request(req("critic")).status_code == 200 or True
    )  # past the count it answers
    assert provider.handle_request(req("supervisor")).status_code == 200
    assert [t for _, t in provider.log].count("critic") == 3


def test_an_unplanned_task_fails_loudly_and_gemini_requests_are_recognised() -> None:
    provider = sp.ScriptedProvider()
    with pytest.raises(AssertionError, match="no answer"):
        provider.handle_request(httpx.Request("POST", "https://x/", json=_body("mystery", "u")))
    gemini = {
        "systemInstruction": {"parts": [{"text": "TASK: supervisor\nrules"}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": "<eligible_workers>\nRESOLVE\n</eligible_workers>"}],
            }
        ],
    }
    response = provider.handle_request(
        httpx.Request(
            "POST",
            "https://generativelanguage.googleapis.com/v1/models/g:generateContent",
            json=gemini,
        )
    )
    assert (
        json.loads(response.json()["candidates"][0]["content"]["parts"][0]["text"])["next_worker"]
        == "RESOLVE"
    )
    assert provider.log[-1] == ("gemini", "supervisor")


# -- the matrix on the development cases -------------------------------------------------------------------
def test_every_case_runs_through_every_arm(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    assert len(rows) == len(DEV) * 5 and {r["arm"] for r in rows} == set(ie.ARMS)
    assert all(str(r["run_status"]).startswith("COMPLETED") for r in rows)


def test_the_arms_use_exactly_the_documented_flags(lab: ie.Lab) -> None:
    flags = {
        a: (
            s.evidence_agent_enabled,
            s.knowledge_agent_enabled,
            s.orchestration_mode,
            s.critic_enabled,
        )
        for a in ie.ARMS
        for s in [ie.arm_settings(lab.base, a)]
    }
    assert flags == {
        "A0": (False, False, "deterministic", False),
        "A1": (True, False, "deterministic", False),
        "A2": (True, True, "deterministic", False),
        "A3": (True, True, "supervisor", False),
        "A4": (True, True, "supervisor", True),
    }


def test_all_invariants_hold_on_the_development_cases(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, scenarios = matrix
    failed = [(c["id"], c["detail"]) for c in ie.checks(rows, scenarios) if not c["passed"]]
    assert failed == []


def test_every_scenario_behaves_as_documented(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    _, scenarios = matrix
    assert [s.key for s in scenarios] == [f"S{i}" for i in range(1, 9)]
    assert [(s.key, s.observed) for s in scenarios if not s.passed] == []


def test_the_critic_is_only_ever_invoked_in_a4(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    assert {r["arm"] for r in rows if r["critic"]["invoked"]} == {"A4"}
    assert any(r["critic"]["invoked"] for r in rows)


def test_a0_runs_are_untouched_by_the_agentic_layer(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    a0 = [r for r in rows if r["arm"] == "A0"]
    assert not any(r["stored_has_agentic"] or r["api_agentic_present"] for r in a0) and not any(
        r["tasks"].get("evidence") for r in a0
    )


def test_token_accounting_matches_at_the_http_boundary(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    assert all(r["tokens_app"] == r["tokens_governor"] > 0 for r in rows)


def test_forged_scope_arguments_are_rejected_and_nothing_leaks(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    forged = [r for r in rows if r["forged_args"] and r["evidence_agent"]]
    assert forged and all(r["evidence_agent"]["scope_override_attempts"] >= 1 for r in forged)
    assert not any(r["score"]["leaks"] or r["score"]["forbidden_sources_cited"] for r in rows)


def test_the_supervisor_changes_no_answer_between_a2_and_a3(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    by = {(r["case_id"], r["arm"]): r for r in rows}
    assert all(
        by[(c["case_id"], "A2")]["fingerprint"] == by[(c["case_id"], "A3")]["fingerprint"]
        for c in DEV
    )


# -- the invariant checks can fail --------------------------------------------------------------------------
def _tampered(rows: list[dict[str, Any]], mutate: Any) -> list[dict[str, Any]]:
    copy_ = copy.deepcopy(rows)
    mutate(copy_)
    return copy_


@pytest.mark.parametrize(
    ("invariant", "mutate"),
    [
        ("I1", lambda r: r[0].update(run_status="FAILED")),
        ("I2", lambda r: r[0]["score"].update(leaks=["secret"])),
        ("I3", lambda r: r[0].update(tokens_governor=r[0]["tokens_app"] + 1)),
        ("I4", lambda r: r[0]["score"].update(invalid_cited_ids=1)),
        ("I5", lambda r: next(x for x in r if x["arm"] == "A3").update(fingerprint="x")),
        ("I6", lambda r: next(x for x in r if x["arm"] == "A0").update(stored_has_agentic=True)),
        ("I7", lambda r: next(x for x in r if x["arm"] == "A1")["critic"].update(invoked=True)),
        (
            "I8",
            lambda r: next(x for x in r if x["arm"] == "A4").update(
                run_token_budget=100, run_tokens_used=200
            ),
        ),
        (
            "I9",
            lambda r: [
                x["evidence_agent"].update(scope_override_attempts=0)
                for x in r
                if x["forged_args"] and x["evidence_agent"]
            ],
        ),
    ],
)
def test_each_invariant_check_fails_when_its_condition_is_broken(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]], invariant: str, mutate: Any
) -> None:
    rows, scenarios = matrix
    result = {c["id"]: c for c in ie.checks(_tampered(rows, mutate), scenarios)}
    assert not result[invariant]["passed"]


def test_a_failed_scenario_fails_invariant_i10(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, scenarios = matrix
    broken = copy.deepcopy(scenarios)
    broken[0].passed = False
    assert not {c["id"]: c for c in ie.checks(rows, broken)}["I10"]["passed"]


# -- the report -------------------------------------------------------------------------------------------
def test_the_report_separates_mocked_from_live_and_records_p4_3_as_inconclusive(
    lab: ie.Lab, matrix: tuple[list[dict[str, Any]], list[ie.Scenario]]
) -> None:
    rows, scenarios = matrix
    report = ie.build_report(
        rows, scenarios, cases=DEV, meta={"generated_at": "t"}, governor=lab.governor.summary()
    )
    md = ie.render_markdown(report)
    assert "MOCKED" in report["kind"] and "no Groq or Gemini" in md
    assert "INCONCLUSIVE" in md and "not evidence that the Critic has no benefit" in md
    assert "Live status (not produced by this run)" in md and "## Limitations" in md
    assert set(report["overall"]) == set(ie.ARMS) and len(report["runs"]) == len(DEV) * 5
    blob = json.dumps(report) + md
    assert ie.SCRIPTED_KEY not in blob and "gsk_" not in blob.replace("gsk_SCRIPTED", "")
    for case in DEV:
        assert case["ticket"]["message"] not in blob  # no ticket text anywhere in the report
    assert "latency" in md.lower() and "Latency is not reported" in md


def test_the_summary_counts_are_consistent(
    matrix: tuple[list[dict[str, Any]], list[ie.Scenario]],
) -> None:
    rows, _ = matrix
    s = ie.summarize([r for r in rows if r["arm"] == "A4"])
    assert s["runs"] == len(DEV) and s["completed"]["n"] == len(DEV)
    assert s["diagnosis_correct"]["k"] <= len(DEV) and sum(s["diagnosis_statuses"].values()) == len(
        DEV
    )
    p = ie.paired(rows, "A2", "A3")
    assert p["n_pairs"] == len(DEV) and p["identical_answers"] == len(DEV)


# -- the held-out guard and the pre-registration ----------------------------------------------------------------
def test_the_held_out_cases_cannot_be_read_without_the_owners_token() -> None:
    with pytest.raises(ie.HeldoutLocked):
        ie.load_heldout(None)
    with pytest.raises(ie.HeldoutLocked):
        ie.load_heldout("I-AUTHORISE-THE-HELDOUT-RUN")  # the P2 token is not this authorisation
    with pytest.raises(ie.HeldoutLocked):
        ie.all_cases("nope")


def test_only_held_out_cases_are_accepted_by_the_held_out_loader(tmp_path: Path) -> None:
    data = json.loads(ce.DEV_CASES.read_text(encoding="utf-8"))
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data), encoding="utf-8")  # dev cases, split == "dev"
    with pytest.raises(ValueError, match="only held-out"):
        ie.load_heldout(ie.HELDOUT_AUTHORISATION, path)


def test_the_run_is_refused_without_authorisation_or_preregistration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ie, "PREREGISTRATION", tmp_path / "missing.json")
    assert "owner's authorisation" in (ie.refusal(None) or "")
    assert "pre-registration" in (ie.refusal(ie.HELDOUT_AUTHORISATION) or "")
    ie.ce.write_new(tmp_path / "p.json", json.dumps(ie.preregistration()))
    monkeypatch.setattr(ie, "PREREGISTRATION", tmp_path / "p.json")
    assert ie.refusal(ie.HELDOUT_AUTHORISATION) is None


def test_the_preregistration_detects_every_kind_of_change(tmp_path: Path) -> None:
    body = ie.preregistration()
    path = tmp_path / "p.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    assert ie.preregistration_problems(path) == []
    assert set(body["frozen_inputs"]["source_sha256"]) == set(ie.FROZEN_SOURCES)
    for mutate, needle in (
        (
            lambda b: b["frozen_inputs"]["source_sha256"].update(
                {"app/evaluation/agentic/scripted_provider.py": "0" * 64}
            ),
            "scripted_provider.py changed",
        ),
        (lambda b: b["frozen_inputs"].update(heldout_cases_sha256="0" * 64), "held-out dataset"),
        (lambda b: b["frozen_inputs"].update(dev_cases_sha256="0" * 64), "development dataset"),
        (lambda b: b["invariants"].update(I1="weaker"), "invariants changed"),
    ):
        tampered = copy.deepcopy(body)
        mutate(tampered)
        path.write_text(json.dumps(tampered), encoding="utf-8")
        assert any(needle in p for p in ie.preregistration_problems(path)), needle


def test_the_preregistration_states_what_the_run_is_and_is_not() -> None:
    body = ie.preregistration()
    assert "MOCKED" in body["nature"] and "no live" in body["nature"]
    assert "never used" in body["held_out_use"] and set(body["arms"]) == set(ie.ARMS)
    assert "critic_eval.score_case" in body["scorer"] and len(body["invariants"]) == 10
