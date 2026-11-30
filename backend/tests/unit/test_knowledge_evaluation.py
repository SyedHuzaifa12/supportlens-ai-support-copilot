"""The Knowledge Agent evaluation tooling: dataset locking, calibration rules, the scripted rewriter,
report protection and the held-out guard (docs/09 section 7.3). No database, no models, no network."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from app.evaluation.agentic import __main__ as cli
from app.evaluation.agentic import knowledge as kn
from app.schemas.analysis import KnowledgeCitation


def tq(
    i: int, expected: tuple[str, ...] = ("KB-A",), tenant: str = "tenant_northstar"
) -> kn.TicketQuery:
    return kn.TicketQuery(
        id=f"q{i}",
        split="dev",
        category="auth",
        tenant=tenant,
        integration_key="crm_sync",
        product_version="4.2",
        query="Sync stopped",
        expected=expected,
        acceptable=(),
        forbidden=(),
    )


def probe(i: int, score: float | None, docs: int, *, hit: bool, expected: bool = True) -> kn.Probe:
    q = tq(i, ("KB-A",) if expected else ())
    cits = [
        KnowledgeCitation(
            evidence_id=f"kb:{uuid.UUID(int=i * 10 + d)}",
            chunk_id=uuid.UUID(int=i * 10 + d),
            document_id=uuid.UUID(int=i * 100 + d),
            source_id="KB-A" if (hit and d == 0) else f"KB-{i}-{d}",
            document_title="t",
            document_type="runbook",
            final_rank=d + 1,
            score=score or 0.0,
            score_kind="cross_encoder",
            excerpt="e",
        )
        for d in range(docs)
    ]
    p = kn._summarise(q, cits)
    if score is None:
        p.top_score = None
    return p


# -- the splits ------------------------------------------------------------------------------------------------------
def test_the_dev_loader_returns_only_dev_queries() -> None:
    queries = kn.load_ticket_queries(kn.DEV)
    assert queries and {q.split for q in queries} == {"dev"}
    assert len({q.id for q in queries}) == len(queries)


def test_the_heldout_split_needs_the_owners_confirmation(tmp_path: Path) -> None:
    for token in (None, "", "yes", "i-authorise-the-heldout-run"):
        with pytest.raises(kn.HeldoutLocked):
            kn.load_ticket_queries(kn.HELDOUT, confirmation=token)
    with pytest.raises(ValueError):
        kn.load_ticket_queries("test")
    # the token path works (on a private copy, so this test never reads the frozen held-out file)
    copy = tmp_path / "q.json"
    copy.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "h1", "origin": "standalone", "split": "heldout", "category": "auth",
                        "tenant": "tenant_northstar", "integration_key": "crm_sync",
                        "product_version": "4.2", "query": "x", "expected_sources": ["KB-A"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )  # fmt: skip
    got = kn.load_ticket_queries(kn.HELDOUT, path=copy, confirmation=kn.HELDOUT_CONFIRMATION)
    assert [q.id for q in got] == ["h1"]


def test_the_experiment_is_locked_without_the_token() -> None:
    from app.evaluation.agentic import heldout as H

    llm = H.BudgetedLLM(inner=None)  # type: ignore[arg-type]  # never reached
    with pytest.raises(kn.HeldoutLocked):
        H.run_experiment(  # type: ignore[arg-type]
            None, None, llm, confirmation=None, weak_score_threshold=None, min_distinct_docs=None
        )
    assert llm.calls == 0


def test_there_is_no_unbudgeted_path_to_the_heldout_split() -> None:
    assert not hasattr(kn, "run_heldout") and not hasattr(kn, "llm_rewriter")


def test_the_cli_refuses_the_heldout_split_without_the_token_before_touching_anything(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    touched: list[str] = []
    monkeypatch.setattr(cli, "get_settings", lambda: touched.append("settings"))
    assert cli.main(["heldout"]) == 2
    assert cli.main(["heldout", "--confirm-heldout", "nope"]) == 2
    assert touched == []  # no settings, engine or model was even built
    assert "refused" in capsys.readouterr().err


def test_the_heldout_run_needs_the_live_opt_in_as_well(monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    ok = argparse.Namespace(confirm_heldout=kn.HELDOUT_CONFIRMATION)
    monkeypatch.delenv("RUN_LIVE_GROQ_TESTS", raising=False)
    assert "RUN_LIVE_GROQ_TESTS" in (cli.heldout_refusal(ok) or "")
    monkeypatch.setenv("RUN_LIVE_GROQ_TESTS", "1")
    assert cli.heldout_refusal(ok) is None
    assert cli.heldout_refusal(argparse.Namespace(confirm_heldout="x")) is not None


def test_the_live_run_forces_no_retries_no_repairs_no_fallback() -> None:
    from tests.conftest import make_settings

    base = make_settings(
        "postgresql+psycopg://u:p@h/d", llm_max_retries=2, llm_max_repair_attempts=2
    )
    live = cli.live_settings(base)
    assert (live.llm_max_retries, live.llm_max_repair_attempts) == (0, 0)
    assert live.llm_fallback_provider == "" and live.llm_reasoning_effort == "low"
    assert base.llm_max_retries == 2  # the caller's settings are untouched


def test_dev_commands_only_ever_load_the_dev_split(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(
        cli.kn, "load_ticket_queries", lambda split, **_kw: seen.append(split) or [tq(1)]
    )
    monkeypatch.setattr(cli.kn, "probe_first_pass", lambda *_a: probe(1, 1.0, 2, hit=True))
    monkeypatch.setattr(
        cli.kn, "evaluate_retry_path", lambda *_a, **_k: {"rows": [], "summary": {}}
    )
    settings = type(
        "S",
        (),
        {
            "knowledge_weak_score_threshold": None,
            "knowledge_min_distinct_docs": None,
            "retrieval_final_top_k": 5,
            "reranker_enabled": True,
        },
    )()
    service = type(
        "Svc",
        (),
        {
            "embedder": type(
                "E", (), {"identity": type("I", (), {"model": "m", "revision": "r"})()}
            )()
        },
    )()
    cli.calibrate_dev(None, service, None, settings)  # type: ignore[arg-type]
    cli.retry_mocked_dev(None, service, None, settings)  # type: ignore[arg-type]
    assert seen and set(seen) == {"dev"}


def test_reports_are_never_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "r.json"
    cli.write_new(target, {"a": 1})
    with pytest.raises(SystemExit):
        cli.write_new(target, {"a": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}


# -- calibration rules ------------------------------------------------------------------------------------------------
def test_no_first_pass_misses_means_no_threshold_is_supported() -> None:
    probes = [probe(i, float(i), 3, hit=True) for i in range(1, 12)]
    c = kn.calibrate(probes)
    assert c["counts"]["first_pass_misses"] == 0
    assert c["w2_low_top_score"]["supported"] is None and "misses" in c["w2_low_top_score"]["why"]
    assert c["w3_thin_coverage"]["supported"] is None
    assert c["w1_no_results"]["fires_on"] == []


def test_a_threshold_is_supported_only_if_it_meets_the_preset_limits() -> None:
    misses = [probe(i, -6.0 - i, 2, hit=False) for i in range(1, 7)]  # 6 low-scoring misses
    hits = [probe(i, 3.0 + i, 3, hit=True) for i in range(20, 27)]  # 7 high-scoring hits
    c = kn.calibrate(misses + hits)
    w2 = c["w2_low_top_score"]
    assert w2["supported"] is not None and w2["supported"] - 10 < -7.0  # a real, low threshold
    row = next(r for r in w2["sweep"] if r["threshold"] == w2["supported"])
    assert row["miss_recall"] >= kn.RULES["min_miss_recall"]
    assert row["false_retry_rate"] <= kn.RULES["max_false_retry_rate"]


def test_overlapping_scores_do_not_support_any_threshold() -> None:
    misses = [probe(i, float(i), 2, hit=False) for i in range(1, 8)]
    hits = [probe(i + 20, float(i), 2, hit=True) for i in range(1, 8)]  # the same score range
    assert kn.calibrate(misses + hits)["w2_low_top_score"]["supported"] is None


def test_too_few_hits_or_misses_is_reported_not_guessed() -> None:
    few = [probe(1, -5.0, 2, hit=False)] + [probe(i, 5.0, 3, hit=True) for i in range(2, 9)]
    c = kn.calibrate(few)
    assert c["w2_low_top_score"]["supported"] is None
    assert "1 first-pass misses" in c["w2_low_top_score"]["why"]


def test_unanswerable_queries_are_not_counted_as_misses() -> None:
    probes = [probe(i, -9.0, 2, hit=False, expected=False) for i in range(1, 9)]
    c = kn.calibrate(probes)
    assert c["counts"]["first_pass_misses"] == 0 and c["counts"]["unanswerable"] == 8


def test_the_decision_limits_are_the_ones_fixed_in_advance() -> None:
    assert kn.RULES == {
        "min_misses": 5,
        "min_hits": 5,
        "min_miss_recall": 0.8,
        "max_false_retry_rate": 0.2,
    }


# -- the scripted stand-in ------------------------------------------------------------------------------------------
def test_the_scripted_rewriter_is_deterministic_and_never_sees_the_answer() -> None:
    q = "Connector shows auth_expired and logs say invalid_grant. The sync keeps failing since Sunday."
    a, b = kn.scripted_rewrite(q), kn.scripted_rewrite(q)
    assert a == b and a.strategy == "USE_ERROR_CODES"
    assert a.rewritten_query.startswith("auth_expired invalid_grant")
    plain = kn.scripted_rewrite("Contacts arriving hours late and nothing changes in the CRM")
    assert plain.strategy == "SIMPLIFY" and "contacts" in plain.rewritten_query
    assert kn.scripted_rewrite("a b").rewritten_query  # never empty
    import inspect

    assert list(inspect.signature(kn.scripted_rewrite).parameters) == ["query"]


# -- the retry-path summary --------------------------------------------------------------------------------------------
def test_summarise_arm_flags_a_lowered_hit_and_a_violation() -> None:
    def row(i: int, b: float, a: float | None, *, forbidden: bool = False) -> dict[str, Any]:
        r: dict[str, Any] = {
            "id": f"q{i}",
            "weak": False,
            "retried": a is not None,
            "rewrite_outcome": "RETRIED" if a is not None else None,
            "before": {"hit@5": b, "mrr": b, "forbidden_in_top5": [], "cross_tenant": []},
        }
        if a is not None:
            r["after"] = {
                "hit@5": a, "mrr": a,
                "forbidden_in_top5": ["KB-X"] if forbidden else [], "cross_tenant": [],
            }  # fmt: skip
        return r

    s = kn.summarise_arm(
        [row(1, 1.0, 0.0), row(2, 0.0, 1.0), row(3, 1.0, 1.0, forbidden=True), row(4, 1.0, None)]
    )
    sub = s["retried_subset"]
    assert (
        sub["hit_lowered"] == ["q1"]
        and sub["hit_improved"] == ["q2"]
        and sub["mrr_lowered"] == ["q1"]
    )
    assert s["forbidden_violations_after"] == 1 and s["retries_performed"] == 3
    assert s["retry_rate"] == 0.75
