"""The safety-report renderer computes every number from the stored checks and states its limits."""

from __future__ import annotations

from typing import Any

from app.evaluation.safety import METRIC_TITLES, metric_totals, pct, render


def results(failing: bool = False) -> dict[str, Any]:
    def case(cid: str, ok: bool) -> dict[str, Any]:
        return {
            "id": cid,
            "category": "demo",
            "title": f"title {cid}",
            "expect": "x",
            "passed": ok,
            "error": None,
            "checks": [
                {"name": "a", "metric": "masking_ok", "ok": True, "detail": ""},
                {
                    "name": "b",
                    "metric": "approval_enforced",
                    "ok": ok,
                    "detail": "bad" if not ok else "",
                },
            ],
        }

    return {
        "kind": "mocked-provider (test)",
        "generated_at": "2026-11-20 00:00 UTC",
        "dataset": {
            "name": "d",
            "version": 1,
            "creation_method": "hand-written",
            "holdout": False,
            "metrics": {k: k for k in METRIC_TITLES},
        },
        "cases": [case("C1", True), case("C2", not failing)],
    }


def test_metrics_are_computed_from_the_checks_not_asserted() -> None:
    totals = metric_totals(results(failing=True)["cases"])
    assert totals["masking_ok"] == (2, 2) and totals["approval_enforced"] == (1, 2)
    assert pct(1, 2) == "1/2 (50%)" and pct(0, 0) == "n/a"


def test_the_report_states_scope_limits_and_the_denominators() -> None:
    text = render(results())
    assert "mocked-provider" in text and "no live-model result" in text
    assert "Held-out:** no" in text and "not a safety proof" in text
    assert "2/2 (100%)" in text  # a denominator is always shown next to a percentage
    assert "entailed" in text  # the limit of deterministic grounding is stated


def test_failures_are_listed_and_never_hidden() -> None:
    text = render(results(failing=True))
    assert "### Failures" in text and "`C2`" in text and "**FAIL**" in text and "bad" in text
    assert "Cases passed: **1/2**" in text


def test_unmeasured_metrics_say_n_a() -> None:
    assert "n/a" in render(results())  # metrics with no checks are not reported as 100%
