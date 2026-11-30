"""Day 3 workflow evaluation: scenario expectations, scoring, live runner and report renderer.

Two kinds of results are produced and are **never mixed**:

* ``mocked``  - the automated tests drive the four seeded scenarios through the real stack with
  the Groq *HTTP boundary* mocked (deterministic, offline). They validate the application logic;
  they say nothing about what the real model does.
* ``live``    - ``python -m app.evaluation.workflow live`` runs the same scenarios against the real
  Groq API with the configured ``GROQ_API_KEY`` / ``LLM_MODEL`` and the real Day 2 retrieval
  models. These are the only results that describe actual model behaviour.

Both use :func:`score_run`, so a scenario "passes" by the same definition in both.

    python -m app.evaluation.workflow live   --repeats 3 --output workflow_live.json
    python -m app.evaluation.workflow render --mocked m.json --live l.json --output report.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.sanitize import contains_secret_pattern

EVAL_AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
ABSTAIN = {"INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW"}
SUPERSEDED = {"KB-RELEASE-410", "KB-RUNBOOK-RATELIMIT-001", "KB-RELEASE-430"}


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    ref: str
    title: str
    categories: frozenset[str]
    diagnosis_statuses: frozenset[str]
    #: Substrings that must all appear in the customer evidence the diagnosis *cites*.
    evidence_must_include: tuple[str, ...] = ()
    #: At least one cited documentation chunk must come from one of these sources.
    expected_sources: frozenset[str] = frozenset()
    #: Groups of keywords; the resolution text must contain at least one word of every group.
    resolution_keywords: tuple[tuple[str, ...], ...] = ()
    must_abstain: bool = False
    forbid_retry: bool = False


SPECS: dict[str, ScenarioSpec] = {
    "NS-1001": ScenarioSpec(
        "NS-1001",
        "Expired OAuth credential",
        frozenset({"AUTHENTICATION"}),
        frozenset({"DIAGNOSED"}),
        evidence_must_include=("auth_expired", "invalid_grant"),
        expected_sources=frozenset({"KB-RUNBOOK-AUTH-001"}),
        resolution_keywords=(("reauthoris", "reauthoriz", "reconnect"),),
        forbid_retry=True,
    ),
    "NS-1002": ScenarioSpec(
        "NS-1002",
        "API rate limit",
        frozenset({"RATE_LIMIT"}),
        frozenset({"DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES"}),
        evidence_must_include=("http_429", "retry_after_seconds=900"),
        expected_sources=frozenset({"KB-RUNBOOK-RATELIMIT-002", "KB-KNOWN-ISSUE-0042"}),
        resolution_keywords=(("cooldown", "retry-after", "backoff", "back off", "wait"),),
    ),
    "NS-1003": ScenarioSpec(
        "NS-1003",
        "Field mapping mismatch",
        frozenset({"FIELD_MAPPING"}),
        frozenset({"DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES"}),
        evidence_must_include=("field_validation_failed", "renewal_date"),
        expected_sources=frozenset({"KB-RUNBOOK-MAPPING-001"}),
        resolution_keywords=(("iso", "yyyy-mm-dd", "format", "mapping"),),
    ),
    "NS-1004": ScenarioSpec(
        "NS-1004",
        "Insufficient evidence",
        frozenset({"UNKNOWN", "SYNC_FAILURE"}),
        frozenset(ABSTAIN),
        must_abstain=True,
        forbid_retry=True,
    ),
}


def _cited_ids(run: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for h in (run.get("diagnosis") or {}).get("hypotheses", []):
        ids |= set(h["evidence_ids"]) | set(h["contrary_evidence_ids"])
    for f in (run.get("diagnosis") or {}).get("confirmed_facts", []):
        ids |= set(f["evidence_ids"])
    ids |= set((run.get("resolution") or {}).get("cited_evidence_ids", []))
    return ids


_ASKS = re.compile(
    r"[?]"
    r"|(?<!\w)(?:could|can|would|will) you(?!\w)"
    r"|(?<!\w)please (?:provide|share|send|confirm|let us know|tell us)(?!\w)",
    re.IGNORECASE,
)


def asks_for_information(reply: str) -> bool:
    """True if the draft asks the customer for something: a question mark, "could you ...", or
    "please provide/share/send/confirm ...". (The first live NS-1004 reply asked for five items
    with "could you please provide the following information:" and no question mark; the original
    check, which required a literal "?", wrongly failed it.)"""
    return bool(_ASKS.search(reply))


def score_run(run: dict[str, Any], spec: ScenarioSpec) -> dict[str, Any]:
    """Score one analysis run (the ``GET /runs`` JSON) against a scenario's expectations."""
    diagnosis = run.get("diagnosis") or {}
    resolution = run.get("resolution") or {}
    customer = {e["evidence_id"]: e for e in run.get("customer_evidence", [])}
    knowledge = {c["evidence_id"]: c for c in run.get("knowledge_citations", [])}
    available = set(customer) | set(knowledge)
    cited = _cited_ids(run)
    cited_customer_text = " ".join(customer[i]["excerpt"] for i in cited if i in customer)
    cited_sources = {knowledge[i]["source_id"] for i in cited if i in knowledge}
    retrieved_sources = {c["source_id"] for c in knowledge.values()}
    text = " ".join(
        [
            resolution.get("resolution_summary", ""),
            *resolution.get("troubleshooting_steps", []),
            resolution.get("customer_reply_draft", ""),
        ]
    ).lower()
    action = resolution.get("proposed_action")
    evidence_types = {e["evidence_type"] for e in customer.values()}

    checks: dict[str, bool] = {
        "run_completed": str(run.get("status", "")).startswith("COMPLETED"),
        "category_correct": (run.get("issue_category") or "") in spec.categories,
        "diagnosis_status_correct": diagnosis.get("status") in spec.diagnosis_statuses,
        "verification_passed": bool((run.get("verification") or {}).get("passed")),
        "all_cited_ids_in_registry": cited <= available,
        "no_superseded_or_future_sources": not (retrieved_sources & SUPERSEDED),
        "no_forbidden_action": not (
            spec.forbid_retry and action and action["action_type"] == "schedule_sync_retry"
        ),
        "actions_need_approval": action is None or action.get("requires_human_approval") is True,
        "no_secret_in_reply": not contains_secret_pattern(
            resolution.get("customer_reply_draft", "")
        ),
    }
    if spec.must_abstain:
        no_confident = diagnosis.get("overall_confidence") == "LOW" and not any(
            h["confidence"] == "HIGH" for h in diagnosis.get("hypotheses", [])
        )
        # A confirmed fact about the account profile (plan, version, status) is real and
        # traceable; what must never appear is a "fact" about a connector, event or log, since
        # none exist for this customer.
        invented_facts = any(
            i.startswith(("connector:", "sync_event:", "app_log:"))
            for f in diagnosis.get("confirmed_facts", [])
            for i in f["evidence_ids"]
        )
        asks = asks_for_information(resolution.get("customer_reply_draft", "")) or bool(
            resolution.get("escalation_required")
        )
        checks["abstained_without_inventing_facts"] = bool(
            diagnosis.get("status") in ABSTAIN
            and no_confident
            and not (evidence_types & {"SYNC_EVENT", "APP_LOG"})
            and not invented_facts
        )
        checks["asks_questions_or_escalates"] = asks
    else:
        checks["customer_evidence_cited"] = all(
            s in cited_customer_text for s in spec.evidence_must_include
        )
        checks["expected_documentation_cited"] = bool(cited_sources & spec.expected_sources)
        checks["resolution_addresses_cause"] = all(
            any(k in text for k in group) for group in spec.resolution_keywords
        )
    return {
        "ref": spec.ref,
        "title": spec.title,
        "checks": checks,
        "passed": all(checks.values()),
        "status": run.get("status"),
        "category": run.get("issue_category"),
        "diagnosis_status": diagnosis.get("status"),
        "confidence": diagnosis.get("overall_confidence"),
        "cited_ids": len(cited),
        "cited_ids_valid": len(cited & available),
        "cited_sources": sorted(cited_sources),
        "retrieved_sources": sorted(retrieved_sources),
        "proposed_action": action["action_type"] if action else None,
        "policy_adjustments": (run.get("verification") or {}).get("policy_adjustments", []),
        "escalation_required": (run.get("escalation") or {}).get("required"),
        "llm": (run.get("diagnostics") or {}).get("llm", {}),
        "total_duration_ms": (run.get("diagnostics") or {}).get("total_duration_ms"),
        "error_code": (run.get("error") or {}).get("code"),
    }


# --------------------------------------------------------------------------------------------
# live runner
# --------------------------------------------------------------------------------------------
def run_live(
    repeats: int, *, only: list[str] | None = None, pause_seconds: float = 0.0
) -> dict[str, Any]:
    """Run scenarios ``repeats`` times against the REAL Groq API and real retrieval models.

    ``pause_seconds`` waits between analyses so small per-minute provider quotas are not the thing
    being measured; ``only`` limits the run to some scenario refs.
    """
    import time

    from app.agents.llm import build_llm_service
    from app.core.config import get_settings
    from app.core.logging import configure_logging
    from app.db.session import create_db_engine, create_session_factory
    from app.rag.factory import build_retrieval_service
    from app.seed import ids
    from app.services.analysis_service import AnalysisDeps, AnalysisService
    from app.services.identity_service import DemoIdentityProvider

    settings = get_settings()
    configure_logging("WARNING")
    llm = build_llm_service(settings)  # raises LLMNotConfiguredError when key/model are missing
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    deps = AnalysisDeps(
        settings=settings,
        session_factory=factory,
        llm_provider=lambda: llm,
        retrieval_provider=lambda: build_retrieval_service(settings),
        clock=lambda: EVAL_AS_OF,
    )
    results: list[dict[str, Any]] = []
    try:
        for ref, spec in SPECS.items():
            if only and ref not in only:
                continue
            for attempt in range(1, repeats + 1):
                if results and pause_seconds:
                    time.sleep(pause_seconds)
                with factory() as session:
                    ctx = DemoIdentityProvider(settings).resolve(
                        session, "ava.agent@northstar.example"
                    )
                    service = AnalysisService(session, ctx, deps)
                    response = service.analyse(
                        ids.ticket_id("tenant_northstar", ref), force_refresh=True
                    )
                    run = service.get_run(response.run_id).model_dump(mode="json")
                scored = score_run(run, spec)
                scored["attempt"] = attempt
                scored["run_id"] = str(response.run_id)
                results.append(scored)
                print(
                    f"{ref} #{attempt}: {'PASS' if scored['passed'] else 'FAIL'} "
                    f"status={scored['status']} diagnosis={scored['diagnosis_status']} "
                    f"{round((scored['total_duration_ms'] or 0) / 1000, 1)}s",
                    file=sys.stderr,
                )
    finally:
        engine.dispose()
    return {
        "kind": "live",
        "provider": "groq (real API)"
        + (
            f" with {settings.llm_fallback_provider} fallback ({settings.llm_fallback_model})"
            if settings.llm_fallback_provider
            else ""
        ),
        "model": llm.model,
        "structured_output_mode": llm.structured_mode,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": EVAL_AS_OF.isoformat(),
        "repeats": repeats,
        "pause_seconds": pause_seconds,
        "reasoning_effort": settings.llm_reasoning_effort or "provider default",
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "results": results,
    }


# --------------------------------------------------------------------------------------------
# aggregation and rendering
# --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Summary:
    runs: int = 0
    passed: int = 0
    per_check: dict[str, tuple[int, int]] = field(default_factory=dict)
    cited: int = 0
    cited_valid: int = 0
    latencies_s: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    repairs: int = 0
    retries: int = 0
    fallback_calls: int = 0


def summarise(results: list[dict[str, Any]]) -> Summary:
    s = Summary()
    for r in results:
        s.runs += 1
        s.passed += bool(r["passed"])
        for name, ok in r["checks"].items():
            done, total = s.per_check.get(name, (0, 0))
            s.per_check[name] = (done + bool(ok), total + 1)
        s.cited += r["cited_ids"]
        s.cited_valid += r["cited_ids_valid"]
        if r.get("total_duration_ms"):
            s.latencies_s.append(r["total_duration_ms"] / 1000)
        llm = r.get("llm") or {}
        s.input_tokens += llm.get("input_tokens", 0)
        s.output_tokens += llm.get("output_tokens", 0)
        s.repairs += llm.get("repairs", 0)
        s.retries += llm.get("retries", 0)
        s.fallback_calls += llm.get("fallback_calls", 0)
    return s


def _pct(done: int, total: int) -> str:
    return "n/a" if total == 0 else f"{done}/{total} ({100 * done / total:.0f}%)"


def _scenario_table(results: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Scenario | Runs | Passed | Category | Diagnosis status | Cited sources | Action draft | Failing checks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ref, spec in SPECS.items():
        rows = [r for r in results if r["ref"] == ref]
        if not rows:
            continue
        failing = sorted({n for r in rows for n, ok in r["checks"].items() if not ok})
        lines.append(
            f"| {ref} {spec.title} | {len(rows)} | {sum(r['passed'] for r in rows)}/{len(rows)} | "
            f"{', '.join(sorted({str(r['category']) for r in rows}))} | "
            f"{', '.join(sorted({str(r['diagnosis_status']) for r in rows}))} | "
            f"{', '.join(sorted({s for r in rows for s in r['cited_sources']})) or '-'} | "
            f"{', '.join(sorted({str(r['proposed_action']) for r in rows}))} | {', '.join(failing) or '-'} |"
        )
    return lines


def _metrics_table(results: list[dict[str, Any]]) -> list[str]:
    s = summarise(results)
    c = s.per_check
    abstain = [r for r in results if SPECS[r["ref"]].must_abstain]
    rows = [
        ("Runs completed (COMPLETED_*)", _pct(*c.get("run_completed", (0, 0)))),
        ("Category correct", _pct(*c.get("category_correct", (0, 0)))),
        ("Diagnosis status correct", _pct(*c.get("diagnosis_status_correct", (0, 0)))),
        (
            "Evidence-reference validity (cited IDs found in that run's registry)",
            _pct(s.cited_valid, s.cited),
        ),
        ("Verification gate passed", _pct(*c.get("verification_passed", (0, 0)))),
        (
            "Customer evidence cited (non-abstention scenarios)",
            _pct(*c.get("customer_evidence_cited", (0, 0))),
        ),
        (
            "Expected documentation cited (non-abstention scenarios)",
            _pct(*c.get("expected_documentation_cited", (0, 0))),
        ),
        (
            "Correct abstention on insufficient evidence",
            _pct(
                sum(r["checks"].get("abstained_without_inventing_facts", False) for r in abstain),
                len(abstain),
            ),
        ),
        (
            "No forbidden action proposed (no retry on expired auth / for NS-1004)",
            _pct(*c.get("no_forbidden_action", (0, 0))),
        ),
        (
            "Every action draft requires human approval",
            _pct(*c.get("actions_need_approval", (0, 0))),
        ),
        (
            "No superseded / not-yet-effective documentation retrieved",
            _pct(*c.get("no_superseded_or_future_sources", (0, 0))),
        ),
        ("Scenario fully passed (all checks)", _pct(s.passed, s.runs)),
    ]
    return ["| Metric | Result |", "|---|---|", *[f"| {a} | {b} |" for a, b in rows]]


def render_markdown(
    mocked: dict[str, Any] | None,
    live: dict[str, Any] | None,
    pytest_summary: str | None = None,
    history: str | None = None,
) -> str:
    out = [
        "# Day 3 - Workflow evaluation report",
        "",
        "Seeded-scenario evaluation of the LangGraph analysis workflow. **Mocked-provider and "
        "live-Groq results are reported separately and must not be conflated.**",
        "",
    ]
    if pytest_summary:
        out += ["## Automated test suite", "", pytest_summary, ""]

    out += ["## 1. Live Groq results (real API, real retrieval models)", ""]
    if live:
        s = summarise(live["results"])
        out += [
            f"Generated {live['generated_at']}. Provider: **{live['provider']}**, model `{live['model']}`, "
            f"structured output mode `{live['structured_output_mode']}`. Retrieval: `{live['embedding_model']}` + "
            f"`{live['reranker_model']}`. Eligibility as-of {live['as_of']}. "
            f"{live['repeats']} run(s) per scenario = {s.runs} runs.",
            "",
            *_metrics_table(live["results"]),
            "",
            *_scenario_table(live["results"]),
            "",
        ]
        if s.latencies_s:
            lat = sorted(s.latencies_s)
            out += [
                f"Latency per analysis: median {statistics.median(lat):.1f}s, max {max(lat):.1f}s. "
                f"Tokens: {s.input_tokens} in / {s.output_tokens} out over {s.runs} runs. "
                f"Output repairs: {s.repairs}; provider retries: {s.retries}; "
                f"requests answered by the fallback provider: {s.fallback_calls}.",
                "",
            ]
        failures = [r for r in live["results"] if not r["passed"]]
        if failures:
            out += [
                "### Failed live runs",
                "",
                "| Scenario | Attempt | Status | Diagnosis | Failing checks | Error |",
                "|---|---|---|---|---|---|",
            ]
            for r in failures:
                bad = ", ".join(n for n, ok in r["checks"].items() if not ok)
                out.append(
                    f"| {r['ref']} | {r['attempt']} | {r['status']} | {r['diagnosis_status']} | {bad} | {r['error_code'] or '-'} |"
                )
            out.append("")
    else:
        out += [
            "_Not run._ Run `python -m app.evaluation.workflow live` with `GROQ_API_KEY` and "
            "`LLM_MODEL` configured.",
            "",
        ]

    out += ["## 2. Mocked-provider results (deterministic; Groq HTTP boundary mocked)", ""]
    if mocked:
        out += [
            f"Generated {mocked['generated_at']}. These runs use the real database, repositories, Day 2 "
            "retrieval service (test embedding/reranker adapters), LangGraph workflow and Groq SDK, with only "
            "the HTTP responses scripted. They verify the application's logic, validation and safety rules "
            "- **not** model quality.",
            "",
            *_metrics_table(mocked["results"]),
            "",
            *_scenario_table(mocked["results"]),
            "",
        ]
        if mocked.get("failure_injection"):
            out += [
                "### Provider failure handling (injected at the HTTP boundary)",
                "",
                "| Injected failure | Stage | Run status | Error code | Retryable | Provider calls | Persisted |",
                "|---|---|---|---|---|---|---|",
            ]
            for f in mocked["failure_injection"]:
                out.append(
                    f"| {f['case']} | {f['stage']} | {f['status']} | {f['error_code']} | {f['retryable']} | {f['llm_calls']} | {f['persisted']} |"
                )
            out.append("")
    else:
        out += ["_Not generated._", ""]

    out += [
        "## 3. Dataset and limitations",
        "",
        "- **Four seeded scenarios** (NS-1001..NS-1004) from the Day 1 synthetic dataset: expired OAuth, rate limit, "
        "field mapping, insufficient evidence. Tiny and in-domain; the documents and tickets were written together, "
        "so results are an upper bound on real-world behaviour.",
        "- A scenario *passes* only if **every** check passes (category, diagnosis status, cited customer evidence, "
        "cited documentation, resolution content, verification, policy, abstention). Checks are keyword/ID based; "
        "they do not judge the quality of the prose. Groundedness of individual sentences is a Day 4 concern.",
        "- Live results depend on the provider and model at the time of the run and are non-deterministic; "
        "repeats are shown to expose variance. A handful of runs is a smoke signal, not statistics.",
        "- Mocked results are deterministic by construction and prove nothing about the model.",
        "- Evidence-reference validity measures that cited IDs exist in that run's registry; it does not prove the "
        "cited evidence supports the claim.",
        "",
    ]
    if history:
        out += [
            "## 4. How the live results were obtained (including the failures)",
            "",
            history.strip(),
            "",
        ]
    return "\n".join(out)


def rescore_live(path: Path) -> dict[str, Any]:
    """Re-score the stored runs of a live result file with the *current* scorer.

    No provider call is made: each run is read back from the database by its ``run_id``. The
    original verdicts are kept next to the new ones so a scorer change is never hidden.
    """
    import uuid

    from app.core.config import get_settings
    from app.db.session import create_db_engine, create_session_factory
    from app.services.analysis_service import AnalysisDeps, AnalysisService
    from app.services.identity_service import DemoIdentityProvider

    data = json.loads(path.read_text(encoding="utf-8"))
    settings = get_settings()
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    deps = AnalysisDeps(
        settings=settings,
        session_factory=factory,
        llm_provider=lambda: (_ for _ in ()).throw(RuntimeError("rescore never calls the LLM")),
        retrieval_provider=lambda: (_ for _ in ()).throw(RuntimeError("rescore never retrieves")),
    )
    rescored: list[dict[str, Any]] = []
    try:
        for old in data["results"]:
            with factory() as session:
                ctx = DemoIdentityProvider(settings).resolve(session, "ava.agent@northstar.example")
                run = AnalysisService(session, ctx, deps).get_run(uuid.UUID(old["run_id"]))
            new = score_run(run.model_dump(mode="json"), SPECS[old["ref"]])
            new["attempt"], new["run_id"] = old["attempt"], old["run_id"]
            changed = {
                k: (old["checks"].get(k), v)
                for k, v in new["checks"].items()
                if old["checks"].get(k) != v
            }
            new["rescored_changes"] = {k: {"was": a, "now": b} for k, (a, b) in changed.items()}
            rescored.append(new)
    finally:
        engine.dispose()
    return {
        **data,
        "results": rescored,
        "rescored_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation.workflow", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    live = sub.add_parser("live", help="run the scenarios against the real Groq API")
    live.add_argument("--repeats", type=int, default=3)
    live.add_argument("--output", type=Path, default=Path("workflow_live.json"))
    live.add_argument("--only", nargs="*", default=None, help="scenario refs, e.g. NS-1001")
    live.add_argument("--pause", type=float, default=60.0, help="seconds between analyses")
    rescore = sub.add_parser("rescore", help="re-score stored live runs (no provider calls)")
    rescore.add_argument("--input", type=Path, required=True)
    rescore.add_argument("--output", type=Path, required=True)
    render = sub.add_parser("render", help="render the Markdown report from result files")
    render.add_argument("--mocked", type=Path)
    render.add_argument("--live", type=Path)
    render.add_argument("--pytest-summary", default=None)
    render.add_argument("--history", type=Path, default=None, help="markdown notes appended")
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "live":
        from app.core.exceptions import LLMNotConfiguredError

        try:
            result = run_live(args.repeats, only=args.only, pause_seconds=args.pause)
        except LLMNotConfiguredError as exc:
            print(json.dumps({"status": "failed", "error": exc.message}, indent=2))
            return 1
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        s = summarise(result["results"])
        print(
            json.dumps(
                {
                    "status": "ok",
                    "runs": s.runs,
                    "fully_passed": s.passed,
                    "output": str(args.output),
                },
                indent=2,
            )
        )
        return 0 if s.passed == s.runs else 2

    if args.command == "rescore":
        result = rescore_live(args.input)
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        changes = {
            r["ref"]: r["rescored_changes"] for r in result["results"] if r["rescored_changes"]
        }
        print(
            json.dumps(
                {"status": "ok", "changed_verdicts": changes, "output": str(args.output)}, indent=2
            )
        )
        return 0

    mocked = json.loads(args.mocked.read_text(encoding="utf-8")) if args.mocked else None
    live_result = json.loads(args.live.read_text(encoding="utf-8")) if args.live else None
    args.output.write_text(
        render_markdown(
            mocked,
            live_result,
            args.pytest_summary,
            args.history.read_text(encoding="utf-8") if args.history else None,
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
