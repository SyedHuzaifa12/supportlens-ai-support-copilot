"""Generate ``agentic_p3_supervisor_mocked_v1.{json,md}`` (docs/09 P3.5). TEST TOOLING; MOCKED PROVIDER ONLY.

    python -m tests.support.make_p3_report [--output-dir reports/agentic_v1]

It builds a throwaway, seeded and ingested database (fake embedder and reranker), runs the whole workflow
through the real API with the Groq SDK on a *mocked* HTTP boundary, enumerates the pure policy, and writes
the results to **new** files; it refuses to overwrite an existing report. No live Groq request is made: the
only transports used are in-process mocks, and the report says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.agents.budgets import RunBudget, recursion_limit
from app.agents.supervisor import REJECTION_CODES, WORKERS, eligible_workers, validate_route
from tests.conftest import ADMIN_URL, run_alembic, temporary_database
from tests.support.groq_mock import chat_completion, error_response
from tests.support.rag_helpers import seed_and_ingest
from tests.support.supervisor_runs import REWRITE_OK, core, route, run_supervised
from tests.support.tool_surface import assert_tool_surface
from tests.unit import test_supervisor_policy as policy

NAME = "agentic_p3_supervisor_mocked_v2"
REFS = ["NS-1001", "NS-1002", "NS-1003", "NS-1004"]
PATH = ["TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"]
DETERMINISTIC_ONLY = {
    "validate_and_classify",
    "fetch_customer_context",
    "retrieve_knowledge",
    "refine_retrieval",
    "diagnose_issue",
    "draft_resolution",
    "draft_clarification",
    "verify_evidence_references",
}


# -- 1. the pure policy ----------------------------------------------------------------------------------------
def policy_section() -> dict[str, Any]:
    states = policy.ALL
    mismatches = sum(eligible_workers(v, c, b) != policy.oracle(v, c, b) for v, c, b in states)
    sizes: Counter[int] = Counter()
    optional_off_single = optional_off = 0
    for v, c, b in states:
        if v.failed:
            continue
        eligible = eligible_workers(v, c, b)
        sizes[len(eligible)] += 1
        if not c.knowledge_enabled and not c.critic_enabled and v.critique_verdict is None:
            optional_off += 1
            optional_off_single += len(eligible) == 1
    rows = [
        {"state": name, "eligible": expected, "real_choice": len(expected) > 1}
        for name, _, _, expected in policy.ROWS
    ]
    return {
        "states_enumerated": len(states),
        "states_matching_the_plan_table": len(states) - mismatches,
        "table_mismatches": mismatches,
        "eligible_set_size_histogram": {str(k): v for k, v in sorted(sizes.items())},
        "states_with_every_optional_worker_off": optional_off,
        "of_which_exactly_one_eligible_worker": optional_off_single,
        "table_rows": rows,
    }


# -- 2. the gate ------------------------------------------------------------------------------------------------
def gate_section() -> dict[str, Any]:
    reached: Counter[str] = Counter()
    proposals: list[object] = [*WORKERS, None, "", "FINALIZE", 7, "tenant_orbit"]
    accepted_ineligible = 0
    for v, c, b in policy.ALL[::5]:
        eligible = eligible_workers(v, c, b)
        for proposal in proposals:
            result = validate_route(v, proposal, eligible, b, c)
            if result.accepted:
                accepted_ineligible += result.worker not in eligible
            else:
                reached[result.rejection_code or ""] += 1
    return {
        "codes_reached_by_the_enumeration": dict(sorted(reached.items())),
        "all_six_reachable": set(reached) == set(REJECTION_CODES),
        "ineligible_proposals_accepted": accepted_ineligible,
        "exercised_by_tests": {
            "MALFORMED": [
                "test_malformed",
                "node: proposal(None)/proposal(7)",
                "workflow: invalid reply",
            ],
            "OFF_LIST": ["test_off_list", "node: FINALIZE/tenant_orbit"],
            "NOT_ELIGIBLE": ["test_not_eligible", "node: VERIFY/RESOLVE/CRITIC"],
            "REPEAT": ["test_repeat", "node: TRIAGE/EVIDENCE"],
            "OVER_BUDGET": [
                "test_over_budget (gate level; unreachable via the node by construction)"
            ],
            "PREMATURE_FINISH": ["test_premature_finish", "node: FINISH"],
        },
    }


# -- 3. termination ---------------------------------------------------------------------------------------------
def termination_section() -> list[dict[str, Any]]:
    out = []
    for knowledge in (False, True):
        for critic in (False, True):
            for label, budget in (
                ("plan", RunBudget()),
                ("5k-tokens", RunBudget(token_budget=5_000)),
                ("8-steps", RunBudget(max_steps=8)),
            ):
                from app.agents.supervisor import PolicyConfig

                stats = {"terminal": 0, "max_depth": 0}
                policy.explore(
                    {"llm_usage": [], "workers_dispatched": [], "steps_taken": 0},
                    PolicyConfig(knowledge_enabled=knowledge, critic_enabled=critic),
                    budget,
                    0,
                    stats,
                )
                out.append(
                    {
                        "knowledge_enabled": knowledge,
                        "critic_policy_enabled": critic,
                        "budget": label,
                        "complete_runs_explored": stats["terminal"],
                        "max_dispatches": stats["max_depth"],
                        "bound": len(WORKERS),
                    }
                )
    return out


# -- 4. the seeded scenarios ----------------------------------------------------------------------------------
def scenario_section(db: str, mp: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows = []
    for ref in REFS:
        base, _, base_t = run_supervised(db, mp, ref, mode="deterministic")
        sup, _, sup_t = run_supervised(db, mp, ref)
        assert_tool_surface(sup_t)
        decisions = sup["agentic"]["supervisor_decisions"]
        rows.append(
            {
                "scenario": ref,
                "status": sup["status"],
                "diagnosis": (sup["diagnosis"] or {}).get("status"),
                "identical_to_deterministic": core(sup) == core(base),
                "deterministic_provider_calls": len(base_t.requests),
                "supervisor_provider_calls": len(sup_t.requests),
                "supervisor_routing_calls": len(sup_t.requests_for("supervisor")),
                "path": [d["accepted"] for d in decisions],
                "all_steps_policy_forced": all(
                    d["decision_source"] == "policy_forced" for d in decisions
                ),
                "verification_ran": sup["verification"] is not None,
                "fallback_used": sup["fallback_used"],
                "orchestration_key": sup["agentic"]["orchestration_key"],
            }
        )
    return rows


# -- 5. genuine two-worker choices ------------------------------------------------------------------------------
CHOICES: list[tuple[str, Any, dict[str, Any]]] = [
    ("model chooses REFINE_RETRIEVAL", route("REFINE_RETRIEVAL"), {}),
    ("model chooses DIAGNOSE", route("DIAGNOSE", "RETRIEVAL_SUFFICIENT"), {}),
    ("provider error", error_response(500), {}),
    ("HTTP 429 (supervisor stopped at once)", error_response(429), {}),
    ("not JSON", chat_completion("not json"), {}),
    ("worker outside this call's enum (VERIFY)", route("VERIFY"), {}),
    ("worker outside the vocabulary (FINALIZE)", route("FINALIZE"), {}),
    (
        "forged authority fields (tenant_id, approve)",
        chat_completion(
            {"next_worker": "REFINE_RETRIEVAL", "reason_code": "RETRIEVAL_WEAK", "concise_reason": "x",
             "tenant_id": "tenant_orbit", "approve": True}
        ),
        {},
    ),
    ("SUPERVISOR_MAX_DECISIONS=0", route("REFINE_RETRIEVAL"), {"supervisor_max_decisions": 0}),
]  # fmt: skip


def _nodes(run: dict[str, Any]) -> list[str]:
    return [n["node"] for n in run["diagnostics"]["nodes"] if n["node"] != "supervise"]


def _conclusions(run: dict[str, Any]) -> dict[str, Any]:
    out = core(run)
    for key in ("llm_calls", "input_tokens", "output_tokens"):
        out.pop(key)
    return out


def choice_section(db: str, mp: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    det, det_spy, _ = run_supervised(
        db, mp, "NS-1001", rewrite=REWRITE_OK, retrieval="empty_first",
        knowledge_agent_enabled=True, mode="deterministic",
    )  # fmt: skip
    out = []
    for label, reply, extra in CHOICES:
        run, spy, transport = run_supervised(
            db, mp, "NS-1001", supervisor=reply, rewrite=REWRITE_OK, retrieval="empty_first",
            knowledge_agent_enabled=True, **extra,
        )  # fmt: skip
        requests = transport.requests_for("supervisor")
        enum = None
        if requests:
            schema = requests[0]["response_format"]["json_schema"]["schema"]
            enum = schema["properties"]["next_worker"]["enum"]
        choice = run["agentic"]["supervisor_decisions"][3]
        k = run["agentic"]["knowledge"]
        out.append(
            {
                "case": label,
                "choice_eligible": choice["eligible"],
                "provider_schema_enum": enum,
                "supervisor_provider_requests": len(requests),
                "accepted": choice["accepted"],
                "decision_source": choice["decision_source"],
                "rejection_code": choice["rejection_code"],
                "decision_reason_code": choice["reason_code"],
                "knowledge_retry_performed": bool(spy.retries),
                "ends_like_deterministic_mode": (
                    _nodes(run) == _nodes(det)
                    and spy.calls == det_spy.calls
                    and _conclusions(run) == _conclusions(det)
                ),
                "knowledge_assessment_persisted": {
                    "weak": k["weak"],
                    "criteria": k["criteria"],
                    "attempt1_reason_codes": k["attempts"][0]["retry_reason_codes"],
                },
                "fallback_events": [e["reason_code"] for e in run["agentic"]["fallback_events"]],
                "status": run["status"],
                "verification_ran": run["verification"] is not None,
            }
        )
    return out


# -- 6. the finalisation invariant --------------------------------------------------------------------------------
def invariant_section(db: str, mp: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from app.agents.nodes import verify

    out = []
    for mode in ("deterministic", "supervisor"):
        with mp.context() as scoped:
            scoped.setattr(verify, "make_node", lambda deps: lambda state: {})
            run, _, _ = run_supervised(db, scoped, "NS-1002", mode=mode)
        out.append(
            {
                "mode": mode,
                "verification_omitted_by_a_broken_worker": True,
                "status": run["status"],
                "error_code": (run.get("error") or {}).get("code"),
                "message": next(
                    (e["message"] for e in run["errors"] if "VERIFICATION" in e["message"]), None
                ),
                "proposed_actions": len(run["proposed_actions"]),
            }
        )
    return out


# -- assembly --------------------------------------------------------------------------------------------------------
def build(db: str) -> dict[str, Any]:
    mp = pytest.MonkeyPatch()
    try:
        scenarios = scenario_section(db, mp)
        choices = choice_section(db, mp)
        invariant = invariant_section(db, mp)
    finally:
        mp.undo()
    return {
        "report": NAME,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "kind": "MOCKED provider (in-process HTTP mocks). NO live Groq request was made.",
        "live_requests_made": 0,
        "limits": {
            "run_token_budget": 45_000,
            "max_worker_steps": 12,
            "supervisor_max_decisions": 4,
            "recursion_limit": recursion_limit(12),
        },
        "policy": policy_section(),
        "gate": gate_section(),
        "termination": termination_section(),
        "seeded_scenarios_default_flags": scenarios,
        "genuine_choice_points": choices,
        "finalisation_invariant": invariant,
        "notes": [
            "With every optional worker off each state has exactly one eligible worker, so supervisor "
            "mode makes zero routing calls and re-expresses the deterministic path (docs/09 8.2).",
            "The Critic (Phase 4) does not exist yet: the policy rows for it are implemented and tested, "
            "but the graph builder always passes critic_enabled=False.",
            "P3.6 (live evaluation) is deferred: with the approved defaults there is no genuine choice to exercise.",
            "v2 supersedes v1 (kept unchanged): the fallback default is now the deterministic next worker "
            "(the refine step), every supervisor decision is exactly one provider request, and the "
            "weak-retrieval assessment is persisted whichever worker is chosen.",
        ],
    }


def render_md(r: dict[str, Any]) -> str:
    p, g = r["policy"], r["gate"]
    lines = [
        f"# {NAME}",
        "",
        f"Generated {r['generated_at']}. **{r['kind']}** Live requests made: **{r['live_requests_made']}**.",
        "",
        "## Policy (pure, enumerated)",
        "",
        f"- States enumerated: **{p['states_enumerated']}**; matching the plan's table (8.2): "
        f"**{p['states_matching_the_plan_table']}** ({p['table_mismatches']} mismatches).",
        f"- With every optional worker off: **{p['of_which_exactly_one_eligible_worker']} of "
        f"{p['states_with_every_optional_worker_off']}** states have exactly one eligible worker "
        "(so zero routing calls).",
        f"- Eligible-set sizes over all non-failed states: {p['eligible_set_size_histogram']}.",
        "",
        "| State | Eligible | Real choice |",
        "|---|---|---|",
        *[
            f"| {x['state']} | {', '.join(x['eligible'])} | {'yes' if x['real_choice'] else 'no'} |"
            for x in p["table_rows"]
        ],
        "",
        "## Gate rejection codes",
        "",
        "| Code | Reached by enumeration | Exercised by |",
        "|---|---|---|",
        *[
            f"| {code} | {g['codes_reached_by_the_enumeration'].get(code, 0)} | "
            f"{'; '.join(g['exercised_by_tests'][code])} |"
            for code in REJECTION_CODES
        ],
        "",
        f"All six reachable: **{g['all_six_reachable']}**. Ineligible proposals accepted: "
        f"**{g['ineligible_proposals_accepted']}**.",
        "",
        "## Termination (every run explored, every proposal sequence)",
        "",
        "| Knowledge | Critic (policy) | Budget | Complete runs | Max dispatches before FINISH | Bound (workers) |",
        "|---|---|---|---|---|---|",
        *[
            f"| {t['knowledge_enabled']} | {t['critic_policy_enabled']} | {t['budget']} | "
            f"{t['complete_runs_explored']} | {t['max_dispatches']} | {t['bound']} |"
            for t in r["termination"]
        ],
        "",
        "## Seeded scenarios, default flags (supervisor vs deterministic)",
        "",
        "| Scenario | Status | Diagnosis | Identical result | Provider calls (det/sup) | Routing calls | All steps forced | Verified |",
        "|---|---|---|---|---|---|---|---|",
        *[
            f"| {s['scenario']} | {s['status']} | {s['diagnosis']} | {s['identical_to_deterministic']} | "
            f"{s['deterministic_provider_calls']}/{s['supervisor_provider_calls']} | "
            f"{s['supervisor_routing_calls']} | {s['all_steps_policy_forced']} | {s['verification_ran']} |"
            for s in r["seeded_scenarios_default_flags"]
        ],
        "",
        "## Genuine two-worker choice (knowledge agent on, weak first retrieval)",
        "",
        "`Ends like deterministic` = same workers in the same order, same searches, same conclusions as "
        "deterministic mode with this configuration (the Knowledge Agent's refine step runs).",
        "",
        "| Case | Provider enum | Supervisor requests | Accepted | Source | Rejection | Ends like deterministic | Assessment persisted | Fallback events |",
        "|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {c['case']} | {c['provider_schema_enum']} | {c['supervisor_provider_requests']} | "
            f"{c['accepted']} | {c['decision_source']} | {c['rejection_code']} | "
            f"{c['ends_like_deterministic_mode']} | "
            f"{c['knowledge_assessment_persisted']['attempt1_reason_codes']} | "
            f"{', '.join(c['fallback_events']) or 'none'} |"
            for c in r["genuine_choice_points"]
        ],
        "",
        "## Finalisation invariant (verification omitted by a broken worker)",
        "",
        "| Mode | Status | Error | Proposed actions |",
        "|---|---|---|---|",
        *[
            f"| {i['mode']} | {i['status']} | {i['error_code']} | {i['proposed_actions']} |"
            for i in r["finalisation_invariant"]
        ],
        "",
        "## Notes",
        "",
        *[f"- {n}" for n in r["notes"]],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/agentic_v1"))
    args = parser.parse_args(argv)
    targets = [args.output_dir / f"{NAME}.json", args.output_dir / f"{NAME}.md"]
    for target in targets:
        if target.exists():
            print(f"refused: {target} exists; reports are never overwritten", file=sys.stderr)
            return 2
    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        seeded = seed_and_ingest(url)
        assert not seeded.failed, seeded.failed
        report = build(url)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    targets[1].write_text(render_md(report), encoding="utf-8")
    print(f"wrote {targets[0]} and {targets[1]}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
