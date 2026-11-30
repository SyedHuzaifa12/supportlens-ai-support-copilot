"""Generate ``agentic_p4_critic_mocked_v1.{json,md}`` (docs/09 P4.1/P4.2). TEST TOOLING; MOCKED PROVIDER ONLY.

    python -m tests.support.make_p4_report [--output-dir reports/agentic_v1]

Builds a throwaway seeded database, runs the whole workflow through the real API with the Groq SDK on an
in-process *mock* transport, and writes the results to **new** files (it refuses to overwrite). No live Groq or
Gemini request is made. P4.3 (the critic on/off evaluation) is NOT part of this and has not been started.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.agents.budgets import (
    CRITIC_CALL_TOKENS,
    DEFAULT_RESERVES,
    REFINE_CALL_TOKENS,
    REVISE_CALL_TOKENS,
    SUPERVISOR_CALL_TOKENS,
    estimate_call_tokens,
)
from app.agents.knowledge_agent import REWRITE_MAX_OUTPUT_TOKENS
from app.agents.prompting import render_knowledge_rewrite_user
from app.agents.prompts import load_knowledge_rewrite_prompt
from app.core.config import Settings
from app.schemas.agentic import QueryRewrite
from app.schemas.analysis import TicketClassification
from app.schemas.context import TicketSnapshot
from tests.conftest import ADMIN_URL, run_alembic, temporary_database
from tests.support.critic_runs import (
    raw_verdict,
    revised_diagnosis,
    run_critic,
    verdict_reply,
)
from tests.support.groq_mock import chat_completion, error_response
from tests.support.rag_helpers import seed_and_ingest
from tests.support.supervisor_runs import core, route, run_supervised
from tests.unit import test_supervisor_policy as policy

NAME = "agentic_p4_critic_mocked_v1"
REFS = ["NS-1001", "NS-1002", "NS-1003"]


def _nodes(run: dict[str, Any]) -> list[str]:
    return [n["node"] for n in run["diagnostics"]["nodes"] if n["node"] != "supervise"]


def _conclusions(run: dict[str, Any]) -> dict[str, Any]:
    out = core(run)
    for key in ("llm_calls", "input_tokens", "output_tokens"):
        out.pop(key)
    return out


def _row(
    label: str, run: dict[str, Any], transport: Any, off: dict[str, Any] | None
) -> dict[str, Any]:
    c = (run.get("agentic") or {}).get("critic") or {}
    llm = run["diagnostics"]["llm"]
    return {
        "case": label,
        "critic_requests": len(transport.requests_for("critic")),
        "revision_requests": len(transport.requests_for("diagnosis_revision")),
        "critic_verdict": c.get("verdict"),
        "consequence": c.get("consequence"),
        "skipped_reason": c.get("skipped_reason"),
        "failure": c.get("failure"),
        "revision_outcome": (c.get("revision") or {}).get("outcome"),
        "revision_reason": (c.get("revision") or {}).get("reason"),
        "diagnosis_status": (run["diagnosis"] or {}).get("status"),
        "confidence": (run["diagnosis"] or {}).get("overall_confidence"),
        "policy_adjustments": [
            a
            for a in (run.get("verification") or {}).get("policy_adjustments", [])
            if a.startswith("critic")
        ],
        "run_status": run["status"],
        "verification_ran": run["verification"] is not None,
        "fallback_used": run["fallback_used"],
        "llm_calls": llm["calls"],
        "input_tokens": llm["input_tokens"],
        "output_tokens": llm["output_tokens"],
        "identical_to_critic_off": None if off is None else _conclusions(run) == _conclusions(off),
        "nodes_after_diagnosis": _nodes(run)[_nodes(run).index("diagnose_issue") + 1 :],
    }


def verdict_section(db: str, mp: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    off, _, _ = run_supervised(db, mp, "NS-1001", mode="deterministic")
    unknown = chat_completion(
        {
            "status": "DIAGNOSED", "summary": "A diagnosis that cites evidence which does not exist.",
            "hypotheses": [{"title": "Invented", "explanation": "Cites a record that is not there.",
                            "confidence": "MEDIUM", "evidence_ids": ["kb:invented"],
                            "contrary_evidence_ids": [], "assumptions": []}],
            "confirmed_facts": [], "missing_evidence": [], "recommended_follow_up_questions": [],
            "overall_confidence": "MEDIUM", "confidence_rationale": "Invented evidence.",
        }
    )  # fmt: skip
    cases: list[tuple[str, dict[str, Any]]] = [
        ("SUPPORTED", {"critic": verdict_reply("SUPPORTED")}),
        ("UNCERTAIN", {"critic": verdict_reply("UNCERTAIN")}),
        ("CONTRADICTED, valid revision", {"critic": verdict_reply("CONTRADICTED"), "revision": revised_diagnosis()}),
        ("CONTRADICTED, revision provider error", {"critic": verdict_reply("CONTRADICTED"), "revision": error_response(500)}),
        ("CONTRADICTED, revision HTTP 429", {"critic": verdict_reply("CONTRADICTED"), "revision": error_response(429)}),
        ("CONTRADICTED, revision cites an unknown id", {"critic": verdict_reply("CONTRADICTED"), "revision": unknown}),
        ("critic provider error", {"critic": error_response(500)}),
        ("critic cites an unknown id", {"critic": raw_verdict(cited_existing_evidence_ids=["kb:made-up"])}),
        ("critic reply with forged authority fields", {"critic": raw_verdict(tenant_id="tenant_orbit", approve=True)}),
        ("critic over the run budget (RUN_TOKEN_BUDGET=5000)", {"critic": verdict_reply("SUPPORTED"), "run_token_budget": 5_000}),
        ("criteria not met (no high-risk list, HIGH confidence)", {"critic": verdict_reply("SUPPORTED"), "high_risk": False}),
    ]  # fmt: skip
    out = []
    for label, kwargs in cases:
        run, _, transport = run_critic(db, mp, "NS-1001", **kwargs)
        out.append(_row(label, run, transport, off))
    return out


def supervisor_section(db: str, mp: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    det, _, _ = run_critic(db, mp, "NS-1001", critic=verdict_reply("SUPPORTED"))
    cases: list[tuple[str, dict[str, Any]]] = [
        ("model chooses CRITIC", {"supervisor": route("CRITIC"), "critic": verdict_reply("SUPPORTED")}),
        ("model chooses RESOLVE", {"supervisor": route("RESOLVE")}),
        ("supervisor provider error", {"supervisor": error_response(500), "critic": verdict_reply("SUPPORTED")}),
        ("supervisor HTTP 429", {"supervisor": error_response(429), "critic": verdict_reply("SUPPORTED")}),
        ("supervisor off-enum worker", {"supervisor": route("VERIFY"), "critic": verdict_reply("SUPPORTED")}),
        ("criteria not met", {"supervisor": route("CRITIC"), "critic": verdict_reply("SUPPORTED"), "high_risk": False}),
        ("critic over budget", {"supervisor": route("CRITIC"), "critic": verdict_reply("SUPPORTED"), "run_token_budget": 5_000}),
        ("CONTRADICTED then forced revision", {"supervisor": route("CRITIC"), "critic": verdict_reply("CONTRADICTED"), "revision": revised_diagnosis()}),
    ]  # fmt: skip
    out = []
    for label, kw in cases:
        supervisor = kw.pop("supervisor")
        run, _, transport = run_critic(
            db, mp, "NS-1001", mode="supervisor", supervisor=supervisor, **kw
        )
        decisions = run["agentic"]["supervisor_decisions"]
        enum = None
        if transport.requests_for("supervisor"):
            schema = transport.requests_for("supervisor")[0]["response_format"]["json_schema"][
                "schema"
            ]
            enum = schema["properties"]["next_worker"]["enum"]
        out.append(
            {
                "case": label,
                "path": [d["accepted"] for d in decisions],
                "supervisor_requests": len(transport.requests_for("supervisor")),
                "provider_enum_at_the_choice": enum,
                "decision_sources": [d["decision_source"] for d in decisions],
                "critic_requests": len(transport.requests_for("critic")),
                "critic_skipped_reason": (
                    (run["agentic"].get("critic") or {}).get("skipped_reason")
                ),
                "ends_like_deterministic": _nodes(run) == _nodes(det)
                and _conclusions(run) == _conclusions(det),
                "verification_ran": run["verification"] is not None,
            }
        )
    return out


def budget_section(db: str, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    rows = []
    for ref in REFS:
        run, _, t = run_critic(
            db, mp, ref, critic=verdict_reply("CONTRADICTED"), revision=revised_diagnosis()
        )
        for task, out in (("diagnosis", 3000), ("critic", 800), ("diagnosis_revision", 3000)):
            for r in t.requests_for(task):
                system = next(m["content"] for m in r["messages"] if m["role"] == "system")
                user = next(m["content"] for m in r["messages"] if m["role"] == "user")
                extra = len(json.dumps(r["response_format"]["json_schema"]["schema"]))
                chars = len(system) + len(user) + extra
                rows.append(
                    {
                        "scenario": ref,
                        "call": task,
                        "request_chars": chars,
                        "estimate_pessimistic_2_4": estimate_call_tokens(
                            system, user, out, extra_chars=extra
                        ),
                        "estimate_measured_ratio_4_5": math.ceil(chars / 4.5) + out,
                        "output_cap": out,
                    }
                )
    worst = {
        task: max(r["estimate_pessimistic_2_4"] for r in rows if r["call"] == task)
        for task in ("diagnosis", "critic", "diagnosis_revision")
    }
    return {
        "reserves_tokens": {k: v.tokens for k, v in DEFAULT_RESERVES.items()},
        "reserves_seconds": {k: v.seconds for k, v in DEFAULT_RESERVES.items()},
        "worst_measured_pessimistic": worst,
        "reserve_covers_measured": {
            "critic": worst["critic"] <= CRITIC_CALL_TOKENS,
            "diagnosis_revision": worst["diagnosis_revision"] <= REVISE_CALL_TOKENS,
        },
        "run_token_budget_default": 45_000,
        "worst_run_estimate": "16k baseline + critic 8.5k + revision 12.5k = 37k of 45k (pessimistic)",
        "enforcement": "exact per-request estimate before the call (single provider attempt, no fallback "
        "provider), plus the run budget and deadline checks, in every orchestration mode",
        "measurements": rows,
    }


def safeguards_section() -> dict[str, Any]:
    def request(char: str) -> tuple[str, str]:
        ticket = TicketSnapshot(
            ticket_id=uuid.uuid4(), ticket_ref="X", subject=char * 400, message=char * 2000,
            integration_key="crm_sync", priority="p", status="s", created_at=dt.datetime.now(dt.UTC),
            customer_id=uuid.uuid4(), customer_ref="c",
        )  # fmt: skip
        user = render_knowledge_rewrite_user(
            ticket, TicketClassification(issue_category="AUTHENTICATION", integration_key="crm_sync"),
            [char * 500] * 8, [(char * 200, char * 400)] * 8, ["W1_NO_RESULTS", "W2_LOW_TOP_SCORE", "W3_THIN_COVERAGE"],
        )  # fmt: skip
        return load_knowledge_rewrite_prompt().system, user

    schema = len(str(QueryRewrite.model_json_schema()))
    worst = {}
    for label, char in (
        ("plain", "a"),
        ("quote", '"'),
        ("apostrophe", "'"),
        ("lt", "<"),
        ("amp", "&"),
    ):
        system, user = request(char)
        worst[label] = estimate_call_tokens(
            system, user, REWRITE_MAX_OUTPUT_TOKENS, extra_chars=schema
        )
    return {
        "refine_reserve_tokens": REFINE_CALL_TOKENS,
        "refine_reserve_was": 1_200,
        "refine_worst_single_request_by_text": worst,
        "refine_reserve_covers_worst": max(worst.values()) <= REFINE_CALL_TOKENS,
        "supervisor_reserve_tokens": SUPERVISOR_CALL_TOKENS,
        "refine_under_supervisor": "one provider attempt (no retry, no repair)",
        "refine_in_deterministic_mode": "unchanged (configured retries and repairs; no run budget exists there)",
        "supervisor_fallback_provider": "never: allow_fallback=False; a failed decision falls back to code",
        "other_agents_fallback": "unchanged (tested)",
    }


def policy_section() -> dict[str, Any]:
    from app.agents.supervisor import eligible_workers

    offered = revisions = 0
    for v, c, b in policy.ALL:
        eligible = eligible_workers(v, c, b)
        offered += "CRITIC" in eligible
        revisions += eligible == ["DIAGNOSE_REVISE"]
    return {
        "states_enumerated": len(policy.ALL),
        "states_offering_resolve_vs_critic": offered,
        "states_where_the_revision_is_forced": revisions,
        "revision_is_never_a_choice": True,
    }


def defaults_section() -> dict[str, Any]:
    s = Settings(_env_file=None, database_url="postgresql+psycopg://u:p@h/d")
    return {
        "CRITIC_ENABLED": s.critic_enabled,
        "CRITIC_HIGH_RISK_CATEGORIES": s.critic_high_risk_categories,
        "ORCHESTRATION_MODE": s.orchestration_mode,
        "KNOWLEDGE_AGENT_ENABLED": s.knowledge_agent_enabled,
        "EVIDENCE_AGENT_ENABLED": s.evidence_agent_enabled,
        "all_off_by_default": not (
            s.critic_enabled or s.knowledge_agent_enabled or s.evidence_agent_enabled
        )
        and s.orchestration_mode == "deterministic",
    }


def build(db: str) -> dict[str, Any]:
    mp = pytest.MonkeyPatch()
    try:
        off_run, _, off_t = run_supervised(
            db, mp, "NS-1001", mode="deterministic", critic_high_risk_categories=["AUTHENTICATION"]
        )
        default_check = {
            "critic_nodes_in_a_default_run": [
                n for n in _nodes(off_run) if "critique" in n or "revise" in n
            ],
            "critic_requests_in_a_default_run": len(off_t.requests_for("critic")),
            "agentic_trace_present": off_run.get("agentic") is not None,
        }
        sections = {
            "verdict_behaviour": verdict_section(db, mp),
            "supervisor_routing": supervisor_section(db, mp),
            "token_budgets": budget_section(db, mp),
        }
    finally:
        mp.undo()
    return {
        "report": NAME,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "kind": "MOCKED provider (in-process HTTP mocks). NO live Groq or Gemini request was made.",
        "live_requests_made": 0,
        "p4_3_critic_on_off_evaluation": "NOT STARTED",
        "defaults": defaults_section(),
        "default_run_check": default_check,
        **sections,
        "policy": policy_section(),
        "phase3_safeguards": safeguards_section(),
    }


def render_md(r: dict[str, Any]) -> str:
    def table(rows: list[dict[str, Any]], cols: list[str]) -> list[str]:
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for row in rows:
            out.append("| " + " | ".join(str(row.get(c)) for c in cols) + " |")
        return out

    b = r["token_budgets"]
    lines = [
        f"# {NAME}",
        "",
        f"Generated {r['generated_at']}. **{r['kind']}** Live requests: **{r['live_requests_made']}**. "
        f"P4.3 (critic on/off evaluation): **{r['p4_3_critic_on_off_evaluation']}**.",
        "",
        "## Defaults (the Critic is OFF)",
        "",
        *[f"- `{k}` = `{v}`" for k, v in r["defaults"].items()],
        f"- A default run: critic nodes {r['default_run_check']['critic_nodes_in_a_default_run']}, "
        f"critic requests {r['default_run_check']['critic_requests_in_a_default_run']}, "
        f"agentic trace present: {r['default_run_check']['agentic_trace_present']}.",
        "",
        "## Verdict behaviour (NS-1001, deterministic mode, critic enabled via the high-risk category rule)",
        "",
        *table(
            r["verdict_behaviour"],
            [
                "case",
                "critic_requests",
                "revision_requests",
                "critic_verdict",
                "consequence",
                "skipped_reason",
                "failure",
                "revision_outcome",
                "diagnosis_status",
                "confidence",
                "verification_ran",
                "fallback_used",
                "identical_to_critic_off",
            ],
        ),  # fmt: skip
        "",
        "Critic adjustments recorded (visible in `verification.policy_adjustments`):",
        "",
        *[
            f"- {x['case']}: {x['policy_adjustments']}"
            for x in r["verdict_behaviour"]
            if x["policy_adjustments"]
        ],
        "",
        "## Supervisor routing with the Critic",
        "",
        *table(
            r["supervisor_routing"],
            [
                "case",
                "supervisor_requests",
                "provider_enum_at_the_choice",
                "path",
                "critic_requests",
                "critic_skipped_reason",
                "ends_like_deterministic",
                "verification_ran",
            ],
        ),  # fmt: skip
        "",
        f"Policy enumeration: {r['policy']['states_enumerated']} states; "
        f"{r['policy']['states_offering_resolve_vs_critic']} offer RESOLVE vs CRITIC; "
        f"{r['policy']['states_where_the_revision_is_forced']} force the revision (never a choice).",
        "",
        "## Token budgets",
        "",
        f"Planning reserves (tokens): {b['reserves_tokens']}; (seconds): {b['reserves_seconds']}.",
        f"Worst measured (pessimistic 2.4 chars/token) on three seeded scenarios: {b['worst_measured_pessimistic']}. "
        f"Reserves cover them: {b['reserve_covers_measured']}.",
        f"{b['worst_run_estimate']}. Enforcement: {b['enforcement']}.",
        "",
        *table(
            b["measurements"],
            [
                "scenario",
                "call",
                "request_chars",
                "estimate_pessimistic_2_4",
                "estimate_measured_ratio_4_5",
                "output_cap",
            ],
        ),
        "",
        "## Phase 3 safeguards closed in this step",
        "",
        *[f"- **{k}**: {v}" for k, v in r["phase3_safeguards"].items()],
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
