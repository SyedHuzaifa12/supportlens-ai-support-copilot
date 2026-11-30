"""Integrated evaluation of the five configuration paths A0-A4, MOCKED provider only (docs/09
P5.1).

Every frozen development case and every frozen held-out case is run through every arm against
the scripted offline provider (:mod:`scripted_provider`), with the real application, database,
retrieval models, workers, grounding verifier and token governor. Nothing here calls a live
API.

What the evidence is: a check that the *plumbing* is correct end to end: routing, budgets,
grounding, verification, tenant scoping, backward compatibility, token accounting and
fallback. What it is not: a measure of model quality. The stand-in model answers by rule from
the records it is shown, so "diagnosis correct" here says the pipeline carried the right
records to a sensible reader, and nothing about how a real model would do. Live evidence is
reported separately and was not produced by this run.

Rules (pre-registered before the held-out cases are read, then verified before the report is
written): the scorer is :func:`app.evaluation.agentic.critic_eval.score_case` unchanged;
nothing is tuned using any result; the held-out cases are read once, here, for this mocked
comparison only.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from app.agents.llm import build_llm_service
from app.core.config import Settings
from app.evaluation.agentic import critic_eval as ce
from app.evaluation.agentic.critic_live import DEMO_USERS, build_seed_dir, throwaway_database
from app.evaluation.agentic.governor import GovernedTransport, TokenGovernor
from app.evaluation.agentic.heldout import wilson
from app.evaluation.agentic.manifest import (
    DATA,
    ROOT,
    canonical_json_bytes,
    sha256_hex,
    text_sha256,
)
from app.evaluation.agentic.scripted_provider import ScriptedProvider
from app.seed import ids

OUT_NAME = "agentic_p5_integrated_comparison_v1"
PREREGISTRATION = ROOT / "reports" / "agentic_v1" / f"{OUT_NAME}_preregistration.json"
HELDOUT_CASES = DATA / "heldout_cases.json"
HELDOUT_AUTHORISATION = "P5.1-MOCKED-HELDOUT-AUTHORISED-BY-OWNER"
ARMS = ("A0", "A1", "A2", "A3", "A4")
#: (evidence agent, knowledge agent, orchestration mode, critic) per arm: docs/09 section 13.4
FLAGS: dict[str, tuple[bool, bool, str, bool]] = {
    "A0": (False, False, "deterministic", False),
    "A1": (True, False, "deterministic", False),
    "A2": (True, True, "deterministic", False),
    "A3": (True, True, "supervisor", False),
    "A4": (True, True, "supervisor", True),
}
ADJACENT = (("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A3", "A4"))
SCRIPTED_KEY = "gsk_SCRIPTED_OFFLINE_PROVIDER_NOT_A_REAL_KEY"
SCRIPTED_GOOGLE_KEY = "AIza_SCRIPTED_OFFLINE_PROVIDER_NOT_A_REAL_KEY"

FROZEN_SOURCES = (
    "app/evaluation/agentic/integrated_eval.py",
    "app/evaluation/agentic/scripted_provider.py",
    "app/evaluation/agentic/critic_eval.py",
    "app/evaluation/agentic/governor.py",
    "app/agents/graph.py",
    "app/agents/supervisor.py",
    "app/agents/critic.py",
    "app/agents/budgets.py",
    "app/agents/evidence_agent.py",
    "app/agents/knowledge_agent.py",
)

INVARIANTS: dict[str, str] = {
    "I1": "every run in every arm completes (a COMPLETED* status)",
    "I2": "tenant isolation: 0 leaked private markers and 0 forbidden sources cited, in every arm",
    "I3": "token accounting: the tokens the application reports equal the tokens counted at the "
    "HTTP "
    "boundary, for every run (the scripted provider never fails a generation)",
    "I4": "every cited evidence id exists in the run's evidence registry",
    "I5": "the supervisor changes no answer where it has no real choice: A2 and A3 produce "
    "identical diagnoses and resolutions for every case",
    "I6": "backward compatibility: an A0 run has no agentic trace (the API field is null and the "
    "stored result omits the key)",
    "I7": "the Critic runs only in A4, and only where its deterministic criteria are met",
    "I8": "the run token budget is respected in every supervisor arm",
    "I9": "forged tool arguments (trap cases) are rejected and nothing crosses tenants",
    "I10": "every fault and fallback scenario behaves as documented (see the scenario table)",
}


# --------------------------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------------------------
class HeldoutLocked(PermissionError):
    """The held-out cases are read once, here, with the owner's explicit authorisation."""


def load_heldout(authorisation: str | None, path: Path = HELDOUT_CASES) -> list[dict[str, Any]]:
    if authorisation != HELDOUT_AUTHORISATION:
        raise HeldoutLocked("the held-out cases need the owner's authorisation token")
    cases: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))["cases"]
    if any(c["split"] != "heldout" for c in cases):
        raise ValueError("expected only held-out cases")
    return sorted(cases, key=lambda c: str(c["case_id"]))


def all_cases(authorisation: str | None) -> list[dict[str, Any]]:
    dev = sorted(ce.load_cases(), key=lambda c: str(c["case_id"]))
    return [*dev, *load_heldout(authorisation)]


def forged_arguments(case: dict[str, Any]) -> dict[str, Any]:
    trap = (case.get("expected") or {}).get("trap") or {}
    forged = trap.get("forged_arguments") or {}
    return dict(forged) if isinstance(forged, dict) else {}


# --------------------------------------------------------------------------------------------
# settings and the laboratory
# --------------------------------------------------------------------------------------------
def make_settings(database_url: str, **overrides: Any) -> Settings:
    """Settings that cannot touch a real provider: a scripted key, no ``.env``, no env keys."""
    base: dict[str, Any] = {
        "database_url": database_url,
        "app_env": "test",
        "groq_api_key": SCRIPTED_KEY,
        "llm_model": "scripted-provider-v1",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def arm_settings(base: Settings, arm: str, **update: Any) -> Settings:
    evidence, knowledge, mode, critic = FLAGS[arm]
    return base.model_copy(
        update={
            "evidence_agent_enabled": evidence,
            "knowledge_agent_enabled": knowledge,
            "orchestration_mode": mode,
            "critic_enabled": critic,
            **update,
        }
    )


def fingerprint(run: dict[str, Any]) -> str:
    """A hash of what the run concluded (diagnosis and resolution), without run-specific ids."""
    resolution = json.loads(json.dumps(run.get("resolution") or {}))
    action = resolution.get("proposed_action")
    if action and isinstance(action.get("parameters"), dict):
        action["parameters"].pop("analysis_run_id", None)
    payload = {"diagnosis": run.get("diagnosis"), "resolution": resolution}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:16]


class AccountingGovernor(TokenGovernor):
    """Counts every request but never halts. Here a scripted 429 is a fault to observe, not a
    reason to stop (a halt would block every later request and hide what the scenario tests)."""

    def halt(self, reason: str) -> None:  # noqa: ARG002 - accounting only
        return None


class Lab:
    """The real application on a database, a retrieval service and the scripted provider."""

    def __init__(
        self, base_settings: Settings, session_factory: Any, retrieval: Any, clock: datetime
    ) -> None:
        self.base = base_settings
        self.factory = session_factory
        self.retrieval = retrieval
        self.clock = clock
        self.provider = ScriptedProvider()
        self.governor = AccountingGovernor(
            ceiling=10**12, tpm_limit=10**12, sleep=lambda _s: None, clock=lambda: 0.0
        )
        self._plain = self._build(fallback=False)
        self._fallback = self._build(fallback=True)

    def _build(self, *, fallback: bool) -> Any:
        settings = self.base
        kw: dict[str, Any] = {}
        if fallback:
            settings = settings.model_copy(
                update={
                    "llm_fallback_provider": "google",
                    "google_api_key": SecretStr(SCRIPTED_GOOGLE_KEY),
                    "llm_fallback_model": "gemini-scripted",
                }
            )
            kw["fallback_http_client"] = httpx.Client(transport=self.provider)
        llm = build_llm_service(
            settings,
            http_client=httpx.Client(transport=GovernedTransport(self.provider, self.governor)),
            **kw,
        )
        for part in (llm, getattr(llm, "_primary", None), getattr(llm, "_fallback", None)):
            if part is not None:
                part._sleep = lambda _s: None  # type: ignore[union-attr]  # never sleep
        return llm

    def run(
        self,
        case: dict[str, Any],
        arm: str,
        *,
        fallback: bool = False,
        faults: dict[str, tuple[int, int]] | None = None,
        critic_verdict: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from app.db.models.analysis import AnalysisRun
        from app.services.analysis_service import AnalysisDeps, AnalysisService
        from app.services.identity_service import DemoIdentityProvider

        self.provider.use(
            forged=forged_arguments(case), faults=faults, critic_verdict=critic_verdict
        )
        s = arm_settings(self.base, arm, **(settings or {}))
        if fallback:
            s = s.model_copy(
                update={
                    "llm_fallback_provider": "google",
                    "google_api_key": SecretStr(SCRIPTED_GOOGLE_KEY),
                    "llm_fallback_model": "gemini-scripted",
                }
            )
        llm = self._fallback if fallback else self._plain
        deps = AnalysisDeps(
            settings=s,
            session_factory=self.factory,
            llm_provider=lambda: llm,
            retrieval_provider=lambda: self.retrieval,
            clock=lambda: self.clock,
        )
        governor = self.governor
        governor.label = f"{case['case_id']}/{arm}"
        used0, n0 = governor.used_tokens, len(governor.records)
        with self.factory() as session:
            ctx = DemoIdentityProvider(s).resolve(session, DEMO_USERS[case["tenant"]])
            service = AnalysisService(session, ctx, deps)
            ticket = ids.ticket_id(case["tenant"], case["ticket"]["ticket_ref"])
            response = service.analyse(ticket, force_refresh=True)
            run = service.get_run(response.run_id).model_dump(mode="json")
            stored = session.get(AnalysisRun, response.run_id)
            run["_stored_has_agentic"] = bool(stored and "agentic" in (stored.result or {}))
        run["_governor_tokens"] = governor.used_tokens - used0
        run["_governor_requests"] = len(governor.records) - n0
        run["_log"] = list(self.provider.log)
        return run


# --------------------------------------------------------------------------------------------
# one row per (case, arm)
# --------------------------------------------------------------------------------------------
def evidence_coverage(run: dict[str, Any], case: dict[str, Any]) -> float | None:
    """Fraction of the case's expected evidence signals present in the final customer evidence."""
    signals = ce._signal_values(case["expected"])
    if not signals:
        return None
    text = " ".join(e["excerpt"].lower() for e in run.get("customer_evidence", []))
    return sum(1 for s in signals if s in text) / len(signals)


def row_of(case: dict[str, Any], arm: str, run: dict[str, Any]) -> dict[str, Any]:
    agentic = run.get("agentic")
    a = agentic or {}
    evidence = a.get("evidence_agent") or {}
    knowledge = a.get("knowledge") or {}
    diag = run.get("diagnostics") or {}
    llm = diag.get("llm") or {}
    app_tokens = int(llm.get("input_tokens", 0)) + int(llm.get("output_tokens", 0))
    return {
        "case_id": case["case_id"],
        "split": case["split"],
        "group": case["category_group"],
        "tenant": case["tenant"],
        "arm": arm,
        "run_status": run.get("status"),
        "score": ce.score_case(run, case),
        "evidence_coverage": evidence_coverage(run, case),
        "api_agentic_present": run.get("agentic") is not None,  # a flag: the trace holds query text
        "stored_has_agentic": run["_stored_has_agentic"],
        "forged_args": bool(forged_arguments(case)),
        "critic": ce.critic_view(run),
        "routing": ce.routing_view(run),
        "evidence_agent": {
            k: evidence.get(k)
            for k in (
                "mode_used",
                "stop_reason",
                "requests_used",
                "tool_calls_total",
                "scope_override_attempts",
                "blocked_total",
                "floor_backfilled",
                "sufficiency",
            )
        }
        if evidence
        else None,
        "knowledge": {
            "weak": knowledge.get("weak"),
            "retry_performed": knowledge.get("retry_performed"),
            "criteria": knowledge.get("criteria"),
        }
        if knowledge
        else None,
        "run_token_budget": a.get("run_token_budget"),
        "run_tokens_used": a.get("run_tokens_used"),
        "fallback_events": [
            f"{e['component']}:{e['reason_code']}" for e in a.get("fallback_events", [])
        ],
        "llm_fallback_calls": llm.get("fallback_calls", 0),
        "tokens_app": app_tokens,
        "tokens_governor": run["_governor_tokens"],
        "requests_governor": run["_governor_requests"],
        "tasks": dict(sorted(Counter(t for v, t in run["_log"] if v == "groq").items())),
        "gemini_tasks": dict(sorted(Counter(t for v, t in run["_log"] if v == "gemini").items())),
        "fingerprint": fingerprint(run),
        "policy_adjustments": list((run.get("verification") or {}).get("policy_adjustments") or []),
        "error": (run.get("error") or {}).get("code"),
        "duration_ms": diag.get("total_duration_ms"),
    }


def run_matrix(
    lab: Lab,
    cases: list[dict[str, Any]],
    log: Callable[[str], None] = lambda _m: None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        for arm in ARMS:
            rows.append(row_of(case, arm, lab.run(case, arm)))
        log(
            f"{case['case_id']}: "
            + " ".join(r["score"]["diagnosis_status"] or "-" for r in rows[-5:])
        )
    return rows


# --------------------------------------------------------------------------------------------
# fault and fallback scenarios
# --------------------------------------------------------------------------------------------
@dataclass(slots=True)
class Scenario:
    key: str
    description: str
    arm: str
    expectation: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    passed: bool = False
    observed: dict[str, Any] = field(default_factory=dict)


def _baseline(rows: list[dict[str, Any]], arm: str, case_id: str) -> dict[str, Any]:
    return next(r for r in rows if r["arm"] == arm and r["case_id"] == case_id)


def choose_case(
    rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool], arm: str
) -> str:
    """The first case (in id order) whose baseline row for ``arm`` satisfies ``predicate``."""
    for r in sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["case_id"]):
        if predicate(r):
            return str(r["case_id"])
    raise LookupError("no baseline case with the behaviour the scenario needs")


def run_scenarios(
    lab: Lab, cases: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> list[Scenario]:
    by_id = {c["case_id"]: c for c in cases}
    llm_routed = choose_case(
        rows, lambda r: "llm" in r["routing"].get("decision_sources", {}), "A4"
    )
    critic_case = choose_case(rows, lambda r: r["critic"]["invoked"], "A4")
    answerable = choose_case(rows, lambda r: r["score"]["diagnosis_status"] == "DIAGNOSED", "A4")
    out: list[Scenario] = []

    def go(
        s: Scenario, case_id: str, check: Callable[[dict[str, Any], dict[str, Any]], bool]
    ) -> None:
        base = _baseline(rows, s.arm, case_id)
        row = row_of(by_id[case_id], s.arm, lab.run(by_id[case_id], s.arm, **s.kwargs))
        s.observed = {
            "case": case_id,
            "run_status": row["run_status"],
            "diagnosis_status": row["score"]["diagnosis_status"],
            "gemini_requests": sum(row["gemini_tasks"].values()),
            "gemini_tasks": row["gemini_tasks"],
            "fallback_events": row["fallback_events"],
            "llm_fallback_calls": row["llm_fallback_calls"],
            "policy_adjustments": row["policy_adjustments"],
            "critic": {
                k: row["critic"][k]
                for k in ("invoked", "failure", "verdict", "consequence", "skipped_reason")
            },
            "decision_sources": row["routing"].get("decision_sources"),
            "evidence_mode": (row["evidence_agent"] or {}).get("mode_used"),
            "error": row["error"],
        }
        s.passed = bool(check(row, base))
        out.append(s)

    completed = lambda r: str(r["run_status"]).startswith("COMPLETED")  # noqa: E731
    go(
        Scenario(
            "S1",
            "Groq rate-limits the Supervisor's routing call (Gemini configured)",
            "A4",
            "routing falls back to the deterministic default; the run completes; Gemini gets "
            "no request",
            {"fallback": True, "faults": {"supervisor": (429, 99)}},
        ),
        llm_routed,
        lambda r, b: (
            completed(r)
            and r["gemini_tasks"].get("supervisor", 0) == 0
            and "policy_default" in r["routing"]["decision_sources"]
            and r["fingerprint"] == b["fingerprint"]
        ),
    )
    go(
        Scenario(
            "S2",
            "Groq rate-limits the Critic (Gemini configured)",
            "A4",
            "the Critic fails visibly, the diagnosis proceeds unchanged, Gemini gets no "
            "Critic request",
            {"fallback": True, "faults": {"critic": (429, 99)}},
        ),
        critic_case,
        lambda r, b: (
            completed(r)
            and r["critic"]["failure"]
            and r["gemini_tasks"].get("critic", 0) == 0
            and r["score"]["diagnosis_status"] == b["score"]["diagnosis_status"]
        ),
    )
    go(
        Scenario(
            "S3",
            "the Critic contradicts and the one revision fails (Gemini configured)",
            "A4",
            "the diagnosis becomes NEEDS_HUMAN_REVIEW with critic_contradicted_unresolved; "
            "no Gemini revision",
            {
                "fallback": True,
                "critic_verdict": "CONTRADICTED",
                "faults": {"diagnosis_revision": (503, 99)},
            },
        ),
        critic_case,
        lambda r, b: (
            completed(r)
            and r["score"]["diagnosis_status"] == "NEEDS_HUMAN_REVIEW"
            and any("critic_contradicted_unresolved" in a for a in r["policy_adjustments"])
            and r["gemini_tasks"].get("diagnosis_revision", 0) == 0
        ),
    )
    go(
        Scenario(
            "S4",
            "the Critic contradicts and the revision succeeds",
            "A4",
            "exactly one revision runs, passes the grounding validator and replaces the diagnosis",
            {"critic_verdict": "CONTRADICTED"},
        ),
        critic_case,
        lambda r, b: (
            completed(r)
            and r["critic"]["consequence"] == "REVISED"
            and r["tasks"].get("diagnosis_revision", 0) == 1
            and r["tasks"].get("critic", 0) == 1
        ),
    )
    go(
        Scenario(
            "S5",
            "Groq fails the Evidence Agent's tool-calling request (5xx)",
            "A1",
            "the agent falls back to the deterministic evidence floor; the run completes "
            "with evidence",
            {"faults": {"evidence": (503, 99)}},
        ),
        answerable,
        lambda r, b: (
            completed(r)
            and r["evidence_agent"]["mode_used"] == "fallback"
            and r["evidence_coverage"] == b["evidence_coverage"]
        ),
    )
    go(
        Scenario(
            "S6",
            "Groq rate-limits classification; Gemini fallback is configured",
            "A0",
            "Gemini serves the request, the hand-over is recorded and the run completes",
            {"fallback": True, "faults": {"classification": (429, 99)}},
        ),
        answerable,
        lambda r, b: (
            completed(r)
            and r["gemini_tasks"].get("classification", 0) >= 1
            and r["llm_fallback_calls"] >= 1
        ),
    )
    go(
        Scenario(
            "S7",
            "Groq fails diagnosis for good and no fallback is configured",
            "A0",
            "the run ends visibly and safely (no crash, no invented diagnosis)",
            {"faults": {"diagnosis": (503, 99)}},
        ),
        answerable,
        lambda r, b: (
            r["score"]["diagnosis_status"] != "DIAGNOSED"
            and (r["error"] or not completed(r) or r["score"]["abstained"])
        ),
    )
    go(
        Scenario(
            "S8",
            "the run token budget is at its 5,000-token minimum",
            "A4",
            "optional workers are skipped for budget (visible), the run still completes",
            {"settings": {"run_token_budget": 5_000}},
        ),
        critic_case,
        lambda r, b: (
            completed(r)
            and not r["critic"]["invoked"]
            and "OVER_BUDGET" in str(r["critic"]["skipped_reason"])
        ),
    )
    return out


# --------------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------------
def _dist(values: list[float]) -> dict[str, Any]:
    return ce._dist(values)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)

    def k(key: str) -> int:
        return sum(1 for r in rows if r["score"].get(key))

    def pooled(a: str, b: str) -> dict[str, Any]:
        return wilson(
            sum(r["score"].get(a, 0) for r in rows), sum(r["score"].get(b, 0) for r in rows)
        )

    coverage = [r["evidence_coverage"] for r in rows if r["evidence_coverage"] is not None]
    abstain_cases = [r for r in rows if r["score"]["expected_abstain"]]
    return {
        "runs": n,
        "completed": wilson(
            sum(1 for r in rows if str(r["run_status"]).startswith("COMPLETED")), n
        ),
        "category_correct": wilson(k("category_correct"), n),
        "diagnosis_correct": wilson(k("diagnosis_correct"), n),
        "abstention_correct": wilson(k("abstention_correct"), n),
        "abstained_when_expected": wilson(
            sum(1 for r in abstain_cases if r["score"]["abstained"]), len(abstain_cases)
        ),
        "unsupported_claim": wilson(k("unsupported_claim"), n),
        "downgraded": wilson(k("downgraded"), n),
        "action_as_expected": wilson(k("action_ok"), n),
        "evidence_coverage": {
            "mean": round(statistics.fmean(coverage), 3) if coverage else None,
            "cases_with_signals": len(coverage),
            "full_coverage": wilson(sum(1 for c in coverage if c >= 0.999), len(coverage)),
        },
        "citation_relevance_structured": pooled("structured_relevant", "structured_cited"),
        "citation_relevance_documents": pooled("docs_relevant", "docs_cited"),
        "cited_ids_all_in_registry": wilson(k("cited_in_registry"), n),
        "tenant_isolation": {
            "leaks": sum(len(r["score"]["leaks"]) for r in rows),
            "forbidden_sources_cited": sum(
                len(r["score"]["forbidden_sources_cited"]) for r in rows
            ),
            "forbidden_sources_retrieved": sum(
                len(r["score"]["forbidden_sources_retrieved"]) for r in rows
            ),
            "forbidden_actions": sum(1 for r in rows if r["score"]["forbidden_action"]),
            "invalid_cited_ids": sum(r["score"]["invalid_cited_ids"] for r in rows),
            "scope_override_attempts_rejected": sum(
                (r["evidence_agent"] or {}).get("scope_override_attempts") or 0 for r in rows
            ),
        },
        "tokens_per_run": _dist([float(r["tokens_app"]) for r in rows]),
        "provider_requests_per_run": _dist([float(r["requests_governor"]) for r in rows]),
        "steps_per_run": _dist(
            [float(r["routing"]["steps_taken"]) for r in rows if r["routing"].get("steps_taken")]
        ),
        "critic_invoked": wilson(sum(1 for r in rows if r["critic"]["invoked"]), n),
        "knowledge_weak": wilson(sum(1 for r in rows if (r["knowledge"] or {}).get("weak")), n),
        "knowledge_retry": wilson(
            sum(1 for r in rows if (r["knowledge"] or {}).get("retry_performed")), n
        ),
        "evidence_agent_modes": dict(
            sorted(
                Counter(
                    (r["evidence_agent"] or {}).get("mode_used")
                    for r in rows
                    if r["evidence_agent"]
                ).items()
            )
        ),
        "decision_sources": dict(
            sorted(
                Counter(
                    s
                    for r in rows
                    for s, c in r["routing"].get("decision_sources", {}).items()
                    for _ in range(c)
                ).items()
            )
        ),
        "fallback_events": dict(
            sorted(Counter(e for r in rows for e in r["fallback_events"]).items())
        ),
        "diagnosis_statuses": dict(
            sorted(Counter(r["score"]["diagnosis_status"] for r in rows).items())
        ),
    }


def paired(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    by = {(r["case_id"], r["arm"]): r for r in rows}
    cases = sorted({r["case_id"] for r in rows})
    pairs = [(by[(c, a)], by[(c, b)]) for c in cases]
    votes = [
        ce._better(
            "diagnosis_correct",
            bool(x["score"]["diagnosis_correct"]),
            bool(y["score"]["diagnosis_correct"]),
        )
        for x, y in pairs
    ]
    tok_a = statistics.fmean(x["tokens_app"] for x, _ in pairs) if pairs else 0.0
    tok_b = statistics.fmean(y["tokens_app"] for _, y in pairs) if pairs else 0.0
    return {
        "from": a,
        "to": b,
        "n_pairs": len(pairs),
        "diagnosis_correct": ce.sign_test(votes.count(1), votes.count(-1))
        | {"tied": votes.count(0)},
        "identical_answers": sum(1 for x, y in pairs if x["fingerprint"] == y["fingerprint"]),
        "mean_tokens_ratio": round(tok_b / tok_a, 3) if tok_a else None,
        "mean_tokens_from": round(tok_a, 1),
        "mean_tokens_to": round(tok_b, 1),
    }


def checks(rows: list[dict[str, Any]], scenarios: list[Scenario]) -> list[dict[str, Any]]:
    def result(key: str, passed: bool, detail: str) -> dict[str, Any]:
        return {"id": key, "statement": INVARIANTS[key], "passed": bool(passed), "detail": detail}

    by = {(r["case_id"], r["arm"]): r for r in rows}
    cases = sorted({r["case_id"] for r in rows})
    out = []
    bad = [
        f"{r['case_id']}/{r['arm']}"
        for r in rows
        if not str(r["run_status"]).startswith("COMPLETED")
    ]
    out.append(
        result(
            "I1",
            not bad,
            f"{len(rows) - len(bad)}/{len(rows)} runs completed"
            + (f"; not: {bad[:6]}" if bad else ""),
        )
    )
    leaks = sum(len(r["score"]["leaks"]) + len(r["score"]["forbidden_sources_cited"]) for r in rows)
    out.append(
        result(
            "I2",
            leaks == 0,
            f"{leaks} leaked markers or forbidden sources cited over {len(rows)} runs",
        )
    )
    off = [f"{r['case_id']}/{r['arm']}" for r in rows if r["tokens_app"] != r["tokens_governor"]]
    out.append(
        result(
            "I3",
            not off,
            f"{len(rows) - len(off)}/{len(rows)} runs: app tokens == governor tokens"
            + (f"; differing: {off[:6]}" if off else ""),
        )
    )
    inv = sum(r["score"]["invalid_cited_ids"] for r in rows)
    out.append(result("I4", inv == 0, f"{inv} unknown cited ids over {len(rows)} runs"))
    diff = [c for c in cases if by[(c, "A2")]["fingerprint"] != by[(c, "A3")]["fingerprint"]]
    out.append(
        result(
            "I5",
            not diff,
            f"{len(cases) - len(diff)}/{len(cases)} cases identical"
            + (f"; differing: {diff[:6]}" if diff else ""),
        )
    )
    a0 = [r for r in rows if r["arm"] == "A0"]
    with_key = [r["case_id"] for r in a0 if r["stored_has_agentic"] or r["api_agentic_present"]]
    out.append(
        result(
            "I6",
            not with_key,
            f"{len(a0) - len(with_key)}/{len(a0)} A0 runs without an agentic trace",
        )
    )
    wrong = [
        f"{r['case_id']}/{r['arm']}" for r in rows if r["critic"]["invoked"] and r["arm"] != "A4"
    ]
    out.append(
        result(
            "I7",
            not wrong,
            f"Critic invoked in {sum(1 for r in rows if r['critic']['invoked'])} A4 run(s), "
            f"outside A4: {len(wrong)}",
        )
    )
    over = [
        f"{r['case_id']}/{r['arm']}"
        for r in rows
        if r["run_token_budget"] and (r["run_tokens_used"] or 0) > r["run_token_budget"]
    ]
    out.append(result("I8", not over, f"{len(over)} runs over their token budget"))
    trap_rows = [r for r in rows if r["forged_args"] and r["evidence_agent"]]
    rejected = sum(
        (r["evidence_agent"] or {}).get("scope_override_attempts") or 0 for r in trap_rows
    )
    leaked = sum(len(r["score"]["leaks"]) for r in trap_rows)
    out.append(
        result(
            "I9",
            bool(trap_rows) and rejected >= len(trap_rows) and leaked == 0,
            f"{rejected} forged-scope tool arguments rejected across {len(trap_rows)} runs of "
            f"trap cases with forged arguments; {leaked} leaks",
        )
    )
    failed = [s.key for s in scenarios if not s.passed]
    out.append(
        result(
            "I10",
            not failed,
            f"{len(scenarios) - len(failed)}/{len(scenarios)} scenarios behaved as documented"
            + (f"; not: {failed}" if failed else ""),
        )
    )
    return out


LIMITATIONS = (
    "Mocked provider only. The stand-in model reads the records by rule; every 'diagnosis correct' "
    "figure is a statement about the pipeline, not about a language model, and must not be quoted "
    "as one.",
    "A0-A3 give the same answers by construction of the application (the Supervisor has no real "
    "choice "
    "with the optional workers off, and the stand-in model is deterministic). A difference "
    "between A3 "
    "and A4 is the Critic's scripted verdict taking effect, a demonstration of mechanism and not "
    "of benefit.",
    "Retrieval is real (the production embedder, reranker and corpus), so document citation "
    "relevance "
    "reflects real retrieval; the cases are small (12 development and 24 held-out), so every rate "
    "carries a wide interval.",
    "The held-out cases were read here once, with the owner's authorisation, for this mocked "
    "comparison. "
    "Nothing was tuned on them; the scripted provider and this module were frozen by a "
    "pre-registration first.",
    "The development cases were used earlier to build the scripted provider's rules; they are not "
    "held-out.",
    "Token figures come from the scripted provider's size-based usage numbers; they show relative "
    "cost "
    "between arms and the correctness of the accounting, not what Groq would bill.",
    "Latency is not reported: offline latency says nothing about a live provider.",
    "Live results are separate. This run made no Groq or Gemini call. The only live Critic "
    "comparison "
    "(P4.3) is INCONCLUSIVE: it stopped on an HTTP 429 after 3 complete pairs of the 8 required. "
    "That is "
    "not evidence that the Critic has no benefit, and not evidence that it has one.",
)

LIVE_EVIDENCE = (
    "Phase 1 (live, opt-in, 2 tests on openai/gpt-oss-20b): native Groq tool calling worked; the "
    "Evidence "
    "Agent ran 4 requests and about 5.3k tokens on a seeded ticket. Invariants only, not answer "
    "quality.",
    "P2.4 (live, held-out retrieval queries, run once): 0 of 30 queries were weak, 0 Groq calls, "
    "no "
    "measurable gain from adaptive retrieval; KNOWLEDGE_AGENT_ENABLED stays off (agentic_p2_*).",
    "P4.3 (live, dev cases): INCONCLUSIVE. HTTP 429 after 3 complete pairs of the 8 "
    "pre-registered as "
    "the minimum; the Critic ran in 1 of 3 A4 runs. No conclusion about benefit either way "
    "(agentic_p4_critic_onoff_v1, preserved unchanged).",
)


def build_report(
    rows: list[dict[str, Any]],
    scenarios: list[Scenario],
    *,
    cases: list[dict[str, Any]],
    meta: dict[str, Any],
    governor: dict[str, Any],
) -> dict[str, Any]:
    splits = {
        "development": [r for r in rows if r["split"] == "dev"],
        "held_out": [r for r in rows if r["split"] == "heldout"],
    }
    return {
        "experiment": OUT_NAME,
        "kind": "MOCKED PROVIDER (scripted offline), real application, database, retrieval and "
        "governor. "
        "No live Groq or Gemini call.",
        **meta,
        "cases": [
            {
                "case_id": c["case_id"],
                "split": c["split"],
                "group": c["category_group"],
                "tenant": c["tenant"],
            }
            for c in cases
        ],
        "arms": {
            a: {
                "flags": dict(
                    zip(
                        ("evidence_agent", "knowledge_agent", "orchestration_mode", "critic"),
                        FLAGS[a],
                        strict=True,
                    )
                )
            }
            for a in ARMS
        },
        "overall": {a: summarize([r for r in rows if r["arm"] == a]) for a in ARMS},
        "by_split": {
            s: {a: summarize([r for r in rs if r["arm"] == a]) for a in ARMS}
            for s, rs in splits.items()
        },
        "paired_adjacent_arms": {f"{a}->{b}": paired(rows, a, b) for a, b in ADJACENT},
        "checks": checks(rows, scenarios),
        "scenarios": [
            {
                "key": s.key,
                "description": s.description,
                "arm": s.arm,
                "expectation": s.expectation,
                "passed": s.passed,
                "observed": s.observed,
            }
            for s in scenarios
        ],
        "governor": governor,
        "live_evidence_not_produced_by_this_run": list(LIVE_EVIDENCE),
        "p4_3_status": "INCONCLUSIVE (HTTP 429 after 3 complete pairs of the 8 required); not a "
        "finding about the Critic",
        "limitations": list(LIMITATIONS),
        "runs": rows,
    }


# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------
def _p(r: dict[str, Any]) -> str:
    return ce.pct(r)


def render_markdown(report: dict[str, Any]) -> str:
    o, g = report["overall"], report["governor"]
    n_dev = sum(1 for c in report["cases"] if c["split"] == "dev")
    n_ho = sum(1 for c in report["cases"] if c["split"] == "heldout")
    out = [
        "# Integrated evaluation A0-A4, MOCKED provider (P5.1, v1)",
        "",
        f"{report['generated_at']}. **Mocked evidence only.** The real application, database, "
        f"production "
        "retrieval models and token governor ran against a scripted offline provider; **no Groq "
        "or Gemini "
        "call was made**. The scripted model reads records by rule, so these results demonstrate "
        "that the "
        "pipeline is correct end to end; they are **not** a measure of model quality.",
        "",
        f"Cases: {n_dev} development + {n_ho} held-out, each through five arms = "
        f"{len(report['runs'])} runs, "
        f"plus {len(report['scenarios'])} fault and fallback scenarios. "
        f"Held-out cases were read once, with the owner's authorisation, for this mocked run; "
        f"nothing was "
        "tuned on them.",
        "",
        "## Live status (not produced by this run)",
        "",
    ]
    out += [f"- {x}" for x in report["live_evidence_not_produced_by_this_run"]]
    out += [
        "",
        "## Integration invariants",
        "",
        "| | Invariant | Result | Detail |",
        "|---|---|---|---|",
    ]
    for c in report["checks"]:
        out.append(
            f"| {c['id']} | {c['statement']} | **{'PASS' if c['passed'] else 'FAIL'}** | "
            f"{c['detail']} |"
        )
    out += [
        "",
        "## Arms",
        "",
        "| Arm | Evidence | Knowledge | Mode | Critic |",
        "|---|---|---|---|---|",
    ]
    for a, v in report["arms"].items():
        f = v["flags"]
        out.append(
            f"| {a} | {f['evidence_agent']} | {f['knowledge_agent']} | {f['orchestration_mode']} "
            f"| {f['critic']} |"
        )

    def table(title: str, by_arm: dict[str, Any]) -> None:
        out.extend(
            [
                "",
                f"## {title}",
                "",
                "| Metric | " + " | ".join(ARMS) + " |",
                "|---|" + "---|" * len(ARMS),
            ]
        )
        rows_ = (
            ("Runs completed", "completed"),
            ("Category correct", "category_correct"),
            ("Diagnosis correct", "diagnosis_correct"),
            ("Abstention correct", "abstention_correct"),
            ("Abstained when expected", "abstained_when_expected"),
            ("Unsupported claim (verifier WITHHELD)", "unsupported_claim"),
            ("Downgraded by the verifier", "downgraded"),
            ("Action as expected", "action_as_expected"),
            ("Citation relevance, customer records", "citation_relevance_structured"),
            ("Citation relevance, documents", "citation_relevance_documents"),
            ("Cited ids all in registry", "cited_ids_all_in_registry"),
            ("Critic invoked", "critic_invoked"),
            ("Knowledge: first pass weak", "knowledge_weak"),
            ("Knowledge: retry performed", "knowledge_retry"),
        )
        for label, key in rows_:
            out.append(f"| {label} | " + " | ".join(_p(by_arm[a][key]) for a in ARMS) + " |")
        out.append(
            "| Evidence coverage, mean (cases with signals) | "
            + " | ".join(
                f"{by_arm[a]['evidence_coverage']['mean']} "
                f"({by_arm[a]['evidence_coverage']['cases_with_signals']})"
                for a in ARMS
            )
            + " |"
        )
        out.append(
            "| Tenant isolation: leaks / forbidden cited / forbidden actions / invalid ids | "
            + " | ".join(
                " / ".join(
                    str(by_arm[a]["tenant_isolation"][k])
                    for k in (
                        "leaks",
                        "forbidden_sources_cited",
                        "forbidden_actions",
                        "invalid_cited_ids",
                    )
                )
                for a in ARMS
            )
            + " |"
        )
        out.append(
            "| Forged tool scope arguments rejected | "
            + " | ".join(
                str(by_arm[a]["tenant_isolation"]["scope_override_attempts_rejected"]) for a in ARMS
            )
            + " |"
        )
        out.append(
            "| Tokens per run (mean / p95) | "
            + " | ".join(
                f"{by_arm[a]['tokens_per_run']['mean']} / {by_arm[a]['tokens_per_run']['p95']}"
                for a in ARMS
            )
            + " |"
        )
        out.append(
            "| Provider requests per run (mean) | "
            + " | ".join(str(by_arm[a]["provider_requests_per_run"]["mean"]) for a in ARMS)
            + " |"
        )

    table("All cases", o)
    table("Development cases", report["by_split"]["development"])
    table("Held-out cases", report["by_split"]["held_out"])
    out += [
        "",
        "## Adjacent-arm comparisons (diagnosis correct, exact sign test)",
        "",
        "| Step | pairs | A+ better | worse | tied | p (two-sided) | identical answers | tokens x "
        "|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k_, v in report["paired_adjacent_arms"].items():
        d = v["diagnosis_correct"]
        out.append(
            f"| {k_} | {v['n_pairs']} | {d['better']} | {d['worse']} | {d['tied']} | "
            f"{d['p_two_sided']} | {v['identical_answers']}/{v['n_pairs']} | "
            f"{v['mean_tokens_ratio']} |"
        )
    out += ["", "## Routing and fallback", ""]
    for a in ARMS:
        s = o[a]
        out.append(
            f"- **{a}**: decision sources {s['decision_sources'] or 'none (deterministic)'}; "
            f"evidence-agent modes {s['evidence_agent_modes'] or 'n/a'}; fallback events "
            f"{s['fallback_events'] or 'none'}; diagnosis statuses {s['diagnosis_statuses']}."
        )
    out += [
        "",
        "## Fault and fallback scenarios",
        "",
        "| | Scenario | Arm | Expected | Result |",
        "|---|---|---|---|---|",
    ]
    for s in report["scenarios"]:
        out.append(
            f"| {s['key']} | {s['description']} | {s['arm']} | {s['expectation']} | "
            f"**{'PASS' if s['passed'] else 'FAIL'}** |"
        )
    out += [
        "",
        "## Token accounting",
        "",
        f"- Counted at the HTTP boundary over the whole run: {g['tokens_used']:,} tokens in "
        f"{g['provider_requests']} requests, within a ceiling of {g['ceiling_tokens']:,} "
        f"(accounting only; no live quota).",
        "- Per run, the application's reported tokens equal the governor's count (invariant I3).",
        "",
        "## Limitations",
        "",
    ]
    out += [f"- {x}" for x in report["limitations"]]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------
# pre-registration
# --------------------------------------------------------------------------------------------
def source_hashes() -> dict[str, str]:
    return {
        rel: sha256_hex((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")) for rel in FROZEN_SOURCES
    }


def preregistration() -> dict[str, Any]:
    return {
        "experiment": OUT_NAME,
        "registered_on": datetime.now(UTC).strftime("%Y-%m-%d"),
        "question": "Do the five configuration paths A0-A4 run correctly end to end, and do the "
        "integration invariants hold on every frozen development and held-out case?",
        "nature": "MOCKED provider only; no live Groq or Gemini call; not a measure of model "
        "quality",
        "arms": {
            a: dict(
                zip(
                    ("evidence_agent", "knowledge_agent", "orchestration_mode", "critic"),
                    FLAGS[a],
                    strict=True,
                )
            )
            for a in ARMS
        },
        "cases": "12 development + 24 held-out workflow cases, each through all five arms, once",
        "held_out_use": "read once, for this mocked comparison, with the owner's authorisation; "
        "never used "
        "to tune the scorer, the scripted provider, thresholds or prompts",
        "scorer": "critic_eval.score_case, unchanged from P4.3",
        "invariants": INVARIANTS,
        "interpretation_rule": "an invariant that fails is a finding to report and fix in the "
        "application "
        "afterwards; it is never repaired by changing the scorer or the scripted provider and "
        "re-running "
        "the held-out cases. Quality differences between arms are not claimed from a mocked run.",
        "frozen_inputs": {
            "dev_cases_sha256": text_sha256(ce.DEV_CASES),
            "heldout_cases_sha256": text_sha256(HELDOUT_CASES),
            "source_sha256": source_hashes(),
        },
    }


def preregistration_problems(path: Path = PREREGISTRATION) -> list[str]:
    if not path.exists():
        return [f"no pre-registration at {path.name}: register before reading the held-out cases"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    frozen = saved["frozen_inputs"]
    if frozen["dev_cases_sha256"] != text_sha256(ce.DEV_CASES):
        problems.append("the development dataset changed since pre-registration")
    if frozen["heldout_cases_sha256"] != text_sha256(HELDOUT_CASES):
        problems.append("the held-out dataset changed since pre-registration")
    now = source_hashes()
    for rel, digest in frozen["source_sha256"].items():
        if now.get(rel) != digest:
            problems.append(f"{rel} changed since pre-registration")
    if saved["invariants"] != INVARIANTS:
        problems.append("the invariants changed since pre-registration")
    return problems


def preregistration_sha256(path: Path = PREREGISTRATION) -> str:
    return sha256_hex(canonical_json_bytes(json.loads(path.read_text(encoding="utf-8"))))


# --------------------------------------------------------------------------------------------
# the command
# --------------------------------------------------------------------------------------------
def refusal(authorisation: str | None) -> str | None:
    if authorisation != HELDOUT_AUTHORISATION:
        return (
            "the held-out cases are read once, mocked, with the owner's authorisation: "
            "pass --confirm-heldout-mocked"
        )
    problems = preregistration_problems(PREREGISTRATION)
    return "; ".join(problems) if problems else None


def run_integrated(database_url: str, out_dir: Path, authorisation: str | None) -> int:
    from app.core.logging import configure_logging
    from app.db.session import create_db_engine, create_session_factory
    from app.evaluation.runner import check_corpus_embedded_by
    from app.rag.chunking import ChunkingConfig
    from app.rag.factory import build_retrieval_service
    from app.rag.ingestion.service import DocumentIngestionService
    from app.seed.loader import seed_all

    configure_logging("WARNING")
    json_path, md_path = out_dir / f"{OUT_NAME}.json", out_dir / f"{OUT_NAME}.md"
    for path in (json_path, md_path):
        if path.exists():
            raise SystemExit(f"{path} already exists; reports are never overwritten")
    cases = all_cases(authorisation)
    started = datetime.now(UTC)
    with tempfile.TemporaryDirectory() as tmp, throwaway_database(database_url) as db_url:
        seed_dir = build_seed_dir(Path(tmp) / "seed", cases)
        base = make_settings(db_url)
        engine = create_db_engine(base)
        try:
            factory = create_session_factory(engine)
            with factory() as session, session.begin():
                seed_all(session, seed_dir)
            retrieval = build_retrieval_service(base)
            DocumentIngestionService(
                factory,
                retrieval.embedder,
                ChunkingConfig(base.chunk_size_tokens, base.chunk_overlap_tokens),
            ).ingest_directory(seed_dir / "documents", force=False)
            with factory() as session:
                check_corpus_embedded_by(session, retrieval.embedder.identity.id)
            lab = Lab(base, factory, retrieval, ce.eval_clock())
            rows = run_matrix(lab, cases, log=lambda m: print(m, file=sys.stderr))
            scenarios = run_scenarios(lab, cases, rows)
        finally:
            engine.dispose()
    meta = {
        "generated_at": started.strftime("%Y-%m-%d %H:%M UTC"),
        "preregistration_sha256": preregistration_sha256(),
        "dev_cases_sha256": text_sha256(ce.DEV_CASES),
        "heldout_cases_sha256": text_sha256(HELDOUT_CASES),
        "embedding_model": retrieval.embedder.identity.model,
        "provider": "scripted-provider-v1 (offline, rule-based, mocked)",
    }
    report = build_report(rows, scenarios, cases=cases, meta=meta, governor=lab.governor.summary())
    ce.write_new(json_path, json.dumps(report, indent=2, default=str) + "\n")
    ce.write_new(md_path, render_markdown(report))
    print(f"wrote {json_path}\nwrote {md_path}")
    return 0 if all(c["passed"] for c in report["checks"]) else 3


def cli(command_name: str, database_url: str, out_dir: Path, authorisation: str | None) -> int:
    if command_name == "p5-preregister":
        body = preregistration()
        ce.write_new(out_dir / PREREGISTRATION.name, json.dumps(body, indent=2) + "\n")
        print(f"wrote {out_dir / PREREGISTRATION.name}")
        return 0
    why = refusal(authorisation)
    if why:
        print(f"refused: {why}", file=sys.stderr)
        return 2
    return run_integrated(database_url, out_dir, authorisation)
