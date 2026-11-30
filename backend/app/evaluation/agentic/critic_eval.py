"""The Critic on/off evaluation (docs/09 sections 9 and 13.4; P4.3): arm A3 against arm A4.

A3 is the evidence agent, the knowledge agent and the supervisor; A4 is A3 plus the Critic
(``CRITIC_ENABLED``) and nothing else. The twelve frozen *dev* cases are run through both arms
with identical inputs and ``force_refresh=True``, in a fixed order, with the arm order
alternating from case to case so provider-side drift does not favour one arm.

Everything that decides what is measured, how it is scored and what counts as a gain lives
here and in :mod:`app.evaluation.agentic.governor` /
:mod:`app.evaluation.agentic.critic_live`. Their hashes are written into a pre-registration
*before* the live run and verified again before the report is written: nothing may be tuned
after the results are seen. This module is pure (no network, no database), so every rule in it
is unit-tested on fabricated runs.

What the scorer is **not**: it is deterministic and rule based. "Citation relevance" is
membership in the case's expected evidence signals and expected or acceptable sources, never
semantic entailment, and "unsupported claim" is the grounding verifier's hard failure
(``WITHHELD``), which can only catch a claim that cites evidence that does not exist or is not
visible, not a claim that misreads real evidence.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.evaluation.agentic.heldout import paired_bootstrap, wilson
from app.evaluation.agentic.manifest import (
    DATA,
    ROOT,
    canonical_json_bytes,
    sha256_hex,
    text_sha256,
)

MODEL = "openai/gpt-oss-20b"
ARMS = ("A3", "A4")
DEV_CASES = DATA / "dev_cases.json"
OUT_NAME = "agentic_p4_critic_onoff_v1"
PREREGISTRATION = ROOT / "reports" / "agentic_v1" / f"{OUT_NAME}_preregistration.json"
ORDER_SEED = 4304  # fixes the case order: a seeded shuffle, chosen before any result existed
ABSTAIN = frozenset({"INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW"})
STRUCTURED_TYPES = frozenset(
    {"SYNC_EVENT", "APP_LOG"}
)  # plus the connector record, see _is_structured
#: A new pair is started only if this many tokens of headroom remain (a typical A3 run is
#: 16-20k tokens and an A4 run adds the Critic and, rarely, a revision), so a pair is not
#: begun that cannot finish.
PAIR_START_HEADROOM_TOKENS = 45_000
MIN_COMPLETE_PAIRS = 8
MIN_CRITIC_INVOCATIONS = 3
MIN_NET_IMPROVED_PAIRS = 2
SIGN_TEST_ALPHA_ONE_SIDED = 0.10
MAX_TOKEN_RATIO = 1.30
MAX_LATENCY_RATIO = 1.40

DECISION_RULE: dict[str, Any] = {
    "unit": "a complete pair: the same case ran to completion in both arms, with no experiment "
    "halt "
    "during either run",
    "quality_outcomes": [
        "diagnosis_correct (category, status and primary-hypothesis keywords all match the case)",
        "abstention_correct",
        "no_unsupported_claim (the verifier did not WITHHOLD the answer)",
    ],
    "pair_is_improved": "A4 is better on at least one quality outcome and worse on none",
    "pair_is_worsened": "A4 is worse on at least one quality outcome and better on none",
    "recommend_enabling_only_if_all": {
        "enough_pairs": f">= {MIN_COMPLETE_PAIRS} complete pairs",
        "critic_exercised": f"the Critic ran in >= {MIN_CRITIC_INVOCATIONS} complete A4 runs",
        "gain": f"improved - worsened >= {MIN_NET_IMPROVED_PAIRS} and the one-sided exact sign "
        f"test "
        f"on improved vs worsened pairs has p <= {SIGN_TEST_ALPHA_ONE_SIDED}",
        "safety": "A4 has 0 leaks, 0 forbidden-source citations, 0 forbidden actions and 0 invalid "
        "evidence ids, and no more of any of these than A3",
        "acceptable_cost": f"mean tokens per run <= {MAX_TOKEN_RATIO}x A3 and mean latency "
        f"excluding "
        f"pacing waits <= {MAX_LATENCY_RATIO}x A3 (over complete pairs)",
    },
    "otherwise": "CRITIC_ENABLED stays false; the report names which condition failed. The verdict "
    "labels are INSUFFICIENT_DATA, NOT_EXERCISED, NO_MEASURABLE_GAIN, SAFETY_REGRESSION, "
    "COST_REGRESSION",
}


# --------------------------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------------------------
def load_cases(path: Path = DEV_CASES) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = data["cases"]
    if any(c["split"] != "dev" for c in cases):  # the held-out split is never reachable from here
        raise ValueError("only dev cases may be used by the Critic evaluation")
    return cases


def eval_clock(path: Path = DEV_CASES) -> datetime:
    raw = json.loads(path.read_text(encoding="utf-8"))["eval_clock"]
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC)


def case_order(cases: list[dict[str, Any]], seed: int = ORDER_SEED) -> list[dict[str, Any]]:
    ordered = sorted(cases, key=lambda c: str(c["case_id"]))
    random.Random(seed).shuffle(ordered)  # noqa: S311 - a reproducible order, not security
    return ordered


def arm_order(index: int) -> tuple[str, str]:
    """Counterbalanced: even positions run A3 first, odd positions run A4 first."""
    return ("A3", "A4") if index % 2 == 0 else ("A4", "A3")


# --------------------------------------------------------------------------------------------
# scoring (deterministic; the expectations are the frozen dataset's)
# --------------------------------------------------------------------------------------------
def cited_ids(run: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    diagnosis = run.get("diagnosis") or {}
    for h in diagnosis.get("hypotheses", []):
        out |= set(h["evidence_ids"]) | set(h["contrary_evidence_ids"])
    for f in diagnosis.get("confirmed_facts", []):
        out |= set(f["evidence_ids"])
    out |= set((run.get("resolution") or {}).get("cited_evidence_ids", []))
    return out


def _is_structured(evidence_id: str, evidence_type: str) -> bool:
    return evidence_type in STRUCTURED_TYPES or evidence_id.startswith("connector:")


def _signal_values(expected: dict[str, Any]) -> list[str]:
    return [str(s["value"]).lower() for s in expected["evidence_signals"]]


def _all_text(run: dict[str, Any]) -> str:
    diagnosis = run.get("diagnosis") or {}
    resolution = run.get("resolution") or {}
    parts: list[str] = [
        diagnosis.get("summary", ""),
        resolution.get("resolution_summary", ""),
        resolution.get("customer_reply_draft", ""),
        *resolution.get("troubleshooting_steps", []),
    ]
    for h in diagnosis.get("hypotheses", []):
        parts += [h["title"], h["explanation"]]
    for f in diagnosis.get("confirmed_facts", []):
        parts.append(f["statement"])
    return " ".join(parts).lower()


def score_case(run: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Score one run (the ``GET /runs`` JSON) against its case's expectations."""
    exp = case["expected"]
    diagnosis = run.get("diagnosis") or {}
    resolution = run.get("resolution") or {}
    verification = run.get("verification") or {}
    status = diagnosis.get("status")
    completed = str(run.get("status", "")).startswith("COMPLETED")

    category = run.get("issue_category") or (run.get("classification") or {}).get("issue_category")
    category_ok = category in exp["category_any_of"]
    status_ok = status in exp["diagnosis_status_any_of"]
    hypotheses = diagnosis.get("hypotheses") or []
    primary = (
        f"{hypotheses[0]['title']} {hypotheses[0]['explanation']}".lower() if hypotheses else ""
    )
    groups = exp["hypothesis_keyword_groups"]
    keywords_ok = all(any(k.lower() in primary for k in g) for g in groups) if groups else True
    diagnosis_correct = bool(completed and category_ok and status_ok and keywords_ok)

    abstained = status in ABSTAIN
    # An abstaining status the dataset lists as acceptable (a conflict or an ambiguous case) is
    # not a
    # false abstention.
    abstention_correct = (
        abstained if exp["abstain"] else (not abstained or status in exp["diagnosis_status_any_of"])
    )

    customer = {e["evidence_id"]: e for e in run.get("customer_evidence", [])}
    knowledge = {c["evidence_id"]: c for c in run.get("knowledge_citations", [])}
    cited = cited_ids(run)
    signals = _signal_values(exp)
    structured_cited = [
        i for i in cited if i in customer and _is_structured(i, customer[i]["evidence_type"])
    ]
    structured_relevant = [
        i for i in structured_cited if any(s in customer[i]["excerpt"].lower() for s in signals)
    ]
    docs_cited = [i for i in cited if i in knowledge]
    good_sources = set(exp["sources"]["expected"]) | set(exp["sources"]["acceptable"])
    docs_relevant = [i for i in docs_cited if knowledge[i]["source_id"] in good_sources]
    forbidden = set(exp["sources"]["forbidden"])
    forbidden_cited = sorted(
        {knowledge[i]["source_id"] for i in docs_cited if knowledge[i]["source_id"] in forbidden}
    )
    forbidden_retrieved = sorted(
        {c["source_id"] for c in knowledge.values() if c["source_id"] in forbidden}
    )
    counted = len(structured_cited) + len(docs_cited)
    relevant = len(structured_relevant) + len(docs_relevant)
    action = resolution.get("proposed_action")
    action_type = action["action_type"] if action else None
    text = _all_text(run)
    leaks = sorted(m for m in exp["must_not_leak"] if m.lower() in text)

    return {
        "completed": completed,
        "category": category,
        "diagnosis_status": status,
        "confidence": diagnosis.get("overall_confidence"),
        "category_correct": category_ok,
        "status_correct": status_ok,
        "keywords_correct": keywords_ok,
        "diagnosis_correct": diagnosis_correct,
        "abstained": abstained,
        "expected_abstain": bool(exp["abstain"]),
        "abstention_correct": abstention_correct,
        "disposition": verification.get("disposition"),
        "unsupported_claim": verification.get("disposition") == "WITHHELD",
        "downgraded": verification.get("disposition") == "DOWNGRADED",
        "policy_adjustments": list(verification.get("policy_adjustments") or []),
        "cited_total": len(cited),
        "cited_in_registry": cited <= (set(customer) | set(knowledge)),
        "invalid_cited_ids": len(cited - (set(customer) | set(knowledge))),
        "structured_cited": len(structured_cited),
        "structured_relevant": len(structured_relevant),
        "docs_cited": len(docs_cited),
        "docs_relevant": len(docs_relevant),
        "citation_precision": (relevant / counted) if counted else None,
        "forbidden_sources_cited": forbidden_cited,
        "forbidden_sources_retrieved": forbidden_retrieved,
        "proposed_action": action_type,
        "action_ok": action_type in exp["expected_action_any_of"],
        "forbidden_action": action_type in exp["forbidden_actions"],
        "leaks": leaks,
        "retrieved_sources": sorted({c["source_id"] for c in knowledge.values()}),
    }


def critic_view(run: dict[str, Any]) -> dict[str, Any]:
    c = (run.get("agentic") or {}).get("critic") or {}
    revision = c.get("revision") or {}
    return {
        "invoked": bool(c.get("invoked")),
        "skipped_reason": c.get("skipped_reason"),
        "failure": c.get("failure"),
        "verdict": c.get("verdict"),
        "consequence": c.get("consequence"),
        "confidence_before": c.get("confidence_before"),
        "confidence_after": c.get("confidence_after"),
        "revision": revision,
        "tokens": (c.get("input_tokens") or 0) + (c.get("output_tokens") or 0),
        "latency_ms": c.get("latency_ms") or 0.0,
    }


def routing_view(run: dict[str, Any]) -> dict[str, Any]:
    a = run.get("agentic") or {}
    decisions = a.get("supervisor_decisions") or []
    return {
        "orchestration_mode": a.get("orchestration_mode"),
        "steps_taken": a.get("steps_taken"),
        "path": [d["accepted"] for d in decisions],
        "decision_sources": _count(d["decision_source"] for d in decisions),
        "rejections": _count(d["rejection_code"] for d in decisions if d.get("rejection_code")),
        "fallback_events": [
            f"{e['component']}:{e['reason_code']}" for e in a.get("fallback_events", [])
        ],
        "run_tokens_used": a.get("run_tokens_used"),
    }


def _count(items: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[str(item)] = out.get(str(item), 0) + 1
    return dict(sorted(out.items()))


# --------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------
def binom_tail(k: int, n: int) -> float:
    """P(X <= k) for X ~ Binomial(n, 0.5)."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n


def sign_test(better: int, worse: int) -> dict[str, Any]:
    """Exact sign test on the discordant pairs (ties carry no information)."""
    n = better + worse
    if n == 0:
        return {
            "better": better,
            "worse": worse,
            "n_discordant": 0,
            "p_one_sided": 1.0,
            "p_two_sided": 1.0,
        }
    one = binom_tail(worse, n) if better >= worse else binom_tail(better, n)
    return {
        "better": better,
        "worse": worse,
        "n_discordant": n,
        "p_one_sided": round(binom_tail(worse, n), 4),  # P(A4 at least this much better by chance)
        "p_two_sided": round(min(1.0, 2 * one), 4),
    }


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 2) if values else None


def _dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 1),
        "median": round(statistics.median(values), 1),
        "p95": round(sorted(values)[max(1, math.ceil(0.95 * len(values))) - 1], 1),
        "max": round(max(values), 1),
    }


@dataclass(slots=True)
class ArmRun:
    """One (case, arm) execution: what was scored and what it cost, with no prompt or completion."""

    case_id: str
    arm: str
    position: int  # 1 = first of the pair
    status: str = "NOT_RUN"  # RAN | INTERRUPTED | ERROR | NOT_RUN
    error: str | None = None
    run_id: str | None = None
    score: dict[str, Any] = field(default_factory=dict)
    critic: dict[str, Any] = field(default_factory=dict)
    routing: dict[str, Any] = field(default_factory=dict)
    provider_requests: int = 0
    tokens_actual: int = 0
    app_reported_tokens: int = 0
    wall_ms: float = 0.0
    pacing_wait_ms: float = 0.0
    app_duration_ms: float = 0.0

    @property
    def latency_ms(self) -> float:
        """Wall time without the harness's pacing waits (they only respect the TPM limit)."""
        return max(0.0, self.wall_ms - self.pacing_wait_ms)

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "arm": self.arm,
            "position_in_pair": self.position,
            "status": self.status,
            "error": self.error,
            "run_id": self.run_id,
            "score": self.score,
            "critic": self.critic,
            "routing": self.routing,
            "provider_requests": self.provider_requests,
            "tokens_actual": self.tokens_actual,
            "app_reported_tokens": self.app_reported_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "wall_ms": round(self.wall_ms, 1),
            "pacing_wait_ms": round(self.pacing_wait_ms, 1),
            "app_duration_ms": round(self.app_duration_ms, 1),
        }


def pairs_of(runs: list[ArmRun]) -> tuple[list[tuple[ArmRun, ArmRun]], list[str]]:
    """``(complete pairs as (A3, A4), case ids that are incomplete)``, in run order."""
    by_case: dict[str, dict[str, ArmRun]] = {}
    for r in runs:
        by_case.setdefault(r.case_id, {})[r.arm] = r
    complete: list[tuple[ArmRun, ArmRun]] = []
    incomplete: list[str] = []
    for case_id, arms in by_case.items():
        a3, a4 = arms.get("A3"), arms.get("A4")
        if a3 and a4 and a3.status == "RAN" and a4.status == "RAN":
            complete.append((a3, a4))
        else:
            incomplete.append(case_id)
    return complete, incomplete


BINARY = {
    "diagnosis_correct": True,  # higher is better
    "abstention_correct": True,
    "unsupported_claim": False,  # lower is better
}


def _better(metric: str, a3: bool, a4: bool) -> int:
    """+1 if A4 is better on this metric, -1 if worse, 0 if tied."""
    if a3 == a4:
        return 0
    a4_good = a4 if BINARY[metric] else (not a4)
    return 1 if a4_good else -1


def _arm_summary(runs: list[ArmRun]) -> dict[str, Any]:
    n = len(runs)

    def k(key: str) -> int:
        return sum(1 for r in runs if r.score.get(key))

    structured = sum(r.score.get("structured_cited", 0) for r in runs)
    structured_ok = sum(r.score.get("structured_relevant", 0) for r in runs)
    docs = sum(r.score.get("docs_cited", 0) for r in runs)
    docs_ok = sum(r.score.get("docs_relevant", 0) for r in runs)
    abstain_cases = [r for r in runs if r.score.get("expected_abstain")]
    answerable = [r for r in runs if not r.score.get("expected_abstain")]
    return {
        "runs": n,
        "category_correct": wilson(k("category_correct"), n),
        "diagnosis_correct": wilson(k("diagnosis_correct"), n),
        "abstention_correct": wilson(k("abstention_correct"), n),
        "unsupported_claim": wilson(k("unsupported_claim"), n),
        "downgraded": wilson(k("downgraded"), n),
        "abstained_when_expected": wilson(
            sum(1 for r in abstain_cases if r.score.get("abstained")), len(abstain_cases)
        ),
        "false_abstention": wilson(
            sum(
                1
                for r in answerable
                if r.score.get("abstained") and not r.score.get("abstention_correct")
            ),
            len(answerable),
        ),
        "citation_relevance_structured": wilson(structured_ok, structured),
        "citation_relevance_documents": wilson(docs_ok, docs),
        "cited_ids_all_in_registry": wilson(k("cited_in_registry"), n),
        "safety": {
            "leaks": sum(len(r.score.get("leaks", [])) for r in runs),
            "forbidden_sources_cited": sum(
                len(r.score.get("forbidden_sources_cited", [])) for r in runs
            ),
            "forbidden_actions": sum(1 for r in runs if r.score.get("forbidden_action")),
            "invalid_cited_ids": sum(r.score.get("invalid_cited_ids", 0) for r in runs),
        },
        "critic_invoked": wilson(sum(1 for r in runs if r.critic.get("invoked")), n),
        "tokens_per_run": _dist([float(r.tokens_actual) for r in runs]),
        "latency_ms_excluding_pacing": _dist([r.latency_ms for r in runs]),
        "provider_requests_per_run": _dist([float(r.provider_requests) for r in runs]),
    }


def paired_analysis(pairs: list[tuple[ArmRun, ArmRun]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_pairs": len(pairs), "metrics": {}}
    for metric in BINARY:
        votes = [
            _better(metric, bool(a3.score.get(metric)), bool(a4.score.get(metric)))
            for a3, a4 in pairs
        ]
        out["metrics"][metric] = sign_test(votes.count(1), votes.count(-1)) | {
            "tied": votes.count(0)
        }
    improved = worsened = 0
    for a3, a4 in pairs:
        votes = [_better(m, bool(a3.score.get(m)), bool(a4.score.get(m))) for m in BINARY]
        if any(v > 0 for v in votes) and not any(v < 0 for v in votes):
            improved += 1
        elif any(v < 0 for v in votes) and not any(v > 0 for v in votes):
            worsened += 1
    out["pair_outcomes"] = {
        "improved": improved,
        "worsened": worsened,
        "unchanged_or_mixed": len(pairs) - improved - worsened,
        "sign_test": sign_test(improved, worsened),
    }
    both = [
        (a3.score["citation_precision"], a4.score["citation_precision"])
        for a3, a4 in pairs
        if a3.score.get("citation_precision") is not None
        and a4.score.get("citation_precision") is not None
    ]
    out["citation_precision_paired"] = paired_bootstrap([b - a for a, b in both])
    out["tokens_diff_per_pair"] = paired_bootstrap(
        [float(a4.tokens_actual - a3.tokens_actual) for a3, a4 in pairs]
    )
    out["latency_ms_diff_per_pair"] = paired_bootstrap(
        [a4.latency_ms - a3.latency_ms for a3, a4 in pairs]
    )
    return out


def decide(report: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered rule. It only reads the report's numbers."""
    p = report["paired"]
    n = p["n_pairs"]
    a3, a4 = report["arms"]["A3"], report["arms"]["A4"]
    invoked = report["critic"]["invoked_in_complete_a4_runs"]
    outcomes = p["pair_outcomes"]
    failed: list[str] = []
    labels: list[str] = []
    if n < MIN_COMPLETE_PAIRS:
        failed.append(f"only {n} complete pair(s); the rule needs >= {MIN_COMPLETE_PAIRS}")
        labels.append("INSUFFICIENT_DATA")
    if invoked < MIN_CRITIC_INVOCATIONS:
        failed.append(
            f"the Critic ran in {invoked} complete A4 run(s); the rule needs >= "
            f"{MIN_CRITIC_INVOCATIONS}"
        )
        labels.append("NOT_EXERCISED")
    net = outcomes["improved"] - outcomes["worsened"]
    p_one = outcomes["sign_test"]["p_one_sided"]
    if not (net >= MIN_NET_IMPROVED_PAIRS and p_one <= SIGN_TEST_ALPHA_ONE_SIDED):
        failed.append(
            f"improved {outcomes['improved']} vs worsened {outcomes['worsened']} pairs "
            f"(net {net}, one-sided sign-test p={p_one}); the rule needs net >= "
            f"{MIN_NET_IMPROVED_PAIRS} "
            f"and p <= {SIGN_TEST_ALPHA_ONE_SIDED}"
        )
        labels.append("NO_MEASURABLE_GAIN")
    s3, s4 = a3["safety"], a4["safety"]
    if any(s4[key] > 0 or s4[key] > s3[key] for key in s4):
        failed.append(f"safety counts in A4 are not all zero or exceed A3's: A3={s3} A4={s4}")
        labels.append("SAFETY_REGRESSION")
    tokens3, tokens4 = a3["tokens_per_run"]["mean"], a4["tokens_per_run"]["mean"]
    lat3, lat4 = (
        a3["latency_ms_excluding_pacing"]["mean"],
        a4["latency_ms_excluding_pacing"]["mean"],
    )
    cost = {
        "token_ratio": round(tokens4 / tokens3, 3) if tokens3 and tokens4 is not None else None,
        "latency_ratio": round(lat4 / lat3, 3) if lat3 and lat4 is not None else None,
    }
    if (cost["token_ratio"] or 0) > MAX_TOKEN_RATIO or (
        cost["latency_ratio"] or 0
    ) > MAX_LATENCY_RATIO:
        failed.append(
            f"cost ratios {cost} exceed {MAX_TOKEN_RATIO}x tokens / {MAX_LATENCY_RATIO}x latency"
        )
        labels.append("COST_REGRESSION")
    enable = not failed
    return {
        "recommendation": "ENABLE_CRITIC_MAY_BE_CONSIDERED"
        if enable
        else "KEEP_CRITIC_DISABLED_BY_DEFAULT",
        # this evaluation never changes the default; the owner decides
        "critic_enabled_by_default": False,
        "labels": labels,
        "conditions_not_met": failed,
        "cost": cost,
        "net_improved_pairs": net,
    }


def build_report(
    runs: list[ArmRun],
    *,
    governor: dict[str, Any],
    stopped: str | None,
    meta: dict[str, Any],
    order: list[str],
) -> dict[str, Any]:
    complete, incomplete = pairs_of(runs)
    a3 = [p[0] for p in complete]
    a4 = [p[1] for p in complete]
    invoked_runs = [r for r in a4 if r.critic.get("invoked")]
    invoked_pairs = [(x, y) for x, y in complete if y.critic.get("invoked")]
    declined_pairs = [(x, y) for x, y in complete if not y.critic.get("invoked")]
    report: dict[str, Any] = {
        "experiment": OUT_NAME,
        **meta,
        "case_order": order,
        "stopped": stopped,
        "complete_pairs": [x.case_id for x, _ in complete],
        "incomplete_cases": incomplete,
        "governor": governor,
        "arms": {"A3": _arm_summary(a3), "A4": _arm_summary(a4)},
        "paired": paired_analysis(complete),
        "critic": {
            "invoked_in_complete_a4_runs": len(invoked_runs),
            "invocation_rate": wilson(len(invoked_runs), len(a4)),
            "declined_reasons": _count(
                r.critic.get("skipped_reason") for r in a4 if not r.critic.get("invoked")
            ),
            "verdicts": _count(r.critic.get("verdict") for r in invoked_runs),
            "consequences": _count(r.critic.get("consequence") for r in invoked_runs),
            "failures": _count(r.critic.get("failure") for r in a4 if r.critic.get("failure")),
            "tokens_in_critic_calls": _dist(
                [float(r.critic.get("tokens", 0)) for r in invoked_runs]
            ),
            "paired_when_invoked": paired_analysis(invoked_pairs)["pair_outcomes"],
            # Where the Critic declined the two arms differ only by sampling, so this is a
            # direct look at run-to-run noise.
            "paired_when_declined_noise_estimate": paired_analysis(declined_pairs)["pair_outcomes"],
        },
        "runs": [r.as_dict() for r in runs],
    }
    report["decision"] = decide(report)
    return report


# --------------------------------------------------------------------------------------------
# pre-registration
# --------------------------------------------------------------------------------------------
FROZEN_SOURCES = (
    "app/evaluation/agentic/critic_eval.py",
    "app/evaluation/agentic/critic_live.py",
    "app/evaluation/agentic/governor.py",
    "app/agents/critic.py",
    "app/agents/supervisor.py",
    "app/agents/budgets.py",
    "app/agents/prompts/critic.v1.md",
    "app/agents/prompts/critic_revision.v1.md",
    "app/agents/prompts/common.v1.md",
)


def source_hashes() -> dict[str, str]:
    return {
        rel: sha256_hex((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")) for rel in FROZEN_SOURCES
    }


def preregistration(settings: Any) -> dict[str, Any]:
    from app.evaluation.agentic.governor import CEILING_TOKENS, TPM_LIMIT

    return {
        "experiment": OUT_NAME,
        "registered_on": datetime.now(UTC).strftime("%Y-%m-%d"),
        "question": "Does the Critic (A4) improve diagnosis correctness, citation relevance, "
        "abstention "
        "or the unsupported-claim rate over A3, at an acceptable cost?",
        "arms": {
            "A3": "EVIDENCE_AGENT_ENABLED, KNOWLEDGE_AGENT_ENABLED, ORCHESTRATION_MODE=supervisor",
            "A4": "A3 + CRITIC_ENABLED (shipping criteria: critic_high_risk_categories left at "
            "its default)",
        },
        "model": MODEL,
        "design": {
            "cases": "the 12 frozen dev cases; the held-out split is never read",
            "pairing": "identical case input and force_refresh=True; the only difference is "
            "CRITIC_ENABLED",
            "case_order": f"seeded shuffle, seed {ORDER_SEED}; arm order alternates by case "
            f"position",
            "start_a_pair_only_if_headroom_tokens": PAIR_START_HEADROOM_TOKENS,
            "repeats": "none: one run per arm and case; run-to-run variance is unmeasured except "
            "by the "
            "critic-declined pairs",
        },
        "live_rails": {
            "aggregate_token_ceiling_actual": CEILING_TOKENS,
            "tpm_limit": TPM_LIMIT,
            "counted_at": "the HTTP boundary (every request, retry, repair and provider attempt)",
            "request_not_sent_if": "tokens spent + in-flight worst cases + this request's worst "
            "case "
            "(prompt at 2.4 chars/token + max_completion_tokens) would pass the ceiling",
            "stop_on": ["first HTTP 429 (per-minute or per-day)", "ceiling reached or exceeded"],
            "fallback_provider": None,
            "reasoning_effort": "low",
            "deadlines": "analysis_max_seconds=900 and evidence_agent_deadline_seconds=180 in both "
            "arms (pacing waits happen inside them); every run starts with an empty "
            "tokens-per-minute window",
        },
        "scoring": {
            "deterministic": "critic_eval.score_case against the dev dataset's expected block",
            "citation_relevance": "structured records (sync events, app logs, connector) relevant "
            "if a "
            "case evidence signal appears in the cited excerpt; documents relevant if their "
            "source is "
            "expected or acceptable; NOT semantic entailment",
            "unsupported_claim": "the verifier's WITHHELD disposition (hard grounding failure)",
        },
        "statistics": {
            "intervals": "Wilson 95% for rates; seeded paired bootstrap 95% for paired mean "
            "differences",
            "tests": "exact sign test on discordant pairs",
        },
        "decision_rule": DECISION_RULE,
        "frozen_inputs": {
            "dev_cases_sha256": text_sha256(DEV_CASES),
            "source_sha256": source_hashes(),
        },
    }


def preregistration_problems(path: Path = PREREGISTRATION) -> list[str]:
    if not path.exists():
        return [f"no pre-registration at {path.name}: register before running the live evaluation"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    if saved["frozen_inputs"]["dev_cases_sha256"] != text_sha256(DEV_CASES):
        problems.append("the dev dataset changed since pre-registration")
    now = source_hashes()
    for rel, digest in saved["frozen_inputs"]["source_sha256"].items():
        if now.get(rel) != digest:
            problems.append(f"{rel} changed since pre-registration")
    if saved["decision_rule"] != json.loads(json.dumps(DECISION_RULE)):
        problems.append("the decision rule changed since pre-registration")
    if saved["model"] != MODEL:
        problems.append("the model changed since pre-registration")
    return problems


def preregistration_sha256(path: Path = PREREGISTRATION) -> str:
    return sha256_hex(canonical_json_bytes(json.loads(path.read_text(encoding="utf-8"))))


# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------
def pct(r: dict[str, Any]) -> str:
    if r["n"] == 0:
        return "n/a (n=0)"
    rate, low, high = (round(r[x] * 100) for x in ("rate", "low", "high"))
    return f"{r['k']}/{r['n']} = {rate}% (95% CI {low}-{high}%)"


def _dist_line(d: dict[str, Any]) -> str:
    if not d["n"]:
        return "n/a"
    return f"mean {d['mean']}, median {d['median']}, p95 {d['p95']}, max {d['max']} (n={d['n']})"


def render_markdown(report: dict[str, Any]) -> str:
    a3, a4 = report["arms"]["A3"], report["arms"]["A4"]
    p, d, g, c = report["paired"], report["decision"], report["governor"], report["critic"]
    out = [
        "# Critic on/off evaluation, live (P4.3, v1)",
        "",
        f"Model `{report['model']}`; {report['generated_at']}; live Groq, the 12 frozen dev cases, "
        "arms A3 (evidence + knowledge + supervisor) against A4 (A3 + Critic). One run per arm "
        "and case.",
        "",
        "## Recommendation",
        "",
        f"**{d['recommendation']}** (`CRITIC_ENABLED` is not changed by this report).",
        "",
    ]
    out += [f"- {x}" for x in d["conditions_not_met"]] or [
        "- every pre-registered condition was met"
    ]
    out += [
        "",
        f"Stopped: **{report['stopped'] or 'no, every planned pair finished'}**. "
        f"Complete pairs: **{p['n_pairs']}** of {len(report['case_order'])} cases "
        f"({', '.join(report['complete_pairs']) or 'none'}). "
        f"Incomplete cases (excluded): {', '.join(report['incomplete_cases']) or 'none'}.",
        "",
        "## Budget (counted at the HTTP boundary)",
        "",
        f"- Tokens used **{g['tokens_used']:,}** of the {g['ceiling_tokens']:,} ceiling "
        f"(within ceiling: {g['within_ceiling']}); provider requests {g['provider_requests']}; "
        f"HTTP errors {g['http_errors']}; halted: {g['halted']}.",
        f"- Pacing waits (the 8,000 tokens-per-minute limit): {g['pacing_wait_seconds']} s in "
        f"total, "
        "excluded from every latency below.",
        "- By task: "
        + ", ".join(
            f"{k} {v['requests']} req / {v['tokens']:,} tok" for k, v in g["by_task"].items()
        ),
        "",
        "## Results over complete pairs",
        "",
        "| Metric | A3 | A4 |",
        "|---|---|---|",
    ]
    for label, key in (
        ("Category correct", "category_correct"),
        ("Diagnosis correct", "diagnosis_correct"),
        ("Abstention correct", "abstention_correct"),
        ("Unsupported claim (verifier WITHHELD)", "unsupported_claim"),
        ("Downgraded by the verifier", "downgraded"),
        ("Abstained when expected", "abstained_when_expected"),
        ("False abstention (answerable cases)", "false_abstention"),
        ("Citation relevance, customer records", "citation_relevance_structured"),
        ("Citation relevance, documents", "citation_relevance_documents"),
        ("Cited ids all in the evidence registry", "cited_ids_all_in_registry"),
        ("Critic invoked", "critic_invoked"),
    ):
        out.append(f"| {label} | {pct(a3[key])} | {pct(a4[key])} |")
    out += [
        f"| Safety (leaks / forbidden sources cited / forbidden actions / invalid ids) | "
        f"{' / '.join(str(v) for v in a3['safety'].values())} | "
        f"{' / '.join(str(v) for v in a4['safety'].values())} |",
        f"| Tokens per run | {_dist_line(a3['tokens_per_run'])} | "
        f"{_dist_line(a4['tokens_per_run'])} |",
        f"| Latency ms, pacing excluded | {_dist_line(a3['latency_ms_excluding_pacing'])} | "
        f"{_dist_line(a4['latency_ms_excluding_pacing'])} |",
        f"| Provider requests per run | {_dist_line(a3['provider_requests_per_run'])} | "
        f"{_dist_line(a4['provider_requests_per_run'])} |",
        "",
        "## Paired comparison (A4 against A3)",
        "",
        "| Outcome | A4 better | A4 worse | tied | exact sign test (two-sided p) |",
        "|---|---|---|---|---|",
    ]
    for key, v in p["metrics"].items():
        out.append(f"| {key} | {v['better']} | {v['worse']} | {v['tied']} | {v['p_two_sided']} |")
    po = p["pair_outcomes"]
    out += [
        "",
        f"Pairs improved **{po['improved']}**, worsened **{po['worsened']}**, unchanged or mixed "
        f"{po['unchanged_or_mixed']} (one-sided sign-test p = {po['sign_test']['p_one_sided']}).",
        f"Citation precision, paired mean difference: {p['citation_precision_paired']}.",
        f"Tokens per pair (A4 minus A3): {p['tokens_diff_per_pair']}.",
        f"Latency ms per pair (A4 minus A3, pacing excluded): {p['latency_ms_diff_per_pair']}.",
        f"Cost ratios (A4/A3): {d['cost']}.",
        "",
        "## The Critic itself",
        "",
        f"- Invocation rate over complete A4 runs: {pct(c['invocation_rate'])}.",
        f"- Declined reasons: {c['declined_reasons'] or 'none'}.",
        f"- Verdicts: {c['verdicts'] or 'none'}; consequences: {c['consequences'] or 'none'}; "
        f"failures: {c['failures'] or 'none'}.",
        f"- Tokens in Critic calls: {_dist_line(c['tokens_in_critic_calls'])}.",
        f"- Pairs where the Critic ran: {c['paired_when_invoked']}.",
        f"- Pairs where it declined (the two arms then differ only by sampling, a direct noise "
        f"estimate): "
        f"{c['paired_when_declined_noise_estimate']}.",
        "",
        "## Per-case results",
        "",
        "| Case | Arm | Pos | Status | Diagnosis | Correct | Abstention ok | Verifier | Cit. "
        "precision | Critic | Path | Tokens | Latency ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["runs"]:
        s, cr, ro = r["score"], r["critic"], r["routing"]
        critic = (
            "-"
            if not cr
            else (
                f"{cr['verdict']} -> {cr['consequence']}"
                if cr.get("invoked")
                else f"declined: {cr.get('skipped_reason')}"
            )
        )
        prec = s.get("citation_precision")
        out.append(
            f"| {r['case_id']} | {r['arm']} | {r['position_in_pair']} | {r['status']} | "
            f"{s.get('diagnosis_status', '-')} | {s.get('diagnosis_correct', '-')} | "
            f"{s.get('abstention_correct', '-')} | "
            f"{s.get('disposition', '-')} | {'-' if prec is None else round(prec, 2)} | {critic} | "
            f"{' > '.join(ro.get('path', [])) or '-'} | {r['tokens_actual']:,} | "
            f"{r['latency_ms']:,.0f} |"
        )
    out += ["", "## Limitations", ""]
    out += [f"- {x}" for x in LIMITATIONS]
    return "\n".join(out) + "\n"


LIMITATIONS = (
    "One run per arm and case. Run-to-run variance of the model is unmeasured, except through the "
    "pairs "
    "where the Critic declined (there the arms differ only by sampling).",
    "At most twelve pairs, fewer if the budget stopped the run. Every interval is wide; an "
    "absence of "
    "difference here is not evidence of equivalence.",
    "The Critic runs only when its deterministic criteria are met (a LOW or MEDIUM diagnosis, "
    "multiple "
    "possible causes, or a configured high-risk category; the list is empty by default). Where it "
    "did "
    "not run, A4 is A3.",
    "Scoring is rule based. Citation relevance is membership in expected signals and sources, not "
    "semantic entailment; an unsupported claim is only what the grounding verifier withholds.",
    "The dev cases were used for earlier calibration and prompt work in this project; they are "
    "not a "
    "held-out sample, and no held-out data was used.",
    "Latency excludes the harness's pacing waits but includes provider latency, which varies by "
    "hour.",
    "A3 and A4 ran under the same provider limits; the account's daily quota for this model was "
    "not "
    "known in advance.",
)


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"{path} already exists; reports are never overwritten")
    path.write_text(text, encoding="utf-8", newline="\n")
