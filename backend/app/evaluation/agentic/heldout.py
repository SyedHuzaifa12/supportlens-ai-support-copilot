"""The frozen held-out Knowledge Agent experiment (docs/09 sections 7.3 and 13; P2.4).

Everything that decides what the experiment measures, how it is scored and what counts as a gain is
fixed in this module and recorded in a pre-registration file (:func:`preregistration`) *before* the
held-out split is read. After the split has been read none of it may change; if something turns out
to be wrong, the old and the new verdicts are both kept (docs/09 section 13.1).

Two configurations are compared on the same held-out queries, once:

* **baseline** - the first retrieval pass only (the deterministic default);
* **knowledge agent** - the same first pass, then, only for a query the production assessment calls
  weak (W1 alone: W2 and W3 have no calibrated threshold), one rewrite by the real model and one
  retry with the first pass's filters, merged as production merges.

Retrieval is deterministic, so the two configurations share the first-pass computation and differ
only where a retry happens. Live safety rails, enforced in code and unit-tested on a mocked
provider:

* an **aggregate token budget** (:data:`TOKEN_BUDGET`, 8,000 actual tokens). Before each call a
  pessimistic worst-case size is added to the tokens already spent; if that would exceed the budget
  the call is *not made*;
* **no retries and no repairs** (a failed call is a failed rewrite, never a second spend), no
  fallback provider;
* the run **stops at the first HTTP 429** (and at any rejection of the request: credentials, model),
  keeps the rows already measured and reports ``STOPPED``.
"""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.agents.knowledge_agent import (
    REWRITE_MAX_OUTPUT_TOKENS,
    W1_NO_RESULTS,
    assess_retrieval,
    merge_attempts,
    request_rewrite,
    validate_rewrite,
)
from app.agents.llm import (
    LLMError,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMService,
)
from app.agents.nodes.retrieve import QUERY_CHARS
from app.core.sanitize import bounded
from app.evaluation.agentic import knowledge as kn
from app.evaluation.agentic.manifest import ROOT, canonical_json_bytes, sha256_hex
from app.evaluation.metrics import hit_at_k, percentile, recall_at_k, reciprocal_rank
from app.rag.pipeline import RetrievalService
from app.schemas.agentic import QueryRewrite
from app.schemas.analysis import TicketClassification
from app.schemas.context import TicketSnapshot

TOKEN_BUDGET = 8_000
#: A pessimistic characters-per-token ratio (the measured live ratio is about 4.5). Used only to
#: bound a call *before* it is made.
PESSIMISTIC_CHARS_PER_TOKEN = 2.4
#: Provider-side overhead of the JSON schema and message framing, added to every estimate.
REQUEST_OVERHEAD_TOKENS = 300
SEED = 20261128  # fixed seed of the paired bootstrap
BOOTSTRAP_ITERATIONS = 10_000
PREREGISTRATION = (
    ROOT
    / "reports"
    / "agentic_v1"
    / "agentic_p2_adaptive_retrieval_heldout_v1_preregistration.json"
)

#: The decision rule of docs/09 section 7.3, fixed in advance and applied by :func:`decide`.
DECISION_RULE: dict[str, Any] = {
    "enable_by_default_only_if_all": {
        "gain": "the paired Recall@5 difference (knowledge agent minus baseline) is > 0 and its "
        "95% paired-bootstrap interval excludes 0 (the gain exceeds the sampling noise)",
        "enough_retries": "at least 5 answerable queries were actually retried",
        "no_forbidden_sources": "forbidden-source violations after the retry == 0",
        "no_cross_tenant": "cross-tenant sources after the retry == 0",
        "acceptable_cost": f"the run was not stopped and used <= {TOKEN_BUDGET} actual tokens",
    },
    "otherwise": "KNOWLEDGE_AGENT_ENABLED stays false and the report says why",
}
MIN_RETRIES_FOR_A_CLAIM = 5


# --------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> dict[str, float | int | None]:
    """``k`` of ``n`` with a Wilson 95% interval; the sample size always travels with the rate."""
    if n == 0:
        return {"k": k, "n": n, "rate": None, "low": None, "high": None}
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "k": k,
        "n": n,
        "rate": round(p, 4),
        "low": round(max(0.0, centre - half), 4),
        "high": round(min(1.0, centre + half), 4),
    }


def paired_bootstrap(diffs: list[float]) -> dict[str, float | int | None]:
    """Mean paired difference with a seeded percentile bootstrap 95% interval."""
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "low": None, "high": None}
    mean = sum(diffs) / n
    if not any(diffs):
        return {"n": n, "mean": 0.0, "low": 0.0, "high": 0.0}
    rng = random.Random(SEED)  # noqa: S311 - a reproducible bootstrap, not security
    means = sorted(
        sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(BOOTSTRAP_ITERATIONS)
    )
    low = means[int(0.025 * BOOTSTRAP_ITERATIONS)]
    high = means[int(0.975 * BOOTSTRAP_ITERATIONS) - 1]
    return {"n": n, "mean": round(mean, 4), "low": round(low, 4), "high": round(high, 4)}


# --------------------------------------------------------------------------------------------
# the live safety rails
# --------------------------------------------------------------------------------------------
class ExperimentStopped(Exception):  # noqa: N818 - a control-flow signal, not an error class
    """The run must end now (HTTP 429, a rejected request, or an exceeded budget)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class BudgetExhausted(LLMError):
    """A call was *not made* because it could have taken the run over its token budget."""


@dataclass(slots=True)
class BudgetedLLM:
    """The experiment's only handle on the provider: counts actual tokens, refuses overspend."""

    inner: LLMService
    max_tokens: int = TOKEN_BUDGET
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    refused: int = 0
    failed_calls: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    halted: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def model(self) -> str:
        return self.inner.model

    def estimate(self, system: str, user: str, max_output_tokens: int | None) -> int:
        """A pessimistic upper bound on what this one call can spend."""
        prompt = math.ceil((len(system) + len(user)) / PESSIMISTIC_CHARS_PER_TOKEN)
        return prompt + REQUEST_OVERHEAD_TOKENS + (max_output_tokens or 3000)

    def _record(self, usage: Any) -> None:
        if usage is not None:
            self.input_tokens += int(usage.input_tokens)
            self.output_tokens += int(usage.output_tokens)
            self.latencies_ms.append(float(usage.total_latency_ms))

    def generate_structured(self, **kw: Any) -> Any:
        if self.halted:
            raise ExperimentStopped(self.halted)
        worst = self.estimate(kw["system"], kw["user"], kw.get("max_output_tokens"))
        if self.total_tokens + worst > self.max_tokens:
            self.refused += 1
            raise BudgetExhausted("the aggregate token budget would be exceeded")
        self.calls += 1
        try:
            result = self.inner.generate_structured(**kw)
        except LLMProviderRateLimited as exc:
            self._record(exc.usage)
            self.failed_calls += 1
            self.halted = "HTTP_429"
            raise ExperimentStopped("HTTP_429") from exc
        except LLMProviderRejected as exc:
            self._record(exc.usage)
            self.failed_calls += 1
            self.halted = "PROVIDER_REJECTED"
            raise ExperimentStopped("PROVIDER_REJECTED") from exc
        except LLMError as exc:
            self._record(exc.usage)
            self.failed_calls += 1
            self._check_after()
            raise
        self._record(result.usage)
        self._check_after()
        return result

    def _check_after(self) -> None:
        if self.total_tokens > self.max_tokens:
            self.halted = "BUDGET_EXCEEDED"

    def report(self) -> dict[str, Any]:
        return {
            "budget_tokens": self.max_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "within_budget": self.total_tokens <= self.max_tokens,
            "llm_calls_made": self.calls,
            "llm_calls_failed": self.failed_calls,
            "llm_calls_refused_by_budget": self.refused,
            "call_latency_ms": {
                "n": len(self.latencies_ms),
                "p50": percentile(self.latencies_ms, 50),
                "p95": percentile(self.latencies_ms, 95),
                "max": max(self.latencies_ms, default=None),
            },
            "halted": self.halted,
        }


#: What a rewriter returns: the rewrite (or ``None``) and a short outcome code.
Outcome = tuple[QueryRewrite | None, str]
LiveRewriter = Callable[[kn.TicketQuery], Outcome]

_CATEGORY = {
    "auth": "AUTHENTICATION",
    "rate_limit": "RATE_LIMIT",
    "mapping": "FIELD_MAPPING",
    "sync": "SYNC_FAILURE",
}


def live_rewriter(llm: BudgetedLLM) -> LiveRewriter:
    """The production rewrite call (task ``knowledge_rewrite``), through the budget guard."""

    def rewrite(q: kn.TicketQuery) -> Outcome:
        subject, _, message = q.query.partition(". ")
        ticket = TicketSnapshot(
            ticket_id=uuid.uuid5(uuid.NAMESPACE_URL, q.id),
            ticket_ref="EVAL",
            subject=subject,
            message=message or subject,
            integration_key=q.integration_key,
            priority="normal",
            status="open",
            created_at=kn.EVAL_AS_OF,
            customer_id=uuid.uuid5(uuid.NAMESPACE_URL, q.tenant),
            customer_ref="EVAL",
        )
        classification = TicketClassification(
            issue_category=_CATEGORY.get(q.category, "UNKNOWN"),
            integration_key=q.integration_key,
        )
        try:
            parsed, _ = request_rewrite(
                llm,  # type: ignore[arg-type]  # only generate_structured is used
                None,
                ticket,
                classification,
                [bounded(q.query, QUERY_CHARS)],
                [],
                [W1_NO_RESULTS],
            )
        except BudgetExhausted:
            return None, "BUDGET_EXHAUSTED"
        except LLMError as exc:  # ExperimentStopped is not an LLMError and propagates
            return None, f"REWRITE_FAILED:{type(exc).__name__}"
        return parsed, "OK"

    return rewrite


# --------------------------------------------------------------------------------------------
# scoring (fixed before the held-out split is read)
# --------------------------------------------------------------------------------------------
def _score(sources: list[str], q: kn.TicketQuery) -> dict[str, Any]:
    expected = set(q.expected)
    answerable = bool(expected)
    return {
        "hit@1": hit_at_k(sources, expected, 1) if answerable else None,
        "hit@3": hit_at_k(sources, expected, 3) if answerable else None,
        "hit@5": hit_at_k(sources, expected, 5) if answerable else None,
        "recall@5": recall_at_k(sources, expected, 5) if answerable else None,
        "mrr": reciprocal_rank(sources, expected) if answerable else None,
        "forbidden_in_top5": sorted(set(q.forbidden) & set(sources[:5])),
        "cross_tenant": sorted(kn._foreign(q.tenant, sources)),
    }


def _mean(rows: list[dict[str, Any]], side: str, key: str) -> float | None:
    vals = [r[side][key] for r in rows if r[side][key] is not None]
    return None if not vals else round(sum(vals) / len(vals), 4)


def summarise(rows: list[dict[str, Any]], total_queries: int) -> dict[str, Any]:
    evaluated = [r for r in rows if r["status"] != "NOT_EVALUATED"]
    answerable = [r for r in evaluated if r["before"]["hit@5"] is not None]
    retried = [r for r in evaluated if r["retried"]]
    retried_ans = [r for r in retried if r["before"]["hit@5"] is not None]
    hits = [r for r in answerable if r["before"]["hit@5"] == 1.0]
    false_retries = [r for r in retried_ans if r["before"]["hit@5"] == 1.0]
    diffs = [r["after"]["recall@5"] - r["before"]["recall@5"] for r in answerable]
    after_lower = [r for r in answerable if r["after"]["hit@5"] < r["before"]["hit@5"]]
    first_ms = [r["first_pass_ms"] for r in evaluated]
    retry_ms = [r["retry_ms"] for r in retried if r["retry_ms"] is not None]
    metrics = ("hit@1", "hit@3", "hit@5", "recall@5", "mrr")
    return {
        "queries_total": total_queries,
        "queries_evaluated": len(evaluated),
        "answerable_evaluated": len(answerable),
        "weak_by_assessment": wilson(sum(r["weak"] for r in evaluated), len(evaluated)),
        "retries_performed": wilson(len(retried), len(evaluated)),
        "retried_answerable": len(retried_ans),
        "false_retry_rate": wilson(len(false_retries), len(hits)),
        "baseline": {m: _mean(answerable, "before", m) for m in metrics},
        "knowledge_agent": {m: _mean(answerable, "after", m) for m in metrics},
        "hit@5_baseline": wilson(
            sum(r["before"]["hit@5"] == 1.0 for r in answerable), len(answerable)
        ),
        "hit@5_knowledge_agent": wilson(
            sum(r["after"]["hit@5"] == 1.0 for r in answerable), len(answerable)
        ),
        "paired_recall@5_difference": paired_bootstrap(diffs),
        "queries_improved": sum(d > 0 for d in diffs),
        "queries_worse": sum(d < 0 for d in diffs),
        "hit@5_lowered_ids": [r["id"] for r in after_lower],
        "forbidden_violations_baseline": sum(
            bool(r["before"]["forbidden_in_top5"]) for r in evaluated
        ),
        "forbidden_violations_after": sum(bool(r["after"]["forbidden_in_top5"]) for r in evaluated),
        "cross_tenant_baseline": sum(bool(r["before"]["cross_tenant"]) for r in evaluated),
        "cross_tenant_after": sum(bool(r["after"]["cross_tenant"]) for r in evaluated),
        "first_pass_latency_ms": {
            "n": len(first_ms),
            "p50": percentile(first_ms, 50),
            "p95": percentile(first_ms, 95),
        },
        "retry_added_latency_ms": {
            "n": len(retry_ms),
            "p50": percentile(retry_ms, 50),
            "p95": percentile(retry_ms, 95),
        },
        "rewrite_outcomes": _count(r["rewrite_outcome"] for r in evaluated if r["weak"]),
        "added_sources_total": sum(len(r["added_sources"]) for r in retried),
    }


def _count(items: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[str(item)] = out.get(str(item), 0) + 1
    return out


def decide(summary: dict[str, Any], tokens: dict[str, Any], stopped: str | None) -> dict[str, Any]:
    """Apply the pre-registered rule (:data:`DECISION_RULE`) to the measured numbers. Pure."""
    diff = summary["paired_recall@5_difference"]
    gain = (
        diff["mean"] is not None
        and diff["mean"] > 0
        and diff["low"] is not None
        and diff["low"] > 0
    )
    checks = {
        "gain": gain,
        "enough_retries": summary["retried_answerable"] >= MIN_RETRIES_FOR_A_CLAIM,
        "no_forbidden_sources": summary["forbidden_violations_after"] == 0,
        "no_cross_tenant": summary["cross_tenant_after"] == 0,
        "acceptable_cost": stopped is None and bool(tokens["within_budget"]),
    }
    enable = all(checks.values())
    if enable:
        reason = "every pre-registered criterion was met"
    elif not checks["enough_retries"]:
        reason = (
            f"only {summary['retried_answerable']} answerable queries were retried "
            f"(< {MIN_RETRIES_FOR_A_CLAIM}): no measurable gain is possible to claim"
        )
    elif not checks["gain"]:
        reason = "no gain whose interval excludes zero"
    else:
        failed = [k for k, v in checks.items() if not v]
        reason = f"criteria not met: {', '.join(failed)}"
    return {
        "enable_by_default": enable,
        "checks": checks,
        "reason": reason,
        "rule": DECISION_RULE,
    }


# --------------------------------------------------------------------------------------------
# the experiment
# --------------------------------------------------------------------------------------------
def run_experiment(
    service: RetrievalService,
    session: Session,
    llm: BudgetedLLM,
    *,
    confirmation: str | None,
    weak_score_threshold: float | None,
    min_distinct_docs: int | None,
    rewriter: LiveRewriter | None = None,
    queries: list[kn.TicketQuery] | None = None,
) -> dict[str, Any]:
    """One pass over the held-out split for both configurations. Needs the owner's confirmation."""
    held_out = (
        queries
        if queries is not None
        else kn.load_ticket_queries(kn.HELDOUT, confirmation=confirmation)
    )
    rewrite = rewriter or live_rewriter(llm)
    rows: list[dict[str, Any]] = []
    stopped: str | None = None
    for q in held_out:
        if stopped:
            rows.append(_not_evaluated(q))
            continue
        started = time.perf_counter()
        first = kn.probe_first_pass(service, session, q)
        first_ms = (time.perf_counter() - started) * 1000
        state = {
            "retrieved_chunks": [c.model_dump(mode="json") for c in first.citations],
            "retrieval_diagnostics": {"degraded": []},
        }
        assessment = assess_retrieval(
            state, weak_score_threshold=weak_score_threshold, min_distinct_docs=min_distinct_docs
        )
        before = _score(first.sources, q)
        row: dict[str, Any] = {
            "id": q.id,
            "category": q.category,
            "status": "EVALUATED",
            "weak": assessment.weak,
            "criteria": list(assessment.criteria),
            "retried": False,
            "rewrite_outcome": None,
            "first_pass_ms": round(first_ms, 2),
            "retry_ms": None,
            "added_sources": [],
            "before": before,
            "after": before,
        }
        if assessment.weak:
            retry_started = time.perf_counter()
            try:
                rewritten, outcome = rewrite(q)
            except ExperimentStopped as stop:
                stopped = stop.reason
                row.update(rewrite_outcome=f"STOPPED:{stop.reason}", status="STOPPED")
                rows.append(row)
                continue
            row["rewrite_outcome"] = outcome
            if rewritten is not None:
                clean, rejection = validate_rewrite(rewritten, [bounded(q.query, QUERY_CHARS)])
                if clean is None:
                    row["rewrite_outcome"] = f"REWRITE_REJECTED:{rejection}"
                else:
                    second = kn.retrieve_citations(service, session, q, clean, "p2-heldout-retry")
                    merged = merge_attempts(first.citations, second, kn.TOP_K)
                    after_sources = list(dict.fromkeys(c.source_id for c in merged))
                    row.update(
                        retried=True,
                        rewrite_outcome="RETRIED",
                        after=_score(after_sources, q),
                        added_sources=[s for s in after_sources if s not in first.sources],
                    )
            row["retry_ms"] = round((time.perf_counter() - retry_started) * 1000, 2)
        rows.append(row)

    tokens = llm.report()
    summary = summarise(rows, len(held_out))
    return {
        "status": "COMPLETED" if not stopped else f"STOPPED:{stopped}",
        "stopped_reason": stopped,
        "split": kn.HELDOUT,
        "summary": summary,
        "tokens": tokens,
        "decision": decide(summary, tokens, stopped),
        "rows": rows,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }


def _not_evaluated(q: kn.TicketQuery) -> dict[str, Any]:
    empty = dict.fromkeys(("hit@1", "hit@3", "hit@5", "recall@5", "mrr")) | {
        "forbidden_in_top5": [],
        "cross_tenant": [],
    }
    return {
        "id": q.id,
        "category": q.category,
        "status": "NOT_EVALUATED",
        "weak": False,
        "criteria": [],
        "retried": False,
        "rewrite_outcome": None,
        "first_pass_ms": 0.0,
        "retry_ms": None,
        "added_sources": [],
        "before": empty,
        "after": empty,
    }


# --------------------------------------------------------------------------------------------
# pre-registration
# --------------------------------------------------------------------------------------------
FROZEN_SOURCES = (
    "app/evaluation/agentic/heldout.py",
    "app/evaluation/agentic/knowledge.py",
    "app/agents/knowledge_agent.py",
    "app/agents/prompts/knowledge_rewrite.v1.md",
    "app/agents/prompts/common.v1.md",
)


def _source_hashes() -> dict[str, str]:
    return {
        rel: sha256_hex((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")) for rel in FROZEN_SOURCES
    }


def preregistration(settings: Any, model: str) -> dict[str, Any]:
    """What was fixed before the held-out split is read. Written once, then verified by the run."""
    return {
        "experiment": "agentic_p2_adaptive_retrieval_heldout_v1",
        "registered_on": datetime.now(UTC).strftime("%Y-%m-%d"),
        "question": "Does one rewrite-and-retry on a weak first retrieval improve retrieval?",
        "configurations": {
            "baseline": "first retrieval pass only (KNOWLEDGE_AGENT_ENABLED=false)",
            "knowledge_agent": "first pass + at most one rewrite/retry when W1 (no results from a "
            "healthy retrieval) holds; W2 and W3 off (no calibrated threshold)",
        },
        "thresholds": {
            "w2_weak_score_threshold": settings.knowledge_weak_score_threshold,
            "w3_min_distinct_docs": settings.knowledge_min_distinct_docs,
        },
        "model": model,
        "live_rails": {
            "aggregate_token_budget": TOKEN_BUDGET,
            "per_call_max_output_tokens": REWRITE_MAX_OUTPUT_TOKENS,
            "llm_max_retries": 0,
            "llm_max_repair_attempts": 0,
            "fallback_provider": None,
            "stop_on": ["HTTP 429", "request rejected (credentials/model)"],
        },
        "metrics": [
            "retry rate",
            "false-retry rate",
            "Hit@1/3/5",
            "Recall@5",
            "MRR (before vs after)",
            "forbidden-source violations",
            "cross-tenant sources",
            "tokens",
            "latency",
        ],  # fmt: skip
        "statistics": {
            "intervals": "Wilson 95% for rates; seeded paired bootstrap 95% for Recall@5 change",
            "bootstrap_seed": SEED,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "min_retries_for_a_claim": MIN_RETRIES_FOR_A_CLAIM,
        },
        "decision_rule": DECISION_RULE,
        "frozen_inputs": {
            "ticket_query_dataset_sha256": kn.dataset_sha256(),
            "source_sha256": _source_hashes(),
        },
        "repeats": "none: one run per configuration; run-to-run variance is therefore unmeasured",
    }


def preregistration_problems(settings: Any, path: Path = PREREGISTRATION) -> list[str]:
    """Empty only if a pre-registration exists and every frozen input still matches it."""
    if not path.exists():
        return [f"no pre-registration at {path.name}: register before running the held-out split"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if saved["frozen_inputs"]["ticket_query_dataset_sha256"] != kn.dataset_sha256():
        problems.append("the ticket-query dataset changed since pre-registration")
    now = _source_hashes()
    for rel, digest in saved["frozen_inputs"]["source_sha256"].items():
        if now.get(rel) != digest:
            problems.append(f"{rel} changed since pre-registration")
    saved_thresholds = saved["thresholds"]
    if saved_thresholds != {
        "w2_weak_score_threshold": settings.knowledge_weak_score_threshold,
        "w3_min_distinct_docs": settings.knowledge_min_distinct_docs,
    }:
        problems.append("the configured thresholds differ from the pre-registered ones")
    return problems


def preregistration_sha256(path: Path = PREREGISTRATION) -> str:
    return sha256_hex(canonical_json_bytes(json.loads(path.read_text(encoding="utf-8"))))


__all__ = [
    "TOKEN_BUDGET",
    "BudgetExhausted",
    "BudgetedLLM",
    "ExperimentStopped",
    "decide",
    "live_rewriter",
    "paired_bootstrap",
    "preregistration",
    "preregistration_problems",
    "run_experiment",
    "summarise",
    "wilson",
]
