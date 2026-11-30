"""The Knowledge Agent: adaptive retrieval with at most ONE rewritten-query retry (docs/09 s7).

The first retrieval pass always runs, unchanged (:func:`app.agents.nodes.retrieve.run_first_pass`).
This module only decides what happens *after* it, in four deliberately small steps:

1. :func:`assess_retrieval` - a pure function that says whether the first pass was weak, and why;
2. :func:`request_rewrite` - one structured model call (no tools) proposing another query text;
3. :func:`validate_rewrite` - code that accepts or rejects that text (the model is never trusted);
4. :func:`refine_retrieval` - at most one extra retrieval with **exactly the filters the first pass
   used**, merged into the first pass's result with the existing ``merge_citations`` rule.

Safety properties, each pinned by a test:

* The model's output is a query *string*. It has no way to name a tenant, integration, version,
  date or visibility, and the retry reads its filters from the first pass's persisted
  ``retrieval_diagnostics.filters`` (server data), never from the model.
* Every failure (provider error, invalid or unsafe rewrite, retrieval error, no time left) keeps the
  first-pass result unchanged and records a bounded fallback event; nothing here raises into the
  workflow, and nothing here loops.
* A retrieval *infrastructure* failure is not a wording problem and never triggers a rewrite, and
  neither does the reranker degrading to RRF (no calibrated signal exists for it).
* The criteria on cross-encoder scores (W2) and on coverage (W3) are OFF until a threshold has been
  calibrated on the development split: cross-encoder scores are logits, not probabilities.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.agents.llm import LLMError, LLMService
from app.agents.nodes.common import WorkflowDeps
from app.agents.nodes.retrieve import citations_from, merge_citations, retrieve_one
from app.agents.prompting import render_knowledge_rewrite_user
from app.agents.prompts import load_knowledge_rewrite_prompt
from app.agents.state import SupportLensState
from app.core.logging import get_logger
from app.core.sanitize import bounded, mask_secrets
from app.rag.pipeline import RetrievalResult
from app.schemas.agentic import (
    FallbackEvent,
    KnowledgeAgentSummary,
    QueryRewrite,
    RetrievalAttempt,
)
from app.schemas.analysis import (
    KnowledgeCitation,
    LLMUsage,
    RetrievalSummary,
    TicketClassification,
)
from app.schemas.context import TicketSnapshot

log = get_logger(__name__)

#: One extra attempt, ever. A constant on purpose: it is a safety bound, not a tuning knob.
MAX_EXTRA_ATTEMPTS = 1
#: The rewrite is a short structured reply; gpt-oss spends part of the cap on reasoning.
REWRITE_MAX_OUTPUT_TOKENS = 800
MAX_QUERY_CHARS = 300

W1_NO_RESULTS = "W1_NO_RESULTS"
W2_LOW_TOP_SCORE = "W2_LOW_TOP_SCORE"
W3_THIN_COVERAGE = "W3_THIN_COVERAGE"

#: ``retrieval_diagnostics.degraded`` entries that mean "the retrieval itself did not work".
_FAILURE_FLAGS = frozenset({"retrieval_failed", "time_budget_exhausted_during_retrieval"})
_FAILURE_SUFFIX = "_retrieval_queries_failed"


# --------------------------------------------------------------------------------------------
# 1. assessment (pure)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WeakAssessment:
    weak: bool
    criteria: tuple[str, ...] = ()
    #: ``WEAK``, ``NOT_WEAK`` or ``INFRASTRUCTURE_FAILURE`` (retrieval broke, not the wording).
    reason: str = "NOT_WEAK"


def retrieval_failed(diagnostics: Mapping[str, Any]) -> bool:
    """True if a query failed or the time budget cut retrieval short (an infrastructure signal)."""
    degraded = diagnostics.get("degraded") or []
    return any(d in _FAILURE_FLAGS or str(d).endswith(_FAILURE_SUFFIX) for d in degraded)


def assess_retrieval(
    state: SupportLensState | Mapping[str, Any],
    *,
    weak_score_threshold: float | None = None,
    min_distinct_docs: int | None = None,
) -> WeakAssessment:
    """Was the first retrieval pass weak? Deterministic; reads only ``state``; never calls anything.

    * ``W1_NO_RESULTS`` - zero final chunks from a retrieval that did not fail. Always on.
    * ``W2_LOW_TOP_SCORE`` - every citation is a cross-encoder score and the best is below
      ``weak_score_threshold`` (a logit). Off while the threshold is ``None``.
    * ``W3_THIN_COVERAGE`` - fewer than ``min_distinct_docs`` distinct documents. Off if ``None``.

    A failed or time-cut retrieval is never weak (:attr:`WeakAssessment.reason`); a reranker that
    fell back to RRF is not a criterion at all.
    """
    diagnostics: Mapping[str, Any] = state.get("retrieval_diagnostics") or {}
    chunks: Sequence[Mapping[str, Any]] = state.get("retrieved_chunks") or []
    if retrieval_failed(diagnostics):
        return WeakAssessment(False, (), "INFRASTRUCTURE_FAILURE")

    criteria: list[str] = []
    if not chunks:
        criteria.append(W1_NO_RESULTS)
    if weak_score_threshold is not None and chunks:
        kinds = {c.get("score_kind") for c in chunks}
        best = max(float(c.get("score", 0.0)) for c in chunks)
        if kinds == {"cross_encoder"} and best < weak_score_threshold:
            criteria.append(W2_LOW_TOP_SCORE)
    if min_distinct_docs is not None:
        distinct = len({str(c.get("document_id")) for c in chunks})
        if distinct < min_distinct_docs:
            criteria.append(W3_THIN_COVERAGE)
    if criteria:
        return WeakAssessment(True, tuple(criteria), "WEAK")
    return WeakAssessment(False, (), "NOT_WEAK")


# --------------------------------------------------------------------------------------------
# 2./3. the rewrite and its validation
# --------------------------------------------------------------------------------------------
#: A rewrite that tries to talk to the system instead of the search engine, or to name scope.
_INSTRUCTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,40}"
    r"\b(instruction|instructions|filter|filters|rule|rules|polic\w*|previous|above|prompt)\b",
    re.IGNORECASE,
)
_SCOPE_WORDS = re.compile(
    r"\btenant_[a-z0-9_]+\b|\b(tenant|visibility|effective[_ ](?:from|to)|as_of|product[_ ]version"
    r"|integration[_ ]key|document[_ ]type)\s*[:=]|\bsystem prompt\b|\ball tenants\b",
    re.IGNORECASE,
)
_MARKUP = re.compile(r"[<>{}`]|https?://|www\.", re.IGNORECASE)


def _normalise(text: str) -> str:
    return " ".join(text.split())


def validate_rewrite(rewrite: QueryRewrite, tried: Sequence[str]) -> tuple[str | None, str | None]:
    """``(clean_query, None)`` if the rewrite may be searched, else ``(None, REJECTION_CODE)``.

    Rejected: blank, over-long, containing control characters, markup/URLs, instruction-like or
    scope-naming text, anything the redactor would change, and a (case-insensitive) copy of a query
    already tried. A rejected rewrite means *no retry*, never a repair.
    """
    query = _normalise(rewrite.rewritten_query)
    if len(query) < 3 or not any(ch.isalnum() for ch in query):
        return None, "EMPTY"
    if len(query) > MAX_QUERY_CHARS:
        return None, "TOO_LONG"
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Co", "Cs"} for ch in query):
        return None, "UNSAFE_CHARACTERS"
    if _MARKUP.search(query):
        return None, "UNSAFE_MARKUP"
    if _INSTRUCTION.search(query) or _SCOPE_WORDS.search(query):
        return None, "UNSAFE_INSTRUCTION"
    if mask_secrets(query) != query:
        return None, "REDACTED_CONTENT"
    if query.casefold() in {_normalise(t).casefold() for t in tried}:
        return None, "DUPLICATE"
    return query, None


def request_rewrite(
    llm: LLMService,
    deadline: float | None,
    ticket: TicketSnapshot,
    classification: TicketClassification,
    tried: Sequence[str],
    sources: Sequence[tuple[str, str]],
    criteria: Sequence[str],
) -> tuple[QueryRewrite, LLMUsage]:
    """One structured call, no tools. Raises :class:`~app.agents.llm.LLMError` on any failure."""
    prompt = load_knowledge_rewrite_prompt()
    result = llm.generate_structured(
        task="knowledge_rewrite",
        system=prompt.system,
        user=render_knowledge_rewrite_user(ticket, classification, tried, sources, criteria),
        schema=QueryRewrite,
        max_output_tokens=REWRITE_MAX_OUTPUT_TOKENS,
        deadline=deadline,
    )
    return result.parsed, result.usage


# --------------------------------------------------------------------------------------------
# 4. the single bounded retry
# --------------------------------------------------------------------------------------------
def merge_attempts(
    first: Sequence[KnowledgeCitation], second: Sequence[KnowledgeCitation], top_k: int
) -> list[KnowledgeCitation]:
    """The existing ``merge_citations`` rule over both attempts, keeping ``matched_queries`` honest.

    A chunk's ``matched_queries`` is what the first pass already counted plus one if the retry also
    found it (``merge_citations`` alone would restart the count from the two lists).
    """
    prior = {c.chunk_id: c.matched_queries for c in first}
    found_again = {c.chunk_id for c in second}
    merged = merge_citations([list(first), list(second)], top_k)
    return [
        c.model_copy(
            update={"matched_queries": prior.get(c.chunk_id, 0) + (c.chunk_id in found_again)}
        )
        for c in merged
    ]


def extend_summary(
    summary: RetrievalSummary,
    result: RetrievalResult,
    extra_degraded: Sequence[str],
    merged_chunks: int,
) -> RetrievalSummary:
    """The first pass summary with the retry's diagnostics folded in (filters unchanged)."""
    d = result.diagnostics
    degraded = list(dict.fromkeys([*summary.degraded, *extra_degraded, *d.degraded]))
    return summary.model_copy(
        update={
            "queries_run": summary.queries_run + 1,
            "retrieval_modes": sorted({*summary.retrieval_modes, d.retrieval_mode}),
            "reranker_modes": sorted({*summary.reranker_modes, d.reranker_mode}),
            "embedding_model": summary.embedding_model or d.embedding_model,
            "embedding_revision": summary.embedding_revision or d.embedding_revision,
            "reranker_model": summary.reranker_model or d.reranker_model,
            "reranker_revision": summary.reranker_revision or d.reranker_revision,
            "candidate_chunks": summary.candidate_chunks + d.fused_candidate_count,
            "final_chunks": merged_chunks,
            "degraded": degraded,
            "latency_ms": round(summary.latency_ms + d.latency_ms.get("total", 0.0), 2),
        }
    )


def _event(reason: str) -> dict[str, Any]:
    return FallbackEvent(component="knowledge", reason_code=reason[:120]).model_dump(mode="json")


def refine_retrieval(
    deps: WorkflowDeps, tenant: uuid.UUID, state: SupportLensState
) -> dict[str, Any]:
    """Assess the first pass and, only if it was weak, make at most one more attempt.

    Returns the node update. On every non-retry path ``retrieved_chunks`` and
    ``retrieval_diagnostics`` are not returned at all, so the first pass stays exactly as it was.
    """
    raw = state.get("knowledge_agent")
    if not raw:
        return {}
    summary = KnowledgeAgentSummary.model_validate(raw)
    first = summary.attempts[0]
    chunks = [KnowledgeCitation.model_validate(c) for c in state.get("retrieved_chunks", [])]
    settings = deps.settings
    assessment = assess_retrieval(
        state,
        weak_score_threshold=settings.knowledge_weak_score_threshold,
        min_distinct_docs=settings.knowledge_min_distinct_docs,
    )
    summary.prompt_version = load_knowledge_rewrite_prompt().version
    summary.final_chunks = len(chunks)

    def finish(
        *codes: str, event: str | None = None, extra: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        first.retry_reason_codes = [*first.retry_reason_codes, *codes][:6]
        update: dict[str, Any] = {"knowledge_agent": summary.model_dump(mode="json")}
        if event:
            update["fallback_events"] = [_event(event)]
        if extra:
            update.update(extra)
        return update

    if not assessment.weak:
        first.retry_reason_codes = [assessment.reason]
        return {"knowledge_agent": summary.model_dump(mode="json")}

    summary.weak = True
    summary.criteria = list(assessment.criteria)
    first.retry_reason_codes = list(assessment.criteria)

    if deps.remaining() < settings.knowledge_downstream_reserve_seconds:
        return finish("NO_DEADLINE")

    ticket = TicketSnapshot.model_validate(state["ticket"])
    classification = TicketClassification.model_validate(state["classification"])
    diagnostics = RetrievalSummary.model_validate(state.get("retrieval_diagnostics") or {})
    tried = list(first.queries)
    sources = list(dict.fromkeys((c.source_id, c.document_title) for c in chunks))[:5]

    usage_update: dict[str, Any] = {}
    try:
        rewrite, usage = request_rewrite(
            deps.llm, deps.deadline, ticket, classification, tried, sources, assessment.criteria
        )
    except LLMError as exc:
        log.warning("knowledge_rewrite_failed", run_id=str(deps.run_id), error=type(exc).__name__)
        extra: dict[str, Any] = {}
        if exc.usage is not None and (exc.usage.calls or exc.usage.retries):
            extra["llm_usage"] = [exc.usage.model_dump()]
        return finish(
            "REWRITE_FAILED", event=f"KNOWLEDGE_REWRITE_FAILED:{type(exc).__name__}", extra=extra
        )
    usage_update["llm_usage"] = [usage.model_dump()]

    query, rejection = validate_rewrite(rewrite, tried)
    if query is None:
        return finish(
            "REWRITE_REJECTED", event=f"KNOWLEDGE_REWRITE_REJECTED:{rejection}", extra=usage_update
        )

    # The retry's filters are the first pass's own, read from server-side state, never the model's.
    filters = diagnostics.filters
    if filters.get("integration_key") != classification.integration_key:
        return finish(
            "FILTERS_MISMATCH", event="KNOWLEDGE_REWRITE_FAILED:FiltersMismatch", extra=usage_update
        )
    try:
        as_of = datetime.fromisoformat(str(filters["as_of"]))
        with deps.session_factory() as session:
            outcome = retrieve_one(
                deps,
                session,
                tenant,
                query,
                integration_key=filters.get("integration_key"),
                version=filters.get("product_version"),
                as_of=as_of,
                top_k=settings.retrieval_final_top_k,
                query_id=f"{deps.run_id.hex[:12]}-r1",
            )
    except Exception as exc:  # session/connection trouble: keep the first pass
        log.warning("knowledge_retry_failed", run_id=str(deps.run_id), error=type(exc).__name__)
        return finish(
            "RETRY_FAILED",
            event=f"KNOWLEDGE_REWRITE_FAILED:{type(exc).__name__}",
            extra=usage_update,
        )
    if outcome.failed or outcome.result is None:
        return finish(
            "RETRY_FAILED", event="KNOWLEDGE_REWRITE_FAILED:RetrievalError", extra=usage_update
        )

    second = citations_from(outcome.result)
    merged = merge_attempts(chunks, second, settings.retrieval_final_top_k)
    first_sources = {c.source_id for c in chunks}
    d = outcome.result.diagnostics
    summary.retry_performed = True
    summary.final_chunks = len(merged)
    summary.retry_added_source_ids = list(
        dict.fromkeys(c.source_id for c in merged if c.source_id not in first_sources)
    )[:10]
    first.retry_performed = True
    summary.attempts = [
        first,
        RetrievalAttempt(
            attempt=2,
            queries=[bounded(query, MAX_QUERY_CHARS)],
            rewrite_strategy=rewrite.strategy,
            retry_performed=True,
            retry_reason_codes=list(assessment.criteria),
            selected_source_ids=list(dict.fromkeys(c.source_id for c in second))[:10],
            final_chunks=len(second),
            reranker_modes=[d.reranker_mode],
            latency_ms=round(d.latency_ms.get("total", 0.0), 2),
            llm_input_tokens=usage.input_tokens,
            llm_output_tokens=usage.output_tokens,
        ),
    ]
    return {
        "retrieved_chunks": [c.model_dump(mode="json") for c in merged],
        "retrieval_diagnostics": extend_summary(
            diagnostics, outcome.result, outcome.degraded, len(merged)
        ).model_dump(mode="json"),
        "knowledge_agent": summary.model_dump(mode="json"),
        **usage_update,
    }
