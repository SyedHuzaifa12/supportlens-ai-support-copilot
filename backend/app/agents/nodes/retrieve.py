"""Node C - ``retrieve_knowledge``.

Calls the real Day 2 :class:`~app.rag.pipeline.RetrievalService` through its public ``retrieve``
method. Nothing about chunking, embedding, BM25, fusion or reranking is reimplemented here.

* Tenant comes from the server-injected state/deps; the ticket text and model output only supply
  *query strings*.
* Eligibility filters (integration, product version, effective date) are derived from validated
  server-side data (the classification's *validated* integration key and the customer's record),
  never from model-written filters.
* Up to ``MAX_RETRIEVAL_QUERIES`` queries run: the ticket itself, a deterministic error-code query
  built from the customer's own records, then the model's planned queries. Results are merged per
  chunk (best score wins); a chunk found by several queries is flagged via ``matched_queries``.
* Failures degrade safely: a failed query is skipped; if every query fails the run continues with
  no documentation and a typed ``KNOWLEDGE_RETRIEVAL_FAILED`` error. No source is ever invented.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.agents.nodes.common import WorkflowDeps, make_error, tenant_of
from app.agents.state import SupportLensState
from app.core.exceptions import ErrorCode
from app.core.logging import get_logger
from app.core.sanitize import bounded, mask_secrets
from app.rag.pipeline import RetrievalResult
from app.rag.types import InvalidRetrievalFilter
from app.schemas.agentic import RetrievalAttempt
from app.schemas.analysis import KnowledgeCitation, RetrievalSummary, TicketClassification
from app.schemas.context import (
    ApplicationLogView,
    CustomerContext,
    SyncEventView,
    TicketSnapshot,
)

log = get_logger(__name__)

NODE = "retrieve_knowledge"
#: ``knowledge_agent`` is only written when the optional Knowledge Agent is on (docs/09 section 7).
OWNS = frozenset(
    {"retrieval_query", "retrieved_chunks", "retrieval_diagnostics", "knowledge_agent"}
)
MAX_RETRIEVAL_QUERIES = 5
QUERY_CHARS = 400


def error_code_query(ctx: CustomerContext) -> str | None:
    """A lexical query from the customer's own records: error codes and a non-healthy status."""
    codes: list[str] = []
    records: list[SyncEventView | ApplicationLogView] = [
        *ctx.sync_events,
        *ctx.application_logs,
    ]
    for record in records:
        if record.error_code:
            codes.append(record.error_code)
    if ctx.connector and ctx.connector.status != "connected":
        codes.append(ctx.connector.status)
    unique = list(dict.fromkeys(codes))[:4]
    return " ".join(unique) if unique else None


def plan_queries(
    ticket: TicketSnapshot, ctx: CustomerContext, classification: TicketClassification
) -> list[str]:
    original = bounded(f"{ticket.subject}. {ticket.message}", QUERY_CHARS)
    candidates = [original, error_code_query(ctx) or "", *classification.search_queries]
    queries: dict[str, None] = {}
    for q in candidates:
        if q and q.lower() not in {k.lower() for k in queries}:
            queries[q] = None
    return list(queries)[:MAX_RETRIEVAL_QUERIES]


def citations_from(result: RetrievalResult) -> list[KnowledgeCitation]:
    ranked = {r.record.chunk_id: r for r in result.ranked}
    out: list[KnowledgeCitation] = []
    for item in result.evidence.items:
        r = ranked.get(item.chunk_id)
        out.append(
            KnowledgeCitation(
                evidence_id=item.citation_id,
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                source_id=item.source_id,
                document_title=item.document_title,
                section_path=item.section_path,
                document_type=item.document_type,
                integration_key=item.integration_key,
                product_version=item.product_version,
                final_rank=r.final_rank if r else 0,
                score=item.score,
                score_kind=item.score_kind,
                rerank_score=r.rerank_score if r else None,
                rrf_score=r.rrf_score if r else None,
                dense_rank=r.dense_rank if r else None,
                bm25_rank=r.bm25_rank if r else None,
                excerpt=item.excerpt,
            )
        )
    return out


def merge_citations(
    per_query: list[list[KnowledgeCitation]], top_k: int
) -> list[KnowledgeCitation]:
    """Union by chunk: keep the best-scoring occurrence, count how many queries found it."""
    best: dict[uuid.UUID, KnowledgeCitation] = {}
    seen_count: dict[uuid.UUID, int] = {}
    for citations in per_query:
        for c in citations:
            seen_count[c.chunk_id] = seen_count.get(c.chunk_id, 0) + 1
            current = best.get(c.chunk_id)
            if current is None or _better(c, current):
                best[c.chunk_id] = c
    merged = [
        c.model_copy(update={"matched_queries": seen_count[c.chunk_id]}) for c in best.values()
    ]
    kinds = {c.score_kind for c in merged}
    if kinds <= {"cross_encoder"}:
        merged.sort(key=lambda c: (-c.score, str(c.chunk_id)))  # logits are comparable
    else:  # mixed or RRF-only scores are not comparable across queries: order by rank instead
        merged.sort(key=lambda c: (c.final_rank or 10**6, -c.matched_queries, str(c.chunk_id)))
    return [c.model_copy(update={"final_rank": i}) for i, c in enumerate(merged[:top_k], start=1)]


def _better(a: KnowledgeCitation, b: KnowledgeCitation) -> bool:
    if a.score_kind == b.score_kind == "cross_encoder":
        return a.score > b.score
    return (a.final_rank or 10**6) < (b.final_rank or 10**6)


def retrieval_note(summary: RetrievalSummary) -> str:
    if summary.final_chunks == 0:
        return "no documentation retrieved" + (
            " (retrieval failed)" if "retrieval_failed" in summary.degraded else ""
        )
    note = f"{summary.final_chunks} documentation chunks retrieved"
    if any(m != "cross_encoder" for m in summary.reranker_modes):
        note += "; reranker unavailable, ordering is by RRF"
    return note


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    """What one retrieval query did: its result (``None`` if it failed) and what to flag."""

    result: RetrievalResult | None
    degraded: list[str]
    failed: bool


def retrieve_one(
    deps: WorkflowDeps,
    session: Session,
    tenant: uuid.UUID,
    query: str,
    *,
    integration_key: str | None,
    version: str | None,
    as_of: datetime,
    top_k: int,
    query_id: str,
) -> QueryOutcome:
    """One query through the real retrieval service, with the filters it is given (and no others).

    A malformed product-version filter is retried once without it (and flagged); any other error
    is a failed query. Used unchanged by the first pass and by the Knowledge Agent's retry, so both
    apply exactly the same filter handling.
    """
    result: RetrievalResult | None = None
    degraded: list[str] = []
    failed = False
    for use_version in [version, None] if version else [None]:
        try:
            result = deps.retrieval.retrieve(
                session,
                tenant,
                query,
                integration_key=integration_key,
                product_version=use_version,
                as_of=as_of,
                final_top_k=top_k,
                query_id=query_id,
            )
            if version and use_version is None:
                degraded.append("product_version_filter_skipped_invalid")
            break
        except InvalidRetrievalFilter:
            continue  # retry once without the (malformed) version filter
        except Exception as exc:
            failed = True
            log.warning(
                "retrieval_query_failed",
                run_id=str(deps.run_id),
                error_class=type(exc).__name__,
            )
            break
    return QueryOutcome(result, degraded, failed)


def summarise_retrieval(
    results: list[RetrievalResult],
    merged: list[KnowledgeCitation],
    degraded: list[str],
    filters: dict[str, str | None],
) -> RetrievalSummary:
    """The persisted, safe retrieval summary for ``results`` merged into ``merged``."""
    diags = [r.diagnostics for r in results]
    all_degraded = list(degraded)
    for d in diags:
        all_degraded.extend(d.degraded)
    return RetrievalSummary(
        queries_run=len(results),
        retrieval_modes=sorted({d.retrieval_mode for d in diags}),
        reranker_modes=sorted({d.reranker_mode for d in diags}),
        embedding_model=next((d.embedding_model for d in diags if d.embedding_model), None),
        embedding_revision=next(
            (d.embedding_revision for d in diags if d.embedding_revision), None
        ),
        reranker_model=next((d.reranker_model for d in diags if d.reranker_model), None),
        reranker_revision=next((d.reranker_revision for d in diags if d.reranker_revision), None),
        candidate_chunks=sum(d.fused_candidate_count for d in diags),
        final_chunks=len(merged),
        degraded=list(dict.fromkeys(all_degraded)),
        latency_ms=round(sum(d.latency_ms.get("total", 0.0) for d in diags), 2),
        filters=filters,
    )


@dataclass(slots=True)
class FirstPassResult:
    """The complete outcome of the first retrieval pass, for the node and for provenance."""

    queries: list[str]
    merged: list[KnowledgeCitation]
    summary: RetrievalSummary
    results: list[RetrievalResult] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)


def run_first_pass(
    deps: WorkflowDeps,
    tenant: uuid.UUID,
    ticket: TicketSnapshot,
    classification: TicketClassification,
    context: CustomerContext,
) -> FirstPassResult:
    """The retrieval step as it has always run: up to 5 queries, one filter set, one merge."""
    queries = plan_queries(ticket, context, classification)
    version = context.profile.product_version if context.profile else None
    as_of = deps.clock()
    top_k = deps.settings.retrieval_final_top_k

    per_query: list[list[KnowledgeCitation]] = []
    results: list[RetrievalResult] = []
    degraded: list[str] = []
    failures = 0
    with deps.session_factory() as session:
        for index, query in enumerate(queries):
            if deps.remaining() <= 0:
                degraded.append("time_budget_exhausted_during_retrieval")
                break
            outcome = retrieve_one(
                deps,
                session,
                tenant,
                query,
                integration_key=classification.integration_key,
                version=version,
                as_of=as_of,
                top_k=top_k,
                query_id=f"{deps.run_id.hex[:12]}-q{index}",
            )
            degraded.extend(outcome.degraded)
            if outcome.failed:
                failures += 1
            if outcome.result is not None:
                results.append(outcome.result)
                per_query.append(citations_from(outcome.result))

    merged = merge_citations(per_query, top_k)
    errors: list[dict[str, Any]] = []
    if queries and not results:
        degraded.append("retrieval_failed")
        errors.append(
            make_error(
                ErrorCode.KNOWLEDGE_RETRIEVAL_FAILED,
                NODE,
                "Documentation retrieval failed; continuing without documentation.",
            )
        )
    elif failures:
        degraded.append(f"{failures}_retrieval_queries_failed")

    summary = summarise_retrieval(
        results,
        merged,
        degraded,
        {
            "integration_key": classification.integration_key,
            "product_version": version,
            "as_of": as_of.isoformat(),
        },
    )
    return FirstPassResult(queries, merged, summary, results, errors)


def first_attempt_record(first: FirstPassResult) -> RetrievalAttempt:
    """Attempt-level provenance of the first pass (recorded only when the Knowledge Agent is on)."""
    return RetrievalAttempt(
        attempt=1,
        queries=[bounded(mask_secrets(q), 300) for q in first.queries[:5]],
        selected_source_ids=list(dict.fromkeys(c.source_id for c in first.merged))[:10],
        final_chunks=len(first.merged),
        reranker_modes=first.summary.reranker_modes[:4],
        latency_ms=first.summary.latency_ms,
    )


def make_node(deps: WorkflowDeps) -> Any:
    def node(state: SupportLensState) -> dict[str, Any]:
        tenant = tenant_of(state, deps)
        ticket = TicketSnapshot.model_validate(state["ticket"])
        classification = TicketClassification.model_validate(state["classification"])
        context = CustomerContext.model_validate(state["customer_context"])
        first = run_first_pass(deps, tenant, ticket, classification, context)

        update: dict[str, Any] = {}
        if first.errors:
            update["errors"] = first.errors
        update.update(
            {
                "retrieval_query": first.queries[0] if first.queries else "",
                "retrieved_chunks": [c.model_dump(mode="json") for c in first.merged],
                "retrieval_diagnostics": first.summary.model_dump(mode="json"),
            }
        )
        if deps.settings.knowledge_agent_enabled:
            update["knowledge_agent"] = {"attempts": [first_attempt_record(first).model_dump()]}
        return update

    return node
