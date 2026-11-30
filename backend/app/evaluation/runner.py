"""Run the golden dataset through the *real* retrieval pipeline and score four systems.

Systems compared on identical queries (all produced by one ``RetrievalService.retrieve`` call, so
they see exactly the same eligible corpus):

* ``dense_only``  - pgvector cosine ranking (top ``RETRIEVAL_DENSE_TOP_K``)
* ``bm25_only``   - BM25 ranking (top ``RETRIEVAL_BM25_TOP_K``)
* ``rrf``         - Reciprocal Rank Fusion of the two, before reranking
* ``rrf_rerank``  - the production path: RRF candidates re-scored by the cross-encoder

No fake adapters are used here: the evaluation refuses to run unless the corpus was embedded by the
configured real model, and every query must have used the real cross-encoder (otherwise the run is
reported as invalid rather than silently measuring a fallback).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import DocumentChunk
from app.evaluation.dataset import GoldenQuery
from app.evaluation.metrics import (
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    section_hit_at_k,
    unique_in_order,
)
from app.rag.pipeline import RetrievalResult, RetrievalService
from app.seed import ids

SYSTEMS = ("dense_only", "bm25_only", "rrf", "rrf_rerank")
KS = (1, 3, 5)
#: The dataset's "now": tickets in the synthetic data are created on this date.
EVAL_AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
#: Final chunks requested for evaluation (production default is 5; 10 gives @5 headroom after
#: document-level de-duplication).
EVAL_FINAL_TOP_K = 10


class EvaluationInvalid(RuntimeError):
    """The run cannot be trusted (e.g. corpus not embedded by the configured model)."""


@dataclass(slots=True)
class QueryRun:
    query: GoldenQuery
    result: RetrievalResult
    wall_ms: float


def _rankings(result: RetrievalResult) -> dict[str, list[tuple[str, str | None]]]:
    """System -> ranked (source_id, section_path) chunks."""

    def pairs(items: Any) -> list[tuple[str, str | None]]:
        return [(i.record.source_id, i.record.section_path) for i in items]

    return {
        "dense_only": pairs(result.dense),
        "bm25_only": pairs(result.bm25),
        "rrf": pairs(result.fused),
        "rrf_rerank": pairs(result.ranked),
    }


def _all_sources_seen(result: RetrievalResult) -> set[str]:
    stages: list[list[Any]] = [result.dense, result.bm25, result.fused, result.ranked]
    seen = {c.record.source_id for stage in stages for c in stage}
    return seen | {i.source_id for i in result.evidence.items}


def check_corpus_embedded_by(session: Session, expected_embedding_id: str) -> dict[str, int]:
    """Refuse to evaluate against chunks embedded by a different (e.g. fake) model."""
    embedding_id = DocumentChunk.metadata_["embedding_id"].astext
    rows = session.execute(select(embedding_id, func.count()).group_by(text("1"))).all()
    counts = {str(k): int(v) for k, v in rows}
    if set(counts) != {expected_embedding_id}:
        raise EvaluationInvalid(
            f"corpus embedding ids {counts} do not match the configured model "
            f"{expected_embedding_id!r}; run: python -m app.rag.ingestion --force"
        )
    return counts


def run_queries(
    service: RetrievalService, session: Session, queries: list[GoldenQuery]
) -> list[QueryRun]:
    runs: list[QueryRun] = []
    for q in queries:
        started = time.perf_counter()
        result = service.retrieve(
            session,
            ids.tenant_id(q.tenant),
            q.query,
            integration_key=q.integration_key,
            product_version=q.product_version,
            as_of=EVAL_AS_OF,
            final_top_k=EVAL_FINAL_TOP_K,
            query_id=f"eval-{q.id}",
        )
        runs.append(QueryRun(q, result, (time.perf_counter() - started) * 1000))
    return runs


def score_run(run: QueryRun) -> dict[str, Any]:
    q, relevant = run.query, set(run.query.expected_sources)
    forbidden = set(q.must_not_retrieve)
    expected_sections = [(s.source, s.section) for s in q.expected_sections]
    per_system: dict[str, Any] = {}
    for system, chunks in _rankings(run.result).items():
        docs = unique_in_order(src for src, _ in chunks)
        entry: dict[str, Any] = {"top_docs": docs[:10]}
        if q.answerable:
            entry |= {f"hit@{k}": hit_at_k(docs, relevant, k) for k in KS}
            entry |= {f"recall@{k}": recall_at_k(docs, relevant, k) for k in KS}
            entry["mrr"] = reciprocal_rank(docs, relevant)
            entry["ndcg@5"] = ndcg_at_k(docs, relevant, 5)
            if expected_sections:
                entry["section_hit@5"] = section_hit_at_k(chunks, expected_sections, 5)
        entry["forbidden_in_top5"] = sorted(forbidden & set(docs[:5]))
        per_system[system] = entry

    d = run.result.diagnostics
    final = run.result.ranked
    return {
        "id": q.id,
        "category": q.category,
        "answerable": q.answerable,
        "query": q.query,
        "tenant": q.tenant,
        "expected_sources": q.expected_sources,
        "must_not_retrieve": q.must_not_retrieve,
        "systems": per_system,
        "forbidden_anywhere": sorted(forbidden & _all_sources_seen(run.result)),
        "retrieval_mode": d.retrieval_mode,
        "reranker_mode": d.reranker_mode,
        "degraded": d.degraded,
        "top_rerank_score": final[0].rerank_score if final else None,
        "top_rrf_score": final[0].rrf_score if final else None,
        "final_sections": [
            {"source": c.record.source_id, "section": c.record.section_path, "score": c.score}
            for c in final[:5]
        ],
        "latency_ms": run.wall_ms,
        "stage_latency_ms": d.latency_ms,
    }


def aggregate(scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-system means over answerable queries, plus exclusion-rule violations over all."""
    answerable = [s for s in scored if s["answerable"]]
    systems: dict[str, Any] = {}
    for system in SYSTEMS:
        rows = [s["systems"][system] for s in answerable]
        metrics: dict[str, Any] = {}
        for key in (*[f"hit@{k}" for k in KS], *[f"recall@{k}" for k in KS], "mrr", "ndcg@5"):
            metrics[key] = mean([r[key] for r in rows])
        sect = [r["section_hit@5"] for r in rows if "section_hit@5" in r]
        metrics["section_hit@5"] = mean(sect)
        metrics["section_queries"] = len(sect)
        metrics["forbidden_violations_top5"] = sum(
            1 for s in scored if s["systems"][system]["forbidden_in_top5"]
        )
        systems[system] = metrics

    by_category: dict[str, Any] = {}
    for category in sorted({s["category"] for s in scored}):
        rows = [s for s in scored if s["category"] == category]
        ans = [r for r in rows if r["answerable"]]
        by_category[category] = {
            "queries": len(rows),
            "answerable": len(ans),
            **{
                f"{system}_hit@3": mean([r["systems"][system]["hit@3"] for r in ans])
                for system in SYSTEMS
            },
            "rrf_rerank_mrr": mean([r["systems"]["rrf_rerank"]["mrr"] for r in ans]),
        }

    latencies = [s["latency_ms"] for s in scored]
    answerable_scores = [
        s["top_rerank_score"] for s in answerable if s["top_rerank_score"] is not None
    ]
    unanswerable_scores = [
        s["top_rerank_score"]
        for s in scored
        if not s["answerable"] and s["top_rerank_score"] is not None
    ]
    return {
        "queries": len(scored),
        "answerable": len(answerable),
        "systems": systems,
        "by_category": by_category,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": max(latencies),
            "mean": mean(latencies),
        },
        "forbidden_anywhere_violations": sum(1 for s in scored if s["forbidden_anywhere"]),
        "non_real_reranker_queries": sum(
            1 for s in scored if s["reranker_mode"] != "cross_encoder"
        ),
        "degraded_queries": sum(1 for s in scored if s["degraded"]),
        "top_rerank_score": {
            "answerable": _spread(answerable_scores),
            "unanswerable": _spread(unanswerable_scores),
        },
        "failures_top5": [
            {
                "id": s["id"],
                "category": s["category"],
                "query": s["query"],
                "expected": s["expected_sources"],
                "got": s["systems"]["rrf_rerank"]["top_docs"][:5],
                "dense_got": s["systems"]["dense_only"]["top_docs"][:5],
                "bm25_got": s["systems"]["bm25_only"]["top_docs"][:5],
            }
            for s in answerable
            if s["systems"]["rrf_rerank"]["hit@5"] == 0.0
        ],
        "rerank_rank_changes": _rank_changes(answerable),
    }


def _spread(values: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "min": min(values) if values else None,
        "mean": mean(values),
        "max": max(values) if values else None,
    }


def _rank_changes(answerable: list[dict[str, Any]]) -> dict[str, int]:
    """How often did the cross-encoder move the first relevant source up/down vs plain RRF?"""
    from app.evaluation.metrics import reciprocal_rank as rr

    better = worse = same = 0
    for s in answerable:
        rel = set(s["expected_sources"])
        before = rr(s["systems"]["rrf"]["top_docs"], rel)
        after = rr(s["systems"]["rrf_rerank"]["top_docs"], rel)
        if after > before:
            better += 1
        elif after < before:
            worse += 1
        else:
            same += 1
    return {"improved": better, "worsened": worse, "unchanged": same}


# --- quality gates (documented thresholds; the dataset was fixed before the first run) --------
GATES = {
    "rrf_rerank hit@5 >= 0.90": ("rrf_rerank", "hit@5", 0.90),
    "rrf_rerank MRR >= 0.70": ("rrf_rerank", "mrr", 0.70),
}


def evaluate_gates(aggregated: dict[str, Any]) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    for name, (system, metric, threshold) in GATES.items():
        value = aggregated["systems"][system].get(metric)
        gates.append(
            {"gate": name, "value": value, "passed": value is not None and value >= threshold}
        )
    gates.append(
        {
            "gate": "no forbidden source retrieved at any stage (all queries)",
            "value": aggregated["forbidden_anywhere_violations"],
            "passed": aggregated["forbidden_anywhere_violations"] == 0,
        }
    )
    gates.append(
        {
            "gate": "real cross-encoder used for every query (no fallback)",
            "value": aggregated["non_real_reranker_queries"],
            "passed": aggregated["non_real_reranker_queries"] == 0,
        }
    )
    gates.append(
        {
            "gate": "no degraded retrieval on any query",
            "value": aggregated["degraded_queries"],
            "passed": aggregated["degraded_queries"] == 0,
        }
    )
    return gates


def settings_snapshot(settings: Settings) -> dict[str, Any]:
    return {
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "reranker_enabled": settings.reranker_enabled,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "dense_top_k": settings.retrieval_dense_top_k,
        "bm25_top_k": settings.retrieval_bm25_top_k,
        "rrf_k": settings.retrieval_rrf_k,
        "reranker_candidate_top_n": settings.reranker_candidate_top_n,
        "eval_final_top_k": EVAL_FINAL_TOP_K,
        "production_final_top_k": settings.retrieval_final_top_k,
        "eval_as_of": EVAL_AS_OF.isoformat(),
    }
