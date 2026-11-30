"""The retrieval pipeline: orchestration of independent stages. No LangGraph, no LLM.

    prepare query -> dense (pgvector) ┐
                                      ├-> RRF -> cross-encoder rerank -> evidence + citations
                     BM25 (rank_bm25) ┘

Each stage lives in its own module and is independently testable; this class only sequences them,
times them and records diagnostics. The ``tenant_id`` argument is the *only* source of tenancy -
it must come from the server-resolved ``RequestContext`` (or backend-injected workflow state),
never from an LLM or from anything derived from the query text.

Degradation (always recorded in ``diagnostics.degraded``, never silent):
* embedder unavailable/failing -> lexical-only retrieval (``retrieval_mode='lexical_only'``);
* reranker disabled/unavailable/failing -> RRF ordering, labelled ``score_kind='rrf'``.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.rag.bm25_retriever import Bm25Retriever
from app.rag.context import build_context
from app.rag.dense_retriever import DenseRetriever
from app.rag.embeddings import EmbeddingAdapter, EmbeddingError
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.models import ModelUnavailableError
from app.rag.query import PreparedQuery, QueryPreparer
from app.rag.reranker import RerankerAdapter, RerankerStage
from app.rag.types import Candidate, EvidenceContext, FusedCandidate, RankedChunk

log = get_logger(__name__)


def _candidate_summary(c: Candidate) -> dict[str, Any]:
    return {
        "rank": c.rank,
        "score": round(c.score, 6),
        "chunk_id": str(c.record.chunk_id),
        "source_id": c.record.source_id,
        "section_path": c.record.section_path,
    }


@dataclass(frozen=True, slots=True)
class RetrievalDiagnostics:
    query_id: str
    tenant_id: str
    retrieval_mode: str  # hybrid | lexical_only | dense_only | none
    embedding_model: str | None
    embedding_revision: str | None
    dense_candidate_count: int
    bm25_candidate_count: int
    bm25_eligible_chunks: int
    bm25_index_cache_hit: bool
    incompatible_embedding_chunks: int
    fused_candidate_count: int
    reranker_mode: str  # cross_encoder | disabled | fallback_rrf
    reranker_model: str | None
    reranker_revision: str | None
    reranker_candidates_scored: int
    degraded: list[str]
    latency_ms: dict[str, float]
    dense: list[dict[str, Any]] = field(default_factory=list)
    bm25: list[dict[str, Any]] = field(default_factory=list)
    fused: list[dict[str, Any]] = field(default_factory=list)
    final: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query_id: str
    prepared: PreparedQuery
    ranked: list[RankedChunk]
    evidence: EvidenceContext
    dense: list[Candidate]
    bm25: list[Candidate]
    fused: list[FusedCandidate]
    diagnostics: RetrievalDiagnostics


class RetrievalService:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: EmbeddingAdapter,
        reranker: RerankerAdapter | None,
        bm25: Bm25Retriever | None = None,
        preparer: QueryPreparer | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._dense = DenseRetriever(embedder)
        self._bm25 = bm25 or Bm25Retriever()
        self._preparer = preparer or QueryPreparer()
        self._rerank = RerankerStage(
            reranker,
            enabled=settings.reranker_enabled,
            candidate_top_n=settings.reranker_candidate_top_n,
        )

    @property
    def embedder(self) -> EmbeddingAdapter:
        return self._embedder

    def retrieve(
        self,
        session: Session,
        tenant_id: uuid.UUID,
        query: str,
        *,
        integration_key: str | None = None,
        product_version: str | None = None,
        document_types: list[str] | None = None,
        as_of: datetime | None = None,
        final_top_k: int | None = None,
        query_id: str | None = None,
    ) -> RetrievalResult:
        if not isinstance(tenant_id, uuid.UUID):
            raise TypeError("tenant_id must be a uuid.UUID resolved by the server")
        s = self._settings
        started = time.perf_counter()
        qid = query_id or uuid.uuid4().hex
        degraded: list[str] = []
        timings: dict[str, float] = {}

        def lap(name: str, since: float) -> None:
            timings[name] = round((time.perf_counter() - since) * 1000, 2)

        t = time.perf_counter()
        prepared = self._preparer.prepare(
            query,
            integration_key=integration_key,
            product_version=product_version,
            document_types=document_types,
            as_of=as_of,
        )
        lap("prepare", t)

        # --- dense (degrades to lexical-only if the embedder is unavailable) ---------------
        dense: list[Candidate] = []
        emb_model = emb_revision = None
        incompatible = 0
        t = time.perf_counter()
        try:
            dres = self._dense.retrieve(session, tenant_id, prepared, s.retrieval_dense_top_k)
            dense, incompatible = dres.candidates, dres.incompatible_chunks
            emb_model, emb_revision = dres.embedding_model, dres.embedding_revision
            timings["query_embedding"] = dres.query_embedding_ms
            if incompatible:
                degraded.append(f"dense_skipped_{incompatible}_chunks_from_other_embedding_model")
        except (EmbeddingError, ModelUnavailableError) as exc:
            reason = f"{type(exc).__name__}: {exc}"[:300]
            degraded.append(f"dense_unavailable: {reason}")
            log.warning("dense_retrieval_unavailable", query_id=qid, reason=reason)
        lap("dense", t)

        # --- BM25 ---------------------------------------------------------------------------
        t = time.perf_counter()
        bres = self._bm25.retrieve(session, tenant_id, prepared, s.retrieval_bm25_top_k)
        lap("bm25", t)

        # --- fusion -------------------------------------------------------------------------
        t = time.perf_counter()
        fused = reciprocal_rank_fusion(dense, bres.candidates, k=s.retrieval_rrf_k)
        lap("rrf", t)

        # --- rerank -------------------------------------------------------------------------
        top_k = final_top_k or s.retrieval_final_top_k
        t = time.perf_counter()
        ranked, rinfo = self._rerank.rerank(prepared.semantic_text, fused, top_k)
        lap("rerank", t)
        if rinfo.mode != "cross_encoder":
            degraded.append(f"reranker_{rinfo.mode}: {rinfo.reason}")

        # --- evidence + citations -----------------------------------------------------------
        t = time.perf_counter()
        evidence = build_context(ranked, s.context_token_budget, self._safe_token_counter)
        lap("context", t)
        timings["total"] = round((time.perf_counter() - started) * 1000, 2)

        if dense and bres.candidates:
            mode = "hybrid"
        elif bres.candidates:
            mode = "lexical_only"
        elif dense:
            mode = "dense_only"
        else:
            mode = "none"

        diagnostics = RetrievalDiagnostics(
            query_id=qid,
            tenant_id=str(tenant_id),
            retrieval_mode=mode,
            embedding_model=emb_model,
            embedding_revision=emb_revision,
            dense_candidate_count=len(dense),
            bm25_candidate_count=len(bres.candidates),
            bm25_eligible_chunks=bres.eligible_chunks,
            bm25_index_cache_hit=bres.index_cache_hit,
            incompatible_embedding_chunks=incompatible,
            fused_candidate_count=len(fused),
            reranker_mode=rinfo.mode,
            reranker_model=rinfo.model,
            reranker_revision=rinfo.revision,
            reranker_candidates_scored=rinfo.candidates_scored,
            degraded=degraded,
            latency_ms=timings,
            dense=[_candidate_summary(c) for c in dense],
            bm25=[_candidate_summary(c) for c in bres.candidates],
            fused=[
                {
                    "fused_rank": f.fused_rank,
                    "rrf_score": round(f.rrf_score, 8),
                    "dense_rank": f.dense_rank,
                    "bm25_rank": f.bm25_rank,
                    "chunk_id": str(f.record.chunk_id),
                    "source_id": f.record.source_id,
                }
                for f in fused
            ],
            final=[
                {
                    "final_rank": r.final_rank,
                    "score": round(r.score, 6),
                    "score_kind": r.score_kind,
                    "rerank_score": None if r.rerank_score is None else round(r.rerank_score, 6),
                    "rrf_score": round(r.rrf_score, 8),
                    "dense_rank": r.dense_rank,
                    "bm25_rank": r.bm25_rank,
                    "chunk_id": str(r.record.chunk_id),
                    "source_id": r.record.source_id,
                    "section_path": r.record.section_path,
                }
                for r in ranked
            ],
        )
        # Log a summary only: no query text (may contain customer data), no chunk content.
        log.info(
            "retrieval_complete",
            query_id=qid,
            tenant_id=str(tenant_id),
            query_chars=len(prepared.semantic_text),
            retrieval_mode=mode,
            dense=len(dense),
            bm25=len(bres.candidates),
            fused=len(fused),
            reranker_mode=rinfo.mode,
            final=[r.record.source_id for r in ranked],
            degraded=degraded,
            latency_ms=timings["total"],
        )
        return RetrievalResult(
            query_id=qid,
            prepared=prepared,
            ranked=ranked,
            evidence=evidence,
            dense=dense,
            bm25=bres.candidates,
            fused=fused,
            diagnostics=diagnostics,
        )

    def _safe_token_counter(self, text: str) -> int:
        """Tokens via the embedding tokenizer; a coarse estimate if the model is unavailable."""
        try:
            return self._embedder.count_tokens(text)
        except Exception:
            return max(1, int(len(text.split()) * 1.3))
