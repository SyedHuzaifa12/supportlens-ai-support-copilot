"""Dense (semantic) retrieval over pgvector.

* The query is embedded by the same adapter/model/revision that embedded the chunks, using the
  model's query-side encoding (BGE instruction prefix).
* Metric: **cosine distance** (``<=>``); the reported score is the cosine *similarity*
  ``1 - distance``. Vectors are L2-normalised at embedding time.
* Candidate selection happens in SQL through :func:`eligible_chunk_query`; ordering and LIMIT are
  applied to eligible chunks only. Search is exact (sequential scan) - no ANN index - which is
  correct and fast for the MVP corpus; an HNSW index would be added together with a benchmark.
* Only chunks embedded by the *currently configured* model identity (``name@revision``) are
  searched: mixing embedding spaces would silently produce garbage similarities. Eligible chunks
  from another model are counted and reported in diagnostics instead.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.db.models import DocumentChunk
from app.rag.eligibility import (
    CHUNK_COLUMN_COUNT,
    count_eligible_chunks,
    eligible_chunk_query,
    row_to_record,
)
from app.rag.embeddings import EmbeddingAdapter, validate_dimensions
from app.rag.query import PreparedQuery
from app.rag.types import Candidate


@dataclass(frozen=True, slots=True)
class DenseResult:
    candidates: list[Candidate]
    #: eligible chunks skipped because they were embedded by a different model identity
    incompatible_chunks: int
    embedding_model: str
    embedding_revision: str
    query_embedding_ms: float


class DenseRetriever:
    def __init__(self, embedder: EmbeddingAdapter) -> None:
        self._embedder = embedder

    def retrieve(
        self, session: Session, tenant_id: uuid.UUID, query: PreparedQuery, top_k: int
    ) -> DenseResult:
        identity = self._embedder.identity
        started = time.perf_counter()
        query_vector = self._embedder.embed_query(query.semantic_text)
        embed_ms = round((time.perf_counter() - started) * 1000, 2)
        if identity.dimension is not None:
            validate_dimensions([query_vector], identity.dimension)

        distance = DocumentChunk.embedding.cosine_distance(query_vector).label("distance")
        same_model = DocumentChunk.metadata_["embedding_id"].astext == identity.id
        stmt = (
            eligible_chunk_query(tenant_id, query.filters, distance)
            .where(same_model)
            .order_by(distance, DocumentChunk.id)  # chunk id: deterministic tie-break
            .limit(top_k)
        )
        rows = session.execute(stmt).all()
        candidates = [
            Candidate(
                record=row_to_record(row),
                score=1.0 - float(row[CHUNK_COLUMN_COUNT]),
                rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        ]
        incompatible = count_eligible_chunks(session, tenant_id, query.filters, ~same_model)
        return DenseResult(
            candidates=candidates,
            incompatible_chunks=incompatible,
            embedding_model=identity.model,
            embedding_revision=identity.revision,
            query_embedding_ms=embed_ms,
        )
