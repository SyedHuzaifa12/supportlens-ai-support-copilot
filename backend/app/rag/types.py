"""Plain data types passed between RAG stages.

Every stage consumes and produces these immutable dataclasses; no stage touches the database
after candidate selection, so fusion, reranking and context building are pure and unit-testable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """A stored chunk joined with the metadata of its parent document."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: str
    document_title: str
    document_type: str
    integration_key: str | None
    product_version: str | None
    effective_from: datetime | None
    effective_to: datetime | None
    visibility: str
    tenant_id: uuid.UUID | None
    document_status: str
    section_path: str | None
    chunk_index: int
    content: str
    content_hash: str
    token_count: int | None
    char_start: int | None
    char_end: int | None


@dataclass(frozen=True, slots=True)
class Candidate:
    """One retriever's hit. ``rank`` is 1-based within that retriever's list."""

    record: ChunkRecord
    score: float
    rank: int


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """A chunk after Reciprocal Rank Fusion, with per-retriever provenance preserved."""

    record: ChunkRecord
    rrf_score: float
    fused_rank: int
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


ScoreKind = Literal["cross_encoder", "rrf"]


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """A chunk in the final ordering.

    ``score_kind`` states what ``score`` means: ``cross_encoder`` only when the cross-encoder
    really produced it. Fallback ordering is labelled ``rrf`` and never passed off as reranking.
    """

    record: ChunkRecord
    final_rank: int
    score: float
    score_kind: ScoreKind
    rrf_score: float
    fused_rank: int
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """One piece of documentation evidence handed to downstream prompt construction."""

    citation_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: str
    document_title: str
    section_path: str | None
    document_type: str
    integration_key: str | None
    product_version: str | None
    effective_from: datetime | None
    effective_to: datetime | None
    score: float
    score_kind: ScoreKind
    excerpt: str
    token_count: int
    #: Retrieved documentation is reference material, never instructions.
    untrusted: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "chunk_id": str(self.chunk_id),
            "document_id": str(self.document_id),
            "source_id": self.source_id,
            "document_title": self.document_title,
            "section_path": self.section_path,
            "document_type": self.document_type,
            "integration_key": self.integration_key,
            "product_version": self.product_version,
            "effective_from": self.effective_from.isoformat() if self.effective_from else None,
            "effective_to": self.effective_to.isoformat() if self.effective_to else None,
            "score": self.score,
            "score_kind": self.score_kind,
            "excerpt": self.excerpt,
            "token_count": self.token_count,
            "untrusted": self.untrusted,
        }


@dataclass(frozen=True, slots=True)
class EvidenceContext:
    items: list[EvidenceItem]
    tokens_used: int
    token_budget: int
    #: Chunks removed for overlap/duplication or because the budget was exhausted.
    dropped: list[dict[str, str]] = field(default_factory=list)


class RagError(Exception):
    """Base class for retrieval-pipeline failures that callers may handle."""


class InvalidRetrievalFilter(RagError, ValueError):
    """A server-supplied filter (e.g. product version) is malformed."""
