"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

    RRF_score(d) = sum over retrievers i of  1 / (k + rank_i(d))        (rank is 1-based)

Pure and deterministic: no I/O, no randomness. Candidates are de-duplicated by stable chunk ID;
a chunk found by only one retriever simply contributes one term. Per-retriever ranks and original
scores are preserved on the result for diagnostics.

Ordering: higher RRF score first; ties are broken by the better (lower) of the two retriever
ranks, then dense-before-BM25, then chunk ID - so the output is a total, reproducible order.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from app.rag.types import Candidate, ChunkRecord, FusedCandidate

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    dense: Sequence[Candidate],
    bm25: Sequence[Candidate],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[FusedCandidate]:
    if k < 1:
        raise ValueError("RRF k must be >= 1")

    # position in the list defines the rank; a repeated chunk keeps only its best position
    dense_pos = _positions(dense)
    bm25_pos = _positions(bm25)
    records: dict[uuid.UUID, ChunkRecord] = {}
    for cand in [*dense, *bm25]:
        records.setdefault(cand.record.chunk_id, cand.record)

    scored: list[tuple[float, int, int, str, uuid.UUID]] = []
    for chunk_id in records:
        d, b = dense_pos.get(chunk_id), bm25_pos.get(chunk_id)
        score = (1.0 / (k + d[0]) if d else 0.0) + (1.0 / (k + b[0]) if b else 0.0)
        best_rank = min(r[0] for r in (d, b) if r)
        # dense-before-BM25 on exact ties: 0 if present in dense, else 1
        scored.append((-score, best_rank, 0 if d else 1, str(chunk_id), chunk_id))
    scored.sort()

    fused: list[FusedCandidate] = []
    for fused_rank, (neg_score, _best, _src, _key, chunk_id) in enumerate(scored, start=1):
        d, b = dense_pos.get(chunk_id), bm25_pos.get(chunk_id)
        fused.append(
            FusedCandidate(
                record=records[chunk_id],
                rrf_score=-neg_score,
                fused_rank=fused_rank,
                dense_rank=d[0] if d else None,
                dense_score=d[1] if d else None,
                bm25_rank=b[0] if b else None,
                bm25_score=b[1] if b else None,
            )
        )
    return fused


def _positions(candidates: Sequence[Candidate]) -> dict[uuid.UUID, tuple[int, float]]:
    """chunk_id -> (1-based rank by list position, original score); first occurrence wins."""
    out: dict[uuid.UUID, tuple[int, float]] = {}
    for position, cand in enumerate(candidates, start=1):
        out.setdefault(cand.record.chunk_id, (position, cand.score))
    return out
