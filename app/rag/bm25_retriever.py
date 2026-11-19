"""Genuine BM25 lexical retrieval (``rank_bm25``), built over *eligible* chunks only.

This is BM25 - **not** PostgreSQL ``ts_rank`` / full-text search, which is a different ranking
function and is not used anywhere in this project.

How it works
------------
1. Eligible chunks are loaded from PostgreSQL through :func:`eligible_chunk_query` - the same
   tenant/global, status, ingestion-freshness, date, integration and version rules the dense
   retriever uses. Eligibility is applied **before** any scoring.
2. The BM25 statistics (IDF, average document length) are computed over that eligible set only.
   Computing them over the whole corpus would let documents the caller may not see influence
   scores - a small but real information leak - so the index is built per eligible corpus.
3. Each chunk is indexed as its *contextualised* text (heading path + content), tokenised by the
   deterministic :mod:`app.rag.tokenization` tokenizer.
4. ``BM25Okapi`` with ``k1=1.5, b=0.75`` (rank_bm25 defaults) scores the prepared lexical query.
   The IDF uses the non-negative Robertson-Sparck Jones variant
   ``ln(1 + (N - n + 0.5) / (n + 0.5))`` (as in Lucene/Elasticsearch). rank_bm25's stock IDF goes
   negative for terms in more than half the documents, which on a small, tightly filtered corpus
   makes a matching term *lower* a score or even zero out every result.
5. Only chunks that match at least one query term (score > 0) are returned.

Freshness / rebuild: the index is rebuilt whenever the eligible corpus changes. A cache keyed by a
fingerprint of ``(chunk id, content hash, title, section path)`` of the eligible set reuses a
built index when nothing changed, and is invalidated automatically by ingestion or document
updates. Per-chunk tokenisation is cached by the same key.

Scale: this in-memory approach is appropriate for the synthetic MVP corpus (tens of chunks per
tenant). It is not meant for an unbounded corpus; a dedicated search engine would replace it.
"""

from __future__ import annotations

import hashlib
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.rag.eligibility import eligible_chunk_query, row_to_record
from app.rag.query import PreparedQuery
from app.rag.text import contextual_text
from app.rag.tokenization import tokenize
from app.rag.types import Candidate, ChunkRecord

_INDEX_CACHE_SIZE = 32
_TOKEN_CACHE_SIZE = 4096


class LuceneIdfBM25(BM25Okapi):
    """``BM25Okapi`` with a non-negative IDF (see module docstring)."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


@dataclass(frozen=True, slots=True)
class Bm25Index:
    records: list[ChunkRecord]
    bm25: LuceneIdfBM25

    def search(self, query_tokens: list[str], top_k: int) -> list[Candidate]:
        if not query_tokens or not self.records:
            return []
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            ((float(s), r) for s, r in zip(scores, self.records, strict=True) if s > 0),
            key=lambda item: (-item[0], str(item[1].chunk_id)),  # deterministic tie-break
        )
        return [
            Candidate(record=rec, score=score, rank=rank)
            for rank, (score, rec) in enumerate(ranked[:top_k], start=1)
        ]


@dataclass(frozen=True, slots=True)
class Bm25Result:
    candidates: list[Candidate]
    eligible_chunks: int
    index_cache_hit: bool
    query_tokens: list[str]


def build_index(
    records: list[ChunkRecord], token_cache: dict[str, list[str]] | None = None
) -> Bm25Index:
    """Build a BM25 index over ``records`` (must be non-empty)."""
    corpus: list[list[str]] = []
    for rec in records:
        key = _chunk_key(rec)
        tokens = token_cache.get(key) if token_cache is not None else None
        if tokens is None:
            tokens = tokenize(contextual_text(rec.document_title, rec.section_path, rec.content))
            if token_cache is not None:
                token_cache[key] = tokens
        corpus.append(tokens)
    return Bm25Index(records=records, bm25=LuceneIdfBM25(corpus))


def _chunk_key(rec: ChunkRecord) -> str:
    return f"{rec.chunk_id}|{rec.content_hash}|{rec.document_title}|{rec.section_path}"


class Bm25Retriever:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._indexes: OrderedDict[str, Bm25Index] = OrderedDict()
        self._tokens: dict[str, list[str]] = {}

    def retrieve(
        self, session: Session, tenant_id: uuid.UUID, query: PreparedQuery, top_k: int
    ) -> Bm25Result:
        rows = session.execute(eligible_chunk_query(tenant_id, query.filters)).all()
        # stable corpus order -> stable fingerprint and deterministic tie behaviour
        records = sorted((row_to_record(r) for r in rows), key=lambda r: str(r.chunk_id))
        query_tokens = tokenize(query.lexical_text)
        if not records:
            return Bm25Result([], 0, False, query_tokens)

        fingerprint = hashlib.sha256(
            "\n".join(_chunk_key(r) for r in records).encode("utf-8")
        ).hexdigest()
        with self._lock:
            index = self._indexes.get(fingerprint)
            hit = index is not None
            if index is None:
                if len(self._tokens) > _TOKEN_CACHE_SIZE:
                    self._tokens.clear()
                index = build_index(records, self._tokens)
                self._indexes[fingerprint] = index
                while len(self._indexes) > _INDEX_CACHE_SIZE:
                    self._indexes.popitem(last=False)
            else:
                self._indexes.move_to_end(fingerprint)
        return Bm25Result(index.search(query_tokens, top_k), len(records), hit, query_tokens)
