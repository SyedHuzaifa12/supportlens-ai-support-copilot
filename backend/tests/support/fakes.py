"""Deterministic fake adapters. FOR TESTS ONLY - never used by the application or evaluation.

These let unit/integration tests exercise the real ingestion, SQL eligibility, pgvector search,
BM25, RRF, reranker-stage and context code with no model download. Results produced with them
are *not* retrieval-quality results and must never be reported as such.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from app.rag.embeddings import EmbeddingError
from app.rag.models import ModelIdentity, ModelUnavailableError
from app.rag.tokenization import tokenize

DIM = 384


class FakeEmbedder:
    """Signed feature-hashing bag-of-words, L2 normalised: texts sharing words are close.

    Not semantic - but similarity is meaningful enough for deterministic ranking tests.
    ``calls`` counts embedding requests so tests can assert "no unnecessary embedding work".
    """

    def __init__(self, dimension: int = DIM, revision: str = "test-rev-1") -> None:
        self._identity = ModelIdentity("fake-hash-embedder", revision, dimension)
        self.dimension = dimension
        self.document_texts_embedded = 0
        self.query_calls = 0

    @property
    def identity(self) -> ModelIdentity:
        return self._identity

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            vec[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_texts_embedded += len(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vector(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class WrongDimensionEmbedder(FakeEmbedder):
    """Claims 384 dimensions but returns 383 - must be rejected before persistence."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v[:-1] for v in super().embed_documents(texts)]


class UnavailableEmbedder(FakeEmbedder):
    """Simulates a missing model: every embedding call fails like an un-prefetched cache."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise ModelUnavailableError("embedding model not cached (test double)")

    def embed_query(self, text: str) -> list[float]:
        raise ModelUnavailableError("embedding model not cached (test double)")


class BrokenEmbedder(FakeEmbedder):
    """Raises an EmbeddingError at inference time."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("inference blew up (test double)")


class FakeReranker:
    """Scores a passage by how many distinct query tokens it contains (deterministic)."""

    identity = ModelIdentity("fake-reranker", "test-rev-1")

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(p)))) for p in passages]


class FailingReranker:
    identity = ModelIdentity("failing-reranker", "test-rev-1")

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        raise RuntimeError("cross-encoder inference failed (test double)")


class MalformedReranker:
    identity = ModelIdentity("malformed-reranker", "test-rev-1")

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float("nan")] * len(passages)


class ScriptedReranker:
    """Returns pre-set scores in candidate order (for exact ordering assertions)."""

    identity = ModelIdentity("scripted-reranker", "test-rev-1")

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return self._scores[: len(passages)]
