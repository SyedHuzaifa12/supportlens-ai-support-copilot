"""Embedding adapter: a small protocol plus the real sentence-transformers implementation.

The real model is loaded lazily, exactly once per process, behind a lock - importing this module
or starting the API never loads torch, and non-RAG endpoints keep working when the models are
absent. Every vector is validated against the configured dimension before it is persisted or
used in a query, so a model/schema mismatch fails loudly instead of corrupting the index.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, Protocol

from app.core.config import Settings
from app.core.logging import get_logger
from app.rag.models import (
    ModelIdentity,
    ModelSpec,
    ModelUnavailableError,
    hf_cache_dir,
    resolve_local_snapshot,
)
from app.rag.types import RagError

log = get_logger(__name__)


class EmbeddingError(RagError):
    """Embedding generation failed (model missing, runtime error, bad output)."""


class EmbeddingDimensionError(EmbeddingError):
    """The model produced vectors whose width does not match the configured/schema dimension."""


def validate_dimensions(vectors: Sequence[Sequence[float]], expected: int) -> None:
    """Raise :class:`EmbeddingDimensionError` unless each vector has exactly ``expected`` floats."""
    for i, vec in enumerate(vectors):
        if len(vec) != expected:
            raise EmbeddingDimensionError(
                f"embedding {i} has dimension {len(vec)}, expected {expected}"
            )


class EmbeddingAdapter(Protocol):
    """What the pipeline needs from an embedding model."""

    @property
    def identity(self) -> ModelIdentity: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def count_tokens(self, text: str) -> int: ...


class SentenceTransformerEmbedder:
    """``BAAI/bge-small-en-v1.5`` (default) on CPU via sentence-transformers.

    * Documents are encoded as-is; queries get the BGE retrieval instruction prefix
      (``EMBEDDING_QUERY_PREFIX``), as the model was trained.
    * Vectors are L2-normalised, so cosine distance and dot product agree.
    * Token counts come from the model's own tokenizer (``add_special_tokens=False``).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._spec = ModelSpec.embedding(settings)
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._revision: str | None = None

    # -- identity (cheap: resolves the cached snapshot path, does not load torch) ------------
    @property
    def identity(self) -> ModelIdentity:
        if self._revision is None:
            path = resolve_local_snapshot(self._spec, hf_cache_dir(self._settings))
            self._revision = path.name
        return ModelIdentity(
            model=self._spec.repo_id,
            revision=self._revision,
            dimension=self._settings.embedding_dimensions,
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            path = resolve_local_snapshot(self._spec, hf_cache_dir(self._settings))
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(str(path), device="cpu")
                dim_getter = (
                    getattr(model, "get_embedding_dimension", None)
                    or model.get_sentence_embedding_dimension
                )
                dim = dim_getter()
            except ModelUnavailableError:
                raise
            except Exception as exc:
                raise ModelUnavailableError(
                    f"embedding model failed to initialise: {type(exc).__name__}: {exc}"[:500]
                ) from exc
            if dim != self._settings.embedding_dimensions:
                raise EmbeddingDimensionError(
                    f"model {self._spec.repo_id} outputs {dim} dimensions but "
                    f"EMBEDDING_DIMENSIONS={self._settings.embedding_dimensions} "
                    "(and the database column is vector(384))"
                )
            tokenizer = model.tokenizer
            tokenizer.model_max_length = 10**9  # we count tokens; we do not truncate here
            self._model, self._tokenizer, self._revision = model, tokenizer, path.name
            log.info(
                "embedding_model_loaded",
                model=self._spec.repo_id,
                revision=path.name,
                dimension=dim,
            )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        self._ensure_loaded()
        try:
            arr = self._model.encode(
                texts,
                batch_size=self._settings.embedding_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"embedding failed: {type(exc).__name__}: {exc}"[:500]) from exc
        vectors: list[list[float]] = [[float(x) for x in row] for row in arr]
        validate_dimensions(vectors, self._settings.embedding_dimensions)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(list(texts)) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self._settings.embedding_query_prefix + text])[0]

    def count_tokens(self, text: str) -> int:
        self._ensure_loaded()
        return len(self._tokenizer.encode(text, add_special_tokens=False))
