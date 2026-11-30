"""Cross-encoder reranking with an explicit, honest fallback.

Three outcomes, always reported in :class:`RerankInfo` and never conflated:

* ``cross_encoder`` - the model scored the candidates (``score_kind == "cross_encoder"``).
* ``disabled``      - ``RERANKER_ENABLED=false``; RRF order is used.
* ``fallback_rrf``  - the model could not initialise or failed at inference; RRF order is used and
                      ``reason`` says why.

Fallback results carry ``score_kind == "rrf"`` so downstream code and reports can never mistake
them for cross-encoder output.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.core.config import Settings
from app.core.logging import get_logger
from app.rag.models import (
    ModelIdentity,
    ModelSpec,
    ModelUnavailableError,
    hf_cache_dir,
    resolve_local_snapshot,
)
from app.rag.text import contextual_text
from app.rag.types import FusedCandidate, RankedChunk

log = get_logger(__name__)

RerankMode = Literal["cross_encoder", "disabled", "fallback_rrf"]


class RerankerAdapter(Protocol):
    @property
    def identity(self) -> ModelIdentity: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """``cross-encoder/ms-marco-MiniLM-L-6-v2`` (default) on CPU.

    Scores are the model's raw logits (identity activation): a sigmoid would saturate near 1.0
    for strong matches and create ties that destroy the ordering we are paying to compute.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._spec = ModelSpec.reranker(settings)
        self._lock = threading.Lock()
        self._model: Any = None
        self._activation: Any = None
        self._revision: str | None = None

    @property
    def identity(self) -> ModelIdentity:
        if self._revision is None:
            self._revision = resolve_local_snapshot(self._spec, hf_cache_dir(self._settings)).name
        return ModelIdentity(model=self._spec.repo_id, revision=self._revision)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            path = resolve_local_snapshot(self._spec, hf_cache_dir(self._settings))
            try:
                import torch
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(str(path), device="cpu", max_length=512)
                self._activation = torch.nn.Identity()
            except Exception as exc:
                raise ModelUnavailableError(
                    f"reranker model failed to initialise: {type(exc).__name__}: {exc}"[:500]
                ) from exc
            self._revision = path.name
            log.info("reranker_model_loaded", model=self._spec.repo_id, revision=path.name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        self._ensure_loaded()
        pairs = [(query, p) for p in passages]
        raw = self._model.predict(
            pairs, batch_size=16, show_progress_bar=False, activation_fn=self._activation
        )
        return [float(x) for x in raw]


@dataclass(frozen=True, slots=True)
class RerankInfo:
    mode: RerankMode
    reason: str | None
    model: str | None
    revision: str | None
    candidates_scored: int
    latency_ms: float


class RerankerStage:
    def __init__(
        self,
        adapter: RerankerAdapter | None,
        *,
        enabled: bool,
        candidate_top_n: int,
    ) -> None:
        self._adapter = adapter
        self._enabled = enabled
        self._top_n = candidate_top_n

    def rerank(
        self, query: str, fused: Sequence[FusedCandidate], top_k: int
    ) -> tuple[list[RankedChunk], RerankInfo]:
        started = time.perf_counter()
        top_k = min(top_k, len(fused))
        if not fused:
            return [], RerankInfo(
                "disabled" if not self._enabled else "cross_encoder", None, None, None, 0, 0.0
            )

        if not self._enabled or self._adapter is None:
            reason = "RERANKER_ENABLED=false" if not self._enabled else "no reranker configured"
            return self._fallback(fused, top_k, "disabled", reason, started)

        candidates = list(fused[: self._top_n])
        try:
            scores = self._adapter.score(
                query,
                [
                    contextual_text(
                        c.record.document_title, c.record.section_path, c.record.content
                    )
                    for c in candidates
                ],
            )
            if len(scores) != len(candidates) or any(not math.isfinite(s) for s in scores):
                raise ValueError("reranker returned a malformed score list")
            identity = self._adapter.identity
        except Exception as exc:  # any model/runtime failure must degrade, never break retrieval
            reason = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("reranker_fallback_to_rrf", reason=reason)
            return self._fallback(fused, top_k, "fallback_rrf", reason, started)

        # Highest score first; RRF rank breaks ties so ordering is fully deterministic.
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].fused_rank))
        ranked = [
            _ranked(candidates[i], rank, scores[i], "cross_encoder", scores[i])
            for rank, i in enumerate(order[:top_k], start=1)
        ]
        info = RerankInfo(
            "cross_encoder",
            None,
            identity.model,
            identity.revision,
            len(candidates),
            round((time.perf_counter() - started) * 1000, 2),
        )
        return ranked, info

    def _fallback(
        self,
        fused: Sequence[FusedCandidate],
        top_k: int,
        mode: RerankMode,
        reason: str,
        started: float,
    ) -> tuple[list[RankedChunk], RerankInfo]:
        ranked = [
            _ranked(c, rank, c.rrf_score, "rrf", None)
            for rank, c in enumerate(fused[:top_k], start=1)
        ]
        info = RerankInfo(
            mode, reason, None, None, 0, round((time.perf_counter() - started) * 1000, 2)
        )
        return ranked, info


def _ranked(
    c: FusedCandidate,
    final_rank: int,
    score: float,
    kind: Literal["cross_encoder", "rrf"],
    rerank_score: float | None,
) -> RankedChunk:
    return RankedChunk(
        record=c.record,
        final_rank=final_rank,
        score=score,
        score_kind=kind,
        rrf_score=c.rrf_score,
        fused_rank=c.fused_rank,
        dense_rank=c.dense_rank,
        dense_score=c.dense_score,
        bm25_rank=c.bm25_rank,
        bm25_score=c.bm25_score,
        rerank_score=rerank_score,
    )
