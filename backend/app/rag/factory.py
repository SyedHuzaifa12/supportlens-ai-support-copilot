"""Wiring of the real (production) RAG components from :class:`Settings`.

Models are created lazily by the adapters themselves, so building the service is cheap and never
loads torch or touches the network; the first retrieval/ingestion call loads from the local cache.
"""

from __future__ import annotations

from app.core.config import Settings
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.pipeline import RetrievalService
from app.rag.reranker import CrossEncoderReranker


def build_retrieval_service(settings: Settings) -> RetrievalService:
    return RetrievalService(
        settings=settings,
        embedder=SentenceTransformerEmbedder(settings),
        reranker=CrossEncoderReranker(settings) if settings.reranker_enabled else None,
    )
