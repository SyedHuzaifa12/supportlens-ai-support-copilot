"""Helpers shared by RAG integration/security tests (fake adapters only)."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.rag.bm25_retriever import Bm25Retriever
from app.rag.chunking import ChunkingConfig
from app.rag.embeddings import EmbeddingAdapter
from app.rag.ingestion import DocumentIngestionService, IngestionReport
from app.rag.pipeline import RetrievalService
from app.rag.reranker import RerankerAdapter
from app.seed.loader import DEFAULT_SEED_DIR, seed_all
from tests.conftest import make_settings
from tests.support.fakes import FakeEmbedder, FakeReranker

#: The "now" of the synthetic dataset (tickets were created on 2026-11-17).
AS_OF = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
DOCS_DIR = DEFAULT_SEED_DIR / "documents"


def chunking_config(settings: Settings | None = None) -> ChunkingConfig:
    s = settings or make_settings("postgresql+psycopg://u:p@h/d")
    return ChunkingConfig(s.chunk_size_tokens, s.chunk_overlap_tokens)


def ingestion_service(
    engine: Engine, embedder: EmbeddingAdapter, config: ChunkingConfig | None = None
) -> DocumentIngestionService:
    factory = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    return DocumentIngestionService(factory, embedder, config or chunking_config())


def ingest_all(
    url: str,
    embedder: EmbeddingAdapter | None = None,
    directory: Path = DOCS_DIR,
    force: bool = False,
) -> IngestionReport:
    engine = create_engine(url)
    try:
        return ingestion_service(engine, embedder or FakeEmbedder()).ingest_directory(
            directory, force=force
        )
    finally:
        engine.dispose()


def seed_and_ingest(url: str, embedder: EmbeddingAdapter | None = None) -> IngestionReport:
    engine = create_engine(url)
    try:
        with Session(engine) as session, session.begin():
            seed_all(session)
    finally:
        engine.dispose()
    return ingest_all(url, embedder)


def seed_copy(tmp_path: Path) -> Path:
    """A private, editable copy of the seed data directory."""
    dest = tmp_path / "seed"
    shutil.copytree(DEFAULT_SEED_DIR, dest)
    return dest


def write_doc(
    directory: Path,
    source_id: str,
    body: str,
    *,
    title: str | None = None,
    document_type: str = "runbook",
    visibility: str = "global",
    tenant: str | None = None,
    integration_key: str | None = "crm_sync",
    product_version: str | None = None,
    effective_from: str | None = None,
    effective_to: str | None = None,
    status: str = "active",
    suffix: str = ".md",
) -> Path:
    def q(v: str | None) -> str:
        return "null" if v is None else f'"{v}"'

    front = (
        f"source_id: {source_id}\ntitle: {title or source_id}\ndocument_type: {document_type}\n"
        f"visibility: {visibility}\n"
        + (f"tenant: {tenant}\n" if tenant else "")
        + f"integration_key: {q(integration_key)}\nproduct_version: {q(product_version)}\n"
        f"effective_from: {q(effective_from)}\neffective_to: {q(effective_to)}\nstatus: {status}\n"
    )
    path = directory / f"{source_id}{suffix}"
    path.write_text(f"---\n{front}---\n{body}\n", encoding="utf-8")
    return path


def make_service(
    url: str,
    embedder: EmbeddingAdapter | None = None,
    reranker: RerankerAdapter | None | bool = True,
    **settings_overrides: object,
) -> RetrievalService:
    """Build a RetrievalService. ``reranker=True`` -> FakeReranker, ``None``/``False`` -> none."""
    settings = make_settings(url, **settings_overrides)
    adapter = FakeReranker() if reranker is True else (reranker or None)
    return RetrievalService(
        settings=settings,
        embedder=embedder or FakeEmbedder(),
        reranker=adapter,  # type: ignore[arg-type]
        bm25=Bm25Retriever(),
    )


@contextmanager
def session_for(url: str) -> Iterator[Session]:
    engine = create_engine(url)
    try:
        with Session(engine, expire_on_commit=False) as session:
            yield session
    finally:
        engine.dispose()


Factory = Callable[[], str]
