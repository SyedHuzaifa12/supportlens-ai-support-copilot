"""Ingestion of *customer-uploaded* documents (docs/18 C-2), run by the worker.

Reuses the Day 2 chunker, contextual text, embedding adapter and chunk layout, so uploaded chunks
are retrieved by exactly the same eligibility predicate and ranking as every other document.

States: ``pending`` (queued) -> ``processing`` (committed before the heavy work, so the UI shows
real progress) -> ``ingested`` or ``failed`` (with a sanitised error). The document row is
re-read under the same advisory lock the deletion path takes, so a document deleted while queued or
processing ends as a no-op and never gets chunks written after its deletion.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import delete, insert, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.enums import IngestionStatus
from app.core.hashing import sha256_text
from app.core.logging import get_logger
from app.db.models import DocumentChunk, KnowledgeDocument
from app.db.repositories.saas import UploadedDocumentRepository
from app.rag.chunking import CHUNKER_VERSION, ChunkingConfig, MarkdownChunker
from app.rag.embeddings import EmbeddingAdapter, validate_dimensions
from app.rag.ingestion.service import chunk_id_for, sanitise_error
from app.rag.text import contextual_text
from app.services.storage import ObjectStore

log = get_logger(__name__)

UploadOutcome = Literal["ingested", "unchanged", "missing", "failed"]


def document_lock(session: Session, document_id: uuid.UUID) -> None:
    """The same transaction-scoped lock key the seed ingestion service uses for this document."""
    session.execute(
        text("SELECT pg_advisory_xact_lock(:key)"),
        {"key": document_id.int & 0x7FFFFFFFFFFFFFFF},
    )


@dataclass(slots=True)
class UploadIngestionResult:
    outcome: UploadOutcome
    chunks: int = 0
    error: str | None = None


def decode_upload(data: bytes) -> str:
    return data.decode("utf-8-sig")


class UploadIngestionService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedder: EmbeddingAdapter,
        config: ChunkingConfig,
        store: ObjectStore,
    ) -> None:
        self._factory = session_factory
        self._embedder = embedder
        self._config = config
        self._store = store

    def ingest(self, tenant_id: uuid.UUID, document_id: uuid.UUID) -> UploadIngestionResult:
        with self._factory() as session, session.begin():
            document_lock(session, document_id)
            doc = UploadedDocumentRepository(session, tenant_id).get_for_update(document_id)
            if doc is None:
                return UploadIngestionResult("missing")
            if (
                doc.ingestion_status == IngestionStatus.INGESTED.value
                and doc.ingested_content_hash == doc.content_hash
            ):
                return UploadIngestionResult("unchanged", chunks=doc.chunk_count)
            doc.ingestion_status = IngestionStatus.PROCESSING.value
            doc.ingestion_error = None
        try:
            with self._factory() as session, session.begin():
                document_lock(session, document_id)
                doc = UploadedDocumentRepository(session, tenant_id).get_for_update(document_id)
                if doc is None:  # deleted while we were queued/processing
                    return UploadIngestionResult("missing")
                chunks = self._build(session, doc)
                log.info("upload_ingested", document_id=str(document_id), chunks=chunks)
                return UploadIngestionResult("ingested", chunks=chunks)
        except Exception as exc:
            error = sanitise_error(exc)
            log.error("upload_ingestion_failed", document_id=str(document_id), error=error)
            with self._factory() as session, session.begin():
                doc = UploadedDocumentRepository(session, tenant_id).get_for_update(document_id)
                if doc is not None:
                    doc.ingestion_status = IngestionStatus.FAILED.value
                    doc.ingestion_error = error
            return UploadIngestionResult("failed", error=error)

    def _build(self, session: Session, doc: KnowledgeDocument) -> int:
        assert doc.tenant_id is not None and doc.storage_key is not None  # noqa: S101
        body = decode_upload(self._store.get(session, doc.tenant_id, doc.id, doc.storage_key))
        if sha256_text(body) != doc.content_hash:
            raise ValueError("stored object does not match the registered content hash")
        identity = self._embedder.identity
        size, overlap = self._config.size_tokens, self._config.overlap_tokens
        signature = f"{CHUNKER_VERSION}|{size}|{overlap}|{identity.id}"
        drafts = MarkdownChunker(self._config, self._embedder.count_tokens).chunk(doc.title, body)
        if not drafts:
            raise ValueError("document produced no chunks (is it empty?)")
        texts = [contextual_text(doc.title, d.section_path, d.text) for d in drafts]
        vectors = self._embedder.embed_documents(texts)
        if identity.dimension is not None:
            validate_dimensions(vectors, identity.dimension)
        session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        rows: list[dict[str, Any]] = []
        for i, d in enumerate(drafts):
            content_hash = sha256_text(d.text)
            rows.append(
                {
                    "id": chunk_id_for(doc.id, d.index, content_hash),
                    "document_id": doc.id,
                    "tenant_id": doc.tenant_id,
                    "chunk_index": d.index,
                    "section_path": d.section_path,
                    "content": d.text,
                    "token_count": d.token_count,
                    "embedding": vectors[i],
                    "content_hash": content_hash,
                    "metadata": {
                        "source_id": doc.source_id,
                        "heading_level": d.heading_level,
                        "char_start": d.char_start,
                        "char_end": d.char_end,
                        "chunker_version": CHUNKER_VERSION,
                        "chunking_signature": signature,
                        "embedding_id": identity.id,
                        "embedding_model": identity.model,
                        "embedding_revision": identity.revision,
                        "embedding_dimension": len(vectors[i]),
                        "embedding_text_hash": sha256_text(texts[i]),
                        "uploaded": True,
                    },
                }
            )
        chunk_table: Any = DocumentChunk.__table__
        session.execute(insert(chunk_table), rows)
        doc.ingestion_status = IngestionStatus.INGESTED.value
        doc.ingested_content_hash = doc.content_hash
        doc.ingested_at = datetime.now(UTC)
        doc.chunk_count = len(rows)
        doc.ingestion_error = None
        return len(rows)
