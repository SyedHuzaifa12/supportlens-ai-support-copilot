"""Document ingestion: parse -> chunk -> embed -> persist, safely and idempotently.

Guarantees
----------
* **One transaction per document.** Chunks are replaced and the document's ingestion state is
  updated atomically; a parse, embedding or persistence failure rolls the whole document back, so
  a document is never left half-chunked or partially active. Concurrent ingestion of the same
  document is serialised with a transaction-scoped advisory lock.
* **Idempotent.** Re-ingesting unchanged content (same content hash, same chunker settings, same
  embedding model identity) performs **no** chunking, embedding or chunk writes - only a metadata
  refresh - and reports ``unchanged``.
* **Cheap updates.** When content changes, chunks whose contextualised text is unchanged reuse
  their stored embedding (same model identity); only new/changed chunks are embedded.
* **Stale content is never served.** ``ingested_content_hash`` records which content the chunks
  came from; retrieval requires it to equal the document's current ``content_hash``.
* **Duplicates.** Identical content under a *different* source ID in the same scope is skipped
  (``skipped_duplicate``); the smallest source ID is the canonical original.
* **Failure tracking.** Failures are returned in the report and persisted as a short sanitised
  ``ingestion_error`` (exception type + first line, truncated) - never document text, SQL
  parameters or secrets. A previously good ingestion is left intact and still served if only a
  later re-ingestion attempt failed.

Document identity: ``ids.document_id(scope, source_id)`` - the same deterministic ID the seed
uses, so ingestion and seeding address the same row. Chunk identity:
``uuid5(document_id / chunk_index / chunk content hash)``.
"""

from __future__ import annotations

import contextlib
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import case, delete, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from app.core.enums import IngestionStatus
from app.core.hashing import sha256_text
from app.core.logging import get_logger
from app.db.models import DocumentChunk, KnowledgeDocument
from app.rag.chunking import CHUNKER_VERSION, ChunkingConfig, MarkdownChunker
from app.rag.embeddings import EmbeddingAdapter, validate_dimensions
from app.rag.text import contextual_text
from app.seed import ids
from app.seed.documents import SeedDataError, SeedDocument, document_files, parse_document
from app.seed.loader import document_row, upsert_rows

log = get_logger(__name__)

CHUNK_NAMESPACE = uuid.UUID("c2d4a1b7-6e0f-4b53-8f1e-3a9d5c7e2b10")

OutcomeStatus = Literal["created", "updated", "unchanged", "skipped_duplicate", "failed"]


def chunk_id_for(document_id: uuid.UUID, chunk_index: int, content_hash: str) -> uuid.UUID:
    """Deterministic chunk identity: stable while (document, position, content) are unchanged."""
    return uuid.uuid5(CHUNK_NAMESPACE, f"{document_id}/{chunk_index}/{content_hash}")


def sanitise_error(exc: BaseException) -> str:
    """Short error description that cannot contain document content or SQL parameters."""
    if isinstance(exc, DBAPIError) and exc.orig is not None:
        exc = exc.orig  # SQLAlchemy's own str() embeds the statement and bound parameters
    first_line = (str(exc).splitlines() or [""])[0]
    return f"{type(exc).__name__}: {' '.join(first_line.split())}"[:300]


@dataclass(slots=True)
class IngestionOutcome:
    source_id: str
    scope: str
    status: OutcomeStatus
    chunks: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    token_counts: list[int] = field(default_factory=list)
    duplicate_of: str | None = None
    error: str | None = None


@dataclass(slots=True)
class IngestionReport:
    outcomes: list[IngestionOutcome]
    duration_s: float
    embedding_model: str | None = None
    embedding_revision: str | None = None
    chunk_size_tokens: int = 0
    chunk_overlap_tokens: int = 0

    def counts(self) -> dict[str, int]:
        return dict(Counter(o.status for o in self.outcomes))

    @property
    def failed(self) -> list[IngestionOutcome]:
        return [o for o in self.outcomes if o.status == "failed"]

    def summary(self) -> dict[str, Any]:
        tokens = [t for o in self.outcomes for t in o.token_counts]
        return {
            "documents": len(self.outcomes),
            "by_status": self.counts(),
            "chunks_total": sum(o.chunks for o in self.outcomes),
            "chunks_embedded": sum(o.chunks_embedded for o in self.outcomes),
            "chunks_reused": sum(o.chunks_reused for o in self.outcomes),
            "chunk_tokens": (
                {
                    "min": min(tokens),
                    "max": max(tokens),
                    "mean": round(sum(tokens) / len(tokens), 1),
                }
                if tokens
                else None
            ),
            "embedding_model": self.embedding_model,
            "embedding_revision": self.embedding_revision,
            "chunk_size_tokens": self.chunk_size_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "duration_s": round(self.duration_s, 2),
            "failures": [{"source_id": o.source_id, "error": o.error} for o in self.failed],
        }


class DocumentIngestionService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedder: EmbeddingAdapter,
        config: ChunkingConfig,
    ) -> None:
        self._factory = session_factory
        self._embedder = embedder
        self._config = config

    # ------------------------------------------------------------------ public API
    def ingest_directory(self, directory: Path, *, force: bool = False) -> IngestionReport:
        started = time.perf_counter()
        outcomes = [self.ingest_file(p, force=force) for p in document_files(directory)]
        identity = None
        with contextlib.suppress(Exception):  # model unavailable: outcomes carry the failure
            identity = self._embedder.identity
        return IngestionReport(
            outcomes=outcomes,
            duration_s=time.perf_counter() - started,
            embedding_model=identity.model if identity else None,
            embedding_revision=identity.revision if identity else None,
            chunk_size_tokens=self._config.size_tokens,
            chunk_overlap_tokens=self._config.overlap_tokens,
        )

    def ingest_file(self, path: Path, *, force: bool = False) -> IngestionOutcome:
        try:
            doc = parse_document(path)
        except SeedDataError as exc:
            # No manifest -> no document row to annotate; the report and the log carry it.
            error = sanitise_error(exc)
            log.error("ingestion_parse_failed", file=path.name, error=error)
            return IngestionOutcome(
                source_id=path.stem, scope="unknown", status="failed", error=error
            )

        scope = doc.manifest.tenant or ids.GLOBAL_SCOPE
        try:
            with self._factory() as session, session.begin():
                outcome = self._ingest(session, doc, scope, force)
        except Exception as exc:  # per-document isolation: one bad file must not stop the run
            error = sanitise_error(exc)
            log.error(
                "ingestion_failed", source_id=doc.manifest.source_id, scope=scope, error=error
            )
            self._record_failure(doc, error)
            return IngestionOutcome(
                source_id=doc.manifest.source_id, scope=scope, status="failed", error=error
            )
        log.info(
            "ingestion_document",
            source_id=outcome.source_id,
            scope=scope,
            status=outcome.status,
            chunks=outcome.chunks,
            embedded=outcome.chunks_embedded,
            reused=outcome.chunks_reused,
        )
        return outcome

    # ------------------------------------------------------------------ one document
    def _ingest(
        self, session: Session, doc: SeedDocument, scope: str, force: bool
    ) -> IngestionOutcome:
        row = document_row(doc)
        doc_id: uuid.UUID = row["id"]
        source_id = doc.manifest.source_id
        session.execute(
            text("SELECT pg_advisory_xact_lock(:key)"), {"key": doc_id.int & 0x7FFFFFFFFFFFFFFF}
        )

        identity = self._embedder.identity
        size, overlap = self._config.size_tokens, self._config.overlap_tokens
        signature = f"{CHUNKER_VERSION}|{size}|{overlap}|{identity.id}"
        existing = session.get(KnowledgeDocument, doc_id)

        # -- duplicate content under another source id in the same scope --------------------
        # Deterministic canonical choice: among identical-content documents the one with the
        # smallest source_id is the original; the others are skipped. (Independent of the order
        # files happen to be processed in, so the original is never displaced by a later copy.)
        tenant_clause = (
            KnowledgeDocument.tenant_id.is_(None)
            if row["tenant_id"] is None
            else KnowledgeDocument.tenant_id == row["tenant_id"]
        )
        duplicate_of = session.execute(
            select(KnowledgeDocument.source_id)
            .where(
                tenant_clause,
                KnowledgeDocument.content_hash == doc.content_hash,
                KnowledgeDocument.id != doc_id,
                KnowledgeDocument.source_id < source_id,
                KnowledgeDocument.ingestion_status.in_(
                    [IngestionStatus.PENDING.value, IngestionStatus.INGESTED.value]
                ),
            )
            .order_by(KnowledgeDocument.source_id)
            .limit(1)
        ).scalar_one_or_none()
        if duplicate_of is not None:
            upsert_rows(session, KnowledgeDocument, [row])
            session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc_id))
            self._mark(session, doc_id, IngestionStatus.SKIPPED_DUPLICATE, None, 0, None)
            return IngestionOutcome(
                source_id, scope, "skipped_duplicate", duplicate_of=duplicate_of
            )

        # -- unchanged: same content, chunker settings and embedding identity ---------------
        if (
            existing is not None
            and not force
            and existing.ingestion_status == IngestionStatus.INGESTED.value
            and existing.ingested_content_hash == doc.content_hash
            and existing.chunk_count > 0
            and self._chunks_current(session, doc_id, signature, existing.chunk_count)
        ):
            upsert_rows(session, KnowledgeDocument, [row])  # metadata may have changed
            return IngestionOutcome(source_id, scope, "unchanged", chunks=existing.chunk_count)

        # -- (re)build ------------------------------------------------------------------------
        chunker = MarkdownChunker(self._config, self._embedder.count_tokens)
        drafts = chunker.chunk(doc.manifest.title, doc.body)
        if not drafts:
            raise ValueError("document produced no chunks")

        texts = [contextual_text(doc.manifest.title, d.section_path, d.text) for d in drafts]
        text_hashes = [sha256_text(t) for t in texts]
        reusable: dict[str, list[float]] = {}
        had_chunks = False
        if existing is not None:
            old = session.execute(
                select(
                    DocumentChunk.metadata_["embedding_text_hash"].astext, DocumentChunk.embedding
                ).where(
                    DocumentChunk.document_id == doc_id,
                    DocumentChunk.metadata_["embedding_id"].astext == identity.id,
                )
            ).all()
            had_chunks = (existing.chunk_count or 0) > 0 or bool(old)
            if not force:
                reusable = {h: [float(x) for x in v] for h, v in old if h and v is not None}

        to_embed = [i for i, h in enumerate(text_hashes) if h not in reusable]
        fresh = self._embedder.embed_documents([texts[i] for i in to_embed]) if to_embed else []
        if identity.dimension is not None:
            validate_dimensions(fresh, identity.dimension)
        vectors: dict[int, list[float]] = dict(zip(to_embed, fresh, strict=True))
        for i, h in enumerate(text_hashes):
            if i not in vectors:
                vectors[i] = reusable[h]

        # -- persist atomically: metadata, replace chunks, flip ingestion state ----------------
        upsert_rows(session, KnowledgeDocument, [row])
        session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc_id))
        chunk_rows = []
        for i, d in enumerate(drafts):
            content_hash = sha256_text(d.text)
            chunk_rows.append(
                {
                    "id": chunk_id_for(doc_id, d.index, content_hash),
                    "document_id": doc_id,
                    "tenant_id": row["tenant_id"],
                    "chunk_index": d.index,
                    "section_path": d.section_path,
                    "content": d.text,
                    "token_count": d.token_count,
                    "embedding": vectors[i],
                    "content_hash": content_hash,
                    "metadata": {
                        "source_id": source_id,
                        "heading_level": d.heading_level,
                        "char_start": d.char_start,
                        "char_end": d.char_end,
                        "chunker_version": CHUNKER_VERSION,
                        "chunking_signature": signature,
                        "embedding_id": identity.id,
                        "embedding_model": identity.model,
                        "embedding_revision": identity.revision,
                        "embedding_dimension": len(vectors[i]),
                        "embedding_text_hash": text_hashes[i],
                    },
                }
            )
        chunk_table: Any = DocumentChunk.__table__
        session.execute(insert(chunk_table), chunk_rows)
        self._mark(
            session, doc_id, IngestionStatus.INGESTED, doc.content_hash, len(chunk_rows), None
        )
        return IngestionOutcome(
            source_id,
            scope,
            "updated" if had_chunks else "created",
            chunks=len(chunk_rows),
            chunks_embedded=len(to_embed),
            chunks_reused=len(chunk_rows) - len(to_embed),
            token_counts=[d.token_count for d in drafts],
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _chunks_current(
        session: Session, doc_id: uuid.UUID, signature: str, expected_count: int
    ) -> bool:
        """True iff every stored chunk was built with exactly this chunker + embedding identity."""
        total, matching = session.execute(
            select(
                func.count(),
                func.count().filter(
                    DocumentChunk.metadata_["chunking_signature"].astext == signature
                ),
            ).where(DocumentChunk.document_id == doc_id)
        ).one()
        return bool(total == matching == expected_count)

    @staticmethod
    def _mark(
        session: Session,
        doc_id: uuid.UUID,
        status: IngestionStatus,
        ingested_hash: str | None,
        chunk_count: int,
        error: str | None,
    ) -> None:
        session.execute(
            update(KnowledgeDocument)
            .where(KnowledgeDocument.id == doc_id)
            .values(
                ingestion_status=status.value,
                ingested_content_hash=ingested_hash,
                ingested_at=datetime.now(UTC) if status is IngestionStatus.INGESTED else None,
                ingestion_error=error,
                chunk_count=chunk_count,
            )
        )

    def _record_failure(self, doc: SeedDocument, error: str) -> None:
        """Persist the failure in its own transaction; never raises."""
        row = document_row(doc)
        try:
            with self._factory() as session, session.begin():
                exists = session.get(KnowledgeDocument, row["id"]) is not None
                if not exists:
                    upsert_rows(session, KnowledgeDocument, [row])
                # A previously good ingestion keeps its status (and keeps being served);
                # a document that never ingested becomes 'failed'.
                session.execute(
                    update(KnowledgeDocument)
                    .where(KnowledgeDocument.id == row["id"])
                    .values(
                        ingestion_error=error,
                        ingestion_status=case(
                            (
                                KnowledgeDocument.ingestion_status
                                == IngestionStatus.INGESTED.value,
                                IngestionStatus.INGESTED.value,
                            ),
                            else_=IngestionStatus.FAILED.value,
                        ),
                    )
                )
        except Exception as exc:  # recording is best-effort; the report still carries the error
            log.error(
                "ingestion_failure_not_recorded",
                source_id=doc.manifest.source_id,
                error=sanitise_error(exc),
            )
