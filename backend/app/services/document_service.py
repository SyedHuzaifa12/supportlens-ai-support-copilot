"""Customer document lifecycle: upload, status, short-lived links, deletion (docs/18 C-2, C-3).

Upload rules (server-side, whatever the browser claims):

* only members with ``knowledge.write`` in a *customer* organization (never the demo tenant);
* body size capped while streaming (``MAX_UPLOAD_BYTES``; 413 above it) and by the plan's storage
  quota; per-organization write rate limit;
* type allow-list by extension (``.md``, ``.markdown``, ``.txt``); the declared ``Content-Type``
  must be compatible, and the bytes are sniffed: known binary signatures (PDF, ZIP/Office, ELF, PE,
  images, archives), NUL bytes, invalid UTF-8 or a high share of control characters are refused.
  PDF is deliberately not accepted in this release (no parser dependency is shipped; docs/23);
* the filename is display metadata only (sanitised basename); storage keys are generated;
* a malware-scan hook runs before anything is stored (the default scanner records ``not_scanned``);
* the document row, its stored object, the ingestion job and the audit event commit together.

Deletion removes the document row, which cascades to its chunks (embeddings) and its stored object
in one transaction under the document's ingestion lock, so it stops being retrievable at commit.
It is idempotent: deleting an already-deleted (or another tenant's) id is the same ``204``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import time
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.enums import IngestionStatus, JobKind, JobStatus, Visibility
from app.core.exceptions import (
    DocumentNotFoundError,
    ForbiddenError,
    PayloadTooLargeError,
    RateLimitedError,
    UploadRejectedError,
)
from app.core.hashing import sha256_text
from app.core.permissions import Permission
from app.core.rate_limit import RateLimiter
from app.core.security import RequestContext
from app.db.models import BackgroundJob, KnowledgeDocument
from app.db.repositories.saas import BackgroundJobRepository, UploadedDocumentRepository
from app.rag.ingestion.uploads import decode_upload, document_lock
from app.schemas.saas import DocumentLinkResponse, DocumentListResponse, DocumentView, UploadParams
from app.services.audit_service import AuditEventType, AuditService
from app.services.organization_service import require_customer_org
from app.services.storage import ObjectStore, storage_key
from app.services.usage_service import QuotaService

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}
#: Declared types a browser may send for those files (many send none or octet-stream for .md).
COMPATIBLE_DECLARED = frozenset(
    {"", "text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"}
)
_BINARY_SIGNATURES: tuple[bytes, ...] = (
    b"%PDF",
    b"PK\x03\x04",
    b"\x7fELF",
    b"MZ",
    b"\x89PNG",
    b"GIF8",
    b"\xff\xd8\xff",
    b"\x1f\x8b",
    b"Rar!",
    b"7z\xbc\xaf",
    b"\xd0\xcf\x11\xe0",  # legacy Office
    b"<?xml",
)
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()-]+")


def sanitize_filename(name: str) -> str:
    """Display-only basename: no directories, no control or exotic characters, bounded length."""
    base = re.split(r"[\\/]", name)[-1]
    base = unicodedata.normalize("NFKC", base)
    base = _UNSAFE_NAME.sub("_", base).strip(" .")
    return (base or "document")[:200]


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    filename: str
    extension: str
    mime_type: str
    text: str
    data: bytes
    sha256: str


def validate_upload(
    filename: str, declared_type: str | None, data: bytes, *, max_bytes: int
) -> ValidatedUpload:
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"The file is larger than {max_bytes} bytes.")
    if not data:
        raise UploadRejectedError("The file is empty.")
    safe = sanitize_filename(filename)
    ext = ("." + safe.rsplit(".", 1)[-1].lower()) if "." in safe else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadRejectedError(
            "Unsupported file type. Upload Markdown (.md) or plain text (.txt) files."
        )
    declared = (declared_type or "").split(";")[0].strip().lower()
    if declared not in COMPATIBLE_DECLARED:
        raise UploadRejectedError("The declared content type does not match a text document.")
    head = data[:16]
    if any(head.startswith(sig) for sig in _BINARY_SIGNATURES) or b"\x00" in data:
        raise UploadRejectedError("The file content is not a text document.")
    try:
        text = decode_upload(data)
    except UnicodeDecodeError:
        raise UploadRejectedError("The file is not valid UTF-8 text.") from None
    controls = sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\t\n\r")
    if controls > max(4, len(text) // 100):
        raise UploadRejectedError("The file contains binary control characters.")
    if not text.strip():
        raise UploadRejectedError("The file has no text.")
    return ValidatedUpload(
        filename=safe,
        extension=ext,
        mime_type=ALLOWED_EXTENSIONS[ext],
        text=text,
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
    )


class UploadScanner(Protocol):
    def scan(self, data: bytes) -> str:
        """Return ``clean`` / ``not_scanned``; raise :class:`UploadRejectedError` if malicious."""
        ...


class NoopScanner:
    """Malware-scan hook placeholder: nothing is scanned (stated in the audit event)."""

    def scan(self, data: bytes) -> str:
        return "not_scanned"


def document_state(doc: KnowledgeDocument) -> str:
    status = doc.ingestion_status
    if status == IngestionStatus.INGESTED.value and doc.ingested_content_hash == doc.content_hash:
        return "ready"
    return {
        IngestionStatus.PENDING.value: "queued",
        IngestionStatus.PROCESSING.value: "processing",
        IngestionStatus.FAILED.value: "failed",
        IngestionStatus.SKIPPED_DUPLICATE.value: "duplicate",
    }.get(status, "queued")


def document_view(doc: KnowledgeDocument) -> DocumentView:
    return DocumentView(
        document_id=doc.id,
        title=doc.title,
        document_type=doc.document_type,
        original_filename=doc.original_filename,
        mime_type=doc.mime_type,
        size_bytes=doc.size_bytes,
        state=document_state(doc),
        error=doc.ingestion_error if doc.ingestion_status == IngestionStatus.FAILED.value else None,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at,
        ingested_at=doc.ingested_at,
    )


class DocumentLinkSigner:
    """HMAC-signed, short-lived document links bound to (document, tenant, user, expiry).

    A link is refused unless the caller is authenticated *and* is the same user in the same
    organization it was issued to - so a link leaked to another tenant (or another member) is
    useless, and every link expires after ``DOCUMENT_URL_TTL_SECONDS``.
    """

    def __init__(self, key: bytes, ttl_seconds: int) -> None:
        self._key = key
        self._ttl = ttl_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> DocumentLinkSigner:
        raw = settings.document_url_signing_key
        key = raw.get_secret_value().encode() if raw else secrets.token_bytes(32)
        return cls(key, settings.document_url_ttl_seconds)

    def _mac(self, doc: uuid.UUID, tenant: uuid.UUID, user: uuid.UUID, exp: int) -> str:
        msg = f"{doc}|{tenant}|{user}|{exp}".encode()
        return (
            base64.urlsafe_b64encode(hmac.new(self._key, msg, hashlib.sha256).digest())
            .decode()
            .rstrip("=")
        )

    def sign(
        self, doc: uuid.UUID, tenant: uuid.UUID, user: uuid.UUID, now: float | None = None
    ) -> tuple[int, str]:
        exp = int((now if now is not None else time.time()) + self._ttl)
        return exp, self._mac(doc, tenant, user, exp)

    def verify(
        self,
        doc: uuid.UUID,
        tenant: uuid.UUID,
        user: uuid.UUID,
        exp: int,
        signature: str,
        now: float | None = None,
    ) -> bool:
        if exp < int(now if now is not None else time.time()):
            return False
        return hmac.compare_digest(self._mac(doc, tenant, user, exp), signature)


@dataclass(slots=True)
class DocumentDeps:
    settings: Settings
    session_factory: sessionmaker[Session]
    store: ObjectStore
    signer: DocumentLinkSigner
    scanner: UploadScanner
    write_limiter: RateLimiter | None = None


class DocumentService:
    def __init__(self, deps: DocumentDeps, ctx: RequestContext) -> None:
        self._d = deps
        self._ctx = ctx

    # ---------------------------------------------------------------- reads
    def list(self) -> DocumentListResponse:
        self._ctx.require(Permission.READ)
        with self._d.session_factory() as session:
            rows = UploadedDocumentRepository(session, self._ctx.tenant_id).list()
            items = [document_view(d) for d in rows]
        return DocumentListResponse(
            items=items,
            max_upload_bytes=self._d.settings.max_upload_bytes,
            allowed_extensions=sorted(ALLOWED_EXTENSIONS),
        )

    def get(self, document_id: uuid.UUID) -> DocumentView:
        self._ctx.require(Permission.READ)
        with self._d.session_factory() as session:
            doc = UploadedDocumentRepository(session, self._ctx.tenant_id).get(document_id)
            if doc is None:
                raise DocumentNotFoundError()
            return document_view(doc)

    def link(self, document_id: uuid.UUID) -> DocumentLinkResponse:
        self._ctx.require(Permission.READ)
        with self._d.session_factory() as session:
            doc = UploadedDocumentRepository(session, self._ctx.tenant_id).get(document_id)
            if doc is None or doc.storage_key is None:
                raise DocumentNotFoundError()
        exp, sig = self._d.signer.sign(document_id, self._ctx.tenant_id, self._ctx.user_id)
        return DocumentLinkResponse(
            url=f"/api/v1/documents/{document_id}/content?expires={exp}&signature={sig}",
            expires_at=datetime.fromtimestamp(exp, UTC),
        )

    def content(
        self, document_id: uuid.UUID, expires: int, signature: str
    ) -> tuple[bytes, str, str]:
        self._ctx.require(Permission.READ)
        if not self._d.signer.verify(
            document_id, self._ctx.tenant_id, self._ctx.user_id, expires, signature
        ):
            raise ForbiddenError("This document link is expired or was issued to someone else.")
        with self._d.session_factory() as session:
            doc = UploadedDocumentRepository(session, self._ctx.tenant_id).get(document_id)
            if doc is None or doc.storage_key is None or doc.tenant_id is None:
                raise DocumentNotFoundError()
            data = self._d.store.get(session, doc.tenant_id, doc.id, doc.storage_key)
            return data, doc.original_filename or "document.txt", doc.mime_type or "text/plain"

    # ---------------------------------------------------------------- writes
    def upload(self, params: UploadParams, declared_type: str | None, data: bytes) -> DocumentView:
        self._ctx.require_write()
        self._ctx.require(Permission.KNOWLEDGE_WRITE)
        require_customer_org(self._ctx)
        if self._d.write_limiter is not None:
            retry = self._d.write_limiter.hit(f"upload:{self._ctx.tenant_id}")
            if retry is not None:
                raise RateLimitedError(
                    "Too many uploads. Retry shortly.", retry_after_seconds=retry
                )
        upload = validate_upload(
            params.filename, declared_type, data, max_bytes=self._d.settings.max_upload_bytes
        )
        scan = self._d.scanner.scan(upload.data)
        tenant = self._ctx.tenant_id
        doc_id = uuid.uuid4()
        key = storage_key(tenant, doc_id, upload.sha256)
        with self._d.session_factory() as session, session.begin():
            quota = QuotaService(session, self._d.settings, tenant)
            quota.lock()
            quota.check_upload(len(upload.data))
            doc = KnowledgeDocument(
                id=doc_id,
                tenant_id=tenant,
                visibility=Visibility.TENANT.value,
                source_id=f"upload-{doc_id.hex[:16]}",
                title=params.title,
                document_type=params.document_type.value,
                content_hash=sha256_text(upload.text),
                status="active",
                ingestion_status=IngestionStatus.PENDING.value,
                chunk_count=0,
                original_filename=upload.filename,
                mime_type=upload.mime_type,
                size_bytes=len(upload.data),
                uploaded_by=self._ctx.user_id,
                storage_backend=self._d.store.backend,
                storage_key=key,
            )
            UploadedDocumentRepository(session, tenant).add(doc)
            session.flush()
            self._d.store.put(session, tenant, doc_id, key, upload.data, upload.sha256)
            BackgroundJobRepository(session, tenant).add(
                BackgroundJob(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    kind=JobKind.DOCUMENT_INGEST.value,
                    status=JobStatus.QUEUED.value,
                    document_id=doc_id,
                    requested_by=self._ctx.user_id,
                    max_attempts=self._d.settings.ingest_job_attempt_limit,
                    payload={},
                )
            )
            AuditService(session, tenant).append(
                AuditEventType.DOCUMENT_UPLOADED,
                actor_user_id=self._ctx.user_id,
                payload={
                    "document_id": str(doc_id),
                    "size_bytes": len(upload.data),
                    "type": upload.mime_type,
                    "scan": scan,
                },
            )
            session.flush()
            return document_view(doc)

    def delete(self, document_id: uuid.UUID) -> None:
        self._ctx.require_write()
        self._ctx.require(Permission.KNOWLEDGE_WRITE)
        require_customer_org(self._ctx)
        tenant = self._ctx.tenant_id
        key: str | None = None
        with self._d.session_factory() as session, session.begin():
            document_lock(session, document_id)
            repo = UploadedDocumentRepository(session, tenant)
            doc = repo.get_for_update(document_id)
            if doc is None:
                return  # idempotent; another tenant's id is indistinguishable from a deleted one
            key = doc.storage_key
            session.delete(doc)  # cascades: document_chunks (embeddings) and document_objects
            session.flush()
            AuditService(session, tenant).append(
                AuditEventType.DOCUMENT_DELETED,
                actor_user_id=self._ctx.user_id,
                payload={"document_id": str(document_id)},
            )
        if key:
            self._d.store.delete_after_commit(key)
