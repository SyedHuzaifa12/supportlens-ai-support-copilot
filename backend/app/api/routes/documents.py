"""Customer knowledge documents (docs/18 C-2, C-3).

Upload is a raw request body (the file bytes) with ``filename``, ``title`` and ``document_type`` as
query parameters and the file's ``Content-Type`` header - no multipart parser dependency, and the
size limit is enforced while the body streams in.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool

from app.api.body import read_limited_body
from app.api.dependencies import DocumentServiceDep
from app.core.enums import DocumentType
from app.schemas.common import ErrorResponse
from app.schemas.saas import DocumentLinkResponse, DocumentListResponse, DocumentView, UploadParams
from app.services.document_service import sanitize_filename

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])
_ERR: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
}


@router.get(
    "",
    response_model=DocumentListResponse,
    responses=_ERR,
    summary="Documents uploaded by this workspace",
)
def list_documents(service: DocumentServiceDep) -> DocumentListResponse:
    return service.list()


@router.post(
    "",
    response_model=DocumentView,
    status_code=202,
    responses=_ERR,
    summary="Upload a Markdown or text document (raw body); ingestion is queued",
)
async def upload_document(
    request: Request,
    service: DocumentServiceDep,
    filename: Annotated[str, Query(min_length=1, max_length=255)],
    title: Annotated[str, Query(min_length=1, max_length=250)],
    document_type: Annotated[DocumentType, Query()] = DocumentType.FAQ,
) -> DocumentView:
    params = UploadParams(title=title, document_type=document_type, filename=filename)
    limit = request.app.state.settings.max_upload_bytes
    data = await read_limited_body(request, limit)
    return await run_in_threadpool(
        service.upload, params, request.headers.get("content-type"), data
    )


@router.get(
    "/{document_id}", response_model=DocumentView, responses=_ERR, summary="Document status"
)
def get_document(document_id: uuid.UUID, service: DocumentServiceDep) -> DocumentView:
    return service.get(document_id)


@router.delete(
    "/{document_id}",
    status_code=204,
    responses=_ERR,
    summary="Delete a document (chunks, embeddings and stored file; idempotent)",
)
def delete_document(document_id: uuid.UUID, service: DocumentServiceDep) -> Response:
    service.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{document_id}/link",
    response_model=DocumentLinkResponse,
    responses=_ERR,
    summary="A short-lived link to the original file (bound to you and this workspace)",
)
def document_link(document_id: uuid.UUID, service: DocumentServiceDep) -> DocumentLinkResponse:
    return service.link(document_id)


@router.get(
    "/{document_id}/content",
    responses=_ERR,
    summary="Download via a signed link (authentication still required)",
)
def document_content(
    document_id: uuid.UUID,
    service: DocumentServiceDep,
    expires: Annotated[int, Query(ge=0)],
    signature: Annotated[str, Query(min_length=10, max_length=100)],
) -> Response:
    data, filename, _mime = service.content(document_id, expires, signature)
    safe = sanitize_filename(filename).replace('"', "")
    return Response(
        content=data,
        # always served as plain text and as a download: never rendered as HTML by a browser
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{safe}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )
