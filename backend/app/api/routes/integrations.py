"""Zendesk connection management, the approved internal-note write, and the webhook receiver."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Header, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.api.body import read_limited_body
from app.api.dependencies import IntegrationDepsDep, IntegrationServiceDep
from app.schemas.common import ErrorResponse
from app.schemas.saas import (
    ConnectCompleteRequest,
    ConnectionView,
    ConnectStartRequest,
    ConnectStartResponse,
    IntegrationsResponse,
    NoteRequest,
    NoteResponse,
    SyncResponse,
    WebhookSecretRequest,
)
from app.services.integration_service import MAX_WEBHOOK_BYTES, WebhookService

router = APIRouter(prefix="/api/v1", tags=["integrations"])
_ERR: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


@router.get(
    "/integrations",
    response_model=IntegrationsResponse,
    responses=_ERR,
    summary="This workspace's integrations (never credentials)",
)
def list_integrations(service: IntegrationServiceDep) -> IntegrationsResponse:
    return service.list()


@router.post(
    "/integrations/zendesk/connect",
    response_model=ConnectStartResponse,
    responses=_ERR,
    summary="Start Zendesk OAuth (returns the authorize URL)",
)
def zendesk_connect(
    body: ConnectStartRequest, service: IntegrationServiceDep
) -> ConnectStartResponse:
    return service.start(body)


@router.post(
    "/integrations/zendesk/callback",
    response_model=ConnectionView,
    responses=_ERR,
    summary="Complete Zendesk OAuth (code + state from the redirect)",
)
def zendesk_callback(
    body: ConnectCompleteRequest, service: IntegrationServiceDep
) -> ConnectionView:
    return service.complete(body)


@router.post(
    "/integrations/{connection_id}/test",
    response_model=ConnectionView,
    responses=_ERR,
    summary="Test the stored credential",
)
def test_connection(connection_id: uuid.UUID, service: IntegrationServiceDep) -> ConnectionView:
    return service.test(connection_id)


@router.post(
    "/integrations/{connection_id}/disconnect",
    response_model=ConnectionView,
    responses=_ERR,
    summary="Revoke and wipe the credential",
)
def disconnect(connection_id: uuid.UUID, service: IntegrationServiceDep) -> ConnectionView:
    return service.disconnect(connection_id)


@router.post(
    "/integrations/{connection_id}/sync",
    response_model=SyncResponse,
    responses=_ERR,
    summary="Queue an incremental sync",
)
def sync(connection_id: uuid.UUID, service: IntegrationServiceDep) -> SyncResponse:
    return service.request_sync(connection_id)


@router.post(
    "/integrations/{connection_id}/webhook-secret",
    response_model=ConnectionView,
    responses=_ERR,
    summary="Store the Zendesk webhook signing secret (encrypted)",
)
def webhook_secret(
    connection_id: uuid.UUID, body: WebhookSecretRequest, service: IntegrationServiceDep
) -> ConnectionView:
    return service.set_webhook_secret(connection_id, body.secret)


@router.post(
    "/runs/{run_id}/zendesk-note",
    response_model=NoteResponse,
    responses=_ERR,
    summary="Post the reviewed draft to Zendesk as an internal note (approved write)",
)
def zendesk_note(
    run_id: uuid.UUID, body: NoteRequest, service: IntegrationServiceDep
) -> NoteResponse:
    return service.post_internal_note(run_id, body)


@router.post(
    "/webhooks/zendesk/{connection_id}",
    status_code=202,
    responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse}},
    summary="Zendesk webhook receiver (HMAC-signed; queues a sync)",
)
async def zendesk_webhook(
    connection_id: uuid.UUID,
    request: Request,
    deps: IntegrationDepsDep,
    signature: Annotated[str | None, Header(alias="X-Zendesk-Webhook-Signature")] = None,
    timestamp: Annotated[str | None, Header(alias="X-Zendesk-Webhook-Signature-Timestamp")] = None,
    invocation: Annotated[str | None, Header(alias="X-Zendesk-Webhook-Invocation-Id")] = None,
) -> JSONResponse:
    body = await read_limited_body(request, MAX_WEBHOOK_BYTES)
    outcome = await run_in_threadpool(
        lambda: WebhookService(deps).handle(
            connection_id,
            signature=signature,
            timestamp=timestamp,
            invocation_id=invocation,
            body=body,
        )
    )
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"status": outcome})
