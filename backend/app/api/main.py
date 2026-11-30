"""FastAPI application factory.

Run with ``uvicorn app.api.main:create_app --factory``. There is deliberately no module-level
``app`` so importing this module never reads configuration or opens connections.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agents.llm import LLMService, build_llm_service
from app.api.dependencies import build_default_identity_provider
from app.api.routes import (
    actions,
    analysis,
    documents,
    health,
    identity,
    integrations,
    jobs,
    organizations,
    tickets,
    workspace,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, ErrorCode
from app.core.lazy import LazyProvider
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import build_limiter
from app.db.session import create_db_engine, create_session_factory
from app.observability.errors import configure_error_reporting, report_exception
from app.observability.tracing import configure_tracing, get_tracer
from app.rag.factory import build_retrieval_service
from app.rag.pipeline import RetrievalService
from app.safety.redaction import configure_redaction
from app.services.analysis_service import AnalysisDeps
from app.services.document_service import DocumentDeps, DocumentLinkSigner, NoopScanner
from app.services.identity_service import IdentityProvider
from app.services.integration_service import ClientFactory, IntegrationDeps
from app.services.storage import ObjectStore, build_object_store

log = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
#: Request headers a browser frontend may send (everything else is refused at preflight).
#: ``AUTH_MODE=demo_header`` (development): the demo identity selector.
CORS_ALLOWED_HEADERS = [
    "Content-Type",
    "X-Demo-User",
    "X-Organization",
    "Idempotency-Key",
    REQUEST_ID_HEADER,
]
#: ``AUTH_MODE=supabase`` (public deployments): the bearer token replaces the selector, which a
#: browser can then not even send cross-origin.
SUPABASE_CORS_ALLOWED_HEADERS = [
    "Content-Type",
    "Authorization",
    "X-Organization",
    "Idempotency-Key",
    REQUEST_ID_HEADER,
]
# Accept a caller-supplied correlation id only if it is short and boring (log-injection safe).
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def _error_response(
    status_code: int, code: ErrorCode, message: str, request_id: str | None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code.value, "message": message, "request_id": request_id}},
    )


def create_app(
    settings: Settings | None = None,
    *,
    llm_service: LLMService | None = None,
    retrieval_service: RetrievalService | None = None,
    identity_provider: IdentityProvider | None = None,
    object_store: ObjectStore | None = None,
    zendesk_client_factory: ClientFactory | None = None,
) -> FastAPI:
    """Application factory.

    ``llm_service`` / ``retrieval_service`` are dependency-injection seams. By default the real
    Groq client and the real Day 2 retrieval service are built lazily on first use; tests inject
    the *same real classes* wired to a mocked HTTP transport / test adapters.
    """
    settings = settings or get_settings()
    configure_redaction(
        extra_patterns=settings.redaction_extra_patterns,
        extra_sensitive_fields=settings.redaction_sensitive_fields,
    )
    configure_logging(settings.log_level)
    configure_tracing(settings)  # no-op unless LANGFUSE_ENABLED and usable
    error_reporting = configure_error_reporting(settings, component="api")

    engine = create_db_engine(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        log.info("startup", config=settings.public_view(), error_reporting=error_reporting)
        if not settings.llm_configured:
            # Not an error: Day-1 features need no LLM. Analysis (Day 3) will report this
            # state explicitly rather than pretending a live model is available.
            log.warning("llm_not_configured", provider=settings.llm_provider)
        yield
        try:
            get_tracer().shutdown()
        except Exception as exc:  # tracing must never break shutdown
            log.warning("tracing_shutdown_failed", error_class=type(exc).__name__)
        engine.dispose()
        log.info("shutdown")

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Evidence-grounded multi-agent customer support resolution copilot.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    app.state.identity_provider = identity_provider or build_default_identity_provider(
        settings, engine
    )
    backend = settings.rate_limit_backend
    app.state.write_limiter = build_limiter(
        backend, engine, settings.write_rate_limit_per_org_per_minute, prefix="write"
    )
    app.state.analysis_deps = AnalysisDeps(
        settings=settings,
        session_factory=app.state.session_factory,
        llm_provider=LazyProvider(lambda: build_llm_service(settings), preset=llm_service),
        retrieval_provider=LazyProvider(
            lambda: build_retrieval_service(settings), preset=retrieval_service
        ),
        org_limiter=build_limiter(
            backend, engine, settings.analysis_rate_limit_per_org_per_minute, prefix="an-org"
        ),
        user_limiter=build_limiter(
            backend, engine, settings.analysis_rate_limit_per_user_per_minute, prefix="an-user"
        ),
    )
    app.state.document_deps = DocumentDeps(
        settings=settings,
        session_factory=app.state.session_factory,
        store=object_store or build_object_store(settings),
        signer=DocumentLinkSigner.from_settings(settings),
        scanner=NoopScanner(),
        write_limiter=app.state.write_limiter,
    )
    app.state.integration_deps = IntegrationDeps(
        settings=settings,
        session_factory=app.state.session_factory,
        client_factory=zendesk_client_factory,
        webhook_limiter=build_limiter(
            backend, engine, settings.webhook_rate_limit_per_connection_per_minute, prefix="wh"
        ),
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = supplied if _SAFE_REQUEST_ID.match(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled_error", method=request.method, path=request.url.path)
            report_exception(
                Exception("unhandled"),
                component="api",
                method=request.method,
                path=request.url.path,
            )
            response = _error_response(
                500, ErrorCode.INTERNAL_ERROR, "An internal error occurred.", request_id
            )
        response.headers[REQUEST_ID_HEADER] = request_id
        log.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return response

    if settings.cors_allow_origins:
        # Added after the request-context middleware, so it is the outermost layer and
        # answers browser preflights before anything else runs. No credentials/cookies are
        # used (identity is a header), so credentialed CORS stays off.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allow_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=(
                SUPABASE_CORS_ALLOWED_HEADERS
                if settings.auth_mode == "supabase"
                else CORS_ALLOWED_HEADERS
            ),
            expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
            max_age=600,
        )

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        response = _error_response(
            exc.status_code, exc.code, exc.message, getattr(request.state, "request_id", None)
        )
        response.headers.update(getattr(exc, "headers", None) or {})
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Report field locations and messages only; never echo submitted values back.
        problems = jsonable_encoder(
            [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        )
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": ErrorCode.VALIDATION_ERROR.value,
                    "message": "Request validation failed.",
                    "request_id": getattr(request.state, "request_id", None),
                    "details": problems,
                }
            },
        )

    app.include_router(health.router)
    app.include_router(identity.router)
    app.include_router(tickets.router)
    app.include_router(analysis.router)
    app.include_router(actions.router)
    app.include_router(jobs.router)
    app.include_router(organizations.router)
    app.include_router(workspace.router)
    app.include_router(documents.router)
    app.include_router(integrations.router)
    return app
