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
from fastapi.responses import JSONResponse

from app.agents.llm import GroqLLMService, build_llm_service
from app.api.dependencies import build_default_identity_provider
from app.api.routes import analysis, health, tickets
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, ErrorCode
from app.core.lazy import LazyProvider
from app.core.logging import configure_logging, get_logger
from app.db.session import create_db_engine, create_session_factory
from app.rag.factory import build_retrieval_service
from app.rag.pipeline import RetrievalService
from app.services.analysis_service import AnalysisDeps

log = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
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
    llm_service: GroqLLMService | None = None,
    retrieval_service: RetrievalService | None = None,
) -> FastAPI:
    """Application factory.

    ``llm_service`` / ``retrieval_service`` are dependency-injection seams. By default the real
    Groq client and the real Day 2 retrieval service are built lazily on first use; tests inject
    the *same real classes* wired to a mocked HTTP transport / test adapters.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    engine = create_db_engine(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        log.info("startup", config=settings.public_view())
        if not settings.llm_configured:
            # Not an error: Day-1 features need no LLM. Analysis (Day 3) will report this
            # state explicitly rather than pretending a live model is available.
            log.warning("llm_not_configured", provider=settings.llm_provider)
        yield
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
    app.state.identity_provider = build_default_identity_provider(settings)
    app.state.analysis_deps = AnalysisDeps(
        settings=settings,
        session_factory=app.state.session_factory,
        llm_provider=LazyProvider(lambda: build_llm_service(settings), preset=llm_service),
        retrieval_provider=LazyProvider(
            lambda: build_retrieval_service(settings), preset=retrieval_service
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

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return _error_response(
            exc.status_code, exc.code, exc.message, getattr(request.state, "request_id", None)
        )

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
    app.include_router(tickets.router)
    app.include_router(analysis.router)
    return app
