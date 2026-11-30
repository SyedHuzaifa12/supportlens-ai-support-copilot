"""Build API clients wired for workflow tests: the REAL Groq SDK on a mocked HTTP boundary, the
REAL Day 2 RetrievalService (with the test embedding/reranker adapters), a fixed clock."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.agents.llm import build_llm_service
from app.api.main import create_app
from app.seed import ids
from tests.conftest import make_settings
from tests.support.gemini_mock import TEST_FALLBACK_MODEL, TEST_GOOGLE_KEY
from tests.support.groq_mock import TEST_KEY, TEST_MODEL, RoutedTransport, Step
from tests.support.rag_helpers import make_service
from tests.support.scenario_llm import SCENARIOS

#: "Now" of the synthetic dataset (tickets were created on 2026-11-17).
NOW = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)
ORBIT_AGENT = {"X-Demo-User": "omar.agent@orbit.example"}
#: Total model attempts when every reply is invalid: the first try plus the configured repairs.
MAX_ATTEMPTS = 1 + make_settings("postgresql+psycopg://u:p@h/d").llm_max_repair_attempts
NS_AGENT = {"X-Demo-User": "ava.agent@northstar.example"}


def ticket_id(ref: str, tenant: str = "tenant_northstar") -> str:
    return str(ids.ticket_id(tenant, ref))


def routes_for(ref: str, **overrides: Step | list[Step]) -> dict[str, Step | list[Step]]:
    routes: dict[str, Step | list[Step]] = dict(SCENARIOS[ref])  # type: ignore[arg-type]
    routes.update(overrides)
    return routes


def make_client(
    db_url: str,
    transport: httpx.BaseTransport,
    *,
    clock: Callable[[], datetime] | None = None,
    fallback_transport: httpx.BaseTransport | None = None,
    **settings_overrides: Any,
) -> TestClient:
    """``fallback_transport`` (a Gemini HTTP boundary) switches the Gemini fallback on."""
    if fallback_transport is not None:
        settings_overrides.update(
            google_api_key=TEST_GOOGLE_KEY,
            llm_fallback_provider="google",
            llm_fallback_model=TEST_FALLBACK_MODEL,
        )
    settings = make_settings(
        db_url, groq_api_key=TEST_KEY, llm_model=TEST_MODEL, **settings_overrides
    )
    llm = build_llm_service(
        settings,
        http_client=httpx.Client(transport=transport),
        fallback_http_client=(
            httpx.Client(transport=fallback_transport) if fallback_transport else None
        ),
    )
    for part in (llm, getattr(llm, "_primary", None), getattr(llm, "_fallback", None)):
        if part is not None:
            part._sleep = lambda _s: None  # type: ignore[attr-defined]  # never really sleep
    app = create_app(settings, llm_service=llm, retrieval_service=make_service(db_url))
    app.state.analysis_deps.clock = clock or (lambda: NOW)
    client = TestClient(app)
    client.__enter__()
    return client


def scenario_client(db_url: str, ref: str, **overrides: Any) -> tuple[TestClient, RoutedTransport]:
    transport = RoutedTransport(routes_for(ref, **overrides))
    return make_client(db_url, transport), transport


def analyse(
    client: TestClient,
    ref: str,
    *,
    headers: dict[str, str] | None = None,
    force: bool = True,
    tenant: str = "tenant_northstar",
) -> dict[str, Any]:
    resp = client.post(
        f"/api/v1/tickets/{ticket_id(ref, tenant)}/analyse",
        json={"force_refresh": force},
        headers=headers or {},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()  # type: ignore[no-any-return]


def get_run(
    client: TestClient, run_id: str, *, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    resp = client.get(f"/api/v1/runs/{run_id}", headers=headers or {})
    assert resp.status_code == 200, resp.text
    return resp.json()  # type: ignore[no-any-return]


def db_scalar(url: str, sql: str, **params: object) -> Any:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return conn.execute(text(sql), params).scalar_one()
    finally:
        engine.dispose()


def new_run_id() -> uuid.UUID:
    return uuid.uuid4()
