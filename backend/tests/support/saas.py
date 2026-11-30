"""Phase 5 SaaS test harness.

* The REAL app (``create_app``) in ``AUTH_MODE=supabase`` with the REAL token verifier over locally
  minted, Supabase-shaped JWTs (``tests/support/supabase_tokens.py``; throwaway keys, no network).
* The REAL Groq SDK adapter on a mocked HTTP boundary (scenario replies; labelled as mocked - not a
  live model) and the REAL Day 2 retrieval service with the fake embedder/reranker.
* The REAL worker (:class:`app.worker.runner.Worker`) driven synchronously by tests.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.agents.llm import build_llm_service
from app.api.main import create_app
from app.core.rate_limit import SlidingWindowLimiter
from app.services.identity_service import SupabaseIdentityProvider
from app.services.integration_service import ClientFactory
from app.services.supabase_auth import SupabaseTokenVerifier
from app.worker.runner import Worker, WorkerDeps
from tests.conftest import make_settings
from tests.support.groq_mock import TEST_KEY, TEST_MODEL, RoutedTransport
from tests.support.rag_helpers import make_service
from tests.support.scenario_llm import SCENARIOS
from tests.support.supabase_tokens import AUDIENCE, ISSUER, SUPABASE_URL, StaticKeys, TokenFactory

TOKENS = TokenFactory()
#: Routes for a ticket with no customer-specific records: classify -> insufficient -> clarification.
CLARIFY_ROUTES = SCENARIOS["NS-1004"]


@dataclass
class User:
    sub: str
    email: str

    def token(self, **claims: Any) -> str:
        return TOKENS.token(sub=self.sub, email=self.email, is_anonymous=False, **claims)

    def h(self, org: str | uuid.UUID | None = None, **extra: str) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.token()}"}
        if org is not None:
            headers["X-Organization"] = str(org)
        headers.update(extra)
        return headers


def new_user(name: str = "user") -> User:
    return User(sub=str(uuid.uuid4()), email=f"{name}-{uuid.uuid4().hex[:8]}@example.test")


def anonymous_headers(org: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {TOKENS.token(is_anonymous=True)}"}
    if org:
        headers["X-Organization"] = org
    return headers


class SaasApp:
    def __init__(
        self,
        url: str,
        *,
        routes: dict[str, Any] | None = None,
        zendesk_client_factory: ClientFactory | None = None,
        **overrides: Any,
    ) -> None:
        self.url = url
        self.transport = RoutedTransport(dict(routes if routes is not None else CLARIFY_ROUTES))
        settings = make_settings(
            url,
            auth_mode="supabase",
            supabase_url=SUPABASE_URL,
            groq_api_key=TEST_KEY,
            llm_model=TEST_MODEL,
            **overrides,
        )
        self.settings = settings
        verifier = SupabaseTokenVerifier(
            issuer=ISSUER, audience=AUDIENCE, keys=StaticKeys(TOKENS.jwks())
        )
        provider = SupabaseIdentityProvider(settings, verifier, SlidingWindowLimiter(100_000))
        llm = build_llm_service(settings, http_client=httpx.Client(transport=self.transport))
        llm._sleep = lambda _s: None  # type: ignore[attr-defined]
        self.app = create_app(
            settings,
            llm_service=llm,
            retrieval_service=make_service(url),
            identity_provider=provider,
            zendesk_client_factory=zendesk_client_factory,
        )
        self.client = TestClient(self.app)
        self.client.__enter__()

    def close(self) -> None:
        self.client.__exit__(None, None, None)

    def worker(self, worker_id: str | None = None) -> Worker:
        deps = WorkerDeps(
            settings=self.settings,
            session_factory=self.app.state.session_factory,
            analysis=self.app.state.analysis_deps,
            integrations=self.app.state.integration_deps,
            store=self.app.state.document_deps.store,
        )
        if worker_id:
            deps.worker_id = worker_id
        return Worker(deps)

    def drain(self, max_jobs: int = 20) -> int:
        worker = self.worker()
        done = 0
        while done < max_jobs and worker.run_once():
            done += 1
        return done

    # -- convenience ---------------------------------------------------------------------
    def create_org(self, owner: User, name: str = "Acme Support") -> str:
        resp = self.client.post("/api/v1/organizations", json={"name": name}, headers=owner.h())
        assert resp.status_code == 201, resp.text
        return str(resp.json()["organization_id"])

    def add_member(self, owner: User, org: str, role: str, name: str = "member") -> User:
        member = new_user(name)
        resp = self.client.post(
            "/api/v1/organization/invitations",
            json={"email": member.email, "role": role},
            headers=owner.h(org),
        )
        assert resp.status_code == 201, resp.text
        token = resp.json()["token"]
        accepted = self.client.post(
            "/api/v1/invitations/accept", json={"token": token}, headers=member.h()
        )
        assert accepted.status_code == 200, accepted.text
        return member

    def create_ticket(self, user: User, org: str, ref: str = "T-1", customer: str = "C-1") -> str:
        resp = self.client.post(
            "/api/v1/tickets",
            json={
                "ticket_ref": ref,
                "customer_external_ref": customer,
                "customer_name": f"Customer {customer}",
                "subject": "Sync stopped working",
                "message": "Our contacts stopped syncing yesterday. Please help.",
            },
            headers=user.h(org),
        )
        assert resp.status_code == 201, resp.text
        return str(resp.json()["id"])


def sql(url: str, statement: str, **params: object) -> list[tuple[Any, ...]]:
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            result = conn.execute(text(statement), params)
            return [tuple(r) for r in result] if result.returns_rows else []
    finally:
        engine.dispose()


def scalar(url: str, statement: str, **params: object) -> Any:
    rows = sql(url, statement, **params)
    return rows[0][0] if rows else None


@contextmanager
def saas_app(url: str, **kwargs: Any) -> Iterator[SaasApp]:
    app = SaasApp(url, **kwargs)
    try:
        yield app
    finally:
        app.close()
