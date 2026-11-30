"""Public demo access (AUTH_MODE=supabase) end to end through the real API and PostgreSQL.

What is proven here:

* every protected route needs a verified Supabase bearer token; X-Demo-User is refused outright;
* a verified caller (anonymous or permanent) is a read-only visitor of the configured demo tenant
  only - the tenant and role come from server configuration, never from the token or the request;
* visitors can read tickets, run history, runs, proposed actions and audit trails of that tenant;
* visitors cannot start an analysis or approve/reject an action: both are 403 DEMO_READ_ONLY and
  change nothing (no run row, no decision, no simulated effect, no audit event, no provider call);
* the per-subject rate limit answers 429 with Retry-After; a JWKS outage fails closed (503).

The pending action is created by the real workflow with **mocked Groq HTTP replies** (a test
fixture, labelled as such - not a live model output).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.rate_limit import SlidingWindowLimiter
from app.seed import ids
from app.services.identity_service import SupabaseIdentityProvider
from app.services.supabase_auth import SupabaseTokenVerifier
from tests.conftest import ADMIN_URL, make_settings, run_alembic, temporary_database
from tests.support.action_helpers import audit_types, propose, retry_events, scalar, status_of
from tests.support.rag_helpers import seed_and_ingest
from tests.support.supabase_tokens import (
    AUDIENCE,
    ISSUER,
    SUPABASE_URL,
    StaticKeys,
    TokenFactory,
)

NETLIFY = "https://supportlens-demo.netlify.app"
NS_TICKETS = [ids.ticket_id("tenant_northstar", r) for r in ("NS-1001", "NS-1002", "NS-1004")]
OR_TICKETS = [ids.ticket_id("tenant_orbit", r) for r in ("OR-2001", "OR-2002")]
TOKENS = TokenFactory()


class _ExplodingLLM:
    """Any attempt to use the model from a visitor request fails the test loudly."""

    model = "must-not-be-used"

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"LLM touched by a read-only visitor ({name})")


def visitor_app(url: str, *, rate_limit: int = 120, keys: Any = None, **overrides: Any) -> Any:
    settings = make_settings(
        url,
        auth_mode="supabase",
        supabase_url=SUPABASE_URL,
        public_demo_rate_limit_per_minute=rate_limit,
        cors_allow_origins=[NETLIFY],
        **overrides,
    )
    verifier = SupabaseTokenVerifier(
        issuer=ISSUER, audience=AUDIENCE, keys=keys or StaticKeys(TOKENS.jwks())
    )
    provider = SupabaseIdentityProvider(settings, verifier, SlidingWindowLimiter(rate_limit))
    return create_app(settings, llm_service=_ExplodingLLM(), identity_provider=provider)  # type: ignore[arg-type]


def bearer(token: str | None = None, **claims: Any) -> dict[str, str]:
    return {"Authorization": f"Bearer {token or TOKENS.token(**claims)}"}


@pytest.fixture(scope="module")
def adb(admin_available: bool) -> Iterator[str]:
    with temporary_database(ADMIN_URL) as url:
        run_alembic(url, "upgrade", "head")
        assert not seed_and_ingest(url).failed
        yield url


@pytest.fixture(scope="module")
def pending(adb: str) -> tuple[str, dict[str, Any]]:
    """A real pending action produced by the workflow (mocked Groq replies - test fixture)."""
    run_id, action = propose(adb, "NS-1002")
    assert action["approval_status"] == "pending"
    return run_id, action


@pytest.fixture(scope="module")
def visitor(adb: str) -> Iterator[TestClient]:
    with TestClient(visitor_app(adb)) as c:
        yield c


# -- authentication is required --------------------------------------------------------------------------
PROTECTED = [
    ("GET", "/api/v1/me"),
    ("GET", "/api/v1/tickets"),
    ("GET", f"/api/v1/tickets/{NS_TICKETS[0]}"),
    ("GET", f"/api/v1/tickets/{NS_TICKETS[0]}/runs"),
    ("GET", f"/api/v1/runs/{uuid.uuid4()}"),
    ("GET", f"/api/v1/runs/{uuid.uuid4()}/actions"),
    ("GET", f"/api/v1/runs/{uuid.uuid4()}/audit"),
    ("POST", f"/api/v1/tickets/{NS_TICKETS[0]}/analyse"),
]


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_protected_routes_reject_missing_tokens(
    visitor: TestClient, method: str, path: str
) -> None:
    r = visitor.request(method, path)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHENTICATED"
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer not.a.jwt"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer " + TOKENS.token(aud="anon")},
        {"Authorization": "Bearer " + TOKENS.token(role="service_role")},
        {"Authorization": "Bearer " + TOKENS.token(exp=1_000_000_000)},
        {"Authorization": "Bearer " + TOKENS.token(iss="https://other.supabase.co/auth/v1")},
    ],
    ids=["garbage", "basic", "wrong-aud", "service-role", "expired", "wrong-iss"],
)
def test_invalid_tokens_are_rejected(visitor: TestClient, headers: dict[str, str]) -> None:
    assert visitor.get("/api/v1/tickets", headers=headers).status_code == 401


@pytest.mark.parametrize(
    "email", ["ava.agent@northstar.example", "noah.admin@northstar.example", "x@y.z"]
)
def test_the_demo_header_never_authenticates_in_supabase_mode(
    visitor: TestClient, email: str
) -> None:
    alone = visitor.get("/api/v1/tickets", headers={"X-Demo-User": email})
    assert alone.status_code == 401
    # not even alongside a valid token (a client still sending it is misconfigured)
    both = visitor.get("/api/v1/tickets", headers={**bearer(), "X-Demo-User": email})
    assert both.status_code == 401
    assert "X-Demo-User" in both.json()["error"]["message"]


def test_health_and_readiness_stay_public(visitor: TestClient) -> None:
    assert visitor.get("/health").status_code == 200
    assert visitor.get("/ready").status_code == 200


# -- identity and tenant derivation ----------------------------------------------------------------------
@pytest.mark.parametrize("anonymous", [True, False])
def test_me_reports_a_read_only_demo_visitor(visitor: TestClient, anonymous: bool) -> None:
    body = visitor.get("/api/v1/me", headers=bearer(is_anonymous=anonymous)).json()
    assert body["auth_mode"] == "supabase"
    assert body["principal"] == "public_demo_visitor"
    assert body["is_anonymous"] is anonymous
    assert body["read_only"] is True
    assert body["tenant_slug"] == "tenant_northstar"
    assert body["role"] == "support_agent"
    assert body["email"] is None
    assert body["capabilities"]["start_analysis"] is False
    assert body["capabilities"]["decide_actions"] is False
    # Phase 5: a visitor holds no capability at all
    assert not any(body["capabilities"].values())
    assert "read-only" in body["notice"]
    assert "sub" not in body and "subject" not in body


def test_visitors_see_only_the_configured_demo_tenant(visitor: TestClient) -> None:
    listing = visitor.get("/api/v1/tickets", headers=bearer()).json()
    refs = {t["ticket_ref"] for t in listing["items"]}
    assert refs and all(r.startswith("NS-") for r in refs)
    for ticket in NS_TICKETS:
        assert visitor.get(f"/api/v1/tickets/{ticket}", headers=bearer()).status_code == 200
    for ticket in OR_TICKETS:
        r = visitor.get(f"/api/v1/tickets/{ticket}", headers=bearer())
        assert r.status_code == 404
        assert visitor.get(f"/api/v1/tickets/{ticket}/runs", headers=bearer()).status_code == 404


def test_tenant_and_role_cannot_be_chosen_by_the_client(visitor: TestClient) -> None:
    token = TOKENS.token(
        tenant_id="tenant_orbit",
        user_metadata={"role": "support_admin", "tenant": "tenant_orbit"},
        app_metadata={"role": "support_admin"},
    )
    headers = {**bearer(token), "X-Tenant-Id": "tenant_orbit", "X-Role": "support_admin"}
    me = visitor.get("/api/v1/me", headers=headers, params={"tenant_id": "tenant_orbit"}).json()
    assert (me["tenant_slug"], me["role"], me["read_only"]) == (
        "tenant_northstar",
        "support_agent",
        True,
    )
    r = visitor.get(f"/api/v1/tickets/{OR_TICKETS[0]}", headers=headers)
    assert r.status_code == 404


def test_a_different_configured_demo_tenant_is_honoured(adb: str) -> None:
    with TestClient(visitor_app(adb, default_demo_tenant_id="tenant_orbit")) as c:
        refs = {t["ticket_ref"] for t in c.get("/api/v1/tickets", headers=bearer()).json()["items"]}
        assert refs and all(r.startswith("OR-") for r in refs)


def test_an_unknown_demo_tenant_fails_closed(adb: str) -> None:
    with TestClient(visitor_app(adb, default_demo_tenant_id="tenant_missing")) as c:
        r = c.get("/api/v1/tickets", headers=bearer())
        assert r.status_code == 503 and r.json()["error"]["code"] == "NOT_READY"


# -- read paths over real persisted records --------------------------------------------------------------
def test_visitors_can_read_runs_actions_and_audit(
    visitor: TestClient, pending: tuple[str, dict[str, Any]]
) -> None:
    run_id, action = pending
    ticket = ids.ticket_id("tenant_northstar", "NS-1002")
    history = visitor.get(f"/api/v1/tickets/{ticket}/runs", headers=bearer()).json()
    assert run_id in {r["run_id"] for r in history["runs"]}
    run = visitor.get(f"/api/v1/runs/{run_id}", headers=bearer()).json()
    assert [a["action_id"] for a in run["proposed_actions"]] == [action["action_id"]]
    acts = visitor.get(f"/api/v1/runs/{run_id}/actions", headers=bearer()).json()
    assert acts["actions"][0]["approval_status"] == "pending"
    trail = visitor.get(f"/api/v1/runs/{run_id}/audit", headers=bearer()).json()
    assert trail["run_id"] == run_id and trail["events"]


def test_unknown_runs_are_404_for_visitors(visitor: TestClient) -> None:
    assert visitor.get(f"/api/v1/runs/{uuid.uuid4()}", headers=bearer()).status_code == 404


# -- write paths are refused and change nothing ----------------------------------------------------------
def _counts(url: str) -> tuple[int, int, int]:
    return (
        scalar(url, "SELECT count(*) FROM analysis_runs"),
        scalar(url, "SELECT count(*) FROM audit_events"),
        scalar(url, "SELECT count(*) FROM proposed_actions WHERE decision IS NOT NULL"),
    )


@pytest.mark.parametrize("anonymous", [True, False])
@pytest.mark.parametrize("force_refresh", [False, True])
def test_visitors_cannot_start_an_analysis(
    adb: str, visitor: TestClient, anonymous: bool, force_refresh: bool
) -> None:
    before = _counts(adb)
    r = visitor.post(
        f"/api/v1/tickets/{NS_TICKETS[0]}/analyse",
        headers=bearer(is_anonymous=anonymous),
        json={"force_refresh": force_refresh},
    )
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "DEMO_READ_ONLY"
    assert _counts(adb) == before  # no run row, no audit event


def test_visitors_cannot_analyse_another_tenants_ticket_either(
    adb: str, visitor: TestClient
) -> None:
    before = _counts(adb)
    r = visitor.post(f"/api/v1/tickets/{OR_TICKETS[0]}/analyse", headers=bearer())
    assert r.status_code == 403  # refused before any lookup: no existence oracle either
    assert _counts(adb) == before


@pytest.mark.parametrize("decision", ["approve", "reject"])
@pytest.mark.parametrize("anonymous", [True, False])
def test_visitors_cannot_decide_a_real_pending_action(
    adb: str,
    visitor: TestClient,
    pending: tuple[str, dict[str, Any]],
    decision: str,
    anonymous: bool,
) -> None:
    run_id, action = pending
    before = _counts(adb)
    events_before = audit_types(adb, action["action_id"])
    r = visitor.post(
        f"/api/v1/runs/{run_id}/actions/{action['action_id']}/decision",
        headers=bearer(is_anonymous=anonymous),
        json={
            "decision": decision,
            "reason": "visitor attempt",
            "idempotency_key": f"visitor-{uuid.uuid4().hex[:12]}",
        },
    )
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "DEMO_READ_ONLY"
    assert status_of(adb, action["action_id"]) == "pending"
    assert retry_events(adb, action["action_id"]) == 0
    assert audit_types(adb, action["action_id"]) == events_before
    assert _counts(adb) == before


def test_decision_refusal_does_not_reveal_whether_an_action_exists(visitor: TestClient) -> None:
    r = visitor.post(
        f"/api/v1/runs/{uuid.uuid4()}/actions/{uuid.uuid4()}/decision",
        headers=bearer(),
        json={
            "decision": "approve",
            "reason": "visitor attempt",
            "idempotency_key": "visitor-key-0001",
        },
    )
    assert r.status_code == 403 and r.json()["error"]["code"] == "DEMO_READ_ONLY"


# -- abuse and availability ------------------------------------------------------------------------------
def test_requests_beyond_the_per_subject_limit_get_429(adb: str) -> None:
    with TestClient(visitor_app(adb, rate_limit=10)) as c:
        token = TOKENS.token()
        codes = [c.get("/api/v1/me", headers=bearer(token)).status_code for _ in range(10)]
        assert codes == [200] * 10
        limited = c.get("/api/v1/me", headers=bearer(token))
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMITED"
        assert int(limited.headers["retry-after"]) >= 1
        # another session has its own budget
        assert c.get("/api/v1/me", headers=bearer()).status_code == 200


def test_a_jwks_outage_fails_closed(adb: str) -> None:
    with TestClient(visitor_app(adb, keys=StaticKeys(None, unavailable=True))) as c:
        r = c.get("/api/v1/tickets", headers=bearer())
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "AUTH_PROVIDER_UNAVAILABLE"


# -- CORS in supabase mode -------------------------------------------------------------------------------
def _preflight(c: TestClient, headers: str) -> Any:
    return c.options(
        "/api/v1/tickets",
        headers={
            "Origin": NETLIFY,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": headers,
        },
    )


def test_cors_allows_the_bearer_header_and_refuses_the_demo_selector(visitor: TestClient) -> None:
    ok = _preflight(visitor, "authorization,content-type,idempotency-key,x-request-id")
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == NETLIFY
    assert "access-control-allow-credentials" not in ok.headers
    assert _preflight(visitor, "x-demo-user").status_code == 400
    evil = visitor.options(
        "/api/v1/tickets",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in evil.headers
