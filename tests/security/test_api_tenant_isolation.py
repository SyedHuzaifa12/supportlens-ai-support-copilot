"""API-level isolation and identity: the server, not the client, decides tenant and role."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.enums import Role
from app.core.exceptions import UnauthenticatedError
from app.seed import ids
from app.services.identity_service import DemoIdentityProvider

NS_AGENT = "ava.agent@northstar.example"
NS_ADMIN = "noah.admin@northstar.example"
OR_AGENT = "omar.agent@orbit.example"
OR_ADMIN = "olivia.admin@orbit.example"


def headers(email: str) -> dict[str, str]:
    return {"X-Demo-User": email}


NS_TICKETS = [
    ids.ticket_id("tenant_northstar", r)
    for r in ("NS-1001", "NS-1002", "NS-1003", "NS-1004", "NS-0911")
]
OR_TICKETS = [ids.ticket_id("tenant_orbit", r) for r in ("OR-2001", "OR-2002")]


@pytest.mark.parametrize("ticket_id", NS_TICKETS, ids=lambda t: str(t)[:8])
def test_orbit_users_cannot_read_any_northstar_ticket(
    client: TestClient, ticket_id: uuid.UUID
) -> None:
    owner = client.get(f"/api/v1/tickets/{ticket_id}", headers=headers(NS_AGENT))
    assert owner.status_code == 200  # positive control
    for email in (OR_AGENT, OR_ADMIN):  # admins get no cross-tenant privilege either
        r = client.get(f"/api/v1/tickets/{ticket_id}", headers=headers(email))
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "TICKET_NOT_FOUND"


@pytest.mark.parametrize("ticket_id", OR_TICKETS, ids=lambda t: str(t)[:8])
def test_northstar_users_cannot_read_any_orbit_ticket(
    client: TestClient, ticket_id: uuid.UUID
) -> None:
    assert client.get(f"/api/v1/tickets/{ticket_id}", headers=headers(OR_AGENT)).status_code == 200
    for email in (NS_AGENT, NS_ADMIN):
        assert client.get(f"/api/v1/tickets/{ticket_id}", headers=headers(email)).status_code == 404


def test_cross_tenant_404_is_indistinguishable_from_nonexistent(client: TestClient) -> None:
    """No existence oracle: a real foreign ticket and a random id look identical."""
    foreign = client.get(f"/api/v1/tickets/{NS_TICKETS[0]}", headers=headers(OR_AGENT))
    missing = client.get(f"/api/v1/tickets/{uuid.uuid4()}", headers=headers(OR_AGENT))
    assert foreign.status_code == missing.status_code == 404
    strip = lambda r: {k: v for k, v in r.json()["error"].items() if k != "request_id"}  # noqa: E731
    assert strip(foreign) == strip(missing)


def test_listings_are_disjoint_between_tenants(client: TestClient) -> None:
    ns = {
        t["id"]
        for t in client.get("/api/v1/tickets?limit=200", headers=headers(NS_AGENT)).json()["items"]
    }
    orb = {
        t["id"]
        for t in client.get("/api/v1/tickets?limit=200", headers=headers(OR_AGENT)).json()["items"]
    }
    assert ns and orb and not (ns & orb)


@pytest.mark.parametrize(
    ("params", "extra_headers"),
    [
        ("?tenant_id=tenant_orbit", {}),
        ("?tenant=tenant_orbit&tenant_slug=tenant_orbit", {}),
        ("", {"X-Tenant-Id": "tenant_orbit"}),
        ("", {"X-Tenant": str(ids.tenant_id("tenant_orbit"))}),
        ("", {"X-Role": "support_admin", "X-User-Role": "support_admin"}),
    ],
)
def test_client_supplied_tenant_or_role_is_ignored(
    client: TestClient, params: str, extra_headers: dict[str, str]
) -> None:
    r = client.get(f"/api/v1/tickets{params}", headers={**headers(NS_AGENT), **extra_headers})
    refs = {t["ticket_ref"][:2] for t in r.json()["items"]}
    assert r.status_code == 200 and refs == {"NS"}


def test_tenant_id_in_a_request_body_has_no_effect_on_a_get(client: TestClient) -> None:
    r = client.request(
        "GET",
        "/api/v1/tickets",
        json={"tenant_id": str(ids.tenant_id("tenant_orbit"))},
        headers=headers(NS_AGENT),
    )
    assert {t["ticket_ref"][:2] for t in r.json()["items"]} == {"NS"}


# -- identity ----------------------------------------------------
@pytest.mark.parametrize(
    "claimed", ["mallory@evil.example", "AVA.AGENT@NORTHSTAR.EXAMPLE.evil", " ", "' OR 1=1 --"]
)
def test_unknown_demo_users_are_rejected(client: TestClient, claimed: str) -> None:
    r = client.get("/api/v1/tickets", headers=headers(claimed))
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHENTICATED"


def test_demo_user_email_matching_is_case_insensitive_and_resolves_tenant(
    client: TestClient,
) -> None:
    r = client.get("/api/v1/tickets", headers=headers("OMAR.AGENT@ORBIT.EXAMPLE"))
    assert r.status_code == 200
    assert {t["ticket_ref"][:2] for t in r.json()["items"]} == {"OR"}


def test_no_header_uses_the_configured_default_tenant(
    make_client: Callable[..., TestClient],
) -> None:
    orbit_default = make_client(default_demo_tenant_id="tenant_orbit")
    refs = {t["ticket_ref"][:2] for t in orbit_default.get("/api/v1/tickets").json()["items"]}
    assert refs == {"OR"}


def test_unknown_default_tenant_fails_closed(make_client: Callable[..., TestClient]) -> None:
    r = make_client(default_demo_tenant_id="tenant_nonexistent").get("/api/v1/tickets")
    assert r.status_code == 401


def test_with_demo_auth_disabled_every_request_is_rejected(
    make_client: Callable[..., TestClient],
) -> None:
    c = make_client(demo_auth_mode=False)
    assert c.get("/api/v1/tickets").status_code == 401
    assert c.get("/api/v1/tickets", headers=headers(NS_AGENT)).status_code == 401
    assert c.get(f"/api/v1/tickets/{NS_TICKETS[0]}", headers=headers(NS_ADMIN)).status_code == 401
    # health endpoints stay available
    assert c.get("/health").status_code == 200


def test_identity_provider_derives_tenant_and_role_from_the_user_record(
    db_session: Session,
) -> None:
    provider = DemoIdentityProvider(
        Settings(_env_file=None, database_url="postgresql+psycopg://u:p@h/d")
    )  # type: ignore[call-arg]
    cases = {
        NS_AGENT: ("tenant_northstar", Role.SUPPORT_AGENT),
        NS_ADMIN: ("tenant_northstar", Role.SUPPORT_ADMIN),
        OR_AGENT: ("tenant_orbit", Role.SUPPORT_AGENT),
        OR_ADMIN: ("tenant_orbit", Role.SUPPORT_ADMIN),
    }
    for email, (slug, role) in cases.items():
        ctx = provider.resolve(db_session, email)
        assert (ctx.tenant_slug, ctx.role) == (slug, role)
        assert ctx.tenant_id == ids.tenant_id(slug)
        assert ctx.user_id == ids.user_id(email)


def test_inactive_demo_user_is_rejected(db_session: Session) -> None:
    from sqlalchemy import text

    db_session.execute(
        text("UPDATE demo_users SET is_active = false WHERE email = :e"), {"e": NS_AGENT}
    )
    provider = DemoIdentityProvider(
        Settings(_env_file=None, database_url="postgresql+psycopg://u:p@h/d")
    )  # type: ignore[call-arg]
    with pytest.raises(UnauthenticatedError):
        provider.resolve(db_session, NS_AGENT)
    # the default-user path skips inactive agents too (only ava is an agent in Northstar)
    with pytest.raises(UnauthenticatedError):
        provider.resolve(db_session, None)


def test_error_payloads_carry_request_id_and_never_internal_detail(client: TestClient) -> None:
    r = client.get(
        f"/api/v1/tickets/{uuid.uuid4()}",
        headers={**headers(NS_AGENT), "X-Request-ID": "audit-trace-0001"},
    )
    assert r.headers["X-Request-ID"] == "audit-trace-0001"
    assert r.json()["error"]["request_id"] == "audit-trace-0001"
    for leak in ("Traceback", "sqlalchemy", "psycopg", "SELECT "):
        assert leak not in r.text
