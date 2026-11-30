"""Phase 5.1/5.2: permanent accounts, organization selection, membership-derived roles, RBAC matrix.

Real API + PostgreSQL + the real Supabase token verifier over locally minted tokens (no network).
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from app.seed import ids
from tests.support.saas import TOKENS, SaasApp, User, anonymous_headers, new_user, scalar, sql
from tests.support.supabase_tokens import AUDIENCE, ISSUER

NS = ids.tenant_id("tenant_northstar")


@pytest.fixture(scope="module")
def saas(saas_db_url: str) -> Iterator[SaasApp]:
    app = SaasApp(saas_db_url)
    yield app
    app.close()


# ------------------------------------------------------------------ authentication (5.1)
def test_missing_malformed_and_badly_signed_tokens_are_401(saas: SaasApp) -> None:
    c = saas.client
    assert c.get("/api/v1/organizations").status_code == 401
    assert (
        c.get("/api/v1/organizations", headers={"Authorization": "Bearer abc"}).status_code == 401
    )
    assert c.get("/api/v1/organizations", headers={"Authorization": "Basic xyz"}).status_code == 401
    rogue = ec.generate_private_key(ec.SECP256R1())
    forged = TOKENS.token(key=rogue, is_anonymous=False, email="x@example.test")
    assert (
        c.get("/api/v1/organizations", headers={"Authorization": f"Bearer {forged}"}).status_code
        == 401
    )


@pytest.mark.parametrize(
    "claims",
    [
        {"iss": "https://evil.supabase.co/auth/v1"},
        {"aud": "service_role"},
        {"exp": 1_000_000_000},
        {"role": "service_role"},
    ],
    ids=["wrong-issuer", "wrong-audience", "expired", "not-authenticated-role"],
)
def test_wrong_issuer_audience_expiry_or_role_is_401(saas: SaasApp, claims: dict) -> None:
    token = TOKENS.token(is_anonymous=False, email="x@example.test", **claims)
    resp = saas.client.get("/api/v1/organizations", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401


def test_hs256_token_signed_with_a_guessable_secret_is_refused(saas: SaasApp) -> None:
    token = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "iss": ISSUER,
            "aud": AUDIENCE,
            "role": "authenticated",
            "exp": 9_999_999_999,
            "iat": 1,
        },
        "secret",
        algorithm="HS256",
        headers={"kid": "test-ec-key"},
    )
    assert (
        saas.client.get(
            "/api/v1/organizations", headers={"Authorization": f"Bearer {token}"}
        ).status_code
        == 401
    )


def test_x_demo_user_never_authenticates_in_supabase_mode(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    resp = saas.client.get(
        "/api/v1/tickets",
        headers={"X-Demo-User": "ava.agent@northstar.example", "X-Organization": org},
    )
    assert resp.status_code == 401
    both = saas.client.get("/api/v1/tickets", headers={**owner.h(org), "X-Demo-User": "x@y.z"})
    assert both.status_code == 401


def test_anonymous_sessions_stay_read_only_demo_and_cannot_use_workspaces(saas: SaasApp) -> None:
    c = saas.client
    me = c.get("/api/v1/me", headers=anonymous_headers()).json()
    assert me["principal_kind"] == "anonymous_demo" and me["read_only"] is True
    assert me["tenant_slug"] == "tenant_northstar"
    assert c.get("/api/v1/organizations", headers=anonymous_headers()).status_code == 403
    assert (
        c.post(
            "/api/v1/organizations", json={"name": "Nope"}, headers=anonymous_headers()
        ).status_code
        == 403
    )
    owner = new_user("owner")
    org = saas.create_org(owner)
    # an anonymous caller naming a real organization is refused, not downgraded
    resp = c.get("/api/v1/tickets", headers=anonymous_headers(org))
    assert resp.status_code == 403 and resp.json()["error"]["code"] == "PERMANENT_ACCOUNT_REQUIRED"


def test_permanent_account_without_membership_keeps_demo_read_only_access(saas: SaasApp) -> None:
    user = new_user("convert")
    me = saas.client.get("/api/v1/me", headers=user.h()).json()
    assert me["principal_kind"] == "permanent_demo" and me["read_only"] is True
    assert me["permanent_account"] is True and me["permissions"] == ["audit.read", "workspace.read"]
    tickets = saas.client.get("/api/v1/tickets", headers=user.h()).json()["items"]
    assert tickets and all(t["ticket_ref"].startswith("NS-") for t in tickets)
    resp = saas.client.post(
        f"/api/v1/tickets/{ids.ticket_id('tenant_northstar', 'NS-1001')}/analyse",
        json={},
        headers=user.h(),
    )
    assert resp.status_code == 403 and resp.json()["error"]["code"] == "DEMO_READ_ONLY"


def test_anonymous_to_permanent_conversion_grants_no_role_by_itself(saas: SaasApp) -> None:
    """Same Supabase subject after linkIdentity/updateUser: still only demo access until invited."""
    sub = str(uuid.uuid4())
    anon = {"Authorization": f"Bearer {TOKENS.token(sub=sub, is_anonymous=True)}"}
    assert saas.client.get("/api/v1/me", headers=anon).json()["read_only"] is True
    converted = User(sub=sub, email=f"conv-{uuid.uuid4().hex[:6]}@example.test")
    me = saas.client.get("/api/v1/me", headers=converted.h()).json()
    assert me["principal_kind"] == "permanent_demo" and me["read_only"] is True
    assert (
        saas.client.get("/api/v1/organizations", headers=converted.h()).json()["organizations"]
        == []
    )


def test_forged_role_tenant_and_metadata_claims_grant_nothing(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    viewer = saas.add_member(owner, org, "viewer", "viewer")
    forged = TOKENS.token(
        sub=viewer.sub,
        email=viewer.email,
        is_anonymous=False,
        user_metadata={"role": "owner", "organization_id": org},
        app_metadata={"role": "owner", "tenant_id": str(NS)},
        org_role="owner",
        tenant_id=str(NS),
    )
    headers = {"Authorization": f"Bearer {forged}", "X-Organization": org}
    me = saas.client.get("/api/v1/me", headers=headers).json()
    assert me["org_role"] == "viewer"
    assert saas.client.get("/api/v1/organization/members", headers=headers).status_code == 403


def test_guessed_or_foreign_organization_ids_are_403_without_leaking(saas: SaasApp) -> None:
    a, b = new_user("a"), new_user("b")
    org_a, org_b = saas.create_org(a, "Org A"), saas.create_org(b, "Org B")
    for selector in (org_b, str(uuid.uuid4()), str(NS), "not-a-uuid", "tenant_northstar"):
        resp = saas.client.get("/api/v1/tickets", headers=a.h(selector))
        assert resp.status_code == 403, selector
        assert resp.json()["error"]["code"] == "ORGANIZATION_ACCESS_DENIED"
        assert "Org B" not in resp.text
    assert saas.client.get("/api/v1/tickets", headers=a.h(org_a)).status_code == 200


def test_deleted_account_tokens_are_refused(saas: SaasApp) -> None:
    user = new_user("leaver")
    assert saas.client.get("/api/v1/me", headers=user.h()).status_code == 200
    resp = saas.client.request(
        "DELETE", "/api/v1/account", json={"confirm": "DELETE MY ACCOUNT"}, headers=user.h()
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["identity_provider"] == "not_configured"
    again = saas.client.get("/api/v1/me", headers=user.h())
    assert again.status_code == 401 and again.json()["error"]["code"] == "ACCOUNT_DELETED"
    email = scalar(saas.url, "SELECT email FROM user_accounts WHERE auth_subject = :s", s=user.sub)
    assert email is None


# ------------------------------------------------------------------ organizations (5.2)
def test_creator_becomes_owner_and_org_is_a_customer_workspace(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner, "Owner Inc")
    me = saas.client.get("/api/v1/me", headers=owner.h(org)).json()
    assert me["principal_kind"] == "saas_member" and me["org_role"] == "owner"
    assert me["organization_kind"] == "customer" and me["read_only"] is False
    detail = saas.client.get("/api/v1/organization", headers=owner.h(org)).json()
    assert (
        detail["name"] == "Owner Inc" and detail["kind"] == "customer" and detail["plan"] == "trial"
    )
    events = [
        r[0]
        for r in sql(saas.url, "SELECT event_type FROM audit_events WHERE tenant_id = :t", t=org)
    ]
    assert "organization.created" in events


def test_body_supplied_owner_or_tenant_fields_are_422(saas: SaasApp) -> None:
    owner = new_user("owner")
    resp = saas.client.post(
        "/api/v1/organizations", json={"name": "X Co", "tenant_id": str(NS)}, headers=owner.h()
    )
    assert resp.status_code == 422
    org = saas.create_org(owner)
    member = new_user("m")
    resp = saas.client.post(
        "/api/v1/organization/invitations",
        json={"email": member.email, "role": "agent", "organization_id": str(NS)},
        headers=owner.h(org),
    )
    assert resp.status_code == 422


def test_invitation_is_single_use_email_bound_and_hashed(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    invitee, stranger = new_user("invitee"), new_user("stranger")
    created = saas.client.post(
        "/api/v1/organization/invitations",
        json={"email": invitee.email.upper(), "role": "agent"},
        headers=owner.h(org),
    ).json()
    token = created["token"]
    assert created["accept_path"].startswith("/invite#token=")  # fragment: never sent to servers
    stored = scalar(
        saas.url,
        "SELECT token_hash FROM invitations WHERE id = :i",
        i=created["invitation"]["invitation_id"],
    )
    assert stored != token and len(stored) == 64
    # forwarded link: another account cannot use it (same uniform error as an unknown token)
    wrong = saas.client.post(
        "/api/v1/invitations/accept", json={"token": token}, headers=stranger.h()
    )
    unknown = saas.client.post(
        "/api/v1/invitations/accept", json={"token": "x" * 43}, headers=stranger.h()
    )
    assert wrong.status_code == unknown.status_code == 404
    assert wrong.json()["error"]["code"] == unknown.json()["error"]["code"] == "INVITATION_INVALID"
    ok = saas.client.post("/api/v1/invitations/accept", json={"token": token}, headers=invitee.h())
    assert ok.status_code == 200 and ok.json()["organization"]["role"] == "agent"
    replay = saas.client.post(
        "/api/v1/invitations/accept", json={"token": token}, headers=invitee.h()
    )
    assert replay.status_code == 404


def test_expired_and_revoked_invitations_cannot_be_accepted(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    a, b = new_user("a"), new_user("b")
    ta = saas.client.post(
        "/api/v1/organization/invitations",
        json={"email": a.email, "role": "viewer"},
        headers=owner.h(org),
    ).json()
    tb = saas.client.post(
        "/api/v1/organization/invitations",
        json={"email": b.email, "role": "viewer"},
        headers=owner.h(org),
    ).json()
    sql(
        saas.url,
        "UPDATE invitations SET created_at = now() - interval '9 days', "
        "expires_at = now() - interval '1 day' WHERE id = :i",
        i=ta["invitation"]["invitation_id"],
    )
    assert (
        saas.client.post(
            "/api/v1/invitations/accept", json={"token": ta["token"]}, headers=a.h()
        ).status_code
        == 404
    )
    assert (
        saas.client.delete(
            f"/api/v1/organization/invitations/{tb['invitation']['invitation_id']}",
            headers=owner.h(org),
        ).status_code
        == 204
    )
    assert (
        saas.client.post(
            "/api/v1/invitations/accept", json={"token": tb["token"]}, headers=b.h()
        ).status_code
        == 404
    )


def test_removed_member_loses_access_on_the_next_request(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    agent = saas.add_member(owner, org, "agent", "agent")
    assert saas.client.get("/api/v1/tickets", headers=agent.h(org)).status_code == 200
    members = saas.client.get("/api/v1/organization/members", headers=owner.h(org)).json()[
        "members"
    ]
    mid = next(m["membership_id"] for m in members if m["email"] == agent.email)
    assert (
        saas.client.delete(f"/api/v1/organization/members/{mid}", headers=owner.h(org)).status_code
        == 204
    )
    assert saas.client.get("/api/v1/tickets", headers=agent.h(org)).status_code == 403


def test_disabled_member_is_refused_and_reenabled_member_works(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    agent = saas.add_member(owner, org, "agent")
    mid = next(
        m["membership_id"]
        for m in saas.client.get("/api/v1/organization/members", headers=owner.h(org)).json()[
            "members"
        ]
        if m["email"] == agent.email
    )
    saas.client.patch(
        f"/api/v1/organization/members/{mid}", json={"status": "disabled"}, headers=owner.h(org)
    )
    assert saas.client.get("/api/v1/tickets", headers=agent.h(org)).status_code == 403
    saas.client.patch(
        f"/api/v1/organization/members/{mid}", json={"status": "active"}, headers=owner.h(org)
    )
    assert saas.client.get("/api/v1/tickets", headers=agent.h(org)).status_code == 200


def test_last_owner_cannot_be_removed_demoted_or_leave(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    me = next(
        m
        for m in saas.client.get("/api/v1/organization/members", headers=owner.h(org)).json()[
            "members"
        ]
        if m["is_you"]
    )
    leave = saas.client.delete(
        f"/api/v1/organization/members/{me['membership_id']}", headers=owner.h(org)
    )
    assert leave.status_code == 409 and leave.json()["error"]["code"] == "LAST_OWNER"
    # a second owner makes leaving possible (safe transfer path)
    second = saas.add_member(owner, org, "owner", "second")
    assert (
        saas.client.delete(
            f"/api/v1/organization/members/{me['membership_id']}", headers=owner.h(org)
        ).status_code
        == 204
    )
    members = saas.client.get("/api/v1/organization/members", headers=second.h(org)).json()[
        "members"
    ]
    assert [m["role"] for m in members] == ["owner"]
    delete_self = saas.client.request(
        "DELETE", "/api/v1/account", json={"confirm": "DELETE MY ACCOUNT"}, headers=second.h()
    )
    assert delete_self.status_code == 409 and delete_self.json()["error"]["code"] == "LAST_OWNER"


def test_concurrent_demotion_of_the_two_owners_leaves_one(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    other = saas.add_member(owner, org, "owner", "co-owner")
    members = saas.client.get("/api/v1/organization/members", headers=owner.h(org)).json()[
        "members"
    ]
    ids_by_email = {m["email"]: m["membership_id"] for m in members}
    results: list[int] = []

    def demote(actor: User, target: str) -> None:
        r = saas.client.patch(
            f"/api/v1/organization/members/{ids_by_email[target]}",
            json={"role": "admin"},
            headers=actor.h(org),
        )
        results.append(r.status_code)

    threads = [
        threading.Thread(target=demote, args=(owner, other.email)),
        threading.Thread(target=demote, args=(other, owner.email)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    owners = scalar(
        saas.url,
        "SELECT count(*) FROM memberships WHERE tenant_id = :t AND role = 'owner' "
        "AND status = 'active'",
        t=org,
    )
    # owner rows are locked for the whole transaction: exactly one demotion wins
    assert owners == 1
    assert sorted(results) == [200, 409]


def test_admins_cannot_touch_owners_or_grant_owner(saas: SaasApp) -> None:
    owner = new_user("owner")
    org = saas.create_org(owner)
    admin = saas.add_member(owner, org, "admin", "admin")
    members = saas.client.get("/api/v1/organization/members", headers=admin.h(org)).json()[
        "members"
    ]
    owner_mid = next(m["membership_id"] for m in members if m["role"] == "owner")
    admin_mid = next(m["membership_id"] for m in members if m["is_you"])
    assert (
        saas.client.patch(
            f"/api/v1/organization/members/{owner_mid}",
            json={"role": "viewer"},
            headers=admin.h(org),
        ).status_code
        == 403
    )
    assert (
        saas.client.delete(
            f"/api/v1/organization/members/{owner_mid}", headers=admin.h(org)
        ).status_code
        == 403
    )
    assert (
        saas.client.patch(
            f"/api/v1/organization/members/{admin_mid}",
            json={"role": "owner"},
            headers=admin.h(org),
        ).status_code
        == 403
    )
    invite_owner = saas.client.post(
        "/api/v1/organization/invitations",
        json={"email": new_user().email, "role": "owner"},
        headers=admin.h(org),
    )
    assert invite_owner.status_code == 403


# ------------------------------------------------------------------ role x endpoint matrix
MATRIX = [
    # (method, path, body, minimum role)
    ("GET", "/api/v1/tickets", None, "viewer"),
    ("GET", "/api/v1/organization", None, "viewer"),
    ("GET", "/api/v1/organization/usage", None, "viewer"),
    ("GET", "/api/v1/organization/audit", None, "viewer"),
    (
        "POST",
        "/api/v1/tickets",
        {"customer_external_ref": "C-9", "subject": "Matrix ticket", "message": "Matrix body text"},
        "agent",
    ),
    ("POST", "/api/v1/customers", {"external_ref": "MX-{n}", "name": "Matrix"}, "agent"),
    ("GET", "/api/v1/organization/members", None, "admin"),
    (
        "POST",
        "/api/v1/organization/invitations",
        {"email": "x{n}@example.test", "role": "viewer"},
        "admin",
    ),
    ("PATCH", "/api/v1/organization", {"data_retention_days": 90}, "admin"),
    ("GET", "/api/v1/organization/export", None, "admin"),
    ("POST", "/api/v1/integrations/zendesk/connect", {"subdomain": "acme"}, "admin"),
]
ORDER = ["viewer", "agent", "admin", "owner"]


@pytest.fixture(scope="module")
def roles(saas: SaasApp) -> tuple[str, dict[str, User]]:
    owner = new_user("owner")
    org = saas.create_org(owner, "Matrix Org")
    users = {"owner": owner}
    for role in ("admin", "agent", "viewer"):
        users[role] = saas.add_member(owner, org, role, role)
    return org, users


@pytest.mark.parametrize(
    "method,path,body,minimum", MATRIX, ids=[f"{m} {p}" for m, p, _b, _r in MATRIX]
)
def test_role_matrix(
    saas: SaasApp,
    roles: tuple[str, dict[str, User]],
    method: str,
    path: str,
    body: dict | None,
    minimum: str,
) -> None:
    org, users = roles
    for role in ORDER:
        payload = None
        if body is not None:
            payload = {
                k: (v.format(n=uuid.uuid4().hex[:6]) if isinstance(v, str) else v)
                for k, v in body.items()
            }
        resp = saas.client.request(method, path, json=payload, headers=users[role].h(org))
        allowed = ORDER.index(role) >= ORDER.index(minimum)
        if allowed:
            # 503 = Zendesk not configured on this server: authorization passed first
            assert resp.status_code in (200, 201, 503), (role, path, resp.text)
        else:
            assert resp.status_code == 403, (role, path, resp.status_code)


def test_only_owners_can_delete_the_organization(
    saas: SaasApp, roles: tuple[str, dict[str, User]]
) -> None:
    org, users = roles
    for role in ("viewer", "agent", "admin"):
        resp = saas.client.request(
            "DELETE",
            "/api/v1/organization",
            json={"confirm_name": "Matrix Org"},
            headers=users[role].h(org),
        )
        assert resp.status_code == 403, role
