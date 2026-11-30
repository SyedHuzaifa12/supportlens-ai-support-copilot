"""Phase 5.4 Zendesk integration against an in-process FAKE Zendesk (``httpx.MockTransport``).

This is mocked verification of the code paths (OAuth state/PKCE, encryption, refresh, sync, rate
limits, webhooks, the approved write). It is NOT verification against a real Zendesk sandbox - that
remains BLOCKED on a design-partner sandbox account (docs/23).
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from app.core.crypto import generate_key
from app.integrations.zendesk import ZendeskClient
from app.services.integration_service import zendesk_signature
from tests.support.saas import SaasApp, anonymous_headers, new_user, scalar, sql

REDIRECT = "http://localhost:5173/integrations/zendesk/callback"


class FakeZendesk:
    def __init__(self) -> None:
        self.access = "zd-access-1"
        self.refresh = "zd-refresh-1"
        self.revoked = False
        self.rate_limit_next = 0
        self.notes: list[dict[str, Any]] = []
        self.calls: list[str] = []
        self.verifier_challenges: list[str] = []
        self.tickets = [
            {
                "id": 101,
                "subject": "Login fails",
                "description": "Cannot log in",
                "status": "open",
                "priority": "high",
                "requester_id": 7,
                "organization_id": 70,
                "created_at": "2026-11-20T10:00:00Z",
            },
            {
                "id": 102,
                "subject": "Export slow",
                "description": "Exports take an hour",
                "status": "pending",
                "priority": None,
                "requester_id": 8,
                "organization_id": None,
                "created_at": "2026-11-21T10:00:00Z",
            },
            {
                "id": 103,
                "subject": "Gone",
                "description": "x",
                "status": "deleted",
                "requester_id": 8,
            },
            {
                "id": 104,
                "subject": "Solved one",
                "description": "Fixed",
                "status": "solved",
                "priority": "low",
                "requester_id": 8,
                "created_at": "2026-11-22T10:00:00Z",
            },
        ]

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append(f"{request.method} {path}")
        if path == "/oauth/tokens":
            body = json.loads(request.content)
            if body["grant_type"] == "authorization_code":
                if body["code"] != "good-code" or body["redirect_uri"] != REDIRECT:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                self.verifier_challenges.append(
                    base64.urlsafe_b64encode(
                        hashlib.sha256(body["code_verifier"].encode()).digest()
                    )
                    .decode()
                    .rstrip("=")
                )
            elif body["grant_type"] == "refresh_token":
                if body["refresh_token"] != self.refresh:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                self.access, self.refresh = "zd-access-2", "zd-refresh-2"
            return httpx.Response(
                200,
                json={
                    "access_token": self.access,
                    "refresh_token": self.refresh,
                    "expires_in": 7200,
                    "token_type": "bearer",
                    "scope": "tickets:read users:read organizations:read tickets:write",
                },
            )
        if request.headers.get("Authorization") != f"Bearer {self.access}" or self.revoked:
            return httpx.Response(401, json={"error": "invalid_token"})
        if self.rate_limit_next:
            self.rate_limit_next -= 1
            return httpx.Response(429, headers={"Retry-After": "7"})
        if path == "/api/v2/oauth/tokens/current.json" and request.method == "DELETE":
            self.revoked = True
            return httpx.Response(204)
        if path == "/api/v2/users/me.json":
            return httpx.Response(200, json={"user": {"id": 1}})
        if path == "/api/v2/incremental/tickets/cursor.json":
            q = parse_qs(request.url.query.decode())
            start = int(q.get("cursor", ["0"])[0])
            page = self.tickets[start : start + 2]
            nxt = start + 2
            return httpx.Response(
                200,
                json={
                    "tickets": page,
                    "after_cursor": str(nxt),
                    "end_of_stream": nxt >= len(self.tickets),
                },
            )
        if path.endswith("/show_many.json"):
            kind = path.split("/")[3]
            ids = [int(i) for i in parse_qs(request.url.query.decode())["ids"][0].split(",")]
            return httpx.Response(200, json={kind: [{"id": i, "name": f"{kind}-{i}"} for i in ids]})
        if path.endswith("/comments.json"):
            tid = int(path.split("/")[4])
            return httpx.Response(
                200,
                json={
                    "comments": [
                        {
                            "id": tid * 10 + 1,
                            "author_id": 7,
                            "plain_body": "first",
                            "public": True,
                            "created_at": "2026-11-20T10:00:00Z",
                        },
                        {
                            "id": tid * 10 + 2,
                            "author_id": 99,
                            "plain_body": "agent note",
                            "public": False,
                        },
                    ],
                    "meta": {"has_more": False},
                },
            )
        if request.method == "PUT" and path.startswith("/api/v2/tickets/"):
            self.notes.append(json.loads(request.content))
            return httpx.Response(200, json={"audit": {"id": 555}})
        return httpx.Response(404)


@pytest.fixture
def env(saas_db_url: str) -> Iterator[tuple[SaasApp, FakeZendesk]]:
    sql(
        saas_db_url,
        "UPDATE background_jobs SET status = 'cancelled', finished_at = now() "
        "WHERE status IN ('queued', 'running')",
    )
    fake = FakeZendesk()

    def factory(sub: str) -> ZendeskClient:
        return ZendeskClient(
            sub,
            client_id="cid",
            client_secret="csec",
            http=httpx.Client(transport=httpx.MockTransport(fake.handler)),
        )

    app = SaasApp(
        saas_db_url,
        zendesk_client_factory=factory,
        zendesk_client_id="cid",
        zendesk_client_secret="csec",
        zendesk_redirect_uri=REDIRECT,
        integration_encryption_keys=generate_key("k1"),
        zendesk_note_write_enabled=True,
        write_rate_limit_per_org_per_minute=1000,
        job_retry_base_seconds=1,
    )
    yield app, fake
    app.close()


def connect(s: SaasApp, user: Any, org: str, subdomain: str = "acme") -> dict[str, Any]:
    start = s.client.post(
        "/api/v1/integrations/zendesk/connect", json={"subdomain": subdomain}, headers=user.h(org)
    )
    assert start.status_code == 200, start.text
    url = urlparse(start.json()["authorize_url"])
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert url.netloc == f"{subdomain}.zendesk.com" and q["code_challenge_method"] == "S256"
    assert "tickets:write" in q["scope"]  # note write enabled in this fixture
    done = s.client.post(
        "/api/v1/integrations/zendesk/callback",
        json={"code": "good-code", "state": q["state"]},
        headers=user.h(org),
    )
    assert done.status_code == 200, done.text
    return {"state": q["state"], "challenge": q["code_challenge"], **done.json()}


def run_jobs(s: SaasApp) -> None:
    sql(s.url, "UPDATE background_jobs SET run_after = now() WHERE status = 'queued'")
    s.drain()


def test_oauth_connect_stores_only_ciphertext_and_returns_no_credentials(env: Any) -> None:
    s, fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    conn = connect(s, owner, org)
    assert conn["status"] == "connected" and fake.verifier_challenges == [conn["challenge"]]  # PKCE
    stored = sql(
        s.url,
        "SELECT access_token_enc, refresh_token_enc FROM integration_connections WHERE id = :c",
        c=conn["connection_id"],
    )[0]
    assert all(v.startswith("v1.k1.") and "zd-" not in v for v in stored)
    listing = s.client.get("/api/v1/integrations", headers=owner.h(org))
    assert (
        "zd-access" not in listing.text
        and "zd-refresh" not in listing.text
        and "_enc" not in listing.text
    )
    assert (
        s.client.post(
            f"/api/v1/integrations/{conn['connection_id']}/test", headers=owner.h(org)
        ).json()["status"]
        == "connected"
    )


def test_oauth_state_is_single_use_and_bound_to_org_and_account(env: Any) -> None:
    s, _fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    admin = s.add_member(owner, org, "admin", "admin")
    start = s.client.post(
        "/api/v1/integrations/zendesk/connect", json={"subdomain": "acme"}, headers=owner.h(org)
    )
    state = parse_qs(urlparse(start.json()["authorize_url"]).query)["state"][0]
    body = {"code": "good-code", "state": state}
    other_owner = new_user("other")
    other_org = s.create_org(other_owner)
    # another organization (CSRF / login-CSRF) and another member of the same org are refused
    assert (
        s.client.post(
            "/api/v1/integrations/zendesk/callback", json=body, headers=other_owner.h(other_org)
        ).status_code
        == 400
    )
    assert (
        s.client.post(
            "/api/v1/integrations/zendesk/callback", json=body, headers=admin.h(org)
        ).status_code
        == 400
    )
    assert (
        s.client.post(
            "/api/v1/integrations/zendesk/callback",
            json={"code": "good-code", "state": "f" * 43},
            headers=owner.h(org),
        ).status_code
        == 400
    )
    assert (
        s.client.post(
            "/api/v1/integrations/zendesk/callback", json=body, headers=owner.h(org)
        ).status_code
        == 200
    )
    replay = s.client.post("/api/v1/integrations/zendesk/callback", json=body, headers=owner.h(org))
    assert replay.status_code == 400 and replay.json()["error"]["code"] == "OAUTH_STATE_INVALID"


def test_expired_state_and_rejected_code_fail_safely(env: Any) -> None:
    s, _fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    start = s.client.post(
        "/api/v1/integrations/zendesk/connect", json={"subdomain": "acme"}, headers=owner.h(org)
    )
    state = parse_qs(urlparse(start.json()["authorize_url"]).query)["state"][0]
    sql(
        s.url,
        "UPDATE oauth_states SET expires_at = now() - interval '1 minute' WHERE tenant_id = :t",
        t=org,
    )
    assert (
        s.client.post(
            "/api/v1/integrations/zendesk/callback",
            json={"code": "good-code", "state": state},
            headers=owner.h(org),
        ).status_code
        == 400
    )
    start = s.client.post(
        "/api/v1/integrations/zendesk/connect", json={"subdomain": "acme"}, headers=owner.h(org)
    )
    state = parse_qs(urlparse(start.json()["authorize_url"]).query)["state"][0]
    bad = s.client.post(
        "/api/v1/integrations/zendesk/callback",
        json={"code": "stolen-code", "state": state},
        headers=owner.h(org),
    )
    assert bad.status_code == 502 and "zd-" not in bad.text
    assert (
        scalar(s.url, "SELECT status FROM integration_connections WHERE tenant_id = :t", t=org)
        == "error"
    )


def test_sync_paginates_backs_off_on_429_and_is_idempotent(env: Any) -> None:
    s, fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    conn = connect(s, owner, org)
    fake.rate_limit_next = 1
    job = s.client.post(
        f"/api/v1/integrations/{conn['connection_id']}/sync", headers=owner.h(org)
    ).json()
    assert job["already_queued"] is False
    s.worker().run_once()
    row = sql(
        s.url,
        "SELECT status, last_error_code, run_after > now() + interval '5 seconds' "
        "FROM background_jobs WHERE id = :j",
        j=job["job"]["job_id"],
    )
    assert row == [("queued", "ZENDESK_RATE_LIMITED", True)]  # Retry-After honoured
    run_jobs(s)
    tickets = sql(
        s.url,
        "SELECT ticket_ref, status, priority, external_id FROM tickets WHERE tenant_id = :t "
        "ORDER BY external_id",
        t=org,
    )
    assert tickets == [
        ("ZD-101", "open", "high", "101"),
        ("ZD-102", "in_progress", "normal", "102"),
        ("ZD-104", "resolved", "low", "104"),
    ]  # 103 was deleted at Zendesk
    customers = {
        r[0] for r in sql(s.url, "SELECT external_ref FROM customers WHERE tenant_id = :t", t=org)
    }
    assert customers == {"zd-org-70", "zd-user-8"}
    internal = sql(
        s.url,
        "SELECT is_internal FROM ticket_messages WHERE tenant_id = :t ORDER BY external_id",
        t=org,
    )
    assert [r[0] for r in internal][:2] == [False, True]
    # a full re-export creates no duplicates
    sql(
        s.url,
        "UPDATE integration_connections SET sync_cursor = NULL WHERE id = :c",
        c=conn["connection_id"],
    )
    s.client.post(f"/api/v1/integrations/{conn['connection_id']}/sync", headers=owner.h(org))
    run_jobs(s)
    assert scalar(s.url, "SELECT count(*) FROM tickets WHERE tenant_id = :t", t=org) == 3
    assert scalar(s.url, "SELECT count(*) FROM ticket_messages WHERE tenant_id = :t", t=org) == 6
    assert (
        scalar(
            s.url,
            "SELECT sum(quantity) FROM usage_records WHERE tenant_id = :t AND kind = 'integration_sync'",
            t=org,
        )
        == 6
    )


def test_expired_token_is_refreshed_and_revoked_token_marks_the_connection(env: Any) -> None:
    s, fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    conn = connect(s, owner, org)
    sql(
        s.url,
        "UPDATE integration_connections SET token_expires_at = now() - interval '1 minute' WHERE id = :c",
        c=conn["connection_id"],
    )
    assert (
        s.client.post(
            f"/api/v1/integrations/{conn['connection_id']}/test", headers=owner.h(org)
        ).json()["status"]
        == "connected"
    )
    assert fake.access == "zd-access-2"  # refresh grant used; new pair stored encrypted
    fake.revoked = True
    s.client.post(f"/api/v1/integrations/{conn['connection_id']}/sync", headers=owner.h(org))
    run_jobs(s)
    state = sql(
        s.url,
        "SELECT status, last_error_code FROM integration_connections WHERE id = :c",
        c=conn["connection_id"],
    )
    assert state == [("error", "ZENDESK_AUTH_REVOKED")]
    assert (
        scalar(
            s.url,
            "SELECT status FROM background_jobs WHERE connection_id = :c ORDER BY created_at DESC LIMIT 1",
            c=conn["connection_id"],
        )
        == "failed"
    )


def test_ciphertext_moved_to_another_org_does_not_decrypt(env: Any) -> None:
    s, _fake = env
    a, b = new_user("a"), new_user("b")
    org_a, org_b = s.create_org(a), s.create_org(b)
    ca, cb = connect(s, a, org_a), connect(s, b, org_b, "beta")
    sql(
        s.url,
        "UPDATE integration_connections SET access_token_enc = (SELECT access_token_enc FROM "
        "integration_connections WHERE id = :a), token_expires_at = NULL WHERE id = :b",
        a=ca["connection_id"],
        b=cb["connection_id"],
    )
    tested = s.client.post(
        f"/api/v1/integrations/{cb['connection_id']}/test", headers=b.h(org_b)
    ).json()
    assert tested["status"] == "error" and tested["last_error_code"] == "ZENDESK_AUTH_REVOKED"


def test_disconnect_revokes_and_wipes_and_other_orgs_cannot_touch_a_connection(env: Any) -> None:
    s, fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    conn = connect(s, owner, org)
    intruder = new_user("intruder")
    other = s.create_org(intruder)
    for action in ("test", "sync", "disconnect"):
        assert (
            s.client.post(
                f"/api/v1/integrations/{conn['connection_id']}/{action}", headers=intruder.h(other)
            ).status_code
            == 404
        )
    assert (
        s.client.get("/api/v1/integrations", headers=intruder.h(other)).json()["connections"] == []
    )
    agent = s.add_member(owner, org, "agent", "agent")
    assert (
        s.client.post(
            f"/api/v1/integrations/{conn['connection_id']}/disconnect", headers=agent.h(org)
        ).status_code
        == 403
    )
    done = s.client.post(
        f"/api/v1/integrations/{conn['connection_id']}/disconnect", headers=owner.h(org)
    )
    assert done.status_code == 200 and done.json()["status"] == "disconnected" and fake.revoked
    creds = sql(
        s.url,
        "SELECT access_token_enc, refresh_token_enc, webhook_secret_enc FROM integration_connections "
        "WHERE id = :c",
        c=conn["connection_id"],
    )
    assert creds == [(None, None, None)]


def test_public_demo_never_sees_customer_integrations(env: Any) -> None:
    s, _fake = env
    owner = new_user("owner")
    connect(s, owner, s.create_org(owner))
    for headers in (anonymous_headers(), new_user("visitor").h()):
        body = s.client.get("/api/v1/integrations", headers=headers).json()
        assert body == {"zendesk_configured": False, "connections": []}


def _signed(
    secret: str, body: bytes, *, ts: str | None = None, invocation: str | None = None
) -> dict[str, str]:
    ts = ts or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return {
        "X-Zendesk-Webhook-Signature": zendesk_signature(secret, ts, body),
        "X-Zendesk-Webhook-Signature-Timestamp": ts,
        "X-Zendesk-Webhook-Invocation-Id": invocation or uuid.uuid4().hex,
        "Content-Type": "application/json",
    }


def test_webhooks_are_signature_verified_replay_safe_and_coalesced(env: Any) -> None:
    s, _fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    conn = connect(s, owner, org)
    cid = conn["connection_id"]
    secret = "whsec-" + uuid.uuid4().hex
    path = f"/api/v1/webhooks/zendesk/{cid}"
    body = b'{"type":"zen:event-type:ticket.created"}'
    assert (
        s.client.post(path, content=body, headers=_signed(secret, body)).status_code == 401
    )  # no secret yet
    assert (
        s.client.post(
            f"/api/v1/integrations/{cid}/webhook-secret",
            json={"secret": secret},
            headers=owner.h(org),
        ).status_code
        == 200
    )
    first = _signed(secret, body, invocation="inv-1")
    assert s.client.post(path, content=body, headers=first).json() == {"status": "accepted"}
    assert s.client.post(path, content=body, headers=first).json() == {"status": "duplicate"}
    assert s.client.post(
        path, content=body, headers=_signed(secret, body, invocation="inv-2")
    ).json() == {"status": "accepted"}
    assert (
        scalar(
            s.url,
            "SELECT count(*) FROM background_jobs WHERE connection_id = :c AND status = 'queued'",
            c=cid,
        )
        == 1
    )
    assert (
        s.client.post(path, content=body + b" ", headers=_signed(secret, body)).status_code == 401
    )  # tampered
    assert (
        s.client.post(path, content=body, headers=_signed("wrong-secret-xxxxxx", body)).status_code
        == 401
    )
    stale = _signed(secret, body, ts="2026-01-01T00:00:00Z")
    assert s.client.post(path, content=body, headers=stale).status_code == 401
    assert (
        s.client.post(
            f"/api/v1/webhooks/zendesk/{uuid.uuid4()}", content=body, headers=_signed(secret, body)
        ).status_code
        == 401
    )
    assert "whsec" not in s.client.get("/api/v1/integrations", headers=owner.h(org)).text


def _reviewable_run(s: SaasApp, org: str, ticket_id: str) -> str:
    run_id = str(uuid.uuid4())
    result = {
        "resolution": {
            "resolution_summary": "Rotate the API token.",
            "customer_reply_draft": "Hello, please re-authorise the connector.",
        }
    }
    sql(
        s.url,
        "INSERT INTO analysis_runs (id, tenant_id, ticket_id, status, input_snapshot, result) "
        "VALUES (:i, :t, :k, 'COMPLETED_AWAITING_REVIEW', '{}'::jsonb, CAST(:r AS jsonb))",
        i=run_id,
        t=org,
        k=ticket_id,
        r=json.dumps(result),
    )
    return run_id


def test_internal_note_is_posted_exactly_once_under_concurrent_approvals(env: Any) -> None:
    s, fake = env
    owner = new_user("owner")
    org = s.create_org(owner)
    agent = s.add_member(owner, org, "agent", "agent")
    viewer = s.add_member(owner, org, "viewer", "viewer")
    conn = connect(s, owner, org)
    s.client.post(f"/api/v1/integrations/{conn['connection_id']}/sync", headers=owner.h(org))
    run_jobs(s)
    ticket = scalar(
        s.url, "SELECT id FROM tickets WHERE tenant_id = :t AND external_id = '101'", t=org
    )
    run_id = _reviewable_run(s, org, str(ticket))
    path = f"/api/v1/runs/{run_id}/zendesk-note"
    assert (
        s.client.post(
            path, json={"idempotency_key": "note-viewer-1", "confirm": True}, headers=viewer.h(org)
        ).status_code
        == 403
    )
    assert (
        s.client.post(
            path, json={"idempotency_key": "note-noconfirm"}, headers=agent.h(org)
        ).status_code
        == 422
    )
    statuses: list[int] = []
    threads = [
        threading.Thread(
            target=lambda i=i: statuses.append(
                s.client.post(
                    path,
                    json={"idempotency_key": f"note-key-{i:04d}", "confirm": True},
                    headers=agent.h(org),
                ).status_code
            )
        )
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(statuses) == [200, 409, 409, 409, 409]
    assert len(fake.notes) == 1
    comment = fake.notes[0]["ticket"]["comment"]
    assert comment["public"] is False and "not visible to the customer" in comment["body"]
    winner = next(
        f"note-key-{i:04d}"
        for i in range(5)
        if scalar(
            s.url,
            "SELECT count(*) FROM integration_writes WHERE idempotency_key = :k",
            k=f"note-key-{i:04d}",
        )
    )
    replay = s.client.post(
        path, json={"idempotency_key": winner, "confirm": True}, headers=agent.h(org)
    )
    assert (
        replay.status_code == 200
        and replay.json()["idempotent_replay"] is True
        and len(fake.notes) == 1
    )
    events = [
        r[0]
        for r in sql(
            s.url, "SELECT event_type FROM audit_events WHERE analysis_run_id = :r", r=run_id
        )
    ]
    assert (
        events.count("integration.note_requested") == 1 and "integration.note_succeeded" in events
    )
    intruder = new_user("intruder")
    assert (
        s.client.post(
            path,
            json={"idempotency_key": "note-x-0001", "confirm": True},
            headers=intruder.h(s.create_org(intruder)),
        ).status_code
        == 404
    )


def test_note_write_is_refused_when_not_enabled(saas_db_url: str) -> None:
    app = SaasApp(saas_db_url)  # ZENDESK_NOTE_WRITE_ENABLED defaults to false
    try:
        owner = new_user("owner")
        org = app.create_org(owner)
        resp = app.client.post(
            f"/api/v1/runs/{uuid.uuid4()}/zendesk-note",
            json={"idempotency_key": "note-off-0001", "confirm": True},
            headers=owner.h(org),
        )
        assert resp.status_code == 403
        start = app.client.post(
            "/api/v1/integrations/zendesk/connect", json={"subdomain": "acme"}, headers=owner.h(org)
        )
        assert (
            start.status_code == 503
            and start.json()["error"]["code"] == "INTEGRATION_NOT_CONFIGURED"
        )
    finally:
        app.close()
