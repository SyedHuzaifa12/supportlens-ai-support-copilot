"""Authorization checks for mutating routes not already covered by the role matrix (S-0 registry)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest

from tests.support.saas import SaasApp, anonymous_headers, new_user


@pytest.fixture(scope="module")
def s(saas_db_url: str) -> Iterator[SaasApp]:
    app = SaasApp(saas_db_url, write_rate_limit_per_org_per_minute=1000)
    yield app
    app.close()


def test_viewers_and_visitors_cannot_write_tickets(s: SaasApp) -> None:
    owner = new_user("owner")
    org = s.create_org(owner)
    viewer = s.add_member(owner, org, "viewer", "viewer")
    tid = s.create_ticket(owner, org)
    for headers in (viewer.h(org),):
        assert (
            s.client.post(
                f"/api/v1/tickets/{tid}/messages", json={"body": "hi"}, headers=headers
            ).status_code
            == 403
        )
        assert s.client.delete(f"/api/v1/tickets/{tid}", headers=headers).status_code == 403
        assert (
            s.client.patch(
                f"/api/v1/tickets/{tid}", json={"status": "resolved"}, headers=headers
            ).status_code
            == 403
        )
    visitor = s.client.post(
        "/api/v1/tickets",
        headers=anonymous_headers(),
        json={"customer_external_ref": "C", "subject": "abc", "message": "abc"},
    )
    assert visitor.status_code == 403 and visitor.json()["error"]["code"] == "DEMO_READ_ONLY"


def test_agents_cannot_delete_documents(s: SaasApp) -> None:
    owner = new_user("owner")
    org = s.create_org(owner)
    agent = s.add_member(owner, org, "agent", "agent")
    assert (
        s.client.delete(f"/api/v1/documents/{uuid.uuid4()}", headers=agent.h(org)).status_code
        == 403
    )


def test_invitation_revocation_requires_member_management(s: SaasApp) -> None:
    owner = new_user("owner")
    org = s.create_org(owner)
    agent = s.add_member(owner, org, "agent", "agent")
    inv = s.client.post(
        "/api/v1/organization/invitations",
        json={"email": "z@example.test", "role": "viewer"},
        headers=owner.h(org),
    ).json()["invitation"]["invitation_id"]
    assert (
        s.client.delete(f"/api/v1/organization/invitations/{inv}", headers=agent.h(org)).status_code
        == 403
    )
    intruder = new_user("intruder")
    other = s.create_org(intruder)
    assert (
        s.client.delete(
            f"/api/v1/organization/invitations/{inv}", headers=intruder.h(other)
        ).status_code
        == 404
    )


def test_webhook_secret_requires_integration_management(s: SaasApp) -> None:
    owner = new_user("owner")
    org = s.create_org(owner)
    agent = s.add_member(owner, org, "agent", "agent")
    resp = s.client.post(
        f"/api/v1/integrations/{uuid.uuid4()}/webhook-secret",
        json={"secret": "x" * 20},
        headers=agent.h(org),
    )
    assert resp.status_code == 403
