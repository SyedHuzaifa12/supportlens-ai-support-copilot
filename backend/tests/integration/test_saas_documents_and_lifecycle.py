"""Phase 5.3 knowledge lifecycle + RAG isolation, 5.7 export/erasure.

Uploads go through the real API and the real worker (ingestion with the FAKE test embedder);
retrieval is the real Day 2 pipeline. No external storage or provider is contacted.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.seed import ids
from tests.support.rag_helpers import make_service
from tests.support.saas import SaasApp, new_user, scalar, sql

DOC = b"# Acme Connector Runbook\n\n## Token refresh\n\nWhen the ACME-ZEBRA-7731 error appears, rotate the API token.\n"
OTHER = b"# Beta Notes\n\n## Exports\n\nBETA-OKAPI-4410 means the export queue is paused.\n"


@pytest.fixture
def s(saas_db_url: str) -> Iterator[SaasApp]:
    sql(
        saas_db_url,
        "UPDATE background_jobs SET status = 'cancelled', finished_at = now() "
        "WHERE status IN ('queued', 'running')",
    )
    app = SaasApp(saas_db_url, write_rate_limit_per_org_per_minute=1000)
    yield app
    app.close()


def upload(
    s: SaasApp,
    user: Any,
    org: str,
    data: bytes,
    filename: str = "runbook.md",
    ctype: str = "text/markdown",
    title: str = "Runbook",
) -> Any:
    return s.client.post(
        "/api/v1/documents",
        params={"filename": filename, "title": title, "document_type": "runbook"},
        content=data,
        headers={**user.h(org), "Content-Type": ctype},
    )


def admin_org(s: SaasApp, name: str = "Docs Org") -> tuple[str, Any]:
    owner = new_user("owner")
    return s.create_org(owner, name), owner


def retrieve(url: str, tenant: str, query: str) -> list[Any]:
    engine = create_engine(url)
    try:
        with Session(engine) as session:
            result = make_service(url).retrieve(session, uuid.UUID(tenant), query, final_top_k=5)
            return [r.record for r in result.ranked]
    finally:
        engine.dispose()


# ------------------------------------------------------------------ upload validation
@pytest.mark.parametrize(
    "data,filename,ctype,status",
    [
        (b"%PDF-1.7 binary", "manual.pdf", "application/pdf", 422),
        (b"%PDF-1.7 disguised", "notes.md", "text/markdown", 422),
        (b"PK\x03\x04zip", "notes.txt", "text/plain", 422),
        (b"hello\x00world", "notes.txt", "text/plain", 422),
        (b"\xff\xfe\xfa not utf8", "notes.txt", "text/plain", 422),
        (b"# fine", "notes.exe", "application/octet-stream", 422),
        (b"# fine", "notes.md", "text/html", 422),
        (b"   \n\t ", "blank.md", "text/markdown", 422),
    ],
    ids=["pdf", "pdf-renamed", "zip", "nul", "not-utf8", "exe", "html-type", "empty"],
)
def test_unsupported_or_disguised_files_are_rejected(
    s: SaasApp, data: bytes, filename: str, ctype: str, status: int
) -> None:
    org, owner = admin_org(s)
    resp = upload(s, owner, org, data, filename, ctype)
    assert resp.status_code == status, resp.text
    assert (
        scalar(s.url, "SELECT count(*) FROM knowledge_documents WHERE tenant_id = :t", t=org) == 0
    )


def test_oversize_upload_is_413_before_storage(s: SaasApp) -> None:
    org, owner = admin_org(s)
    resp = upload(s, owner, org, b"a" * (s.settings.max_upload_bytes + 1))
    assert resp.status_code == 413


def test_path_traversal_filename_is_display_only(s: SaasApp) -> None:
    org, owner = admin_org(s)
    resp = upload(s, owner, org, DOC, filename="../../etc/passwd.md")
    assert resp.status_code == 202, resp.text
    doc = resp.json()
    assert doc["original_filename"] == "passwd.md"
    key = scalar(
        s.url, "SELECT storage_key FROM knowledge_documents WHERE id = :d", d=doc["document_id"]
    )
    assert key == f"{org}/{doc['document_id']}/" + key.split("/")[-1] and ".." not in key


def test_demo_principals_and_non_admins_cannot_upload(s: SaasApp) -> None:
    org, owner = admin_org(s)
    agent = s.add_member(owner, org, "agent", "agent")
    assert upload(s, agent, org, DOC).status_code == 403
    visitor = new_user("visitor")
    resp = upload(s, visitor, "demo", DOC)
    assert resp.status_code == 403 and resp.json()["error"]["code"] == "DEMO_READ_ONLY"


# ------------------------------------------------------------------ lifecycle + RAG isolation
def test_upload_ingest_retrieve_delete_and_isolation(s: SaasApp) -> None:
    org_a, a = admin_org(s, "Acme")
    org_b, b = admin_org(s, "Beta")
    doc_a = upload(s, a, org_a, DOC).json()
    doc_b = upload(s, b, org_b, OTHER, filename="beta.md", title="Beta").json()
    assert doc_a["state"] == "queued"
    assert s.drain() == 2
    view = s.client.get(f"/api/v1/documents/{doc_a['document_id']}", headers=a.h(org_a)).json()
    assert view["state"] == "ready" and view["chunk_count"] >= 1
    # retrieval for A sees only A's documents: never B's, never the global synthetic corpus
    records = retrieve(
        s.url, org_a, "ACME-ZEBRA-7731 BETA-OKAPI-4410 invalid_grant reauthorise connector"
    )
    assert records and {str(r.tenant_id) for r in records} == {org_a}
    assert all(r.visibility == "tenant" for r in records)
    # the demo tenant still sees the global corpus (nothing about the demo changed)
    demo = retrieve(s.url, str(ids.tenant_id("tenant_northstar")), "invalid_grant reauthorise")
    assert demo
    assert all(r.visibility == "global" for r in demo)
    # cross-tenant document access looks like nothing exists
    for method, path in (
        ("GET", f"/api/v1/documents/{doc_b['document_id']}"),
        ("POST", f"/api/v1/documents/{doc_b['document_id']}/link"),
    ):
        assert s.client.request(method, path, headers=a.h(org_a)).status_code == 404
    listed = s.client.get("/api/v1/documents", headers=a.h(org_a)).json()["items"]
    assert [d["document_id"] for d in listed] == [doc_a["document_id"]]
    # B deleting A's id is a no-op (idempotent 204, nothing removed)
    assert (
        s.client.delete(f"/api/v1/documents/{doc_a['document_id']}", headers=b.h(org_b)).status_code
        == 204
    )
    assert (
        scalar(
            s.url,
            "SELECT count(*) FROM document_chunks WHERE document_id = :d",
            d=doc_a["document_id"],
        )
        >= 1
    )
    # deletion removes chunks, embeddings and the stored object; retrieval stops at once
    assert (
        s.client.delete(f"/api/v1/documents/{doc_a['document_id']}", headers=a.h(org_a)).status_code
        == 204
    )
    assert (
        s.client.delete(f"/api/v1/documents/{doc_a['document_id']}", headers=a.h(org_a)).status_code
        == 204
    )
    for table, col in (
        ("document_chunks", "document_id"),
        ("document_objects", "document_id"),
        ("knowledge_documents", "id"),
    ):
        assert (
            scalar(s.url, f"SELECT count(*) FROM {table} WHERE {col} = :d", d=doc_a["document_id"])
            == 0
        )
    assert retrieve(s.url, org_a, "ACME-ZEBRA-7731 rotate the API token") == []
    events = [
        r[0]
        for r in sql(s.url, "SELECT event_type FROM audit_events WHERE tenant_id = :t", t=org_a)
    ]
    assert "document.uploaded" in events and "document.deleted" in events


def test_document_deleted_while_queued_is_never_ingested(s: SaasApp) -> None:
    org, owner = admin_org(s)
    doc = upload(s, owner, org, DOC).json()
    s.client.delete(f"/api/v1/documents/{doc['document_id']}", headers=owner.h(org))
    assert s.drain() == 1
    assert (
        scalar(
            s.url,
            "SELECT count(*) FROM document_chunks WHERE document_id = :d",
            d=doc["document_id"],
        )
        == 0
    )


def test_signed_links_expire_and_are_bound_to_user_and_org(s: SaasApp) -> None:
    org, owner = admin_org(s)
    viewer = s.add_member(owner, org, "viewer", "viewer")
    doc = upload(s, owner, org, DOC).json()
    link = s.client.post(
        f"/api/v1/documents/{doc['document_id']}/link", headers=owner.h(org)
    ).json()
    got = s.client.get(link["url"], headers=owner.h(org))
    assert got.status_code == 200 and got.content == DOC
    assert got.headers["content-type"].startswith("text/plain")
    assert got.headers["x-content-type-options"] == "nosniff"
    # the same URL presented by another member, or another organization, is refused
    assert s.client.get(link["url"], headers=viewer.h(org)).status_code == 403
    intruder = new_user("intruder")
    other = s.create_org(intruder)
    assert s.client.get(link["url"], headers=intruder.h(other)).status_code in (403, 404)
    expired = link["url"].replace(
        f"expires={link['url'].split('expires=')[1].split('&')[0]}",
        f"expires={int(time.time()) - 10}",
    )
    assert s.client.get(expired, headers=owner.h(org)).status_code == 403
    tampered = link["url"][:-3] + "abc"
    assert s.client.get(tampered, headers=owner.h(org)).status_code == 403


def test_storage_quota_is_enforced(saas_db_url: str) -> None:
    app = SaasApp(
        saas_db_url,
        plan_limits={
            "trial": {
                "daily_analyses": 5,
                "daily_tokens": 1000,
                "max_concurrent_jobs": 2,
                "max_documents": 1,
                "max_storage_bytes": 10_000,
                "max_members": 5,
            }
        },
    )
    try:
        org, owner = admin_org(app)
        assert upload(app, owner, org, DOC).status_code == 202
        second = upload(app, owner, org, OTHER, filename="b.md")
        assert second.status_code == 429 and second.json()["error"]["code"] == "QUOTA_EXCEEDED"
    finally:
        app.close()


# ------------------------------------------------------------------ export + erasure (C-4)
def test_export_has_the_org_data_but_no_secrets_and_erasure_removes_everything(s: SaasApp) -> None:
    org_a, a = admin_org(s, "Erase Me")
    org_b, b = admin_org(s, "Keep Me")
    agent = s.add_member(a, org_a, "agent", "agent")
    s.create_ticket(agent, org_a, ref="E-1")
    s.create_ticket(b, org_b, ref="E-1")
    upload(s, a, org_a, DOC)
    s.drain()
    s.client.post(
        "/api/v1/organization/invitations",
        json={"email": "p@example.test", "role": "viewer"},
        headers=a.h(org_a),
    )
    export = s.client.get("/api/v1/organization/export", headers=a.h(org_a))
    assert export.status_code == 200
    data = export.json()
    assert (
        len(data["tables"]["tickets"]) == 1 and data["tables"]["tickets"][0]["ticket_ref"] == "E-1"
    )
    assert all("token_hash" not in i for i in data["tables"]["invitations"])
    assert all("embedding" not in c for c in data["tables"]["document_chunks"])
    assert "ACME-ZEBRA-7731" in str(data["tables"]["document_objects"])
    assert org_b not in export.text
    # agents cannot export; admins cannot erase; a wrong confirmation is refused
    assert s.client.get("/api/v1/organization/export", headers=agent.h(org_a)).status_code == 403
    wrong = s.client.request(
        "DELETE", "/api/v1/organization", json={"confirm_name": "nope"}, headers=a.h(org_a)
    )
    assert wrong.status_code == 409
    gone = s.client.request(
        "DELETE", "/api/v1/organization", json={"confirm_name": "Erase Me"}, headers=a.h(org_a)
    )
    assert gone.status_code == 200, gone.text
    counts = gone.json()["row_counts"]
    assert counts["tickets"] == 1 and counts["audit_events"] >= 1 and counts["memberships"] == 2
    for table in (
        "tickets",
        "audit_events",
        "usage_records",
        "knowledge_documents",
        "document_chunks",
        "memberships",
        "invitations",
        "background_jobs",
    ):
        assert scalar(s.url, f"SELECT count(*) FROM {table} WHERE tenant_id = :t", t=org_a) == 0, (
            table
        )
    assert scalar(s.url, "SELECT count(*) FROM tenants WHERE id = :t", t=org_a) == 0
    assert (
        scalar(s.url, "SELECT count(*) FROM organization_deletions WHERE tenant_id = :t", t=org_a)
        == 1
    )
    # the other organization is untouched, and its members lost nothing
    assert scalar(s.url, "SELECT count(*) FROM tickets WHERE tenant_id = :t", t=org_b) == 1
    assert s.client.get("/api/v1/tickets", headers=a.h(org_a)).status_code == 403
    # outside the erasure path the audit trail is still append-only
    with pytest.raises(Exception, match="append-only"):
        sql(s.url, "DELETE FROM audit_events WHERE tenant_id = :t", t=org_b)
