"""Phase 5 pure units: permission matrix, crypto, upload validation, link signing, Zendesk helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import uuid

import pytest

from app.core.crypto import CryptoError, Keyring, generate_key
from app.core.enums import OrgRole, Role
from app.core.exceptions import (
    DemoReadOnlyError,
    ForbiddenError,
    PayloadTooLargeError,
    UploadRejectedError,
)
from app.core.permissions import ROLE_PERMISSIONS, Permission, can_assign, legacy_role_for
from app.core.security import RequestContext
from app.integrations.zendesk import SUBDOMAIN, ZendeskClient, pkce_challenge, scopes_for
from app.services.document_service import DocumentLinkSigner, sanitize_filename, validate_upload
from app.services.integration_service import zendesk_signature
from app.worker.runner import MAX_BACKOFF_SECONDS, backoff_seconds
from tests.conftest import make_settings


# ---------------------------------------------------------------- permissions
def test_roles_are_strictly_nested() -> None:
    v, a, ad, o = (
        ROLE_PERMISSIONS[r] for r in (OrgRole.VIEWER, OrgRole.AGENT, OrgRole.ADMIN, OrgRole.OWNER)
    )
    assert v < a < ad < o
    assert Permission.ORG_DELETE in o and Permission.ORG_DELETE not in ad
    assert Permission.MEMBERS_MANAGE in ad and Permission.MEMBERS_MANAGE not in a
    assert Permission.ANALYSIS_RUN in a and Permission.ANALYSIS_RUN not in v
    assert legacy_role_for(OrgRole.ADMIN) is Role.SUPPORT_ADMIN
    assert legacy_role_for(OrgRole.VIEWER) is Role.SUPPORT_AGENT


def test_only_owners_assign_owner() -> None:
    assert can_assign(OrgRole.OWNER, OrgRole.OWNER)
    assert not can_assign(OrgRole.ADMIN, OrgRole.OWNER)
    assert can_assign(OrgRole.ADMIN, OrgRole.ADMIN)
    assert not can_assign(OrgRole.AGENT, OrgRole.VIEWER)


def test_read_only_contexts_can_never_hold_write_permissions() -> None:
    ctx = RequestContext(
        user_id=uuid.uuid4(),
        tenant_id=uuid.uuid4(),
        tenant_slug="t",
        role=Role.SUPPORT_ADMIN,
        email="",
        read_only=True,
        permissions=ROLE_PERMISSIONS[OrgRole.OWNER],
    )
    assert ctx.permissions == {Permission.READ, Permission.AUDIT_READ}
    with pytest.raises(DemoReadOnlyError):
        ctx.require(Permission.ANALYSIS_RUN)
    viewer = RequestContext(
        user_id=uuid.uuid4(),
        tenant_id=uuid.uuid4(),
        tenant_slug="t",
        role=Role.SUPPORT_AGENT,
        email="",
        permissions=ROLE_PERMISSIONS[OrgRole.VIEWER],
    )
    with pytest.raises(ForbiddenError):
        viewer.require(Permission.TICKET_WRITE)


def test_legacy_demo_users_keep_their_capabilities() -> None:
    agent = RequestContext(
        user_id=uuid.uuid4(),
        tenant_id=uuid.uuid4(),
        tenant_slug="t",
        role=Role.SUPPORT_AGENT,
        email="",
    )
    assert agent.can(Permission.ANALYSIS_RUN) and agent.can(Permission.ACTION_DECIDE)
    assert not agent.can(Permission.ACTION_DECIDE_HIGH)


# ---------------------------------------------------------------- crypto
def test_keyring_round_trip_aad_binding_and_rotation() -> None:
    old_key, new_key = generate_key("old"), generate_key("new")
    aad = "tenant-a:conn:access"
    token = Keyring.parse(old_key).encrypt("secret-token", aad)
    assert "secret-token" not in token
    with pytest.raises(CryptoError):
        Keyring.parse(old_key).decrypt(token, "tenant-b:conn:access")  # moved to another tenant/row
    # rotation: the new key encrypts, the old one still decrypts until it is removed
    both = Keyring.parse(f"{new_key},{old_key}")
    assert both.decrypt(token, aad) == "secret-token"
    assert both.needs_rotation(token) and not both.needs_rotation(both.encrypt("x", aad))
    impostor = Keyring.parse("old:" + generate_key().split(":")[1])  # same kid, other key material
    with pytest.raises(CryptoError):
        impostor.decrypt(token, aad)
    with pytest.raises(CryptoError):
        Keyring.parse(new_key).decrypt(token, aad)  # old key already dropped


def test_keyring_rejects_bad_configuration() -> None:
    for bad in ("", "nocolon", "k1:short", "bad kid!:" + "A" * 43):
        with pytest.raises(CryptoError):
            Keyring.parse(bad)


# ---------------------------------------------------------------- uploads
def test_upload_validation_accepts_text_and_refuses_the_rest() -> None:
    ok = validate_upload(
        "Guide.MD", "text/markdown; charset=utf-8", b"\xef\xbb\xbf# Guide\nhi", max_bytes=100
    )
    assert ok.mime_type == "text/markdown" and ok.text.startswith("# Guide")
    for name, ctype, data in (
        ("a.md", "text/markdown", b"%PDF-1.4"),
        ("a.md", "application/pdf", b"# x"),
        ("a.svg", "image/svg+xml", b"<svg/>"),
        ("a.txt", "text/plain", b"\x01\x02\x03\x04\x05\x06 abc"),
    ):
        with pytest.raises(UploadRejectedError):
            validate_upload(name, ctype, data, max_bytes=100)
    with pytest.raises(PayloadTooLargeError):
        validate_upload("a.md", "text/markdown", b"x" * 101, max_bytes=100)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Windows\\win.ini", "win.ini"),
        ("a<script>.md", "a_script_.md"),
        ("..", "document"),
        ("x" * 300 + ".md", "x" * 200),
    ],
)
def test_filenames_are_sanitised_for_display(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_document_links_expire_and_bind_document_tenant_and_user() -> None:
    signer = DocumentLinkSigner(b"k" * 32, ttl_seconds=60)
    doc, tenant, user = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    exp, sig = signer.sign(doc, tenant, user, now=1000.0)
    assert signer.verify(doc, tenant, user, exp, sig, now=1030.0)
    assert not signer.verify(doc, tenant, user, exp, sig, now=1061.0)
    assert not signer.verify(doc, uuid.uuid4(), user, exp, sig, now=1030.0)
    assert not signer.verify(doc, tenant, uuid.uuid4(), exp, sig, now=1030.0)
    assert not signer.verify(doc, tenant, user, exp + 100, sig, now=1030.0)


# ---------------------------------------------------------------- zendesk + worker helpers
def test_zendesk_subdomain_validation_prevents_arbitrary_hosts() -> None:
    for bad in ("evil.com/x", "a.b", "-x", "UPPER", "x" * 64, "127.0.0.1"):
        assert not SUBDOMAIN.match(bad)
        with pytest.raises(ValueError):
            ZendeskClient(bad, client_id="c", client_secret="s")
    assert (
        ZendeskClient("acme-support", client_id="c", client_secret="s").base
        == "https://acme-support.zendesk.com"
    )


def test_least_privilege_scopes_and_pkce() -> None:
    assert "tickets:write" not in scopes_for(False)
    assert "tickets:write" in scopes_for(True)
    # RFC 7636 appendix B test vector
    assert (
        pkce_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk")
        == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    )


def test_webhook_signature_matches_zendesk_scheme() -> None:
    expected = base64.b64encode(
        hmac.new(b"sec", b"2026-01-01T00:00:00Zbody", hashlib.sha256).digest()
    ).decode()
    assert zendesk_signature("sec", "2026-01-01T00:00:00Z", b"body") == expected


def test_backoff_is_exponential_and_capped() -> None:
    s = make_settings("postgresql+psycopg://u:p@h/d", job_retry_base_seconds=30)
    assert [backoff_seconds(s, n) for n in (1, 2, 3)] == [30, 60, 120]
    assert backoff_seconds(s, 20) == MAX_BACKOFF_SECONDS
