"""S-0 (docs/18): every mutating route must have a registered authorization test.

The OpenAPI schema is enumerated; each POST/PUT/PATCH/DELETE route must appear in ``REGISTRY`` with at
least one test that proves its authorization (role/membership refusal, read-only refusal, or
signature refusal for the webhook) - and every named test must exist. Adding a new mutating route
without registering an authorization test fails this test, i.e. fails CI.
"""

from __future__ import annotations

import ast
from pathlib import Path

from app.api.main import create_app
from app.core.config import Settings

TESTS = Path(__file__).resolve().parents[1]
AUTHZ = "security/test_saas_auth_and_rbac.py"
JOBS = "integration/test_saas_jobs_and_usage.py"
DOCS = "integration/test_saas_documents_and_lifecycle.py"
ZD = "integration/test_saas_zendesk.py"
DEMO = "security/test_public_demo_auth.py"

REGISTRY: dict[str, list[str]] = {
    "POST /api/v1/tickets/{ticket_id}/analyse": [
        f"{JOBS}::test_jobs_runs_and_events_are_invisible_to_other_orgs_and_viewers_cannot_start",
        f"{AUTHZ}::test_permanent_account_without_membership_keeps_demo_read_only_access",
    ],
    "POST /api/v1/runs/{run_id}/actions/{action_id}/decision": [
        f"{DEMO}::test_visitors_cannot_decide_a_real_pending_action",
    ],
    "POST /api/v1/organizations": [
        f"{AUTHZ}::test_anonymous_sessions_stay_read_only_demo_and_cannot_use_workspaces",
        f"{AUTHZ}::test_body_supplied_owner_or_tenant_fields_are_422",
    ],
    "POST /api/v1/invitations/accept": [
        f"{AUTHZ}::test_invitation_is_single_use_email_bound_and_hashed",
    ],
    "DELETE /api/v1/account": [f"{AUTHZ}::test_last_owner_cannot_be_removed_demoted_or_leave"],
    "PATCH /api/v1/organization": [f"{AUTHZ}::test_role_matrix"],
    "DELETE /api/v1/organization": [
        f"{AUTHZ}::test_only_owners_can_delete_the_organization",
        f"{DOCS}::test_export_has_the_org_data_but_no_secrets_and_erasure_removes_everything",
    ],
    "PATCH /api/v1/organization/members/{membership_id}": [
        f"{AUTHZ}::test_admins_cannot_touch_owners_or_grant_owner",
        f"{AUTHZ}::test_forged_role_tenant_and_metadata_claims_grant_nothing",
    ],
    "DELETE /api/v1/organization/members/{membership_id}": [
        f"{AUTHZ}::test_admins_cannot_touch_owners_or_grant_owner",
    ],
    "POST /api/v1/organization/invitations": [
        f"{AUTHZ}::test_role_matrix",
        f"{AUTHZ}::test_admins_cannot_touch_owners_or_grant_owner",
    ],
    "DELETE /api/v1/organization/invitations/{invitation_id}": [
        f"{AUTHZ}::test_expired_and_revoked_invitations_cannot_be_accepted",
        "security/test_saas_route_authz_extra.py::test_invitation_revocation_requires_member_management",
    ],
    "POST /api/v1/customers": [f"{AUTHZ}::test_role_matrix"],
    "POST /api/v1/tickets": [
        f"{AUTHZ}::test_role_matrix",
        f"{JOBS}::test_two_orgs_with_colliding_refs_are_isolated",
    ],
    "POST /api/v1/tickets/import": [f"{JOBS}::test_csv_import_is_all_or_nothing_and_bounded"],
    "PATCH /api/v1/tickets/{ticket_id}": [
        f"{JOBS}::test_two_orgs_with_colliding_refs_are_isolated"
    ],
    "DELETE /api/v1/tickets/{ticket_id}": [
        f"{JOBS}::test_two_orgs_with_colliding_refs_are_isolated",
        "security/test_saas_route_authz_extra.py::test_viewers_and_visitors_cannot_write_tickets",
    ],
    "POST /api/v1/tickets/{ticket_id}/messages": [
        f"{JOBS}::test_two_orgs_with_colliding_refs_are_isolated",
        "security/test_saas_route_authz_extra.py::test_viewers_and_visitors_cannot_write_tickets",
    ],
    "POST /api/v1/documents": [f"{DOCS}::test_demo_principals_and_non_admins_cannot_upload"],
    "DELETE /api/v1/documents/{document_id}": [
        f"{DOCS}::test_upload_ingest_retrieve_delete_and_isolation",
        "security/test_saas_route_authz_extra.py::test_agents_cannot_delete_documents",
    ],
    "POST /api/v1/documents/{document_id}/link": [
        f"{DOCS}::test_upload_ingest_retrieve_delete_and_isolation",
        f"{DOCS}::test_signed_links_expire_and_are_bound_to_user_and_org",
    ],
    "POST /api/v1/jobs/{job_id}/cancel": [
        f"{JOBS}::test_jobs_runs_and_events_are_invisible_to_other_orgs_and_viewers_cannot_start",
    ],
    "POST /api/v1/integrations/zendesk/connect": [f"{AUTHZ}::test_role_matrix"],
    "POST /api/v1/integrations/zendesk/callback": [
        f"{ZD}::test_oauth_state_is_single_use_and_bound_to_org_and_account",
    ],
    "POST /api/v1/integrations/{connection_id}/test": [
        f"{ZD}::test_disconnect_revokes_and_wipes_and_other_orgs_cannot_touch_a_connection",
    ],
    "POST /api/v1/integrations/{connection_id}/disconnect": [
        f"{ZD}::test_disconnect_revokes_and_wipes_and_other_orgs_cannot_touch_a_connection",
    ],
    "POST /api/v1/integrations/{connection_id}/sync": [
        f"{ZD}::test_disconnect_revokes_and_wipes_and_other_orgs_cannot_touch_a_connection",
    ],
    "POST /api/v1/integrations/{connection_id}/webhook-secret": [
        "security/test_saas_route_authz_extra.py::test_webhook_secret_requires_integration_management",
    ],
    "POST /api/v1/runs/{run_id}/zendesk-note": [
        f"{ZD}::test_internal_note_is_posted_exactly_once_under_concurrent_approvals",
    ],
    "POST /api/v1/webhooks/zendesk/{connection_id}": [
        f"{ZD}::test_webhooks_are_signature_verified_replay_safe_and_coalesced",
    ],
}


def _mutating_routes() -> set[str]:
    settings = Settings(_env_file=None, database_url="postgresql+psycopg://u:p@127.0.0.1:1/x")  # type: ignore[call-arg]
    spec = create_app(settings).openapi()
    return {
        f"{method.upper()} {path}"
        for path, ops in spec["paths"].items()
        for method in ops
        if method in ("post", "put", "patch", "delete")
    }


def _test_names(relative: str) -> set[str]:
    tree = ast.parse((TESTS / relative).read_text(encoding="utf-8"))
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_every_mutating_route_has_a_registered_authorization_test() -> None:
    routes = _mutating_routes()
    missing = sorted(routes - set(REGISTRY))
    assert not missing, f"mutating routes without a registered authorization test: {missing}"
    stale = sorted(set(REGISTRY) - routes)
    assert not stale, f"registry names routes that no longer exist: {stale}"


def test_every_registered_test_exists() -> None:
    for route, refs in REGISTRY.items():
        assert refs, route
        for ref in refs:
            relative, _, name = ref.partition("::")
            assert name in _test_names(relative), f"{route}: {ref} does not exist"
