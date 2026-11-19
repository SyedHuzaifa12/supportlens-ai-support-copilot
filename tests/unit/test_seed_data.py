"""Seed files are valid, consistent, and cover the four required scenarios (no DB needed)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.seed import ids
from app.seed.documents import SeedDataError, load_seed_documents, split_front_matter
from app.seed.loader import DEFAULT_SEED_DIR, load_bundle


@pytest.fixture(scope="module")
def bundle():  # type: ignore[no-untyped-def]
    return load_bundle(DEFAULT_SEED_DIR)


def test_ids_are_deterministic_and_scope_separated() -> None:
    assert ids.tenant_id("tenant_northstar") == ids.tenant_id("tenant_northstar")
    assert ids.tenant_id("tenant_northstar") != ids.tenant_id("tenant_orbit")
    assert ids.ticket_id("tenant_northstar", "NS-1001") != ids.ticket_id("tenant_orbit", "NS-1001")
    assert ids.user_id("A@x.example") == ids.user_id("a@x.example")
    assert ids.document_id("global", "X") != ids.document_id("tenant_orbit", "X")


def test_two_tenants_with_both_roles(bundle) -> None:  # type: ignore[no-untyped-def]
    assert {t.slug for t in bundle.tenants} == {"tenant_northstar", "tenant_orbit"}
    for slug in ("tenant_northstar", "tenant_orbit"):
        roles = {u.role.value for u in bundle.users if u.tenant == slug}
        assert roles == {"support_agent", "support_admin"}
    assert all(u.email.endswith(".example") for u in bundle.users)  # RFC 2606 reserved domain


def test_four_required_scenarios_exist_in_northstar(bundle) -> None:  # type: ignore[no-untyped-def]
    refs = {t.ticket_ref for t in bundle.tickets if t.tenant == "tenant_northstar"}
    assert {"NS-1001", "NS-1002", "NS-1003", "NS-1004"} <= refs
    status = {
        i.customer: i.status.value for i in bundle.integrations if i.tenant == "tenant_northstar"
    }
    assert status["CUST-1001"] == "auth_expired"  # A: expired credential
    assert status["CUST-1002"] == "rate_limited"  # B: rate limit
    assert status["CUST-1003"] == "error"  # C: field mapping mismatch
    assert "CUST-1004" not in status  # D: insufficient evidence - no connector state at all


def test_scenario_evidence_matches_expected_diagnosis(bundle) -> None:  # type: ignore[no-untyped-def]
    def codes(customer: str) -> set[str | None]:
        return {
            e.error_code
            for e in bundle.events
            if e.tenant == "tenant_northstar" and e.customer == customer
        }

    assert "invalid_grant" in codes("CUST-1001")
    assert "http_429" in codes("CUST-1002")
    assert "field_validation_failed" in codes("CUST-1003")
    # D: no events and no logs for the vague-ticket customer
    assert codes("CUST-1004") == set()
    assert not [
        lg for lg in bundle.logs if lg.tenant == "tenant_northstar" and lg.customer == "CUST-1004"
    ]
    # C: the affected field is identifiable from evidence
    cedar = [e for e in bundle.events if e.customer == "CUST-1003" and e.error_code]
    assert all(e.metadata.get("field") == "renewal_date" for e in cedar)
    # A: the last success predates the credential failure
    acme_int = next(i for i in bundle.integrations if i.customer == "CUST-1001")
    first_failure = min(
        e.occurred_at for e in bundle.events if e.customer == "CUST-1001" and e.error_code
    )
    assert acme_int.last_success_at is not None and acme_int.last_success_at < first_failure


def test_ticket_a_uses_the_specified_customer_message(bundle) -> None:  # type: ignore[no-untyped-def]
    t = next(t for t in bundle.tickets if t.ticket_ref == "NS-1001")
    assert t.message == (
        "Our CRM contact sync stopped yesterday. We tried reconnecting the integration, "
        "but it still does not sync. This is blocking our sales team."
    )


def test_historical_tickets_exist_for_related_ticket_lookup(bundle) -> None:  # type: ignore[no-untyped-def]
    resolved = [t for t in bundle.tickets if t.status.value == "resolved"]
    assert len(resolved) >= 3


def test_orbit_has_distractors_for_isolation_tests(bundle) -> None:  # type: ignore[no-untyped-def]
    orbit_codes = {e.error_code for e in bundle.events if e.tenant == "tenant_orbit"}
    assert "invalid_grant" in orbit_codes  # looks like Northstar's scenario A on purpose


def test_knowledge_corpus_shape(bundle) -> None:  # type: ignore[no-untyped-def]
    docs = bundle.documents
    assert 12 <= len(docs) <= 20
    source_ids = [d.manifest.source_id for d in docs]
    assert len(source_ids) == len(set(source_ids))
    types = {d.manifest.document_type.value for d in docs}
    assert types == {"runbook", "policy", "release_note", "known_issue", "faq"}
    private = [d for d in docs if d.manifest.visibility.value == "tenant"]
    assert {d.manifest.tenant for d in private} == {"tenant_northstar", "tenant_orbit"}
    assert all(d.manifest.tenant is None for d in docs if d.manifest.visibility.value == "global")
    assert all(len(d.content_hash) == 64 for d in docs)


def test_corpus_contains_version_and_effective_date_traps(bundle) -> None:  # type: ignore[no-untyped-def]
    by_id = {d.manifest.source_id: d.manifest for d in bundle.documents}
    old, new = by_id["KB-RUNBOOK-RATELIMIT-001"], by_id["KB-RUNBOOK-RATELIMIT-002"]
    assert old.status.value == "superseded" and old.product_version == "4.1"
    assert new.status.value == "active" and new.product_version == "4.2"
    assert old.effective_to is not None and old.effective_to <= new.effective_from  # type: ignore[operator]
    future = by_id["KB-RELEASE-430"]
    assert future.effective_from is not None and future.effective_from.year == 2026
    assert future.effective_from.month == 12  # after the seeded "now" (2026-11-17)
    # a lexical distractor that must be excluded by the integration filter
    assert by_id["KB-RUNBOOK-SLACK-001"].integration_key == "slack_notify"


def test_private_documents_carry_unique_leak_markers(bundle) -> None:  # type: ignore[no-untyped-def]
    orbit = next(d for d in bundle.documents if d.manifest.source_id == "ORBIT-PRIVATE-RUNBOOK-001")
    north = next(
        d for d in bundle.documents if d.manifest.source_id == "NORTHSTAR-PRIVATE-PLAYBOOK-001"
    )
    assert "ORBIT-PRIVATE-MARKER-7f3a" in orbit.body
    assert "NORTHSTAR-PRIVATE-MARKER-91c2" in north.body
    others = [d.body for d in bundle.documents if d not in (orbit, north)]
    assert not any("PRIVATE-MARKER" in b for b in others)


def test_no_secret_like_values_are_seeded(bundle) -> None:  # type: ignore[no-untyped-def]
    blob = json.dumps(
        [i.config_summary for i in bundle.integrations]
        + [e.metadata for e in bundle.events]
        + [lg.metadata for lg in bundle.logs]
    ).lower()
    for needle in ("secret", "password", "api_key", "bearer ", "sk-"):
        assert needle not in blob


# -- front matter parsing and validation errors ---------------------------------------------
def test_front_matter_requires_leading_block() -> None:
    with pytest.raises(SeedDataError, match="front matter"):
        split_front_matter("# no front matter\n")


def test_front_matter_must_be_closed() -> None:
    with pytest.raises(SeedDataError, match="not closed"):
        split_front_matter("---\nsource_id: x\n# body\n")


def test_front_matter_rejects_non_mapping() -> None:
    with pytest.raises(SeedDataError, match="mapping"):
        split_front_matter("---\n- a\n- b\n---\nbody\n")


def test_front_matter_splits_meta_and_body() -> None:
    meta, body = split_front_matter("---\na: 1\n---\n# Title\r\ntext\r\n")
    assert meta == {"a": 1}
    assert body == "# Title\ntext\n"


def _doc(tmp_path: Path, name: str, front: str) -> Path:
    d = tmp_path / "documents"
    d.mkdir(exist_ok=True)
    (d / name).write_text(f"---\n{front}\n---\nbody\n", encoding="utf-8")
    return d


def test_tenant_document_without_tenant_is_rejected(tmp_path: Path) -> None:
    d = _doc(
        tmp_path,
        "a.md",
        "source_id: A\ntitle: T\ndocument_type: runbook\nvisibility: tenant",
    )
    with pytest.raises(SeedDataError, match="must name its tenant"):
        load_seed_documents(d)


def test_global_document_naming_a_tenant_is_rejected(tmp_path: Path) -> None:
    d = _doc(
        tmp_path,
        "a.md",
        "source_id: A\ntitle: T\ndocument_type: runbook\nvisibility: global\ntenant: tenant_orbit",
    )
    with pytest.raises(SeedDataError, match="must not name a tenant"):
        load_seed_documents(d)


def test_unknown_front_matter_field_and_bad_enum_are_rejected(tmp_path: Path) -> None:
    d = _doc(
        tmp_path,
        "a.md",
        "source_id: A\ntitle: T\ndocument_type: blogpost\nvisibility: global",
    )
    with pytest.raises(SeedDataError, match="document_type"):
        load_seed_documents(d)
    d2 = _doc(
        tmp_path,
        "b.md",
        "source_id: B\ntitle: T\ndocument_type: faq\nvisibility: global\nsurprise: 1",
    )
    (d / "a.md").unlink()
    with pytest.raises(SeedDataError, match="surprise"):
        load_seed_documents(d2)


def test_duplicate_source_id_is_rejected(tmp_path: Path) -> None:
    front = "source_id: SAME\ntitle: T\ndocument_type: faq\nvisibility: global"
    _doc(tmp_path, "a.md", front)
    d = _doc(tmp_path, "b.md", front)
    with pytest.raises(SeedDataError, match="duplicate source_id"):
        load_seed_documents(d)


def _copy_seed(tmp_path: Path) -> Path:
    dest = tmp_path / "seed"
    shutil.copytree(DEFAULT_SEED_DIR, dest)
    return dest


def test_dangling_references_abort_before_any_write(tmp_path: Path) -> None:
    seed = _copy_seed(tmp_path)
    tickets = json.loads((seed / "tickets.json").read_text(encoding="utf-8"))
    tickets[0]["customer"] = "CUST-DOES-NOT-EXIST"
    (seed / "tickets.json").write_text(json.dumps(tickets), encoding="utf-8")
    with pytest.raises(SeedDataError, match="unknown customer"):
        load_bundle(seed)


def test_cross_tenant_customer_reference_is_rejected(tmp_path: Path) -> None:
    """A ticket in tenant A pointing at a customer that only exists in tenant B is invalid."""
    seed = _copy_seed(tmp_path)
    tickets = json.loads((seed / "tickets.json").read_text(encoding="utf-8"))
    tickets[0]["tenant"] = "tenant_orbit"  # NS-1001's customer CUST-1001 is a Northstar customer
    (seed / "tickets.json").write_text(json.dumps(tickets), encoding="utf-8")
    with pytest.raises(SeedDataError, match="unknown customer"):
        load_bundle(seed)


def test_duplicate_ticket_refs_are_rejected(tmp_path: Path) -> None:
    seed = _copy_seed(tmp_path)
    tickets = json.loads((seed / "tickets.json").read_text(encoding="utf-8"))
    tickets.append(dict(tickets[0]))
    (seed / "tickets.json").write_text(json.dumps(tickets), encoding="utf-8")
    with pytest.raises(SeedDataError, match="duplicate ticket_ref"):
        load_bundle(seed)


def test_missing_and_malformed_files_give_clear_errors(tmp_path: Path) -> None:
    seed = _copy_seed(tmp_path)
    (seed / "users.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(SeedDataError, match="users.json: invalid JSON"):
        load_bundle(seed)
    (seed / "users.json").unlink()
    with pytest.raises(SeedDataError, match="missing seed file"):
        load_bundle(seed)
