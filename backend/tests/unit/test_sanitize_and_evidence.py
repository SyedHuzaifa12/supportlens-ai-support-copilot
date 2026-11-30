"""Safe-text helpers and the per-run evidence registry (no database)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.agents.evidence import EXCERPT_LIMIT, EvidenceRegistry
from app.core.sanitize import (
    REDACTED,
    REDACTED_EMAIL,
    bounded,
    contains_secret_pattern,
    mask_secrets,
    safe_excerpt,
)
from app.schemas.analysis import KnowledgeCitation
from app.schemas.context import (
    ApplicationLogView,
    ConnectorStatus,
    CustomerContext,
    CustomerProfile,
    EventDetails,
    RelatedTicketView,
    ReleaseEventView,
    SyncEventView,
    TicketSnapshot,
)

NOW = datetime(2026, 11, 17, 14, 0, tzinfo=UTC)


# -- sanitiser ------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "secret",
    [
        "Authorization: Bearer abcdef0123456789abcdef",
        "access_token=ya29.a0AfH6SMBx_secret_value",
        "refresh_token: 1//0gAbCdEfGhIjKlMnOp",
        "client_secret = s3cr3tvalue",
        "password=hunter2hunter2",
        "gsk_TEST_ONLY_not_a_real_key_0000000000000000",
        "sk-proj-abcdefghijklmnop123456",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk",
        "a" * 45,
    ],
)
def test_credential_looking_values_are_masked(secret: str) -> None:
    out = mask_secrets(f"before {secret} after")
    assert REDACTED in out and secret not in out and contains_secret_pattern(secret)


def test_emails_are_masked() -> None:
    assert mask_secrets("contact jane.doe@example.com now") == f"contact {REDACTED_EMAIL} now"


@pytest.mark.parametrize(
    "text",
    [
        "Token refresh rejected by CRM provider: invalid_grant (refresh token expired or revoked).",
        "14 of 1214 contacts rejected: field 'renewal_date' failed validation (expected ISO-8601 date, got '31/12/2026').",
        "HTTP 429 Too Many Requests from CRM API.",
        "Retry 1 sent 70s after the previous attempt; Retry-After of 900s was not honoured.",
        "Connector status set to auth_expired after 3 consecutive invalid_grant responses.",
        "field_mapping.validation: property 'renewal_date': value '15/01/2027' does not match",
    ],
)
def test_diagnostic_vocabulary_is_not_over_masked(text: str) -> None:
    assert mask_secrets(text) == text and not contains_secret_pattern(text)


def test_bounded_collapses_whitespace_and_truncates_with_an_ellipsis() -> None:
    assert bounded("  a \n\t b  ", 50) == "a b"
    assert bounded(None, 5) == "" and bounded("", 5) == ""
    out = bounded("x" * 100, 10)
    assert len(out) == 10 and out.endswith("…")


def test_safe_excerpt_masks_before_truncating() -> None:
    secret = "access_token=" + "A" * 60
    out = safe_excerpt("note " + secret, 12)
    assert "AAAA" not in out and len(out) <= 12


# -- evidence registry ----------------------------------------------------------------------------------
def ticket() -> TicketSnapshot:
    return TicketSnapshot(
        ticket_id=uuid.UUID(int=1),
        ticket_ref="NS-1001",
        subject="Sync stopped",
        message="Sync stopped yesterday.",
        integration_key="crm_sync",
        priority="urgent",
        status="open",
        created_at=NOW,
        customer_id=uuid.UUID(int=2),
        customer_ref="CUST-1001",
    )


def context(**kw: object) -> CustomerContext:
    base: dict[str, object] = {
        "profile": CustomerProfile(
            customer_id=uuid.UUID(int=2),
            external_ref="CUST-1001",
            name="Acme",
            plan="Growth",
            product_version="4.2",
            status="active",
        ),
        "integration_key": "crm_sync",
        "connector": ConnectorStatus(
            integration_id=uuid.UUID(int=3),
            integration_key="crm_sync",
            display_name="CRM Contact Sync",
            status="auth_expired",
            last_success_at=NOW - timedelta(days=1),
        ),
        "sync_events": [
            SyncEventView(
                event_id=uuid.UUID(int=4),
                event_type="token_refresh",
                outcome="failure",
                error_code="invalid_grant",
                message="Token refresh rejected: invalid_grant",
                occurred_at=NOW,
                details=EventDetails(http_status=400, provider_error="invalid_grant"),
            )
        ],
        "application_logs": [
            ApplicationLogView(
                log_id=uuid.UUID(int=5),
                severity="error",
                error_code="invalid_grant",
                message="oauth.token_refresh: provider returned invalid_grant",
                occurred_at=NOW,
                component="oauth",
            )
        ],
        "related_tickets": [
            RelatedTicketView(
                ticket_id=uuid.UUID(int=6),
                ticket_ref="NS-0911",
                subject="Consent screen",
                status="resolved",
                priority="normal",
                created_at=NOW - timedelta(days=60),
            )
        ],
        "release_events": [
            ReleaseEventView(
                release_event_id=uuid.UUID(int=7),
                release_name="CRM Contact Sync 4.2.0",
                product_version="4.2",
                summary="Retry scheduler rewritten",
                occurred_at=NOW - timedelta(days=7),
            )
        ],
    }
    return CustomerContext(**(base | kw))  # type: ignore[arg-type]


def citation(n: int = 1, **kw: object) -> KnowledgeCitation:
    base: dict[str, object] = {
        "evidence_id": f"kb:{uuid.UUID(int=100 + n)}",
        "chunk_id": uuid.UUID(int=100 + n),
        "document_id": uuid.UUID(int=200 + n),
        "source_id": "KB-RUNBOOK-AUTH-001",
        "document_title": "Authentication Failures",
        "section_path": "Authentication Failures > Resolution",
        "document_type": "runbook",
        "integration_key": "crm_sync",
        "product_version": None,
        "final_rank": n,
        "score": 6.0,
        "score_kind": "cross_encoder",
        "excerpt": "Reauthorise the connector with a fresh OAuth consent.",
    }
    return KnowledgeCitation(**(base | kw))  # type: ignore[arg-type]


def test_registry_registers_every_source_with_a_typed_prefixed_id() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [citation()])
    kinds = (
        "TICKET",
        "CUSTOMER_RECORD",
        "SYNC_EVENT",
        "APP_LOG",
        "RELEASE_EVENT",
        "KNOWLEDGE_CHUNK",
    )
    by_type = {t: [r.evidence_id.split(":")[0] for r in reg.of_type(t)] for t in kinds}
    assert by_type == {
        "TICKET": ["ticket", "ticket"],
        "CUSTOMER_RECORD": ["customer", "connector"],
        "SYNC_EVENT": ["sync_event"],
        "APP_LOG": ["app_log"],
        "RELEASE_EVENT": ["release"],
        "KNOWLEDGE_CHUNK": ["kb"],
    }
    assert len(reg) == 8 and len(set(reg.ids())) == 8


def test_customer_and_knowledge_ids_are_distinguishable_and_separated() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [citation()])
    kb = reg.knowledge_ids()
    facts = reg.customer_fact_ids()
    assert kb == {f"kb:{uuid.UUID(int=101)}"} and not (kb & facts)
    assert facts == {
        f"customer:{uuid.UUID(int=2)}",
        f"connector:{uuid.UUID(int=3)}",
        f"sync_event:{uuid.UUID(int=4)}",
        f"app_log:{uuid.UUID(int=5)}",
    }
    # ticket text, release notes and documentation can support but never confirm a customer fact
    assert f"ticket:{uuid.UUID(int=1)}" not in facts
    assert f"release:{uuid.UUID(int=7)}" not in facts
    assert all(r.evidence_type != "KNOWLEDGE_CHUNK" for r in reg.customer_evidence())


def test_connector_and_event_excerpts_carry_the_facts_the_diagnosis_needs() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [])
    connector = reg.get(f"connector:{uuid.UUID(int=3)}")
    assert connector is not None and "connector_status=auth_expired" in connector.excerpt
    event = reg.get(f"sync_event:{uuid.UUID(int=4)}")
    assert event is not None
    assert "error_code=invalid_grant" in event.excerpt and "http_status=400" in event.excerpt
    assert event.occurred_at == NOW


def test_the_ticket_is_registered_as_unverified_claims() -> None:
    t = EvidenceRegistry.build(ticket(), context(), []).get(f"ticket:{uuid.UUID(int=1)}")
    assert t is not None and "claims" in t.relevance_note.lower()


def test_knowledge_evidence_states_it_does_not_prove_customer_events() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [citation()])
    kb = reg.get(f"kb:{uuid.UUID(int=101)}")
    assert kb is not None and "does not prove" in kb.relevance_note
    assert "KB-RUNBOOK-AUTH-001" in kb.source_label


def test_excerpts_are_bounded() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [citation(excerpt="x " * 2000)])
    assert all(len(r.excerpt) <= EXCERPT_LIMIT for r in reg)


def test_duplicate_ids_do_not_overwrite_the_first_registration() -> None:
    reg = EvidenceRegistry.build(
        ticket(), context(), [citation(), citation(excerpt="different text here")]
    )
    assert len(reg.of_type("KNOWLEDGE_CHUNK")) == 1
    first = reg.get(f"kb:{uuid.UUID(int=101)}")
    assert first is not None and "Reauthorise" in first.excerpt


def test_empty_context_registers_only_the_ticket() -> None:
    reg = EvidenceRegistry.build(ticket(), CustomerContext(missing_data=["connector_status"]), [])
    assert reg.ids() == [f"ticket:{uuid.UUID(int=1)}"] and reg.customer_fact_ids() == set()


def test_release_notes_say_whether_they_match_the_customers_version() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [])
    release = reg.get(f"release:{uuid.UUID(int=7)}")
    assert release is not None
    assert "matches the customer's installed version" in release.relevance_note


def test_membership_and_ordering_are_stable() -> None:
    reg = EvidenceRegistry.build(ticket(), context(), [citation(1), citation(2)])
    assert f"kb:{uuid.UUID(int=102)}" in reg and "kb:nonexistent" not in reg
    again = EvidenceRegistry.build(ticket(), context(), [citation(1), citation(2)])
    assert reg.ids() == again.ids()
