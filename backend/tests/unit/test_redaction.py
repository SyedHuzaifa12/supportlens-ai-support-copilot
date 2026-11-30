"""PII / secret masking: positive and negative examples, determinism and the three boundaries.

Pattern masking is best-effort. These tests pin what *is* promised (listed formats are masked,
ordinary diagnostic vocabulary is not) and make no claim beyond that.
"""

from __future__ import annotations

import json
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict

from app.core.logging import redact_sensitive
from app.core.sanitize import contains_secret_pattern, mask_secrets, safe_excerpt
from app.safety.redaction import (
    REDACTED,
    REDACTED_EMAIL,
    REDACTED_PHONE,
    RedactionService,
    configure_redaction,
    get_redactor,
)
from tests.support.groq_mock import ScriptedTransport, chat_completion, make_llm

SVC = RedactionService()

# -- positives -----------------------------------------------------------------------------------
SECRETS = [
    "Authorization: Bearer abcdef0123456789abcdef",
    "authorization=Basic dXNlcjpwYXNzd29yZA==",
    "Bearer abcdef0123456789",
    "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r",
    "key gsk_abcdefghijklmnopqrstuvwx",
    "key sk-abcdefghijklmnopqrstuvwx",
    "key AIzaSyA1234567890abcdefghijklmnopqrstu",
    "key ghp_abcdefghijklmnopqrstuvwx0123",
    "aws AKIAABCDEFGHIJKLMNOP",
    "access_token=ya29.a0AfH6SMBx",
    "refresh_token: 1//0gAbCdEfGhIjK",
    'payload {"client_secret": "s3cr3t-value-123"}',
    "oauth_token = abc123xyz",
    "api_key=abc123",
    "password: hunter2",
    "client-secret=zzz999",
    "x" * 8 + " " + "A1b2C3d4" * 6,  # long opaque blob
]


@pytest.mark.parametrize("sample", SECRETS)
def test_secret_formats_are_masked(sample: str) -> None:
    out = SVC.redact_text(sample)
    assert out.redacted and REDACTED in out.text
    for needle in (
        "abcdef0123456789",
        "dXNlcjpwYXNzd29yZA",
        "eyJzdWIi",
        "abcdefghijklmnopqrstuvwx",
        "AIzaSyA123",
        "AKIAABCDEFGHIJKLMNOP",
        "ya29",
        "0gAbCdEf",
        "s3cr3t-value-123",
        "abc123xyz",
        "hunter2",
        "zzz999",
        "A1b2C3d4A1b2",
    ):
        assert needle not in out.text


def test_emails_are_masked_and_counted_by_category() -> None:
    out = SVC.redact_text("Contact jane.doe+crm@example.co.uk or ops@acme.io today.")
    assert out.text == f"Contact {REDACTED_EMAIL} or {REDACTED_EMAIL} today."
    assert out.counts == {"email": 2}


@pytest.mark.parametrize(
    "phone",
    ["+1 (415) 555-0100", "+44 20 7946 0958", "415-555-0100", "(415) 555-0100", "415.555.0100"],
)
def test_unambiguous_phone_numbers_are_masked(phone: str) -> None:
    out = SVC.redact_text(f"Call me on {phone} please")
    assert REDACTED_PHONE in out.text and "555" not in out.text and out.counts == {"phone": 1}


# -- negatives: ordinary technical evidence must survive -----------------------------------------------
SAFE = [
    "error_code=invalid_grant http_status=401 retry_after_seconds=900",
    "connector_status=auth_expired; last_success=2026-11-14 09:05 UTC",
    "product_version=4.2.0; plan=pro; batch_size=500",
    "2026-11-17T14:00:00+00:00",
    "ticket:29acbfa4-9aad-5459-81f6-40122b41d50f",
    "sync_event:e504be7a-52e7-5bc0-9b7e-6e0b1014089f kb:5135021a-943c-4394-8cc9-a34384f83358",
    "input_tokens=5127 output_tokens=1157 chunk_size_tokens=450",
    "retries were sent 65-90s apart; 429 responses with a 900s cooldown",
    "tenant_id=29acbfa4-9aad-5459-81f6-40122b41d50f",
    "The refresh token expired, so the user must reauthorise the connector.",
    "Request id 6f1c2d3e4a5b46789abcdef012345678",
    "Version 2026.11.17 build 1700000000 on 10.20.30.40",
    "Records 1,000-2,500 of 1700000000",
    "http_429 http_500 field_mapping_rejected",
]


@pytest.mark.parametrize("sample", SAFE)
def test_ordinary_technical_text_is_not_over_redacted(sample: str) -> None:
    assert SVC.redact_text(sample).text == sample
    assert not contains_secret_pattern(sample)


def test_usage_counters_and_ids_survive_structure_redaction() -> None:
    data = {
        "input_tokens": 12,
        "output_tokens": 7,
        "chunk_size_tokens": 450,
        "tenant_id": "29acbfa4-9aad-5459-81f6-40122b41d50f",
        "error_code": "invalid_grant",
        "access_token": "abc",
        "nested": {"client_secret": "x", "Authorization": "Bearer y", "note": "mail a@b.io"},
        "items": [{"password": "p"}, "call 415-555-0100"],
    }
    out = SVC.redact(data)
    assert (
        out["input_tokens"] == 12 and out["output_tokens"] == 7 and out["chunk_size_tokens"] == 450
    )
    assert out["tenant_id"] == data["tenant_id"] and out["error_code"] == "invalid_grant"
    assert out["access_token"] == REDACTED and out["nested"]["client_secret"] == REDACTED
    assert out["nested"]["Authorization"] == REDACTED
    assert out["nested"]["note"] == f"mail {REDACTED_EMAIL}"
    assert out["items"] == [{"password": REDACTED}, f"call {REDACTED_PHONE}"]
    assert data["access_token"] == "abc"  # the input is never mutated


def test_redaction_is_deterministic_and_idempotent() -> None:
    text = "mail jane@example.com, Bearer abcdef0123456789, 415-555-0100"
    once = SVC.mask(text)
    assert once == SVC.mask(text) and SVC.mask(once) == once


def test_redaction_has_no_reverse_mapping() -> None:
    a = SVC.mask("jane@example.com")
    b = SVC.mask("john@example.org")
    assert a == b == REDACTED_EMAIL  # two different values are indistinguishable afterwards


# -- configurability --------------------------------------------------------------------------------
def test_extra_patterns_and_fields_are_honoured() -> None:
    svc = RedactionService(
        extra_patterns=[r"\bACCT-\d{6}\b"], extra_sensitive_fields=["ssn", "contact_name"]
    )
    out = svc.redact({"ssn": "123-45-6789", "contact_name": "Jane", "note": "see ACCT-123456"})
    assert out == {"ssn": REDACTED, "contact_name": REDACTED, "note": f"see {REDACTED}"}
    assert SVC.mask("see ACCT-123456") == "see ACCT-123456"  # defaults do not know the custom rule


def test_process_wide_configuration_reaches_sanitize_and_logging_helpers() -> None:
    configure_redaction(extra_patterns=[r"\bACCT-\d{6}\b"], extra_sensitive_fields=["ssn"])
    assert mask_secrets("see ACCT-123456") == f"see {REDACTED}"
    assert safe_excerpt("ACCT-123456 jane@example.com") == f"{REDACTED} {REDACTED_EMAIL}"
    assert redact_sensitive({"ssn": "1"}) == {"ssn": REDACTED}
    assert get_redactor().contains_sensitive("ACCT-123456")


def test_invalid_extra_pattern_is_rejected_at_startup() -> None:
    from pydantic import ValidationError

    from tests.conftest import make_settings

    with pytest.raises(ValidationError, match="invalid regex"):
        make_settings("postgresql+psycopg://u:p@h/d", redaction_extra_patterns=["("])


# -- boundary 1: the LLM -----------------------------------------------------------------------------
class Out(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Literal["A", "B"]


RAW_USER = (
    "Customer jane.doe@example.com (phone +1 (415) 555-0100) says: token=ya29.secretvalue123 "
    "and Authorization: Bearer abcdef0123456789abcdef fail. error_code=invalid_grant"
)


def test_prompts_are_masked_before_they_reach_the_provider_and_repair_feedback_too() -> None:
    t = ScriptedTransport(chat_completion("not json"), chat_completion({"label": "A"}))
    llm = make_llm(t)
    result = llm.generate_structured(
        task="unit",
        system="TASK: unit\nrules for bob@corp.io",
        user=RAW_USER,
        schema=Out,
    )
    assert result.parsed.label == "A" and len(t.requests) == 2
    wire = json.dumps(t.requests)
    for raw in (
        "jane.doe@example.com",
        "555-0100",
        "ya29.secretvalue123",
        "abcdef0123456789abcdef",
        "bob@corp.io",
    ):
        assert raw not in wire
    assert "error_code=invalid_grant" in wire  # diagnostic evidence is preserved
    assert REDACTED_EMAIL in wire and REDACTED_PHONE in wire


def test_masking_is_logged_as_counts_only(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    llm = make_llm(ScriptedTransport(chat_completion({"label": "A"})))
    llm.generate_structured(task="unit", system="TASK: unit", user=RAW_USER, schema=Out)
    out = capsys.readouterr()
    text = out.out + out.err + caplog.text
    assert "llm_prompt_redacted" in text and "email" in text
    for raw in ("jane.doe@example.com", "ya29.secretvalue123", "abcdef0123456789abcdef"):
        assert raw not in text


def test_gemini_boundary_is_masked_too() -> None:
    from tests.support.gemini_mock import gemini_completion, make_gemini

    t = ScriptedTransport(gemini_completion({"label": "A"}))
    make_gemini(t).generate_structured(task="unit", system="TASK: unit", user=RAW_USER, schema=Out)
    wire = json.dumps(t.requests)
    assert "jane.doe@example.com" not in wire and "ya29.secretvalue123" not in wire


# -- boundary 2: logs ----------------------------------------------------------------------------------
def test_log_events_mask_free_text_secrets_and_sensitive_keys(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    from app.core.logging import configure_logging, get_logger

    configure_logging("INFO")
    get_logger("test").info(
        "probe",
        detail="user jane.doe@example.com sent Bearer abcdef0123456789abcdef",
        access_token="raw-token-value",
        input_tokens=42,
    )
    out = capsys.readouterr()
    text = out.out + out.err + caplog.text
    assert "probe" in text and "input_tokens" in text and "42" in text
    assert "jane.doe@example.com" not in text and "abcdef0123456789abcdef" not in text
    assert "raw-token-value" not in text
