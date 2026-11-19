"""Secret redaction in logs, JSON log shape, and content hashing."""

from __future__ import annotations

import json
import logging

import structlog

from app.core.hashing import normalise_text, sha256_text
from app.core.logging import REDACTED, configure_logging, get_logger, redact_sensitive


def test_redact_sensitive_masks_by_key_name_recursively() -> None:
    payload = {
        "ticket": "NS-1001",
        "api_key": "abc",
        "nested": {"Authorization": "Bearer xyz", "ok": 1, "items": [{"refresh_token": "t"}]},
        "OPENAI_API_KEY": "sk-1",
        "password": "pw",
    }
    out = redact_sensitive(payload)
    assert out["ticket"] == "NS-1001"
    assert out["api_key"] == REDACTED
    assert out["nested"]["Authorization"] == REDACTED
    assert out["nested"]["ok"] == 1
    assert out["nested"]["items"][0]["refresh_token"] == REDACTED
    assert out["OPENAI_API_KEY"] == REDACTED
    assert out["password"] == REDACTED
    # input is not mutated
    assert payload["api_key"] == "abc"


def test_usage_counters_and_config_values_are_not_over_redacted() -> None:
    """Spec 15 requires input_tokens/output_tokens in logs; 'token' as a plural must pass."""
    safe = {
        "input_tokens": 120,
        "output_tokens": 45,
        "total_tokens": 165,
        "chunk_size_tokens": 450,
        "chunk_overlap_tokens": 80,
        "llm_configured": False,
        "node_name": "diagnose_issue",
    }
    assert redact_sensitive(safe) == safe


def test_secret_like_keys_are_redacted_in_every_common_spelling() -> None:
    secrets = {
        "token": "t",
        "access_token": "t",
        "refresh_token": "t",
        "id-token": "t",
        "Authorization": "Bearer x",
        "x-api-key": "k",
        "apikey": "k",
        "client_secret": "s",
        "DB_PASSWORD": "p",
        "passwd": "p",
        "private_key": "k",
        "Set-Cookie": "c",
        "aws_credentials": "c",
    }
    out = redact_sensitive(secrets)
    assert set(out.values()) == {REDACTED}


def test_redact_sensitive_is_depth_bounded() -> None:
    nested: dict = {}
    cursor = nested
    for _ in range(50):
        cursor["k"] = {}
        cursor = cursor["k"]
    redact_sensitive(nested)  # must terminate


def test_logs_are_single_line_json_with_service_and_redaction(
    capsys: object,
) -> None:
    configure_logging("INFO")
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id="req-123456")
    get_logger("test").info("hello", api_key="should-not-appear", detail="visible")
    logging.getLogger("stdlib.logger").warning("from stdlib")
    out = capsys.readouterr().out.strip().splitlines()  # type: ignore[attr-defined]
    structlog.contextvars.clear_contextvars()

    records = [json.loads(line) for line in out]
    ours = next(r for r in records if r["event"] == "hello")
    assert ours["service"] == "supportlens"
    assert ours["request_id"] == "req-123456"
    assert ours["level"] == "info"
    assert ours["detail"] == "visible"
    assert ours["api_key"] == REDACTED
    assert "should-not-appear" not in "\n".join(out)
    assert "timestamp" in ours
    # stdlib records share the JSON shape
    assert any(r["event"] == "from stdlib" for r in records)


def test_normalise_text_is_line_ending_and_trailing_space_insensitive() -> None:
    assert normalise_text("a  \r\nb\r\n\r\n") == "a\nb\n"
    assert sha256_text("a  \r\nb\r\n") == sha256_text("a\nb")


def test_sha256_text_is_64_hex_and_content_sensitive() -> None:
    h = sha256_text("hello")
    assert len(h) == 64 and int(h, 16) >= 0
    assert h != sha256_text("hello!")
