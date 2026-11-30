"""Findings from the first live Groq run, pinned as regression tests:

* prompts/schemas were too large for provider token budgets -> short evidence-ID aliases;
* a failed call lost its token/retry accounting;
* a bare "rejected the request" hid whether it was a 413, a 429 or a schema error.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest

from app.agents.evidence import ALIAS_PREFIX, EvidenceRegistry
from app.agents.json_schema import provider_json_schema, translate_evidence_ids
from app.agents.llm import (
    InvalidAgentOutput,
    LLMProviderRateLimited,
    LLMProviderRejected,
    LLMProviderTimeout,
    provider_error_suffix,
)
from app.agents.nodes.common import llm_failure_update
from app.schemas.analysis import DiagnosisResult
from tests.support.groq_mock import ScriptedTransport, chat_completion, error_response, make_llm
from tests.unit.test_sanitize_and_evidence import citation, context, ticket
from tests.unit.test_workflow_units import diag


def registry() -> EvidenceRegistry:
    return EvidenceRegistry.build(ticket(), context(), [citation(1), citation(2)])


# -- aliases ---------------------------------------------------------------------------------------
def test_aliases_are_short_typed_unique_and_bijective() -> None:
    reg = registry()
    aliases = reg.alias_map()
    assert len(aliases) == len(reg) == len(set(aliases))
    assert set(aliases.values()) == set(reg.ids())  # every canonical ID has exactly one alias
    assert reg.canonical_to_alias() == {v: k for k, v in aliases.items()}
    for alias, canonical in aliases.items():
        assert alias[:2] == ALIAS_PREFIX[canonical.split(":", 1)[0]] and alias[2:].isdigit()
        assert len(alias) >= 3 and len(alias) < len(canonical) / 3  # genuinely shorter


def test_aliases_follow_registration_order_and_are_stable() -> None:
    aliases = list(registry().alias_map())
    assert aliases == list(registry().alias_map())
    assert aliases[0] == "TK01" and "KB01" in aliases and "KB02" in aliases and "CN01" in aliases


def test_alias_namespaces_never_collide_across_kinds() -> None:
    assert len(set(ALIAS_PREFIX.values())) == len(ALIAS_PREFIX)


# -- translation -------------------------------------------------------------------------------------
def test_translation_maps_every_evidence_id_field_and_leaves_everything_else_alone() -> None:
    mapping = {"SE01": "sync_event:aaa", "KB01": "kb:bbb"}
    reply = {
        "hypotheses": [
            {
                "title": "SE01 is not an id here",
                "evidence_ids": ["SE01", "KB01"],
                "contrary_evidence_ids": ["KB01"],
            }
        ],
        "confirmed_facts": [{"statement": "KB01 appears in prose", "evidence_ids": ["SE01"]}],
        "cited_evidence_ids": ["KB01", "ZZ99"],
        "troubleshooting_steps": ["SE01", "KB01"],
    }
    out = translate_evidence_ids(reply, mapping)
    assert out["hypotheses"][0]["evidence_ids"] == ["sync_event:aaa", "kb:bbb"]
    assert out["hypotheses"][0]["contrary_evidence_ids"] == ["kb:bbb"]
    assert out["confirmed_facts"][0]["evidence_ids"] == ["sync_event:aaa"]
    assert out["cited_evidence_ids"] == [
        "kb:bbb",
        "ZZ99",
    ]  # an unknown value is NOT mapped to anything
    assert out["troubleshooting_steps"] == ["SE01", "KB01"]  # prose fields are never rewritten
    assert out["hypotheses"][0]["title"] == "SE01 is not an id here"
    assert reply["cited_evidence_ids"] == ["KB01", "ZZ99"]  # the input is not mutated


def test_translation_tolerates_odd_shapes() -> None:
    assert translate_evidence_ids({"evidence_ids": "not-a-list"}, {"a": "b"}) == {
        "evidence_ids": "not-a-list"
    }
    assert translate_evidence_ids({"evidence_ids": [1, None, "a"]}, {"a": "b"}) == {
        "evidence_ids": [1, None, "b"]
    }
    assert translate_evidence_ids([], {}) == [] and translate_evidence_ids("x", {"x": "y"}) == "x"


def test_the_provider_schema_with_aliases_is_much_smaller_than_with_canonical_ids() -> None:
    reg = registry()
    canonical = len(json.dumps(provider_json_schema(DiagnosisResult, evidence_ids=reg.ids())))
    aliased = len(
        json.dumps(provider_json_schema(DiagnosisResult, evidence_ids=list(reg.alias_map())))
    )
    assert aliased < canonical * 0.7


# -- the service translates before validating ----------------------------------------------------------
def reply_citing(*ids: str) -> dict[str, Any]:
    return json.loads(diag().model_copy(update={}).model_dump_json()) | {
        "hypotheses": [
            {
                "title": "Expired credential",
                "explanation": "invalid_grant recorded in events.",
                "confidence": "HIGH",
                "evidence_ids": list(ids),
                "contrary_evidence_ids": [],
                "assumptions": [],
            }
        ],
        "confirmed_facts": [{"statement": "Connector auth_expired", "evidence_ids": [ids[0]]}],
    }


def test_the_reply_is_translated_to_canonical_ids_before_validation() -> None:
    reg = registry()
    aliases = reg.alias_map()
    t = ScriptedTransport(chat_completion(reply_citing("CN01", "KB01")))
    llm = make_llm(t)
    result = llm.generate_structured(
        task="d",
        system="TASK: d",
        user="u",
        schema=DiagnosisResult,
        evidence_ids=list(aliases),
        id_aliases=aliases,
    )
    assert result.parsed.hypotheses[0].evidence_ids == [aliases["CN01"], aliases["KB01"]]
    assert all(i in reg for i in result.parsed.cited_ids())  # canonical, registered IDs
    enum = str(t.requests[0]["response_format"]["json_schema"]["schema"])
    assert "'CN01'" in enum and "connector:" not in enum  # the model was only offered aliases


def test_an_invented_id_is_not_silently_mapped_to_a_real_one() -> None:
    reg = registry()
    aliases = reg.alias_map()

    def validator(parsed: DiagnosisResult) -> list[str]:
        return [f"unknown: {i}" for i in parsed.cited_ids() if i not in reg]

    t = ScriptedTransport(chat_completion(reply_citing("CN01", "KB99")))
    with pytest.raises(InvalidAgentOutput):
        make_llm(t, llm_max_repair_attempts=0).generate_structured(
            task="d",
            system="TASK: d",
            user="u",
            schema=DiagnosisResult,
            validator=validator,
            evidence_ids=list(aliases),
            id_aliases=aliases,
        )


def test_a_canonical_id_cited_directly_is_not_an_alias_and_stays_unknown() -> None:
    """A model that ignores the aliases and cites a real-looking canonical ID is still checked."""
    reg = registry()
    foreign = f"kb:{uuid.uuid4()}"
    t = ScriptedTransport(chat_completion(reply_citing("CN01", foreign)))
    result = make_llm(t).generate_structured(
        task="d",
        system="TASK: d",
        user="u",
        schema=DiagnosisResult,
        evidence_ids=list(reg.alias_map()),
        id_aliases=reg.alias_map(),
    )
    assert foreign in result.parsed.cited_ids() and foreign not in reg


# -- output cap -----------------------------------------------------------------------------------------
def test_per_call_output_cap_can_only_lower_the_configured_cap() -> None:
    t = ScriptedTransport(chat_completion({"issue_category": "UNKNOWN"}))
    from app.schemas.analysis import TicketClassification

    for configured, requested, expected in (
        (3000, 1200, 1200),
        (1000, 5000, 1000),
        (3000, None, 3000),
    ):
        t.requests.clear()
        make_llm(t, llm_max_output_tokens=configured).generate_structured(
            task="c",
            system="TASK: c",
            user="u",
            schema=TicketClassification,
            max_output_tokens=requested,
        )
        assert t.requests[0]["max_completion_tokens"] == expected


# -- failed calls keep their accounting ------------------------------------------------------------------
def test_a_failed_call_reports_its_retries_and_tokens() -> None:
    t = ScriptedTransport(httpx.ReadTimeout("slow"))
    with pytest.raises(LLMProviderTimeout) as exc:
        make_llm(t, llm_max_retries=2).generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    assert exc.value.usage is not None and exc.value.usage.retries == 2
    update = llm_failure_update(exc.value, "diagnose_issue")
    assert (
        update["llm_usage"][0]["retries"] == 2 and update["workflow_status"] == "FAILED_RETRYABLE"
    )


def test_invalid_output_failure_reports_the_attempts_made() -> None:
    t = ScriptedTransport(chat_completion("garbage"))
    with pytest.raises(InvalidAgentOutput) as exc:
        make_llm(t, llm_max_repair_attempts=1).generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    assert exc.value.usage is not None and (exc.value.usage.calls, exc.value.usage.repairs) == (
        2,
        1,
    )
    assert llm_failure_update(exc.value, "n")["llm_usage"][0]["calls"] == 2


# -- provider error diagnostics -----------------------------------------------------------------------------
def structured_error(status: int, code: str, kind: str, message: str = "m") -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "type": kind, "code": code}})


def test_a_413_is_reported_as_too_large_with_its_status_and_code() -> None:
    t = ScriptedTransport(structured_error(413, "request_too_large", "tokens"))
    with pytest.raises(LLMProviderRejected) as exc:
        make_llm(t).generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    assert (
        "too large" in exc.value.message
        and "HTTP 413" in exc.value.message
        and "request_too_large" in exc.value.message
    )
    assert len(t.requests) == 1 and exc.value.retryable is False  # retrying cannot make it smaller


def test_a_429_names_its_status_and_code() -> None:
    t = ScriptedTransport(structured_error(429, "rate_limit_exceeded", "tokens"))
    with pytest.raises(LLMProviderRateLimited) as exc:
        make_llm(t, llm_max_retries=0).generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    assert "HTTP 429" in exc.value.message and "rate_limit_exceeded" in exc.value.message


def test_a_generic_400_names_its_status_and_code_instead_of_a_bare_rejection() -> None:
    t = ScriptedTransport(
        structured_error(
            400, "invalid_request_error", "invalid_request_error", "bad request detail"
        )
    )
    with pytest.raises(LLMProviderRejected) as exc:
        make_llm(t, llm_structured_output_mode="json_object").generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    assert "HTTP 400" in exc.value.message and "invalid_request_error" in exc.value.message
    assert "bad request detail" not in exc.value.message  # the free-text message is never exposed


def test_unsafe_provider_codes_are_not_echoed() -> None:
    t = ScriptedTransport(
        structured_error(400, "x; DROP TABLE users;--", "has spaces & <tags>", "m")
    )
    with pytest.raises(LLMProviderRejected) as exc:
        make_llm(t).generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    assert exc.value.message.endswith("(HTTP 400).") and "DROP" not in exc.value.message


def test_the_provider_message_is_logged_for_operators_without_the_organisation_id(
    capsys, caplog
) -> None:  # type: ignore[no-untyped-def]
    detail = "Rate limit reached for model `x` in organization `org_01h9secretorg` on tokens per minute (TPM): Limit 8000, Requested 9000."
    t = ScriptedTransport(structured_error(429, "rate_limit_exceeded", "tokens", detail))
    with pytest.raises(LLMProviderRateLimited):
        make_llm(t, llm_max_retries=0).generate_structured(
            task="d", system="TASK: d", user="u", schema=DiagnosisResult
        )
    out = capsys.readouterr()
    logs = out.out + out.err + caplog.text
    assert "llm_provider_error" in logs and "Limit 8000" in logs and "Requested 9000" in logs
    assert "org_01h9secretorg" not in logs and "org_..." in logs


def test_suffix_helper_handles_missing_bodies() -> None:
    import groq

    request = httpx.Request("POST", "https://example.test")
    exc = groq.APIStatusError("boom", response=httpx.Response(418, request=request), body=None)
    assert provider_error_suffix(exc) == " (HTTP 418)"


_ = error_response  # re-exported helper kept importable for ad-hoc debugging


# -- provider-side schema validation (400 json_validate_failed) ---------------------------------------
PROVIDER_MSG = (
    "Generated JSON does not match the expected schema. Please adjust your prompt. See "
    "'failed_generation' for more details. Error: jsonschema: '/cited_evidence_ids' does not "
    "validate with /properties/cited_evidence_ids/maxItems: maxItems: got 15, want 12"
)


def test_the_providers_schema_violation_is_passed_back_so_the_model_can_fix_it() -> None:
    """Live finding: Groq answers a too-long list with 400 json_validate_failed. The old generic
    'invalid JSON' repair message repeated the same mistake; the provider's own detail does not."""
    ok = {"label": "A", "items": []}
    t = ScriptedTransport(
        structured_error(400, "json_validate_failed", "invalid_request_error", PROVIDER_MSG),
        chat_completion(ok),
    )
    from tests.unit.test_llm_groq import Answer

    result = make_llm(t).generate_structured(task="d", system="TASK: d", user="u", schema=Answer)
    assert result.usage.repairs == 1 and result.parsed.label == "A"
    feedback = t.requests[1]["messages"][-1]["content"]
    assert "maxItems: got 15, want 12" in feedback and "/cited_evidence_ids" in feedback
    assert "failed_generation" not in feedback and "Please adjust your prompt" not in feedback


def test_a_provider_validation_error_without_detail_still_gets_a_repair() -> None:
    t = ScriptedTransport(
        structured_error(
            400, "json_validate_failed", "invalid_request_error", "json_validate_failed"
        ),
        chat_completion({"label": "A", "items": []}),
    )
    from tests.unit.test_llm_groq import Answer

    result = make_llm(t).generate_structured(task="d", system="TASK: d", user="u", schema=Answer)
    assert result.usage.repairs == 1
    assert "did not match the schema" in t.requests[1]["messages"][-1]["content"]


def test_two_repair_attempts_are_the_default() -> None:
    from tests.conftest import make_settings

    assert make_settings("postgresql+psycopg://u:p@h/d").llm_max_repair_attempts == 2
