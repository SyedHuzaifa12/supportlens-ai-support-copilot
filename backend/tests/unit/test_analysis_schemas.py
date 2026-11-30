"""Pydantic contracts for the analysis workflow, and the provider JSON-schema converter."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from app.agents.json_schema import provider_json_schema
from app.schemas.analysis import (
    AnalyseRequest,
    AnalysisRunResult,
    ConfirmedFact,
    CreateEscalationParams,
    DiagnosisResult,
    EscalationStatus,
    EvidenceReference,
    LLMProposedAction,
    LLMResolutionDraft,
    ProposedActionDraft,
    ResolutionDraft,
    RootCauseHypothesis,
    ScheduleSyncRetryParams,
    TicketClassification,
)

CUST, INTEG, TICKET, RUN = (uuid.uuid4() for _ in range(4))


def hypothesis(**kw: object) -> dict:  # type: ignore[type-arg]
    base = {
        "title": "Expired OAuth credential",
        "explanation": "The provider rejected the stored refresh token with invalid_grant.",
        "confidence": "HIGH",
        "evidence_ids": ["sync_event:1"],
    }
    return base | kw


def diagnosis(**kw: object) -> dict:  # type: ignore[type-arg]
    base = {
        "status": "DIAGNOSED",
        "summary": "The connector credential is expired.",
        "hypotheses": [hypothesis()],
        "confirmed_facts": [
            {"statement": "Connector status is auth_expired", "evidence_ids": ["connector:1"]}
        ],
        "missing_evidence": [],
        "recommended_follow_up_questions": [],
        "overall_confidence": "HIGH",
        "confidence_rationale": "Structured events and the runbook agree.",
    }
    return base | kw


# -- classification ----------------------------------------------------------------------------------
def test_classification_accepts_valid_output_and_defaults_are_independent() -> None:
    a = TicketClassification(issue_category="AUTHENTICATION", integration_key="crm_sync")
    b = TicketClassification(issue_category="UNKNOWN")
    a.ambiguity_flags.append("x")
    assert b.ambiguity_flags == [] and b.search_queries == [] and b.integration_key is None


def test_classification_search_queries_are_bounded_to_three() -> None:
    q = ["alpha beta", "gamma delta", "epsilon zeta"]
    assert TicketClassification(issue_category="UNKNOWN", search_queries=q).search_queries == q
    with pytest.raises(ValidationError):
        TicketClassification(issue_category="UNKNOWN", search_queries=[*q, "one more query"])


@pytest.mark.parametrize("bad", ["NOT_A_CATEGORY", "authentication", ""])
def test_classification_category_is_a_closed_vocabulary(bad: str) -> None:
    with pytest.raises(ValidationError):
        TicketClassification(issue_category=bad)  # type: ignore[arg-type]


def test_classification_normalises_integration_key_spelling() -> None:
    c = TicketClassification(issue_category="UNKNOWN", integration_key="CRM-Sync ")
    assert c.integration_key == "crm_sync"
    assert (
        TicketClassification(issue_category="UNKNOWN", integration_key="  ").integration_key is None
    )


def test_classification_rejects_unknown_fields_such_as_a_tenant() -> None:
    with pytest.raises(ValidationError):
        TicketClassification(issue_category="UNKNOWN", tenant_id="tenant_orbit")  # type: ignore[call-arg]


def test_classification_required_context_is_closed_and_deduplicated() -> None:
    c = TicketClassification(
        issue_category="UNKNOWN",
        required_context=["sync_events", "sync_events", "application_logs"],
    )
    assert c.required_context == ["sync_events", "application_logs"]
    with pytest.raises(ValidationError):
        TicketClassification(issue_category="UNKNOWN", required_context=["raw_sql"])  # type: ignore[list-item]


# -- hypotheses and diagnosis ----------------------------------------------------------------------------
def test_hypothesis_needs_evidence_or_an_admission_that_it_is_missing() -> None:
    with pytest.raises(ValidationError, match="evidence"):
        RootCauseHypothesis(**hypothesis(evidence_ids=[]))
    ok = RootCauseHypothesis(
        **hypothesis(evidence_ids=[], assumptions=["No sync events exist"], confidence="LOW")
    )
    assert ok.evidence_ids == [] and ok.contrary_evidence_ids == []


def test_valid_diagnosis_roundtrips_and_lists_all_cited_ids() -> None:
    d = DiagnosisResult(**diagnosis(hypotheses=[hypothesis(contrary_evidence_ids=["kb:9"])]))
    assert d.cited_ids() == ["sync_event:1", "kb:9", "connector:1"]
    assert DiagnosisResult.model_validate(d.model_dump()) == d


@pytest.mark.parametrize("status", ["DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES"])
def test_a_diagnosis_needs_at_least_one_hypothesis(status: str) -> None:
    with pytest.raises(ValidationError, match="hypothesis"):
        DiagnosisResult(**diagnosis(status=status, hypotheses=[]))


def test_insufficient_evidence_cannot_be_confident() -> None:
    base = diagnosis(
        status="INSUFFICIENT_EVIDENCE",
        hypotheses=[],
        confirmed_facts=[],
        missing_evidence=["No connector data"],
    )
    with pytest.raises(ValidationError, match="HIGH"):
        DiagnosisResult(**base | {"overall_confidence": "HIGH"})
    with pytest.raises(ValidationError, match="HIGH"):
        DiagnosisResult(
            **base | {"overall_confidence": "LOW", "hypotheses": [hypothesis(confidence="HIGH")]}
        )
    assert DiagnosisResult(**base | {"overall_confidence": "LOW"}).status == "INSUFFICIENT_EVIDENCE"


def test_insufficient_evidence_must_say_what_is_missing_or_what_to_ask() -> None:
    with pytest.raises(ValidationError, match="missing"):
        DiagnosisResult(
            **diagnosis(
                status="INSUFFICIENT_EVIDENCE",
                hypotheses=[],
                confirmed_facts=[],
                overall_confidence="LOW",
            )
        )
    DiagnosisResult(
        **diagnosis(
            status="INSUFFICIENT_EVIDENCE",
            hypotheses=[],
            confirmed_facts=[],
            overall_confidence="LOW",
            recommended_follow_up_questions=["Which integration is affected?"],
        )
    )


def test_needs_human_review_cannot_claim_high_confidence() -> None:
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(status="NEEDS_HUMAN_REVIEW", overall_confidence="HIGH"))


def test_confirmed_facts_must_name_evidence() -> None:
    with pytest.raises(ValidationError):
        ConfirmedFact(statement="Connector is expired", evidence_ids=[])
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(confirmed_facts=[{"statement": "Connector expired"}]))


def test_diagnosis_lists_are_bounded() -> None:
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(hypotheses=[hypothesis()] * 5))
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(recommended_follow_up_questions=["q" * 3] * 6))
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(summary="x" * 1501))


def test_diagnosis_rejects_unknown_fields_and_bad_enums() -> None:
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(tenant_id="tenant_orbit"))
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(status="DONE"))
    with pytest.raises(ValidationError):
        DiagnosisResult(**diagnosis(overall_confidence="CERTAIN"))


# -- actions -------------------------------------------------------------------------------------------------
def sync_retry(**kw: object) -> dict:  # type: ignore[type-arg]
    return {
        "action_type": "schedule_sync_retry",
        "parameters": {
            "customer_id": str(CUST),
            "integration_id": str(INTEG),
            "reason": "Cooldown elapsed",
        },
        "rationale": "Retry after the cooldown has passed.",
        "risk_level": "LOW",
    } | kw


def test_proposed_action_always_requires_human_approval() -> None:
    a = ProposedActionDraft(**sync_retry())
    assert a.requires_human_approval is True and isinstance(a.parameters, ScheduleSyncRetryParams)
    with pytest.raises(ValidationError):
        ProposedActionDraft(**sync_retry(requires_human_approval=False))


def test_only_allowlisted_action_types_exist() -> None:
    for bad in ("delete_account", "run_sql", "send_email", "SCHEDULE_SYNC_RETRY"):
        with pytest.raises(ValidationError):
            ProposedActionDraft(**sync_retry(action_type=bad))


def test_action_parameters_are_validated_by_an_action_specific_schema() -> None:
    with pytest.raises(ValidationError):
        ProposedActionDraft(
            **sync_retry(
                parameters={
                    "customer_id": "not-a-uuid",
                    "integration_id": str(INTEG),
                    "reason": "long enough",
                }
            )
        )
    with pytest.raises(ValidationError):  # arbitrary extra argument
        ProposedActionDraft(
            **sync_retry(
                parameters={
                    "customer_id": str(CUST),
                    "integration_id": str(INTEG),
                    "reason": "long enough",
                    "url": "http://evil",
                }
            )
        )
    with pytest.raises(ValidationError):  # reason too short
        ProposedActionDraft(
            **sync_retry(
                parameters={"customer_id": str(CUST), "integration_id": str(INTEG), "reason": "no"}
            )
        )


def test_parameters_must_match_the_action_type() -> None:
    escalation_params = {
        "ticket_id": str(TICKET),
        "analysis_run_id": str(RUN),
        "reason": "Needs a human",
    }
    ok = ProposedActionDraft(
        action_type="create_escalation",
        parameters=escalation_params,
        rationale="Escalate for review.",
        risk_level="LOW",
    )
    assert isinstance(ok.parameters, CreateEscalationParams)
    with pytest.raises(ValidationError, match="do not match"):
        ProposedActionDraft(
            action_type="schedule_sync_retry",
            parameters=escalation_params,
            rationale="Mismatched.",
            risk_level="LOW",
        )


def test_llm_action_contract_cannot_name_records() -> None:
    """The model supplies only a reason; customer/integration/ticket IDs are server-injected."""
    ok = LLMProposedAction(
        action_type="schedule_sync_retry",
        reason="Cooldown elapsed",
        rationale="Safe retry.",
        risk_level="LOW",
    )
    assert not hasattr(ok, "customer_id")
    with pytest.raises(ValidationError):
        LLMProposedAction(
            action_type="schedule_sync_retry",
            reason="Cooldown elapsed",
            rationale="Safe retry.",
            risk_level="LOW",
            customer_id=str(CUST),
        )  # type: ignore[call-arg]


# -- resolution -----------------------------------------------------------------------------------------------
def resolution(**kw: object) -> dict:  # type: ignore[type-arg]
    return {
        "resolution_summary": "Reauthorise the connector before any retry.",
        "troubleshooting_steps": ["Disconnect the integration", "Connect and approve consent"],
        "customer_reply_draft": "Hello, please reauthorise the connector with a fresh consent.",
        "escalation_required": False,
        "cited_evidence_ids": ["kb:1"],
    } | kw


def test_resolution_roundtrip_and_independent_defaults() -> None:
    a = ResolutionDraft(**resolution())
    b = ResolutionDraft(**resolution())
    a.troubleshooting_steps.append("x step")
    assert b.troubleshooting_steps != a.troubleshooting_steps and a.proposed_action is None


def test_escalation_requires_a_reason() -> None:
    with pytest.raises(ValidationError, match="escalation_reason"):
        ResolutionDraft(**resolution(escalation_required=True))
    with pytest.raises(ValidationError, match="escalation_reason"):
        LLMResolutionDraft(**resolution(escalation_required=True, escalation_reason="  "))
    assert ResolutionDraft(
        **resolution(escalation_required=True, escalation_reason="Needs a lead")
    ).escalation_required


def test_resolution_text_and_lists_are_bounded() -> None:
    with pytest.raises(ValidationError):
        ResolutionDraft(**resolution(customer_reply_draft="short"))
    with pytest.raises(ValidationError):
        ResolutionDraft(**resolution(customer_reply_draft="x" * 2501))
    with pytest.raises(ValidationError):
        ResolutionDraft(**resolution(troubleshooting_steps=["step one"] * 9))
    with pytest.raises(ValidationError):
        ResolutionDraft(**resolution(cited_evidence_ids=[f"kb:{i}" for i in range(25)]))


def test_resolution_embeds_a_validated_typed_action() -> None:
    r = ResolutionDraft(**resolution(proposed_action=sync_retry()))
    assert r.proposed_action is not None and r.proposed_action.requires_human_approval is True


# -- evidence / run result ------------------------------------------------------------------------------------
def test_evidence_reference_bounds_and_types() -> None:
    base = {
        "evidence_id": "sync_event:abc",
        "evidence_type": "SYNC_EVENT",
        "source_label": "Sync event",
        "excerpt": "x" * 600,
        "relevance_note": "n",
    }
    assert EvidenceReference(**base).occurred_at is None
    with pytest.raises(ValidationError):
        EvidenceReference(**base | {"excerpt": "x" * 601})
    with pytest.raises(ValidationError):
        EvidenceReference(**base | {"evidence_type": "SQL_ROW"})


def test_analyse_request_rejects_tenant_and_role_fields() -> None:
    assert AnalyseRequest().force_refresh is False
    assert AnalyseRequest(force_refresh=True).force_refresh is True
    for field in ("tenant_id", "role", "approved"):
        with pytest.raises(ValidationError):
            AnalyseRequest(**{field: "x"})  # type: ignore[arg-type]


def test_run_result_roundtrips_through_json() -> None:
    result = AnalysisRunResult(
        classification=TicketClassification(issue_category="UNKNOWN"),
        context_summary={"missing_data": ["connector_status"]},  # type: ignore[arg-type]
        escalation=EscalationStatus(required=True, reason="No evidence"),
    )
    assert AnalysisRunResult.model_validate_json(result.model_dump_json()) == result


# -- provider JSON schema ------------------------------------------------------------------------------------
def walk(node: object):  # type: ignore[no-untyped-def]
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v)


def test_provider_schema_is_closed_inlined_and_fully_required() -> None:
    schema = provider_json_schema(DiagnosisResult)
    assert "$defs" not in schema and "$ref" not in str(schema)
    for obj in (n for n in walk(schema) if n.get("type") == "object" and "properties" in n):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])  # defaulted fields still required


def test_provider_schema_drops_unverified_keywords_but_keeps_enums_and_item_bounds() -> None:
    schema = provider_json_schema(DiagnosisResult)
    banned = {"maxLength", "minLength", "default", "title", "pattern", "format"}
    # Only inspect schema *nodes* (those that declare a type/anyOf): a property that happens to be
    # NAMED "title" is a legitimate field, not a leftover keyword.
    for node in (n for n in walk(schema) if "type" in n or "anyOf" in n):
        assert not banned & set(node), node
    assert "'MULTIPLE_POSSIBLE_CAUSES'" in str(schema)
    assert (
        "title" in schema["properties"]["hypotheses"]["items"]["properties"]
    )  # the field survives


def test_array_bounds_are_kept_so_the_provider_enforces_them() -> None:
    """Live finding: Groq strict mode enforces maxItems; dropping it let models emit a 4th query."""
    cls = provider_json_schema(TicketClassification)["properties"]
    assert cls["search_queries"]["maxItems"] == 3 and cls["required_context"]["maxItems"] == 6
    diag = provider_json_schema(DiagnosisResult)["properties"]
    assert diag["hypotheses"]["maxItems"] == 4
    fact_ids = diag["confirmed_facts"]["items"]["properties"]["evidence_ids"]
    assert fact_ids["minItems"] == 1 and fact_ids["maxItems"] == 12


def test_provider_schema_restricts_evidence_id_fields_to_registered_ids() -> None:
    ids = ["sync_event:aaa", "kb:bbb"]
    schema = provider_json_schema(DiagnosisResult, evidence_ids=ids)
    hits = [n for n in walk(schema) if n.get("enum") == ids]
    assert len(hits) >= 3  # hypothesis evidence_ids, contrary_evidence_ids, confirmed-fact ids
    res = provider_json_schema(LLMResolutionDraft, evidence_ids=ids)
    assert any(n.get("enum") == ids for n in walk(res))
    # without ids the fields stay free-form (validated later against the registry)
    assert not any(n.get("enum") == ids for n in walk(provider_json_schema(DiagnosisResult)))


def test_provider_schema_keeps_nullable_fields_nullable() -> None:
    schema = provider_json_schema(LLMResolutionDraft)
    assert "anyOf" in str(schema["properties"]["proposed_action"])
    assert "'null'" in str(schema["properties"]["escalation_reason"])


def test_a_model_output_matching_the_provider_schema_validates_with_pydantic() -> None:
    d = DiagnosisResult.model_validate(diagnosis())
    assert d.hypotheses[0].contrary_evidence_ids == []
