"""Grounding verifier: the pure (database-free) rules.

These pin what each rule does and, as importantly, what it does *not* claim: IDs, provenance and
rule-based evidence checks, not semantic entailment.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from app.agents.evidence import EvidenceRegistry
from app.safety.grounding import (
    HARD_CHECKS,
    action_issues,
    apply_soft_rules,
    check_references,
    confidence_ceiling,
    error_family,
    registry_issues,
    secret_issues,
)
from app.schemas.analysis import (
    DiagnosisResult,
    ProposedActionDraft,
    ResolutionDraft,
    RootCauseHypothesis,
    ScheduleSyncRetryParams,
    TicketClassification,
)
from tests.unit.test_sanitize_and_evidence import NOW, citation, context, ticket
from tests.unit.test_workflow_units import connector, ctx, event

RUN = uuid.UUID(int=900)
SE = f"sync_event:{uuid.UUID(int=4)}"
LG = f"app_log:{uuid.UUID(int=5)}"
CN = f"connector:{uuid.UUID(int=3)}"
CU = f"customer:{uuid.UUID(int=2)}"
TK = f"ticket:{uuid.UUID(int=1)}"
RL = f"release:{uuid.UUID(int=7)}"
KB = f"kb:{uuid.UUID(int=101)}"


def registry() -> EvidenceRegistry:
    return EvidenceRegistry.build(ticket(), context(), [citation()])


def hyp(ids: list[str], confidence: str = "HIGH", **kw: Any) -> RootCauseHypothesis:
    return RootCauseHypothesis(
        title="Expired credential",
        explanation="The provider returned invalid_grant on token refresh.",
        confidence=confidence,  # type: ignore[arg-type]
        evidence_ids=ids,
        **kw,
    )


def diagnosis(hypotheses: list[RootCauseHypothesis], **kw: Any) -> DiagnosisResult:
    base: dict[str, Any] = {
        "status": "DIAGNOSED",
        "summary": "The OAuth credential is expired.",
        "hypotheses": hypotheses,
        "confirmed_facts": [{"statement": "Connector is auth_expired", "evidence_ids": [CN]}],
        "overall_confidence": hypotheses[0].confidence,
        "confidence_rationale": "Records agree with the runbook.",
    }
    return DiagnosisResult(**(base | kw))


# -- confidence ceilings ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("ids", "contrary", "expected"),
    [
        ([SE, CN], [], "HIGH"),  # customer record + corroboration
        ([SE, KB], [], "HIGH"),
        ([SE], [], "MEDIUM"),  # a single record is not enough for HIGH
        ([KB], [], "MEDIUM"),  # documentation alone: plausible, not established
        ([SE, CN], [LG], "MEDIUM"),  # contrary evidence caps it
        ([RL], [], "LOW"),  # a release note alone never proves a customer-specific cause
        ([TK], [], "LOW"),  # the customer's own claim alone
        ([RL, TK], [], "LOW"),
        ([], [], "LOW"),
    ],
)
def test_confidence_ceiling_depends_on_what_kind_of_evidence_backs_the_claim(
    ids: list[str], contrary: list[str], expected: str
) -> None:
    h = RootCauseHypothesis(
        title="Some cause",
        explanation="An explanation that is long enough.",
        confidence="HIGH",
        evidence_ids=ids,
        contrary_evidence_ids=contrary,
        assumptions=[] if ids else ["no evidence yet"],
    )
    assert confidence_ceiling(h, registry())[0] == expected


def test_a_high_confidence_claim_on_one_record_is_downgraded_visibly() -> None:
    out = apply_soft_rules(diagnosis([hyp([SE])]), registry(), context())
    assert out.diagnosis.hypotheses[0].confidence == "MEDIUM"
    assert out.diagnosis.overall_confidence == "MEDIUM"
    assert out.diagnosis.status == "DIAGNOSED"
    assert out.confidence_changed and any("HIGH -> MEDIUM" in n for n in out.notes)
    assert "Verifier" in out.diagnosis.confidence_rationale  # the change is visible to a reader


def test_well_supported_high_confidence_is_left_alone() -> None:
    d = diagnosis([hyp([SE, CN])])
    out = apply_soft_rules(d, registry(), context())
    assert out.diagnosis == d and not out.notes and not out.warnings


def test_multiple_possible_causes_can_never_be_high() -> None:
    d = diagnosis([hyp([SE, CN]), hyp([LG, CN], "MEDIUM")], status="MULTIPLE_POSSIBLE_CAUSES")
    out = apply_soft_rules(d, registry(), context())
    assert out.diagnosis.overall_confidence == "MEDIUM"


def test_contrary_customer_records_send_a_diagnosis_to_human_review() -> None:
    d = diagnosis([hyp([SE, CN], contrary_evidence_ids=[LG])])
    out = apply_soft_rules(d, registry(), context())
    assert (
        out.diagnosis.status == "NEEDS_HUMAN_REVIEW" and out.diagnosis.overall_confidence == "LOW"
    )
    assert out.conflicts_found and any("contradict" in w for w in out.warnings)


def test_evidence_cited_both_for_and_against_is_a_conflict() -> None:
    d = diagnosis([hyp([SE, CN], contrary_evidence_ids=[SE])])
    out = apply_soft_rules(d, registry(), context())
    assert out.conflicts_found and any("both for and against" in w for w in out.warnings)
    assert out.diagnosis.hypotheses[0].confidence != "HIGH"


def test_supporting_records_from_different_failure_types_are_flagged() -> None:
    c = ctx(
        connector=connector("rate_limited"),
        sync_events=[event(1, "invalid_grant"), event(2, "http_429")],
    )
    reg = EvidenceRegistry.build(ticket(), c, [])
    ids = [f"sync_event:{uuid.UUID(int=501)}", f"sync_event:{uuid.UUID(int=502)}"]
    out = apply_soft_rules(diagnosis([hyp(ids)]), reg, c)
    assert out.conflicts_found and any("different failure types" in w for w in out.warnings)
    assert out.diagnosis.hypotheses[0].confidence == "MEDIUM"


@pytest.mark.parametrize(
    ("code", "family"),
    [
        ("invalid_grant", "authentication"),
        ("http_401", "authentication"),
        ("http_429", "rate_limit"),
        ("field_mapping_rejected", "mapping"),
        ("http_422", "mapping"),
        ("http_500", None),
        (None, None),
    ],
)
def test_error_families(code: str | None, family: str | None) -> None:
    assert error_family(code) == family


def test_corrections_never_produce_an_invalid_diagnosis() -> None:
    d = diagnosis(
        [hyp([SE], "LOW")],
        status="INSUFFICIENT_EVIDENCE",
        overall_confidence="LOW",
        missing_evidence=["more logs"],
    )
    out = apply_soft_rules(d, registry(), context())
    DiagnosisResult.model_validate(out.diagnosis.model_dump())


# -- hard rules: identity ----------------------------------------------------------------------------------
def test_ids_outside_the_runs_registry_are_reported_whatever_they_look_like() -> None:
    issues = registry_issues(
        [SE, "kb:00000000-0000-0000-0000-00000000dead", f"sync_event:{uuid.uuid4()}", "made-up"],
        registry(),
    )
    assert [i.code for i in issues] == ["UNKNOWN_EVIDENCE_ID"] * 3
    assert issues[0].evidence_id.startswith("kb:")


# -- hard rules: secrets in the output -----------------------------------------------------------------------
def resolution(**kw: Any) -> ResolutionDraft:
    base: dict[str, Any] = {
        "resolution_summary": "Reauthorise the connector with a fresh OAuth consent.",
        "customer_reply_draft": "Hello, please reconnect the CRM integration and approve consent.",
        "escalation_required": False,
        "cited_evidence_ids": [CN, KB],
    }
    return ResolutionDraft(**(base | kw))


@pytest.mark.parametrize(
    "leak",
    [
        "Your token is Bearer abcdef0123456789abcdef",
        "Use api_key=abc123xyz789",
        "password: hunter2hunter2",
        "key gsk_abcdefghijklmnopqrstuvwx",
    ],
)
def test_a_credential_in_the_drafted_answer_is_a_hard_failure(leak: str) -> None:
    r = resolution(customer_reply_draft=f"Hello, please try this. {leak} should work now.")
    assert [i.code for i in secret_issues(diagnosis([hyp([SE, CN])]), r)] == ["SENSITIVE_OUTPUT"]


def test_an_email_or_phone_alone_is_not_treated_as_a_leaked_secret() -> None:
    r = resolution(
        customer_reply_draft="Hello, write to support@example.com or call 415-555-0100 please."
    )
    assert secret_issues(diagnosis([hyp([SE, CN])]), r) == []


def test_clean_output_has_no_secret_issues() -> None:
    assert secret_issues(diagnosis([hyp([SE, CN])]), resolution()) == []


# -- hard rules: actions ----------------------------------------------------------------------------------
def retry_resolution(**kw: Any) -> ResolutionDraft:
    return resolution(
        proposed_action=ProposedActionDraft(
            action_type="schedule_sync_retry",
            parameters=ScheduleSyncRetryParams(
                customer_id=uuid.UUID(int=2), integration_id=uuid.UUID(int=3), reason="Retry once"
            ),
            rationale="A retry may help.",
            risk_level="LOW",
        ),
        **kw,
    )


def run_action_issues(
    res: ResolutionDraft,
    c: Any,
    *,
    category: str = "SYNC_FAILURE",
    d: DiagnosisResult | None = None,
) -> list[str]:
    reg = EvidenceRegistry.build(ticket(), c, [citation()])
    policy, params = action_issues(
        diagnosis=d or diagnosis([hyp([SE, CN])]),
        resolution=res,
        classification=TicketClassification(issue_category=category),  # type: ignore[arg-type]
        registry=reg,
        ctx=c,
        ticket=ticket(),
        run_id=RUN,
        now=NOW,
    )
    return [i.message for i in [*policy, *params]]


HEALTHY = context(
    connector=context().connector.model_copy(update={"status": "connected"}),
    sync_events=[],
    application_logs=[],
)


def test_a_retry_for_an_authentication_problem_is_never_acceptable() -> None:
    res = retry_resolution()
    messages = run_action_issues(res, HEALTHY, category="AUTHENTICATION")
    assert any("reauthorisation" in m for m in messages)


def test_a_retry_is_blocked_while_the_credential_is_expired() -> None:
    messages = run_action_issues(retry_resolution(), context())  # fixture connector: auth_expired
    assert any("reauthorise" in m for m in messages)


def test_a_retry_needs_an_established_diagnosis_and_cited_customer_records() -> None:
    insufficient = diagnosis(
        [hyp([SE], "LOW")],
        status="INSUFFICIENT_EVIDENCE",
        overall_confidence="LOW",
        missing_evidence=["logs"],
    )
    assert any(
        "established diagnosis" in m
        for m in run_action_issues(retry_resolution(), HEALTHY, d=insufficient)
    )
    uncited = retry_resolution(cited_evidence_ids=[KB, TK])
    assert any("cites no customer record" in m for m in run_action_issues(uncited, HEALTHY))


def test_a_valid_retry_has_no_issues() -> None:
    assert run_action_issues(retry_resolution(), HEALTHY) == []


def test_action_parameters_must_equal_the_tickets_own_records() -> None:
    other = retry_resolution().model_copy(deep=True)
    other.proposed_action.parameters = ScheduleSyncRetryParams(  # type: ignore[union-attr]
        customer_id=uuid.uuid4(), integration_id=uuid.UUID(int=3), reason="Retry once"
    )
    assert any("do not match" in m for m in run_action_issues(other, HEALTHY))


def test_check_references_is_the_database_free_entry_point() -> None:
    issues, checked = check_references(
        diagnosis=diagnosis([hyp(["ticket:not-in-registry"])]),
        resolution=None,
        registry=registry(),
        ctx=context(),
        ticket=ticket(),
        run_id=RUN,
        now=NOW,
    )
    assert checked >= 1 and "UNKNOWN_EVIDENCE_ID" in {i.code for i in issues}


def test_the_documented_check_names_cover_every_hard_rule() -> None:
    assert set(HARD_CHECKS) == {
        "evidence_ids_in_registry",
        "customer_records_visible",
        "knowledge_citations_eligible",
        "diagnosis_evidence_rules",
        "action_policy",
        "action_parameters",
        "output_free_of_secrets",
        "schema_revalidation",
    }
