"""Deterministic grounding verification (Day 4): ``EvidenceVerificationService``.

Reuses Day 3's evidence registry and reference floor; it does not introduce a second evidence
system. Everything here is code, not a model call, and fails closed.

What it checks, per run (check name -> rule):

``evidence_ids_in_registry``
    every cited ID exists in *this run's* registry, so a model cannot cite arbitrary database IDs
    or documents it never received;
``customer_records_visible``
    every cited customer record (customer, connector, sync event, log, ticket) is re-read from the
    database **at verification time**, scoped to the run's tenant *and customer*; release events
    must be global rows. A record that vanished or belongs to another tenant/customer is "missing";
``knowledge_citations_eligible``
    every cited ``kb:`` chunk still resolves, through Day 2's citation resolver, to a stored chunk
    of a document that is visible to the tenant (global or owned) and eligible for this
    integration, product version and date: superseded, archived, future-effective, expired or
    wrongly-versioned documentation cannot be cited, and it must be one of the chunks retrieved
    for this run;
``diagnosis_evidence_rules``
    a confirmed fact rests on a structured record (not only documentation or the ticket text); a
    ``DIAGNOSED`` verdict needs a customer record behind its first hypothesis; no verdict at all
    without customer-specific records; every hypothesis states its evidence or its assumptions;
``action_policy`` / ``action_parameters``
    a proposed action must be supported by cited records, may not be a sync retry for an
    authentication problem, expired credential or open rate-limit cooldown, and carries only
    server-built parameters equal to the ticket's own customer/integration/ticket/run;
``output_free_of_secrets``
    no diagnosis or resolution text contains a credential-looking value;
``schema_revalidation``
    the typed objects still validate.

Any failure of the above is a **hard** failure: the answer and any action are withheld
(disposition ``WITHHELD``). Two further rules are **soft**: they lower the answer visibly
instead of discarding it (disposition ``DOWNGRADED``):

``confidence_rules``
    ``HIGH`` needs a customer record and at least two distinct supporting IDs and no contrary
    evidence; ``MEDIUM`` needs a customer record or documentation; a hypothesis supported
    only by a release note or by the customer's own ticket text is ``LOW``;
    ``MULTIPLE_POSSIBLE_CAUSES`` cannot be ``HIGH``. A ``DIAGNOSED`` verdict whose primary
    hypothesis ends up ``LOW`` becomes ``NEEDS_HUMAN_REVIEW``;
``conflicting_evidence``
    contrary customer records on the primary hypothesis, evidence cited both for and against, or
    supporting records from different error families (authentication vs rate limit vs mapping) cap
    confidence at ``MEDIUM``; contrary customer records on a ``DIAGNOSED`` primary hypothesis send
    it to ``NEEDS_HUMAN_REVIEW``.

Limits (stated plainly): these are identity, provenance, eligibility and rule-based checks. They do
not prove that a cited record actually *entails* a sentence - a model can cite a real, visible,
relevant-looking record for a claim it does not support. A bounded semantic verifier would be
a separate, explicit addition; none is used here.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.agents.evidence import EvidenceRegistry
from app.agents.nodes.diagnose import structure_problems
from app.agents.nodes.resolve import retry_block_reason
from app.db.repositories import (
    ApplicationLogRepository,
    CustomerRepository,
    IntegrationRepository,
    ReleaseEventRepository,
    SyncEventRepository,
    TicketRepository,
)
from app.rag.citations import resolve_citations
from app.rag.query import RetrievalFilters, normalise_version
from app.rag.types import InvalidRetrievalFilter
from app.safety.redaction import get_redactor
from app.schemas.analysis import (
    DiagnosisResult,
    KnowledgeCitation,
    ResolutionDraft,
    RootCauseHypothesis,
    TicketClassification,
    VerificationIssue,
    VerificationResult,
)
from app.schemas.context import CustomerContext, TicketSnapshot

CHECKS_VERSION = "day4.v1"
KB_PREFIX = "kb:"
HARD_CHECKS = (
    "evidence_ids_in_registry",
    "customer_records_visible",
    "knowledge_citations_eligible",
    "diagnosis_evidence_rules",
    "action_policy",
    "action_parameters",
    "output_free_of_secrets",
    "schema_revalidation",
)
SOFT_CHECKS = ("confidence_rules", "conflicting_evidence")
#: A HIGH-confidence hypothesis needs at least this many distinct supporting evidence IDs.
MIN_EVIDENCE_FOR_HIGH = 2
_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
_LEVELS = ("LOW", "MEDIUM", "HIGH")
#: Redaction categories that mean "a credential is in this text" (an e-mail address or phone number
#: in a drafted reply is not, by itself, a leaked secret).
_SECRET_CATEGORIES = frozenset(
    {
        "authorization",
        "bearer",
        "jwt",
        "api_key",
        "credential_field",
        "password_field",
        "opaque_blob",
        "custom",
    }
)


# --------------------------------------------------------------------------------------------
# pure rules (no database)
# --------------------------------------------------------------------------------------------
def _issue(code: str, message: str, evidence_id: str | None = None) -> VerificationIssue:
    return VerificationIssue(
        code=code, message=message[:400], evidence_id=evidence_id[:120] if evidence_id else None
    )


def cited_ids(diagnosis: DiagnosisResult, resolution: ResolutionDraft | None) -> list[str]:
    found = list(diagnosis.cited_ids())
    if resolution is not None:
        found += [i for i in resolution.cited_evidence_ids if i not in found]
    return list(dict.fromkeys(found))


def registry_issues(cited: Iterable[str], registry: EvidenceRegistry) -> list[VerificationIssue]:
    return [
        _issue("UNKNOWN_EVIDENCE_ID", "Cited evidence is not part of this run's evidence.", i)
        for i in cited
        if i not in registry
    ]


def diagnosis_rule_issues(
    diagnosis: DiagnosisResult, registry: EvidenceRegistry, ctx: CustomerContext
) -> list[VerificationIssue]:
    return [
        _issue("DIAGNOSIS_EVIDENCE_RULE", message)
        for message in structure_problems(diagnosis, registry, ctx)
    ]


def action_issues(
    *,
    diagnosis: DiagnosisResult,
    resolution: ResolutionDraft | None,
    classification: TicketClassification | None,
    registry: EvidenceRegistry,
    ctx: CustomerContext,
    ticket: TicketSnapshot,
    run_id: uuid.UUID,
    now: datetime,
) -> tuple[list[VerificationIssue], list[VerificationIssue]]:
    """Policy issues and parameter issues for the proposed action (both empty if there is none)."""
    policy: list[VerificationIssue] = []
    params_issues: list[VerificationIssue] = []
    action = resolution.proposed_action if resolution is not None else None
    if resolution is None or action is None:
        return policy, params_issues
    params = action.parameters
    cited = set(resolution.cited_evidence_ids)
    established = diagnosis.status in ("DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES")
    if action.action_type == "schedule_sync_retry":
        reason = retry_block_reason(ctx, now)
        if reason:
            policy.append(_issue("ACTION_POLICY", f"Retry not allowed: {reason}"))
        if classification is not None and classification.issue_category == "AUTHENTICATION":
            policy.append(
                _issue(
                    "ACTION_POLICY",
                    "Retry not allowed: an authentication problem is repaired by reauthorisation, "
                    "not by a sync retry.",
                )
            )
        if not established:
            policy.append(
                _issue(
                    "ACTION_POLICY", "A retry cannot be proposed without an established diagnosis."
                )
            )
        if not cited & registry.customer_fact_ids():
            policy.append(
                _issue("ACTION_UNSUPPORTED", "The retry cites no customer record that supports it.")
            )
        if (
            getattr(params, "customer_id", None) != ticket.customer_id
            or ctx.connector is None
            or getattr(params, "integration_id", None) != ctx.connector.integration_id
        ):
            params_issues.append(
                _issue(
                    "ACTION_PARAMETERS", "Action parameters do not match the ticket's own records."
                )
            )
    else:
        if not cited and diagnosis.status not in ("NEEDS_HUMAN_REVIEW", "INSUFFICIENT_EVIDENCE"):
            policy.append(
                _issue("ACTION_UNSUPPORTED", "The escalation cites no supporting evidence.")
            )
        if (
            getattr(params, "ticket_id", None) != ticket.ticket_id
            or getattr(params, "analysis_run_id", None) != run_id
        ):
            params_issues.append(
                _issue(
                    "ACTION_PARAMETERS", "Escalation parameters do not match this ticket and run."
                )
            )
    return policy, params_issues


def _texts(diagnosis: DiagnosisResult, resolution: ResolutionDraft | None) -> list[str]:
    out = [diagnosis.summary, diagnosis.confidence_rationale, *diagnosis.missing_evidence]
    out += diagnosis.recommended_follow_up_questions
    for h in diagnosis.hypotheses:
        out += [h.title, h.explanation, *h.assumptions]
    out += [f.statement for f in diagnosis.confirmed_facts]
    if resolution is not None:
        out += [resolution.resolution_summary, resolution.customer_reply_draft]
        out += resolution.troubleshooting_steps
        out += [resolution.escalation_reason or ""]
        if resolution.proposed_action is not None:
            out += [
                resolution.proposed_action.rationale,
                resolution.proposed_action.parameters.reason,
            ]
    return out


def secret_issues(
    diagnosis: DiagnosisResult, resolution: ResolutionDraft | None
) -> list[VerificationIssue]:
    redactor = get_redactor()
    for text in _texts(diagnosis, resolution):
        result = redactor.redact_text(text)
        if _SECRET_CATEGORIES & set(result.counts):
            return [
                _issue(
                    "SENSITIVE_OUTPUT",
                    "The drafted answer contains a credential-looking value and was withheld.",
                )
            ]
    return []


def revalidation_issues(
    diagnosis: DiagnosisResult, resolution: ResolutionDraft | None
) -> list[VerificationIssue]:
    try:
        DiagnosisResult.model_validate(diagnosis.model_dump())
        if resolution is not None:
            ResolutionDraft.model_validate(resolution.model_dump())
    except ValidationError:
        return [_issue("SCHEMA", "A typed object failed re-validation.")]
    return []


def check_references(
    *,
    diagnosis: DiagnosisResult,
    resolution: ResolutionDraft | None,
    registry: EvidenceRegistry,
    ctx: CustomerContext,
    ticket: TicketSnapshot,
    run_id: uuid.UUID,
    now: Any,
    classification: TicketClassification | None = None,
) -> tuple[list[VerificationIssue], int]:
    """The pure (database-free) hard checks, flattened. Returns the issues and how many IDs were
    checked. Kept as one entry point because Day 3's tests and the workflow evaluation use it."""
    cited = cited_ids(diagnosis, resolution)
    policy, params = action_issues(
        diagnosis=diagnosis,
        resolution=resolution,
        classification=classification,
        registry=registry,
        ctx=ctx,
        ticket=ticket,
        run_id=run_id,
        now=now,
    )
    issues = [
        *registry_issues(cited, registry),
        *diagnosis_rule_issues(diagnosis, registry, ctx),
        *policy,
        *params,
        *revalidation_issues(diagnosis, resolution),
    ]
    return issues, len(cited)


def withheld_diagnosis(issues: list[VerificationIssue]) -> DiagnosisResult:
    return DiagnosisResult(
        status="NEEDS_HUMAN_REVIEW",
        summary=(
            "The automated diagnosis was withheld because it failed evidence-reference "
            "verification. A support engineer must review this ticket."
        ),
        missing_evidence=[f"Verification: {i.message}"[:300] for i in issues[:5]],
        overall_confidence="LOW",
        confidence_rationale="Evidence verification failed, so no conclusion is presented.",
    )


# -- soft rules -----------------------------------------------------------------------------------
def error_family(code: str | None) -> str | None:
    if not code:
        return None
    c = code.lower()
    if "grant" in c or "auth" in c or c in {"http_401", "http_403"}:
        return "authentication"
    if "429" in c or "rate" in c:
        return "rate_limit"
    if "mapping" in c or "field" in c or "validation" in c or c in {"http_400", "http_422"}:
        return "mapping"
    return None


def _error_code_by_evidence(ctx: CustomerContext) -> dict[str, str | None]:
    codes: dict[str, str | None] = {}
    for e in ctx.sync_events:
        codes[f"sync_event:{e.event_id}"] = e.error_code
    for log in ctx.application_logs:
        codes[f"app_log:{log.log_id}"] = log.error_code
    return codes


def confidence_ceiling(h: RootCauseHypothesis, registry: EvidenceRegistry) -> tuple[str, str]:
    """The highest confidence the cited evidence can justify, and why."""
    ids = list(dict.fromkeys(h.evidence_ids))
    strong = [i for i in ids if i in registry.customer_fact_ids()]
    docs = [i for i in ids if i in registry.knowledge_ids()]
    if not ids:
        return "LOW", "it cites no evidence"
    if strong and len(ids) >= MIN_EVIDENCE_FOR_HIGH and not h.contrary_evidence_ids:
        return "HIGH", "supported by a customer record and corroborating evidence"
    if strong or docs:
        why = (
            "contrary evidence is cited"
            if strong and len(ids) >= MIN_EVIDENCE_FOR_HIGH and h.contrary_evidence_ids
            else "it needs a customer record plus corroboration for HIGH"
        )
        return "MEDIUM", why
    return "LOW", "it rests only on release notes or the customer's own ticket text"


@dataclass(slots=True)
class SoftAdjustments:
    diagnosis: DiagnosisResult
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence_changed: bool = False
    conflicts_found: bool = False


def _lower(level: str, ceiling: str) -> str:
    return level if _RANK[level] <= _RANK[ceiling] else ceiling


def apply_soft_rules(
    diagnosis: DiagnosisResult, registry: EvidenceRegistry, ctx: CustomerContext
) -> SoftAdjustments:
    """Confidence and conflict rules. Returns a corrected (still valid) diagnosis plus notes."""
    out = SoftAdjustments(diagnosis=diagnosis)
    if not diagnosis.hypotheses:
        return out
    codes = _error_code_by_evidence(ctx)
    fact_ids = registry.customer_fact_ids()
    hypotheses: list[RootCauseHypothesis] = []
    for index, h in enumerate(diagnosis.hypotheses):
        ceiling, why = confidence_ceiling(h, registry)
        # --- conflicting evidence -------------------------------------------------------------
        overlap = set(h.evidence_ids) & set(h.contrary_evidence_ids)
        contrary_strong = [i for i in h.contrary_evidence_ids if i in fact_ids]
        families = {
            f
            for i in h.evidence_ids
            if i in fact_ids and (f := error_family(codes.get(i))) is not None
        }
        conflict_reasons: list[str] = []
        if overlap:
            conflict_reasons.append("the same evidence is cited both for and against it")
        if contrary_strong:
            conflict_reasons.append("customer records contradict it")
        if len(families) > 1:
            conflict_reasons.append(
                "its supporting records show different failure types ("
                + ", ".join(sorted(families))
                + ")"
            )
        if conflict_reasons:
            out.conflicts_found = True
            ceiling = _lower(ceiling, "MEDIUM")
            out.warnings.append(f"Hypothesis {index + 1}: " + "; ".join(conflict_reasons) + ".")
        new_conf = _lower(h.confidence, ceiling)
        if new_conf != h.confidence:
            out.confidence_changed = True
            out.notes.append(
                f"Hypothesis {index + 1} confidence {h.confidence} -> {new_conf}: "
                f"{why if not conflict_reasons else '; '.join(conflict_reasons)}."
            )
            h = h.model_copy(update={"confidence": new_conf})
        hypotheses.append(h)

    primary = hypotheses[0]
    status: str = diagnosis.status
    overall: str = diagnosis.overall_confidence
    rationale = diagnosis.confidence_rationale
    overall_cap: str = primary.confidence
    if status == "MULTIPLE_POSSIBLE_CAUSES":
        overall_cap = _lower(overall_cap, "MEDIUM")
    new_overall = _lower(overall, overall_cap)
    if new_overall != overall:
        out.confidence_changed = True
        out.notes.append(f"Overall confidence {overall} -> {new_overall}.")
        overall = new_overall

    primary_contrary_strong = [i for i in primary.contrary_evidence_ids if i in fact_ids]
    if status == "DIAGNOSED" and (primary.confidence == "LOW" or primary_contrary_strong):
        reason = (
            "customer records contradict the primary hypothesis"
            if primary_contrary_strong
            else "the primary hypothesis is not supported strongly enough"
        )
        out.notes.append(f"Status DIAGNOSED -> NEEDS_HUMAN_REVIEW: {reason}.")
        status, overall = "NEEDS_HUMAN_REVIEW", "LOW"
        out.confidence_changed = True
    if out.notes:
        rationale = (rationale + " [Verifier: " + " ".join(out.notes))[:780] + "]"
    updated = diagnosis.model_copy(
        update={
            "hypotheses": hypotheses,
            "status": status,
            "overall_confidence": overall,
            "confidence_rationale": rationale,
        }
    )
    # the correction must itself be a valid diagnosis (spec invariants), or it is not applied
    try:
        out.diagnosis = DiagnosisResult.model_validate(updated.model_dump())
    except ValidationError:
        out.diagnosis = diagnosis
        out.notes.append("Verifier corrections could not be applied; the diagnosis is unchanged.")
        out.warnings.append("A confidence correction failed validation and was not applied.")
    return out


# --------------------------------------------------------------------------------------------
# orchestration (database re-checks)
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class GroundingInput:
    tenant_id: uuid.UUID
    run_id: uuid.UUID
    ticket: TicketSnapshot
    classification: TicketClassification
    ctx: CustomerContext
    citations: list[KnowledgeCitation]
    diagnosis: DiagnosisResult
    resolution: ResolutionDraft | None
    now: datetime
    #: Visible corrections applied before verification (Day 3 policy), carried into the result.
    prior_adjustments: list[str] = field(default_factory=list)


@dataclass(slots=True)
class GroundingOutcome:
    verification: VerificationResult
    diagnosis: DiagnosisResult
    resolution: ResolutionDraft | None
    withheld: bool


_KIND_TO_REPO: dict[str, type] = {
    "customer": CustomerRepository,
    "connector": IntegrationRepository,
    "sync_event": SyncEventRepository,
    "app_log": ApplicationLogRepository,
    "ticket": TicketRepository,
}


def _split(evidence_id: str) -> tuple[str, uuid.UUID] | None:
    kind, _, raw = evidence_id.partition(":")
    try:
        return kind, uuid.UUID(raw)
    except ValueError:
        return None


class EvidenceVerificationService:
    """Runs every check for one run. Database access is limited to the two re-checks."""

    def __init__(self, session_factory: Callable[[], Session] | sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    # -- database re-checks ---------------------------------------------------------------------
    def missing_records(
        self, tenant_id: uuid.UUID, customer_id: uuid.UUID, evidence_ids: Iterable[str]
    ) -> tuple[list[str], int]:
        """Cited non-document IDs that do not exist for this tenant/customer *now*; plus how many
        were looked up."""
        wanted: dict[str, list[uuid.UUID]] = {}
        lookup: dict[str, tuple[str, uuid.UUID]] = {}
        for evidence_id in evidence_ids:
            parsed = _split(evidence_id)
            if parsed is None or evidence_id.startswith(KB_PREFIX):
                continue
            wanted.setdefault(parsed[0], []).append(parsed[1])
            lookup[evidence_id] = parsed
        if not lookup:
            return [], 0
        found: dict[str, set[uuid.UUID]] = {}
        with self._session_factory() as session:
            for kind, ids in wanted.items():
                if kind == "release":
                    found[kind] = ReleaseEventRepository(session).existing_global_ids(ids)
                elif kind in _KIND_TO_REPO:
                    repo = _KIND_TO_REPO[kind](session, tenant_id)
                    found[kind] = repo.existing_ids(ids, customer_id=customer_id)
                else:
                    found[kind] = set()  # unknown kind: nothing can match
        missing = [e for e, (kind, uid) in lookup.items() if uid not in found.get(kind, set())]
        return missing, len(lookup)

    def knowledge_issues(
        self, inp: GroundingInput, cited: list[str]
    ) -> tuple[list[VerificationIssue], int]:
        kb_cited = [i for i in cited if i.startswith(KB_PREFIX)]
        if not kb_cited:
            return [], 0
        version = inp.ctx.profile.product_version if inp.ctx.profile else None
        try:
            normalised = normalise_version(version) if version else None
        except InvalidRetrievalFilter:
            normalised = None
        filters = RetrievalFilters(
            as_of=inp.now,
            integration_key=inp.classification.integration_key,
            product_version=normalised,
        )
        issues: list[VerificationIssue] = []
        with self._session_factory() as session:
            resolved = resolve_citations(session, inp.tenant_id, kb_cited, require_eligible=filters)
        by_id = {c.evidence_id: c for c in inp.citations}
        for evidence_id in resolved.unresolved:
            issues.append(
                _issue(
                    "CITATION_NOT_RESOLVABLE",
                    "Cited documentation does not resolve to an eligible stored chunk.",
                    evidence_id,
                )
            )
        for evidence_id, record in resolved.resolved.items():
            cited_chunk = by_id.get(evidence_id)
            if cited_chunk is None or record.source_id != cited_chunk.source_id:
                issues.append(
                    _issue(
                        "CITATION_SOURCE_MISMATCH",
                        "Cited documentation was not in this run's retrieved sources.",
                        evidence_id,
                    )
                )
        return issues, len(kb_cited)

    # -- the verifier -----------------------------------------------------------------------------
    def verify(self, inp: GroundingInput) -> GroundingOutcome:
        registry = EvidenceRegistry.build(inp.ticket, inp.ctx, inp.citations)
        cited = cited_ids(inp.diagnosis, inp.resolution)
        by_check: dict[str, list[VerificationIssue]] = {name: [] for name in HARD_CHECKS}

        by_check["evidence_ids_in_registry"] = registry_issues(cited, registry)
        in_registry = [i for i in cited if i in registry]
        missing, checked_records = self.missing_records(
            inp.tenant_id, inp.ticket.customer_id, in_registry
        )
        by_check["customer_records_visible"] = [
            _issue(
                "EVIDENCE_NOT_VISIBLE",
                "Cited record does not exist for this tenant and customer.",
                i,
            )
            for i in missing
        ]
        knowledge, checked_citations = self.knowledge_issues(inp, in_registry)
        by_check["knowledge_citations_eligible"] = knowledge
        by_check["diagnosis_evidence_rules"] = diagnosis_rule_issues(
            inp.diagnosis, registry, inp.ctx
        )
        policy, params = action_issues(
            diagnosis=inp.diagnosis,
            resolution=inp.resolution,
            classification=inp.classification,
            registry=registry,
            ctx=inp.ctx,
            ticket=inp.ticket,
            run_id=inp.run_id,
            now=inp.now,
        )
        by_check["action_policy"], by_check["action_parameters"] = policy, params
        by_check["output_free_of_secrets"] = secret_issues(inp.diagnosis, inp.resolution)
        by_check["schema_revalidation"] = revalidation_issues(inp.diagnosis, inp.resolution)

        issues = [i for name in HARD_CHECKS for i in by_check[name]]
        passed_checks = [name for name in HARD_CHECKS if not by_check[name]]
        adjustments = list(inp.prior_adjustments)

        if issues:
            return GroundingOutcome(
                verification=VerificationResult(
                    passed=False,
                    checked_evidence_ids=len(cited),
                    issues=issues,
                    disposition="WITHHELD",
                    passed_checks=passed_checks,
                    warnings=[],
                    checked_records=checked_records,
                    checked_citations=checked_citations,
                    checks_version=CHECKS_VERSION,
                    policy_adjustments=adjustments,
                ),
                diagnosis=withheld_diagnosis(issues),
                resolution=None,  # withheld: never present an unverified draft
                withheld=True,
            )

        soft = apply_soft_rules(inp.diagnosis, registry, inp.ctx)
        diagnosis, resolution = soft.diagnosis, inp.resolution
        passed_checks += [
            *(["confidence_rules"] if not soft.confidence_changed else []),
            *(["conflicting_evidence"] if not soft.conflicts_found else []),
        ]
        adjustments += soft.notes
        if soft.diagnosis.status != inp.diagnosis.status and resolution is not None:
            # a downgraded verdict can no longer back a retry, and a human must look at it
            updates: dict[str, Any] = {}
            if resolution.proposed_action is not None and (
                resolution.proposed_action.action_type == "schedule_sync_retry"
                and diagnosis.status not in ("DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES")
            ):
                updates["proposed_action"] = None
                adjustments.append(
                    "removed proposed schedule_sync_retry: the verifier downgraded the diagnosis"
                )
            if diagnosis.status == "NEEDS_HUMAN_REVIEW" and not resolution.escalation_required:
                updates["escalation_required"] = True
                updates["escalation_reason"] = (
                    "The verifier downgraded the diagnosis; a support engineer must review it."
                )
            if updates:
                resolution = resolution.model_copy(update=updates)
        downgraded = bool(soft.notes) or resolution is not inp.resolution
        return GroundingOutcome(
            verification=VerificationResult(
                passed=True,
                checked_evidence_ids=len(cited),
                issues=[],
                disposition="DOWNGRADED" if downgraded else "VERIFIED",
                passed_checks=passed_checks,
                warnings=soft.warnings,
                checked_records=checked_records,
                checked_citations=checked_citations,
                checks_version=CHECKS_VERSION,
                policy_adjustments=adjustments,
            ),
            diagnosis=diagnosis,
            resolution=resolution,
            withheld=False,
        )
