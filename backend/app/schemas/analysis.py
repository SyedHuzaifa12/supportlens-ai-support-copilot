"""Contracts for the Day 3 analysis workflow.

Three layers, deliberately separate:

1. **LLM output contracts** (``TicketClassification``, ``DiagnosisResult``, ``LLMResolutionDraft``):
   what a model is asked to produce. ``extra="forbid"`` so an unexpected field (for example a
   smuggled ``tenant_id``) is *rejected*, never silently accepted.
2. **Domain contracts** (``EvidenceReference``, ``ResolutionDraft``, ``ProposedActionDraft``):
   what the application stores and returns. ``ProposedActionDraft.parameters`` is validated by an
   action-specific schema whose record IDs are injected by the server, never chosen by the model.
3. **API/run contracts** (``AnalysisRunResult``, ``AnalyseRequest``, ``AnalysisRunResponse``).

All list fields are bounded. Semantic names follow docs/03_TECHNICAL_SPECIFICATION.md section 5;
``DiagnosisResult.confirmed_facts`` is a list of ``ConfirmedFact`` (statement + evidence IDs)
instead of bare strings so the "a confirmed fact must be traceable to customer evidence" rule is
checkable by code rather than by trust.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    field_validator,
    model_serializer,
    model_validator,
)

from app.schemas._base import _Strict
from app.schemas.actions import ProposedActionView
from app.schemas.agentic import AgenticTrace, ToolCallTrace

# --------------------------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------------------------
IssueCategory = Literal["AUTHENTICATION", "RATE_LIMIT", "FIELD_MAPPING", "SYNC_FAILURE", "UNKNOWN"]
ContextCategory = Literal[
    "customer_profile",
    "connector_status",
    "sync_events",
    "application_logs",
    "related_tickets",
    "release_events",
]
EvidenceType = Literal[
    "CUSTOMER_RECORD", "SYNC_EVENT", "APP_LOG", "TICKET", "KNOWLEDGE_CHUNK", "RELEASE_EVENT"
]
#: Evidence types that establish facts about *this customer's* account. A knowledge chunk, a
#: release note or the customer's own ticket text can support a hypothesis but cannot, alone,
#: confirm what happened to the account.
CUSTOMER_FACT_TYPES: frozenset[str] = frozenset({"CUSTOMER_RECORD", "SYNC_EVENT", "APP_LOG"})
#: Structured records that can back a *confirmed fact*. Release events are global product facts
#: fetched by the context tools ("the 4.2.0 release notes list known issue 0042"); they confirm
#: statements about the product, never about this customer, so they are not in
#: ``CUSTOMER_FACT_TYPES`` and cannot, alone, support a diagnosis.
CONFIRMABLE_TYPES: frozenset[str] = CUSTOMER_FACT_TYPES | {"RELEASE_EVENT"}
Confidence = Literal["LOW", "MEDIUM", "HIGH"]
DiagnosisStatus = Literal[
    "DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES", "INSUFFICIENT_EVIDENCE", "NEEDS_HUMAN_REVIEW"
]
ActionTypeLiteral = Literal["schedule_sync_retry", "create_escalation"]
RiskLevelLiteral = Literal["LOW", "MEDIUM", "HIGH"]

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
EvidenceId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=120)]
IntegrationKey = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[a-z0-9_]+$"),
]


def _unique(values: list[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


# --------------------------------------------------------------------------------------------
# 5.1 Classification
# --------------------------------------------------------------------------------------------
class TicketClassification(_Strict):
    issue_category: IssueCategory
    #: Candidate integration. Never trusted: the node validates it against the integrations the
    #: ticket/customer actually have before it is used for any query.
    integration_key: IntegrationKey | None = None
    search_queries: list[Annotated[str, StringConstraints(min_length=3, max_length=200)]] = Field(
        default_factory=list, max_length=3
    )
    required_context: list[ContextCategory] = Field(default_factory=list, max_length=6)
    ambiguity_flags: list[ShortText] = Field(default_factory=list, max_length=5)

    @field_validator("integration_key", mode="before")
    @classmethod
    def _normalise_key(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip().lower().replace("-", "_").replace(" ", "_")
            return cleaned or None
        return value

    @field_validator("required_context")
    @classmethod
    def _unique_context(cls, value: list[str]) -> list[str]:
        return _unique(value)


# --------------------------------------------------------------------------------------------
# 5.2 Evidence
# --------------------------------------------------------------------------------------------
class EvidenceReference(_Strict):
    evidence_id: EvidenceId
    evidence_type: EvidenceType
    source_label: Annotated[str, StringConstraints(max_length=200)]
    #: Safe and bounded: credential-looking values are masked before an excerpt is built.
    excerpt: Annotated[str, StringConstraints(max_length=600)]
    occurred_at: datetime | None = None
    relevance_note: Annotated[str, StringConstraints(max_length=300)]


# --------------------------------------------------------------------------------------------
# 5.3 / 5.4 Diagnosis
# --------------------------------------------------------------------------------------------
class RootCauseHypothesis(_Strict):
    title: Annotated[str, StringConstraints(min_length=3, max_length=150)]
    explanation: Annotated[str, StringConstraints(min_length=10, max_length=1200)]
    confidence: Confidence
    evidence_ids: list[EvidenceId] = Field(max_length=24)
    contrary_evidence_ids: list[EvidenceId] = Field(default_factory=list, max_length=24)
    assumptions: list[ShortText] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def _cites_evidence_or_admits_it_is_missing(self) -> RootCauseHypothesis:
        # Spec 9: every hypothesis must include evidence IDs or state that evidence is missing.
        if not self.evidence_ids and not self.assumptions:
            raise ValueError(
                "a hypothesis must cite evidence_ids or list assumptions explaining what "
                "evidence is missing"
            )
        return self


class ConfirmedFact(_Strict):
    """A statement about the customer's account, with the records that establish it."""

    statement: Annotated[str, StringConstraints(min_length=5, max_length=300)]
    evidence_ids: list[EvidenceId] = Field(min_length=1, max_length=12)


class DiagnosisResult(_Strict):
    status: DiagnosisStatus
    summary: Annotated[str, StringConstraints(min_length=10, max_length=1500)]
    hypotheses: list[RootCauseHypothesis] = Field(default_factory=list, max_length=4)
    confirmed_facts: list[ConfirmedFact] = Field(default_factory=list, max_length=10)
    missing_evidence: list[ShortText] = Field(default_factory=list, max_length=8)
    recommended_follow_up_questions: list[ShortText] = Field(default_factory=list, max_length=5)
    overall_confidence: Confidence
    confidence_rationale: Annotated[str, StringConstraints(min_length=5, max_length=800)]

    @model_validator(mode="after")
    def _status_is_consistent_with_content(self) -> DiagnosisResult:
        if self.status in ("DIAGNOSED", "MULTIPLE_POSSIBLE_CAUSES") and not self.hypotheses:
            raise ValueError(f"status {self.status} requires at least one hypothesis")
        if self.status == "INSUFFICIENT_EVIDENCE":
            if self.overall_confidence != "LOW" or any(
                h.confidence == "HIGH" for h in self.hypotheses
            ):
                raise ValueError("INSUFFICIENT_EVIDENCE cannot carry HIGH confidence")
            if not (self.missing_evidence or self.recommended_follow_up_questions):
                raise ValueError(
                    "INSUFFICIENT_EVIDENCE must say what is missing or what to ask the customer"
                )
        if self.status == "NEEDS_HUMAN_REVIEW" and self.overall_confidence == "HIGH":
            raise ValueError("NEEDS_HUMAN_REVIEW cannot carry HIGH confidence")
        return self

    def cited_ids(self) -> list[str]:
        """Every evidence ID this diagnosis refers to (hypotheses, contrary, confirmed facts)."""
        found: list[str] = []
        for h in self.hypotheses:
            found += [*h.evidence_ids, *h.contrary_evidence_ids]
        for f in self.confirmed_facts:
            found += f.evidence_ids
        return _unique(found)


# --------------------------------------------------------------------------------------------
# 5.5 / 5.6 Actions and resolution
# --------------------------------------------------------------------------------------------
Reason = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=500)]


class ScheduleSyncRetryParams(_Strict):
    customer_id: uuid.UUID
    integration_id: uuid.UUID
    reason: Reason


class CreateEscalationParams(_Strict):
    ticket_id: uuid.UUID
    analysis_run_id: uuid.UUID
    reason: Reason


class ProposedActionDraft(_Strict):
    """A *draft*. Nothing here is executed, sent or approved in Day 3."""

    action_type: ActionTypeLiteral
    parameters: ScheduleSyncRetryParams | CreateEscalationParams
    rationale: Annotated[str, StringConstraints(min_length=5, max_length=600)]
    risk_level: RiskLevelLiteral
    requires_human_approval: Literal[True] = True

    @model_validator(mode="after")
    def _parameters_match_action_type(self) -> ProposedActionDraft:
        expected = (
            ScheduleSyncRetryParams
            if self.action_type == "schedule_sync_retry"
            else CreateEscalationParams
        )
        if not isinstance(self.parameters, expected):
            raise ValueError(f"parameters do not match action_type {self.action_type}")
        return self


class ResolutionDraft(_Strict):
    resolution_summary: Annotated[str, StringConstraints(min_length=10, max_length=1000)]
    troubleshooting_steps: list[Annotated[str, StringConstraints(min_length=3, max_length=400)]] = (
        Field(default_factory=list, max_length=8)
    )
    customer_reply_draft: Annotated[str, StringConstraints(min_length=20, max_length=2500)]
    escalation_required: bool
    escalation_reason: Annotated[str, StringConstraints(max_length=500)] | None = None
    cited_evidence_ids: list[EvidenceId] = Field(default_factory=list, max_length=24)
    proposed_action: ProposedActionDraft | None = None

    @model_validator(mode="after")
    def _escalation_needs_a_reason(self) -> ResolutionDraft:
        if self.escalation_required and not (self.escalation_reason or "").strip():
            raise ValueError("escalation_required=true needs an escalation_reason")
        return self


class LLMProposedAction(_Strict):
    """What the *model* may say about an action. It cannot name records: the server fills in
    ``customer_id`` / ``integration_id`` / ``ticket_id`` from trusted context."""

    action_type: ActionTypeLiteral
    reason: Reason
    rationale: Annotated[str, StringConstraints(min_length=5, max_length=600)]
    risk_level: RiskLevelLiteral


class LLMResolutionDraft(_Strict):
    resolution_summary: Annotated[str, StringConstraints(min_length=10, max_length=1000)]
    troubleshooting_steps: list[Annotated[str, StringConstraints(min_length=3, max_length=400)]] = (
        Field(default_factory=list, max_length=8)
    )
    customer_reply_draft: Annotated[str, StringConstraints(min_length=20, max_length=2500)]
    escalation_required: bool
    escalation_reason: Annotated[str, StringConstraints(max_length=500)] | None = None
    cited_evidence_ids: list[EvidenceId] = Field(default_factory=list, max_length=24)
    proposed_action: LLMProposedAction | None = None

    @model_validator(mode="after")
    def _escalation_needs_a_reason(self) -> LLMResolutionDraft:
        if self.escalation_required and not (self.escalation_reason or "").strip():
            raise ValueError("escalation_required=true needs an escalation_reason")
        return self


# --------------------------------------------------------------------------------------------
# Run-level result
# --------------------------------------------------------------------------------------------
class KnowledgeCitation(_Strict):
    """A retrieved documentation chunk with its Day 2 scores. ``evidence_id`` is ``kb:<uuid>``."""

    evidence_id: EvidenceId
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_id: str
    document_title: str
    section_path: str | None = None
    document_type: str
    integration_key: str | None = None
    product_version: str | None = None
    final_rank: int
    score: float
    score_kind: Literal["cross_encoder", "rrf"]
    rerank_score: float | None = None
    rrf_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    matched_queries: int = 1
    excerpt: str


class VerificationIssue(_Strict):
    code: str
    message: Annotated[str, StringConstraints(max_length=400)]
    evidence_id: str | None = None


VerificationDisposition = Literal["VERIFIED", "DOWNGRADED", "WITHHELD"]


class VerificationResult(_Strict):
    """Outcome of the deterministic grounding verifier (Day 3 floor + Day 4 rules).

    ``disposition``: ``VERIFIED`` (every check passed), ``DOWNGRADED`` (reviewable, but the
    verifier lowered a confidence/status or removed an action, visibly) or ``WITHHELD`` (a hard
    check failed: the answer and any action are not shown or persisted). ``passed`` is true for
    the first two. These are ID/provenance/eligibility and rule-based claim checks; they are not a
    semantic entailment proof that each sentence is supported by its citation.
    """

    passed: bool
    checked_evidence_ids: int = 0
    issues: list[VerificationIssue] = Field(default_factory=list)
    disposition: VerificationDisposition | None = None
    #: Names of the checks that ran and found nothing wrong.
    passed_checks: list[str] = Field(default_factory=list)
    #: Non-fatal observations (for example mixed error families behind one hypothesis).
    warnings: list[str] = Field(default_factory=list)
    #: Customer records / documentation chunks re-read from the database at verification time.
    checked_records: int = 0
    checked_citations: int = 0
    checks_version: str | None = None
    #: Deterministic corrections applied *visibly* (never silently), e.g. a forbidden retry
    #: proposal removed or a diagnosis downgraded.
    policy_adjustments: list[str] = Field(default_factory=list)


class EscalationStatus(_Strict):
    required: bool
    reason: str | None = None


class WorkflowError(_Strict):
    code: str
    node: str
    message: Annotated[str, StringConstraints(max_length=400)]
    retryable: bool = False


class NodeTiming(_Strict):
    node: str
    status: Literal["ok", "degraded", "failed", "skipped"]
    duration_ms: float


class LLMUsage(_Strict):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_latency_ms: float = 0.0
    repairs: int = 0
    retries: int = 0
    #: Logical LLM requests the primary could not serve and the fallback provider took over.
    fallback_calls: int = 0
    #: Error class names that triggered a hand-over (e.g. ``LLMProviderRateLimited``).
    fallback_reasons: list[str] = Field(default_factory=list)
    #: Providers that actually produced or attempted a reply, in order of first use.
    providers_used: list[str] = Field(default_factory=list)


class RunDiagnostics(_Strict):
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    model_provider: str = "groq"
    model_name: str | None = None
    structured_output_mode: str | None = None
    #: Configured fallback (None when there is none); whether it was used is ``llm.fallback_calls``.
    fallback_provider: str | None = None
    fallback_model: str | None = None
    nodes: list[NodeTiming] = Field(default_factory=list)
    llm: LLMUsage = Field(default_factory=LLMUsage)
    total_duration_ms: float = 0.0


class RetrievalSummary(_Strict):
    """Safe subset of the Day 2 retrieval diagnostics (no query text, no chunk content)."""

    queries_run: int = 0
    retrieval_modes: list[str] = Field(default_factory=list)
    reranker_modes: list[str] = Field(default_factory=list)
    embedding_model: str | None = None
    embedding_revision: str | None = None
    reranker_model: str | None = None
    reranker_revision: str | None = None
    candidate_chunks: int = 0
    final_chunks: int = 0
    degraded: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    filters: dict[str, str | None] = Field(default_factory=dict)


class ContextSummary(_Strict):
    """What was (and was not) found for the customer; no causal claims."""

    customer_ref: str | None = None
    plan: str | None = None
    product_version: str | None = None
    integration_key: str | None = None
    connector_status: str | None = None
    sync_events_found: int = 0
    application_logs_found: int = 0
    related_tickets_found: int = 0
    release_events_found: int = 0
    missing_data: list[str] = Field(default_factory=list)
    cooldown_ends_at: datetime | None = None


class AnalysisRunResult(_Strict):
    """The persisted ``analysis_runs.result`` document."""

    schema_version: Literal[1] = 1
    classification: TicketClassification
    context_summary: ContextSummary
    customer_evidence: list[EvidenceReference] = Field(default_factory=list)
    knowledge_citations: list[KnowledgeCitation] = Field(default_factory=list)
    diagnosis: DiagnosisResult | None = None
    resolution: ResolutionDraft | None = None
    verification: VerificationResult | None = None
    escalation: EscalationStatus
    retrieval: RetrievalSummary = Field(default_factory=RetrievalSummary)
    diagnostics: RunDiagnostics = Field(default_factory=RunDiagnostics)
    errors: list[WorkflowError] = Field(default_factory=list)
    #: Trace of the optional agentic upgrade. ``None`` (the default) is *omitted* from the stored
    # JSON,
    #: so a run produced without the upgrade is byte-identical to one produced before it existed.
    agentic: AgenticTrace | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_agentic(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if data.get("agentic") is None:
            data.pop("agentic", None)
        return data


# --------------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------------
class AnalyseRequest(BaseModel):
    """The only client input. ``extra="forbid"``: a ``tenant_id`` or ``role`` in the body is a
    validation error, not something quietly ignored."""

    model_config = ConfigDict(extra="forbid")

    force_refresh: bool = False


class RunError(BaseModel):
    code: str
    message: str
    retryable: bool = False


class AnalyseResponse(BaseModel):
    run_id: uuid.UUID
    ticket_id: uuid.UUID
    status: str
    #: True when an existing run was returned instead of starting a new one.
    reused: bool = False
    error: RunError | None = None
    #: Customer organizations run analyses asynchronously: ``202`` with the queued run and the job
    #: that will execute it (poll ``GET /runs/{run_id}`` or ``GET /jobs/{job_id}``).
    job_id: uuid.UUID | None = None
    queued: bool = False


class AnalysisRunSummary(BaseModel):
    """One row of a ticket's run history: lifecycle columns only, never the result document."""

    run_id: uuid.UUID
    ticket_id: uuid.UUID
    status: str
    issue_category: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: RunError | None = None


class TicketRunsResponse(BaseModel):
    """``GET /api/v1/tickets/{ticket_id}/runs``: the ticket's runs, newest first (read-only)."""

    ticket_id: uuid.UUID
    limit: int
    runs: list[AnalysisRunSummary] = Field(default_factory=list)


class AnalysisRunResponse(BaseModel):
    run_id: uuid.UUID
    ticket_id: uuid.UUID
    ticket_ref: str | None = None
    status: str
    issue_category: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: RunError | None = None
    classification: TicketClassification | None = None
    context_summary: ContextSummary | None = None
    diagnosis: DiagnosisResult | None = None
    customer_evidence: list[EvidenceReference] = Field(default_factory=list)
    knowledge_citations: list[KnowledgeCitation] = Field(default_factory=list)
    resolution: ResolutionDraft | None = None
    escalation: EscalationStatus | None = None
    verification: VerificationResult | None = None
    retrieval: RetrievalSummary | None = None
    diagnostics: RunDiagnostics | None = None
    errors: list[WorkflowError] = Field(default_factory=list)
    #: Actions the run proposed (persisted, pending until a reviewer decides).
    proposed_actions: list[ProposedActionView] = Field(default_factory=list)
    #: Optional agentic-upgrade trace (``None`` for a run without it) and convenience mirrors of the
    #: Evidence Agent's tool-call trace and of "an agentic component fell back to the deterministic
    # path".
    agentic: AgenticTrace | None = None
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    fallback_used: bool = False
