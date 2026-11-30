"""Optional trace of the agentic upgrade, stored under the single ``agentic`` key of a run result.

Everything new lives here and **nowhere else**: no existing persisted model gains a field, so a run
produced with every agentic flag off is byte-for-byte what it was before, and code from before the
upgrade can still read it (docs/09 section 10). A run that does carry ``agentic`` needs this code.

``fallback_used`` here means "an agentic component fell back to the deterministic path". It is not
the Gemini *provider* fallback, which stays in ``diagnostics.llm.fallback_calls``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
)

from app.schemas._base import _Strict


class ToolStatus(StrEnum):
    SUCCEEDED = "SUCCEEDED"  # executed (an empty result is still a success)
    BLOCKED = "BLOCKED"  # rejected before execution: unknown tool, bad or forbidden arguments
    FAILED = "FAILED"  # executed but errored or timed out
    SKIPPED = "SKIPPED"  # not executed: duplicate, no integration scope, call cap, budget


class ExecutionMode(StrEnum):
    MODEL_SELECTED = "model_selected"
    DETERMINISTIC_FLOOR = "deterministic_floor"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"


class DomainState(StrEnum):
    NOT_QUERIED = "NOT_QUERIED"
    QUERIED_NO_RESULTS = "QUERIED_NO_RESULTS"
    QUERY_FAILED = "QUERY_FAILED"
    QUERIED_WITH_RESULTS = "QUERIED_WITH_RESULTS"


SafeText = Annotated[str, StringConstraints(max_length=120)]


class ToolCallTrace(_Strict):
    """One tool call as recorded for the run: never raw results, raw arguments or secrets."""

    call_id: Annotated[str, StringConstraints(max_length=64)]
    tool_name: Annotated[str, StringConstraints(max_length=40)]
    round_index: int = Field(ge=0, le=8)  # 1-4 for model rounds; 0 for deterministic floor/fallback
    status: ToolStatus
    reason_code: Annotated[str, StringConstraints(max_length=40)] | None = None
    duration_ms: float = 0.0
    #: Effective (validated, clamped) argument values only; empty for a blocked call.
    arguments_summary: dict[str, str | int | bool | None] = Field(default_factory=dict)
    #: Blocked calls: the *names* of the rejected arguments (never their values), at most five.
    rejected_argument_names: list[Annotated[str, StringConstraints(max_length=30)]] = Field(
        default_factory=list, max_length=5
    )
    clamped: bool = False
    result_count: int | None = None
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    execution_mode: ExecutionMode
    #: Tokens of the model request that produced this call, when the provider reported them.
    round_input_tokens: int | None = None
    round_output_tokens: int | None = None


class EvidenceAgentSummary(_Strict):
    mode_used: Literal["agent", "fallback", "disabled"]
    tool_calling_mode: Literal[
        "native_groq_function_calling", "json_tool_intent", "deterministic_fallback"
    ]
    requests_used: int = 0
    tool_calls_total: int = 0
    model_selected_calls: int = 0
    blocked_total: int = 0
    skipped_total: int = 0
    failed_total: int = 0
    scope_override_attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    stop_reason: Literal[
        "MODEL_DONE",
        "MAX_ROUNDS",
        "MAX_CALLS",
        "TOKEN_BUDGET",
        "DEADLINE",
        "PROVIDER_ERROR",
        "NOT_SUPPORTED",
        "NO_DEADLINE",
        "DISABLED",
    ]
    domains: dict[str, DomainState] = Field(default_factory=dict)
    floor_backfilled: list[str] = Field(default_factory=list)
    sufficiency: Literal["SUFFICIENT", "THIN", "NONE"] = "NONE"
    prompt_version: str | None = None


# --------------------------------------------------------------------------------------------
# Knowledge Agent (adaptive retrieval, docs/09 section 7)
# --------------------------------------------------------------------------------------------
class QueryRewrite(_Strict):
    """The one structured thing the rewrite model may produce: a query string and why.

    There is deliberately no field for a filter, tenant, version, date or visibility: the model
    cannot express a change of retrieval scope, so none can be validated, trusted or leaked.
    """

    rewritten_query: Annotated[str, StringConstraints(min_length=3, max_length=300)]
    strategy: Literal["USE_ERROR_CODES", "EXPAND_TERMS", "SIMPLIFY", "OTHER"]
    rationale: Annotated[str, StringConstraints(max_length=200)]


class RetrievalAttempt(_Strict):
    """Provenance of one retrieval attempt (1 = the unchanged first pass, 2 = the single retry)."""

    attempt: Literal[1, 2]
    queries: list[Annotated[str, StringConstraints(max_length=300)]] = Field(
        default_factory=list, max_length=5
    )
    rewrite_strategy: str | None = None
    retry_performed: bool = False
    #: Attempt 1: why a retry was (not) made: the criteria that fired (``W1_NO_RESULTS``...), or
    #: ``NOT_WEAK`` / ``INFRASTRUCTURE_FAILURE`` / ``NO_DEADLINE`` / ``REWRITE_*``.
    retry_reason_codes: list[SafeText] = Field(default_factory=list, max_length=6)
    selected_source_ids: list[Annotated[str, StringConstraints(max_length=80)]] = Field(
        default_factory=list, max_length=10
    )
    final_chunks: int = 0
    reranker_modes: list[str] = Field(default_factory=list, max_length=4)
    latency_ms: float = 0.0
    llm_input_tokens: int | None = None
    llm_output_tokens: int | None = None


class KnowledgeAgentSummary(_Strict):
    """What the Knowledge Agent decided for this run. Present only when the flag was on."""

    weak: bool = False
    criteria: list[SafeText] = Field(default_factory=list, max_length=4)
    retry_performed: bool = False
    #: The merged result after the retry, if one was made (else the first pass's size).
    final_chunks: int = 0
    #: Sources the retry added to the first pass's result (empty when it added nothing).
    retry_added_source_ids: list[Annotated[str, StringConstraints(max_length=80)]] = Field(
        default_factory=list, max_length=10
    )
    attempts: list[RetrievalAttempt] = Field(default_factory=list, max_length=2)
    prompt_version: str | None = None


class SupervisorDecisionTrace(_Strict):
    """One routing decision. ``policy_forced`` = one eligible worker, so no model call."""

    step: int = Field(ge=1, le=20)
    eligible: list[Annotated[str, StringConstraints(max_length=24)]] = Field(max_length=10)
    #: What the model proposed (``None`` if it was not asked or its reply was unusable).
    proposed: Annotated[str, StringConstraints(max_length=24)] | None = None
    accepted: Annotated[str, StringConstraints(max_length=24)]
    decision_source: Literal["llm", "policy_forced", "policy_default"]
    reason_code: Annotated[str, StringConstraints(max_length=40)] | None = None
    rejection_code: Annotated[str, StringConstraints(max_length=24)] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: float = 0.0


# --------------------------------------------------------------------------------------------
# Critic (docs/09 section 9)
# --------------------------------------------------------------------------------------------
EvidenceIdText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=120)
]
ClaimText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
NoteText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
CriticVerdictName = Literal["SUPPORTED", "CONTRADICTED", "UNCERTAIN"]


class ChallengedClaim(_Strict):
    claim_ref: ClaimText
    issue: Literal["UNSUPPORTED", "CONTRADICTED", "OVERCONFIDENT", "MISSING_EVIDENCE"]
    evidence_ids: list[EvidenceIdText] = Field(default_factory=list, max_length=6)


class CriticVerdict(_Strict):
    """The only thing the Critic model may produce. It reviews a diagnosis; it adds no evidence.

    Every ID it cites must already be in this run's evidence registry (the provider schema restricts
    the fields to that set and code re-checks them), so a verdict can point at evidence but never
    create any.
    """

    verdict: CriticVerdictName
    challenged_claims: list[ChallengedClaim] = Field(default_factory=list, max_length=5)
    missing_evidence: list[NoteText] = Field(default_factory=list, max_length=5)
    cited_existing_evidence_ids: list[EvidenceIdText] = Field(default_factory=list, max_length=12)
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, max_length=400)]


class CriticRevision(_Strict):
    """What happened to the one allowed revision after a ``CONTRADICTED`` verdict."""

    attempted: bool = False
    #: ``REVISED``: a revision that passed the grounding validator replaced the diagnosis.
    #: ``UNRESOLVED``: it could not (or did not) and the diagnosis became ``NEEDS_HUMAN_REVIEW``.
    outcome: Literal["REVISED", "UNRESOLVED"] | None = None
    #: Why it is unresolved: ``SKIPPED:<budget reason>``, ``REVISION_FAILED:<error class>``,
    #: ``UNCHANGED`` (the model returned the same diagnosis).
    reason: Annotated[str, StringConstraints(max_length=80)] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    prompt_version: str | None = None


class CriticSummary(_Strict):
    """The Critic's trace. Critic text lives here and is never copied into the diagnosis."""

    invoked: bool = False
    #: Why it did not run: ``CRITERIA_NOT_MET``, ``DECLINED_BY_SUPERVISOR`` or a budget reason.
    skipped_reason: Annotated[str, StringConstraints(max_length=60)] | None = None
    #: ``CRITIC_FAILED:<error class>`` when the call failed (the diagnosis then proceeds unchanged).
    failure: Annotated[str, StringConstraints(max_length=80)] | None = None
    verdict: CriticVerdictName | None = None
    challenged_claims: list[ChallengedClaim] = Field(default_factory=list, max_length=5)
    missing_evidence: list[NoteText] = Field(default_factory=list, max_length=5)
    cited_evidence_ids: list[EvidenceIdText] = Field(default_factory=list, max_length=12)
    rationale: Annotated[str, StringConstraints(max_length=400)] | None = None
    confidence_before: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    confidence_after: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    #: What code did with the verdict.
    consequence: (
        Literal[
            "NONE",
            "CONFIDENCE_LOWERED",
            "REVISION_PENDING",
            "REVISED",
            "UNRESOLVED_HUMAN_REVIEW",
        ]
        | None
    ) = None
    revision: CriticRevision = Field(default_factory=CriticRevision)
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0.0
    prompt_version: str | None = None


class FallbackEvent(_Strict):
    component: Literal["evidence", "knowledge", "supervisor", "critic"]
    reason_code: SafeText


class AgenticTrace(_Strict):
    orchestration_mode: Literal["deterministic", "supervisor"] = "deterministic"
    orchestration_key: str
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    evidence_agent: EvidenceAgentSummary | None = None
    fallback_used: bool = False
    fallback_events: list[FallbackEvent] = Field(default_factory=list)
    steps_taken: int = 0
    #: Input + output tokens of every LLM call of the run (all workers, including repairs).
    run_tokens_used: int = 0
    #: 0 = no run-level token budget is enforced (Phase 1 only budgets the Evidence Agent).
    run_token_budget: int = 0
    #: Adaptive-retrieval trace. ``None`` (flag off) is *omitted* from the stored JSON, so a run
    #: with only the Evidence Agent keeps exactly the shape it had before the Knowledge Agent.
    knowledge: KnowledgeAgentSummary | None = None
    #: One entry per supervisor step (empty, and omitted from the stored JSON, otherwise).
    supervisor_decisions: list[SupervisorDecisionTrace] = Field(default_factory=list)
    #: The Critic's trace (``None``, and omitted from the stored JSON, when the critic is off).
    critic: CriticSummary | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_optionals(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Keys a run did not use are left out, so older runs keep exactly the shape they had."""
        data: dict[str, Any] = handler(self)
        if data.get("knowledge") is None:
            data.pop("knowledge", None)
        if not data.get("supervisor_decisions"):
            data.pop("supervisor_decisions", None)
        if data.get("critic") is None:
            data.pop("critic", None)
        return data
