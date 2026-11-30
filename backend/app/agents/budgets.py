"""Run budgets: tokens, time and steps, and which workers they may stop (docs/09 section 8.6).

One rule carries the whole module (decision X8): **a budget can degrade the upgrade, never the
safety path.** Optional workers (the knowledge retry, the critic and its revision) and the
supervisor's own model call are only started if they fit. The mandatory path (triage, evidence,
retrieval, diagnosis, resolution, verification, finalisation) is never skipped for budget reasons;
it is still bounded by the run deadline that every node already enforces.

Everything here is pure: it reads numbers and returns a verdict, so it can be tested exhaustively.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: Workers that always run, whatever the budget says.
MANDATORY_WORKERS = frozenset(
    {"TRIAGE", "EVIDENCE", "RETRIEVE", "DIAGNOSE", "RESOLVE", "VERIFY", "FINISH"}
)
#: Workers (and the supervisor's model call, named ``SUPERVISOR``) that a budget may skip.
OPTIONAL_WORKERS = frozenset({"REFINE_RETRIEVAL", "CRITIC", "DIAGNOSE_REVISE", "SUPERVISOR"})


@dataclass(frozen=True, slots=True)
class Reserve:
    """What an optional worker needs to start: the tokens it may use and the seconds it may take."""

    tokens: int
    seconds: int


#: What one supervisor decision can spend at most: one provider attempt (``single_attempt``), so
#: its worst-case prompt (the shared rules, the routing prompt and the largest summary, at a
#: pessimistic 2.4 characters per token) plus the 500-token output cap. The plan's 900 was a typical
#: figure; a reserve must bound the worst case, and a test proves this one does.
SUPERVISOR_CALL_TOKENS = 3_000
#: The Knowledge Agent's rewrite when it runs under the Supervisor (one attempt, escaped text
#: capped): its worst request, even adversarially escaped, at 2.4 characters per token plus the
#: 800-token output cap. The plan's 1,200 did not cover even a typical request (about 2.3k), let
#: alone a repair.
REFINE_CALL_TOKENS = 5_000
#: The Critic and the diagnosis revision size their request from the *actual* prompt (see
#: :func:`estimate_call_tokens`); these two are planning reserves for the policy, set from the
#: pessimistic (2.4 chars/token) estimate of real requests on the three seeded scenarios (Critic
#: 6.8k to 7.4k, revision 10.1k to 10.7k, the existing diagnosis call 9.4k to 9.9k) plus about 15%.
#: The enforcement is the exact per-request check inside the workers, which also holds for an
#: unusually large evidence set. Worst run with both: 16k baseline + 8.5k + 12.5k = 37k of 45k.
CRITIC_CALL_TOKENS = 8_500
REVISE_CALL_TOKENS = 12_500

#: Plan section 8.6 seconds: refine 55, supervisor 50, critic 45 (Day 3 measured 53.9 s median and
#: 82.6 s maximum for the nodes that follow). Tokens: see the constants above. The revision's 45 s
#: is not in the plan: it takes the critic's, as the nodes after both are the same.
DEFAULT_RESERVES: dict[str, Reserve] = {
    "REFINE_RETRIEVAL": Reserve(tokens=REFINE_CALL_TOKENS, seconds=55),
    "SUPERVISOR": Reserve(tokens=SUPERVISOR_CALL_TOKENS, seconds=50),
    "CRITIC": Reserve(tokens=CRITIC_CALL_TOKENS, seconds=45),
    "DIAGNOSE_REVISE": Reserve(tokens=REVISE_CALL_TOKENS, seconds=45),
}

OVER_BUDGET = "OVER_BUDGET"
NO_DEADLINE = "NO_DEADLINE"
STEP_CAP = "STEP_CAP"


@dataclass(frozen=True, slots=True)
class BudgetCheck:
    ok: bool
    #: ``None`` when ok; else ``OVER_BUDGET`` (tokens), ``NO_DEADLINE`` (seconds) or ``STEP_CAP``.
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RunBudget:
    token_budget: int = 45_000
    max_steps: int = 12
    max_decisions: int = 4
    reserves: Mapping[str, Reserve] = None  # type: ignore[assignment]  # set in __post_init__

    def __post_init__(self) -> None:
        if self.reserves is None:
            object.__setattr__(self, "reserves", DEFAULT_RESERVES)

    @classmethod
    def from_settings(cls, settings: Any) -> RunBudget:
        return cls(
            token_budget=int(settings.run_token_budget),
            max_steps=int(settings.max_worker_steps),
            max_decisions=int(settings.supervisor_max_decisions),
        )

    def check(
        self, worker: str, *, tokens_used: int, seconds_remaining: float, steps: int
    ) -> BudgetCheck:
        """May ``worker`` start now? Mandatory workers always may.

        Optional workers need a free step, ``tokens_used + reserve.tokens <= token_budget`` and
        ``seconds_remaining >= reserve.seconds``. The first failing test names the reason.
        """
        if worker in MANDATORY_WORKERS:
            return BudgetCheck(True)
        reserve = self.reserves.get(worker)
        if reserve is None:  # an unknown optional worker has no reserve: it is not allowed
            return BudgetCheck(False, OVER_BUDGET)
        if steps >= self.max_steps:
            return BudgetCheck(False, STEP_CAP)
        if tokens_used + reserve.tokens > self.token_budget:
            return BudgetCheck(False, OVER_BUDGET)
        if seconds_remaining < reserve.seconds:
            return BudgetCheck(False, NO_DEADLINE)
        return BudgetCheck(True)


def tokens_used(usage_entries: Iterable[Mapping[str, Any]]) -> int:
    """Input + output tokens of every LLM call so far (the sum of ``state["llm_usage"]``)."""
    return sum(
        int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0)) for u in usage_entries
    )


def recursion_limit(max_steps: int) -> int:
    """LangGraph supersteps needed by a supervisor run: each worker is two (the worker and the
    supervise node that follows it), plus headroom. Computed from the step cap, never a constant."""
    return 2 * (max_steps + 8) + 4


#: Pessimistic characters per token for a bound (the measured live ratio is about 4.5).
PESSIMISTIC_CHARS_PER_TOKEN = 2.4
#: Provider-side framing and the JSON schema, added to every estimate.
REQUEST_OVERHEAD_TOKENS = 300


def estimate_call_tokens(
    system: str, user: str, max_output_tokens: int, *, extra_chars: int = 0
) -> int:
    """An upper bound on what one provider request can spend: the prompt at a pessimistic ratio, the
    framing overhead and the output cap (``extra_chars``: e.g. the JSON schema that is sent).
    With ``single_attempt`` that is the call's whole cost."""
    import math

    prompt = math.ceil((len(system) + len(user) + extra_chars) / PESSIMISTIC_CHARS_PER_TOKEN)
    return prompt + REQUEST_OVERHEAD_TOKENS + max_output_tokens


def fits_budget(budget: RunBudget, *, tokens_used: int, estimate: int) -> bool:
    """Would a request of at most ``estimate`` tokens keep the run within its token budget?"""
    return tokens_used + estimate <= budget.token_budget
