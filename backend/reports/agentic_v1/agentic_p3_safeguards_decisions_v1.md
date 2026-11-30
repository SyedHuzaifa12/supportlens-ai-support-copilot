# Phase 3 safeguards closed before Phase 4: final decisions (v1)

Date: 2026-11-28. Evidence: mocked provider only. Tests: `tests/unit/test_phase3_safeguards.py`,
`tests/unit/test_supervisor_request_budget.py`, `tests/integration/test_supervisor_closeout.py`.

## 1. No fallback provider for a Supervisor decision

**Decision.** A Supervisor decision is never handed to the fallback provider (Gemini). After a Groq HTTP 429 the
supervisor falls back to deterministic routing at once and is disabled for the rest of the run. The same holds
for any other provider failure of a *supervisor* call (5xx, timeout): the free deterministic default is the
right answer to a failed routing decision, and a hand-over would spend a second provider's quota and a second,
unaccounted request.

**How.** `generate_structured(..., allow_fallback=False)`. Only `FallbackLLMService` acts on it (it re-raises the
primary error instead of handing over); a single provider ignores it. The supervisor passes it on every call, so
no other agent's behaviour changes: a Groq 429 on classification is still served by Gemini (tested end to end,
`test_the_other_agents_still_hand_over_to_the_fallback_provider`).

**Proof.** With a Gemini fallback configured and the supervisor's Groq call returning 429, the Gemini transport
receives zero requests for the whole run, the run records no hand-over, and the routing is the deterministic
default (`REFINE_RETRIEVAL`).

**Also decided, for the new Phase 4 workers.** The Critic and the diagnosis revision use the same
`allow_fallback=False` and a single attempt: both are new, and a fixed token reserve cannot be honest if a
second provider may add a request.

## 2. The Knowledge Agent's refinement reserve

**Question.** Does the plan's 1,200-token reserve cover the rewrite call's worst request, including output,
retries and repairs?

**Answer: no.** Measured on the real renderer (pessimistic 2.4 characters/token unless stated):

| Request | Tokens |
|---|---|
| plan's reserve | 1,200 |
| one ordinary attempt at the live-measured 4.5 chars/token | about 2,300 |
| one ordinary attempt, pessimistic | 3,312 |
| one attempt with every field full and adversarially escaped (before the cap below) | 9,033 |
| ordinary prompt with the default 2 repairs (each adds the reply and feedback) | about 11,800 |

**Decision (three parts).**

1. *Bound the request text after escaping.* `html.escape` can expand a character six-fold, so bounding the raw
   text bounded nothing. `esc_within` caps each field's *escaped* length on a whole entity. Ordinary text renders
   exactly as before; only pathological input is trimmed. The worst case, for any escape-expanding character,
   is now 4,558 tokens (single attempt, pessimistic, 800-token output cap).
2. *One attempt under the Supervisor.* Where a run budget exists (supervisor mode) the rewrite is wrapped in
   `SingleAttemptLLM`: no retry, no repair. Its failure is the refine worker's own, already-handled fallback
   (the first-pass result is kept). **Deterministic mode is unchanged**: it keeps the configured retries and
   repairs, and no run budget exists there for them to bypass. The worker itself (`knowledge_agent.py`) was not
   edited.
3. *Reserve = the proven worst case.* `REFINE_CALL_TOKENS = 5,000` (4,558 proven plus headroom), pinned by a
   test that rebuilds the worst request for five escape-expanding characters.

**Consequence.** With the plan's default 45,000-token run budget refinement stays offered until about 40,000
tokens are used. At the 5,000-token minimum budget it is never offered (visible, recorded as
`REFINE_SKIPPED:OVER_BUDGET`).

**Not changed, and why.** The supervisor's own reserve was already a proven bound (3,000). The Critic and the
revision (Phase 4) size each request from its real prompt (see the Phase 4 report), so a large evidence set
cannot slip past a fixed reserve.
