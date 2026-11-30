# agentic_p4_critic_mocked_v1

Generated 2026-11-28 10:08 UTC. **MOCKED provider (in-process HTTP mocks). NO live Groq or Gemini request was made.** Live requests: **0**. P4.3 (critic on/off evaluation): **NOT STARTED**.

## Defaults (the Critic is OFF)

- `CRITIC_ENABLED` = `False`
- `CRITIC_HIGH_RISK_CATEGORIES` = `[]`
- `ORCHESTRATION_MODE` = `deterministic`
- `KNOWLEDGE_AGENT_ENABLED` = `False`
- `EVIDENCE_AGENT_ENABLED` = `False`
- `all_off_by_default` = `True`
- A default run: critic nodes [], critic requests 0, agentic trace present: False.

## Verdict behaviour (NS-1001, deterministic mode, critic enabled via the high-risk category rule)

| case | critic_requests | revision_requests | critic_verdict | consequence | skipped_reason | failure | revision_outcome | diagnosis_status | confidence | verification_ran | fallback_used | identical_to_critic_off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SUPPORTED | 1 | 0 | SUPPORTED | NONE | None | None | None | DIAGNOSED | HIGH | True | False | True |
| UNCERTAIN | 1 | 0 | UNCERTAIN | CONFIDENCE_LOWERED | None | None | None | DIAGNOSED | MEDIUM | True | False | False |
| CONTRADICTED, valid revision | 1 | 1 | CONTRADICTED | REVISED | None | None | REVISED | DIAGNOSED | MEDIUM | True | False | False |
| CONTRADICTED, revision provider error | 1 | 1 | CONTRADICTED | UNRESOLVED_HUMAN_REVIEW | None | None | UNRESOLVED | NEEDS_HUMAN_REVIEW | LOW | True | True | False |
| CONTRADICTED, revision HTTP 429 | 1 | 1 | CONTRADICTED | UNRESOLVED_HUMAN_REVIEW | None | None | UNRESOLVED | NEEDS_HUMAN_REVIEW | LOW | True | True | False |
| CONTRADICTED, revision cites an unknown id | 1 | 1 | CONTRADICTED | UNRESOLVED_HUMAN_REVIEW | None | None | UNRESOLVED | NEEDS_HUMAN_REVIEW | LOW | True | True | False |
| critic provider error | 1 | 0 | None | NONE | None | CRITIC_FAILED:LLMProviderUnavailable | None | DIAGNOSED | HIGH | True | True | True |
| critic cites an unknown id | 1 | 0 | None | NONE | None | CRITIC_FAILED:InvalidAgentOutput | None | DIAGNOSED | HIGH | True | True | True |
| critic reply with forged authority fields | 1 | 0 | None | NONE | None | CRITIC_FAILED:InvalidAgentOutput | None | DIAGNOSED | HIGH | True | True | True |
| critic over the run budget (RUN_TOKEN_BUDGET=5000) | 0 | 0 | None | None | OVER_BUDGET | None | None | DIAGNOSED | HIGH | True | True | True |
| criteria not met (no high-risk list, HIGH confidence) | 0 | 0 | None | None | CRITERIA_NOT_MET | None | None | DIAGNOSED | HIGH | True | False | True |

Critic adjustments recorded (visible in `verification.policy_adjustments`):

- UNCERTAIN: ['critic_uncertain: confidence lowered HIGH -> MEDIUM']
- CONTRADICTED, valid revision: ['critic_contradicted_diagnosis_revised: the diagnosis was revised once after a critique']
- CONTRADICTED, revision provider error: ['critic_contradicted_unresolved: diagnosis replaced by NEEDS_HUMAN_REVIEW (REVISION_FAILED:LLMProviderUnavailable)']
- CONTRADICTED, revision HTTP 429: ['critic_contradicted_unresolved: diagnosis replaced by NEEDS_HUMAN_REVIEW (REVISION_FAILED:LLMProviderRateLimited)']
- CONTRADICTED, revision cites an unknown id: ['critic_contradicted_unresolved: diagnosis replaced by NEEDS_HUMAN_REVIEW (REVISION_FAILED:InvalidAgentOutput)']

## Supervisor routing with the Critic

| case | supervisor_requests | provider_enum_at_the_choice | path | critic_requests | critic_skipped_reason | ends_like_deterministic | verification_ran |
|---|---|---|---|---|---|---|---|
| model chooses CRITIC | 1 | ['RESOLVE', 'CRITIC'] | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'CRITIC', 'RESOLVE', 'VERIFY', 'FINISH'] | 1 | None | True | True |
| model chooses RESOLVE | 1 | ['RESOLVE', 'CRITIC'] | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'RESOLVE', 'VERIFY', 'FINISH'] | 0 | DECLINED_BY_SUPERVISOR | False | True |
| supervisor provider error | 1 | ['RESOLVE', 'CRITIC'] | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'CRITIC', 'RESOLVE', 'VERIFY', 'FINISH'] | 1 | None | True | True |
| supervisor HTTP 429 | 1 | ['RESOLVE', 'CRITIC'] | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'CRITIC', 'RESOLVE', 'VERIFY', 'FINISH'] | 1 | None | True | True |
| supervisor off-enum worker | 1 | ['RESOLVE', 'CRITIC'] | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'CRITIC', 'RESOLVE', 'VERIFY', 'FINISH'] | 1 | None | True | True |
| criteria not met | 0 | None | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'RESOLVE', 'VERIFY', 'FINISH'] | 0 | CRITERIA_NOT_MET | False | True |
| critic over budget | 0 | None | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'RESOLVE', 'VERIFY', 'FINISH'] | 0 | OVER_BUDGET | False | True |
| CONTRADICTED then forced revision | 1 | ['RESOLVE', 'CRITIC'] | ['TRIAGE', 'EVIDENCE', 'RETRIEVE', 'DIAGNOSE', 'CRITIC', 'DIAGNOSE_REVISE', 'RESOLVE', 'VERIFY', 'FINISH'] | 1 | None | False | True |

Policy enumeration: 6720 states; 8 offer RESOLVE vs CRITIC; 192 force the revision (never a choice).

## Token budgets

Planning reserves (tokens): {'REFINE_RETRIEVAL': 5000, 'SUPERVISOR': 3000, 'CRITIC': 8500, 'DIAGNOSE_REVISE': 12500}; (seconds): {'REFINE_RETRIEVAL': 55, 'SUPERVISOR': 50, 'CRITIC': 45, 'DIAGNOSE_REVISE': 45}.
Worst measured (pessimistic 2.4 chars/token) on three seeded scenarios: {'diagnosis': 9929, 'critic': 7380, 'diagnosis_revision': 10724}. Reserves cover them: {'critic': True, 'diagnosis_revision': True}.
16k baseline + critic 8.5k + revision 12.5k = 37k of 45k (pessimistic). Enforcement: exact per-request estimate before the call (single provider attempt, no fallback provider), plus the run budget and deadline checks, in every orchestration mode.

| scenario | call | request_chars | estimate_pessimistic_2_4 | estimate_measured_ratio_4_5 | output_cap |
|---|---|---|---|---|---|
| NS-1001 | diagnosis | 14522 | 9351 | 6228 | 3000 |
| NS-1001 | critic | 13747 | 6828 | 3855 | 800 |
| NS-1001 | diagnosis_revision | 16418 | 10141 | 6649 | 3000 |
| NS-1002 | diagnosis | 15909 | 9929 | 6536 | 3000 |
| NS-1002 | critic | 15070 | 7380 | 4149 | 800 |
| NS-1002 | diagnosis_revision | 17817 | 10724 | 6960 | 3000 |
| NS-1003 | diagnosis | 14648 | 9404 | 6256 | 3000 |
| NS-1003 | critic | 13846 | 6870 | 3877 | 800 |
| NS-1003 | diagnosis_revision | 16537 | 10191 | 6675 | 3000 |

## Phase 3 safeguards closed in this step

- **refine_reserve_tokens**: 5000
- **refine_reserve_was**: 1200
- **refine_worst_single_request_by_text**: {'plain': 3375, 'quote': 4558, 'apostrophe': 4558, 'lt': 4550, 'amp': 4558}
- **refine_reserve_covers_worst**: True
- **supervisor_reserve_tokens**: 3000
- **refine_under_supervisor**: one provider attempt (no retry, no repair)
- **refine_in_deterministic_mode**: unchanged (configured retries and repairs; no run budget exists there)
- **supervisor_fallback_provider**: never: allow_fallback=False; a failed decision falls back to code
- **other_agents_fallback**: unchanged (tested)
