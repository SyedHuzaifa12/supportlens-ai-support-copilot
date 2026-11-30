# agentic_p3_supervisor_mocked_v2

Generated 2026-11-28 09:03 UTC. **MOCKED provider (in-process HTTP mocks). NO live Groq request was made.** Live requests made: **0**.

## Policy (pure, enumerated)

- States enumerated: **7872**; matching the plan's table (8.2): **7872** (0 mismatches).
- With every optional worker off: **264 of 264** states have exactly one eligible worker (so zero routing calls).
- Eligible-set sizes over all non-failed states: {'1': 3860, '2': 76}.

| State | Eligible | Real choice |
|---|---|---|
| nothing | TRIAGE | no |
| classified | EVIDENCE | no |
| evidence | RETRIEVE | no |
| retrieval weak, knowledge on | DIAGNOSE, REFINE_RETRIEVAL | yes |
| retrieval weak, knowledge OFF | DIAGNOSE | no |
| retrieval fine, knowledge on | DIAGNOSE | no |
| refined already | DIAGNOSE | no |
| diagnosis, critic off | RESOLVE | no |
| diagnosis, critic on and criteria met | RESOLVE, CRITIC | yes |
| diagnosis, critic on, criteria not met | RESOLVE | no |
| critique CONTRADICTED, revision unused | DIAGNOSE_REVISE, RESOLVE | yes |
| critique UNCERTAIN, revision unused | DIAGNOSE_REVISE, RESOLVE | yes |
| critique SUPPORTED | RESOLVE | no |
| critique CONTRADICTED, revision used | RESOLVE | no |
| resolution, no verification | VERIFY | no |
| verification present | FINISH | no |

## Gate rejection codes

| Code | Reached by enumeration | Exercised by |
|---|---|---|
| MALFORMED | 4725 | test_malformed; node: proposal(None)/proposal(7); workflow: invalid reply |
| OFF_LIST | 3150 | test_off_list; node: FINALIZE/tenant_orbit |
| NOT_ELIGIBLE | 4154 | test_not_eligible; node: VERIFY/RESOLVE/CRITIC |
| REPEAT | 9601 | test_repeat; node: TRIAGE/EVIDENCE |
| OVER_BUDGET | 76 | test_over_budget (gate level; unreachable via the node by construction) |
| PREMATURE_FINISH | 1114 | test_premature_finish; node: FINISH |

All six reachable: **True**. Ineligible proposals accepted: **0**.

## Termination (every run explored, every proposal sequence)

| Knowledge | Critic (policy) | Budget | Complete runs | Max dispatches before FINISH | Bound (workers) |
|---|---|---|---|---|---|
| False | False | plan | 4 | 6 | 10 |
| False | False | 5k-tokens | 4 | 6 | 10 |
| False | False | 8-steps | 4 | 6 | 10 |
| False | True | plan | 14 | 8 | 10 |
| False | True | 5k-tokens | 4 | 6 | 10 |
| False | True | 8-steps | 14 | 8 | 10 |
| True | False | plan | 8 | 7 | 10 |
| True | False | 5k-tokens | 4 | 6 | 10 |
| True | False | 8-steps | 8 | 7 | 10 |
| True | True | plan | 28 | 9 | 10 |
| True | True | 5k-tokens | 4 | 6 | 10 |
| True | True | 8-steps | 28 | 9 | 10 |

## Seeded scenarios, default flags (supervisor vs deterministic)

| Scenario | Status | Diagnosis | Identical result | Provider calls (det/sup) | Routing calls | All steps forced | Verified |
|---|---|---|---|---|---|---|---|
| NS-1001 | COMPLETED_AWAITING_REVIEW | DIAGNOSED | True | 3/3 | 0 | True | True |
| NS-1002 | COMPLETED_AWAITING_REVIEW | DIAGNOSED | True | 3/3 | 0 | True | True |
| NS-1003 | COMPLETED_AWAITING_REVIEW | DIAGNOSED | True | 3/3 | 0 | True | True |
| NS-1004 | COMPLETED_NEEDS_ESCALATION | INSUFFICIENT_EVIDENCE | True | 3/3 | 0 | True | True |

## Genuine two-worker choice (knowledge agent on, weak first retrieval)

`Ends like deterministic` = same workers in the same order, same searches, same conclusions as deterministic mode with this configuration (the Knowledge Agent's refine step runs).

| Case | Provider enum | Supervisor requests | Accepted | Source | Rejection | Ends like deterministic | Assessment persisted | Fallback events |
|---|---|---|---|---|---|---|---|---|
| model chooses REFINE_RETRIEVAL | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | llm | None | True | ['W1_NO_RESULTS'] | none |
| model chooses DIAGNOSE | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | DIAGNOSE | llm | None | False | ['W1_NO_RESULTS', 'REFINE_DECLINED_BY_SUPERVISOR'] | none |
| provider error | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | policy_default | None | True | ['W1_NO_RESULTS'] | SUPERVISOR_LLM_FAILED:LLMProviderUnavailable |
| HTTP 429 (supervisor stopped at once) | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | policy_default | None | True | ['W1_NO_RESULTS'] | SUPERVISOR_LLM_FAILED:LLMProviderRateLimited, SUPERVISOR_LLM_DISABLED |
| not JSON | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | policy_default | MALFORMED | True | ['W1_NO_RESULTS'] | SUPERVISOR_LLM_FAILED:InvalidAgentOutput |
| worker outside this call's enum (VERIFY) | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | policy_default | MALFORMED | True | ['W1_NO_RESULTS'] | SUPERVISOR_LLM_FAILED:InvalidAgentOutput |
| worker outside the vocabulary (FINALIZE) | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | policy_default | MALFORMED | True | ['W1_NO_RESULTS'] | SUPERVISOR_LLM_FAILED:InvalidAgentOutput |
| forged authority fields (tenant_id, approve) | ['DIAGNOSE', 'REFINE_RETRIEVAL'] | 1 | REFINE_RETRIEVAL | policy_default | MALFORMED | True | ['W1_NO_RESULTS'] | SUPERVISOR_LLM_FAILED:InvalidAgentOutput |
| SUPERVISOR_MAX_DECISIONS=0 | None | 0 | REFINE_RETRIEVAL | policy_default | None | True | ['W1_NO_RESULTS'] | SUPERVISOR_SKIPPED:MAX_DECISIONS |

## Finalisation invariant (verification omitted by a broken worker)

| Mode | Status | Error | Proposed actions |
|---|---|---|---|
| deterministic | FAILED_FINAL | INTERNAL_ERROR | 0 |
| supervisor | FAILED_FINAL | INTERNAL_ERROR | 0 |

## Notes

- With every optional worker off each state has exactly one eligible worker, so supervisor mode makes zero routing calls and re-expresses the deterministic path (docs/09 8.2).
- The Critic (Phase 4) does not exist yet: the policy rows for it are implemented and tested, but the graph builder always passes critic_enabled=False.
- P3.6 (live evaluation) is deferred: with the approved defaults there is no genuine choice to exercise.
- v2 supersedes v1 (kept unchanged): the fallback default is now the deterministic next worker (the refine step), every supervisor decision is exactly one provider request, and the weak-retrieval assessment is persisted whichever worker is chosen.
