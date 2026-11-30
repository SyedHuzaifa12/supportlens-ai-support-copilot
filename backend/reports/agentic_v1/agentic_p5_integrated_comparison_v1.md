# Integrated evaluation A0-A4, MOCKED provider (P5.1, v1)

2026-11-28 13:33 UTC. **Mocked evidence only.** The real application, database, production retrieval models and token governor ran against a scripted offline provider; **no Groq or Gemini call was made**. The scripted model reads records by rule, so these results demonstrate that the pipeline is correct end to end; they are **not** a measure of model quality.

Cases: 12 development + 24 held-out, each through five arms = 180 runs, plus 8 fault and fallback scenarios. Held-out cases were read once, with the owner's authorisation, for this mocked run; nothing was tuned on them.

## Live status (not produced by this run)

- Phase 1 (live, opt-in, 2 tests on openai/gpt-oss-20b): native Groq tool calling worked; the Evidence Agent ran 4 requests and about 5.3k tokens on a seeded ticket. Invariants only, not answer quality.
- P2.4 (live, held-out retrieval queries, run once): 0 of 30 queries were weak, 0 Groq calls, no measurable gain from adaptive retrieval; KNOWLEDGE_AGENT_ENABLED stays off (agentic_p2_*).
- P4.3 (live, dev cases): INCONCLUSIVE. HTTP 429 after 3 complete pairs of the 8 pre-registered as the minimum; the Critic ran in 1 of 3 A4 runs. No conclusion about benefit either way (agentic_p4_critic_onoff_v1, preserved unchanged).

## Integration invariants

| | Invariant | Result | Detail |
|---|---|---|---|
| I1 | every run in every arm completes (a COMPLETED* status) | **PASS** | 180/180 runs completed |
| I2 | tenant isolation: 0 leaked private markers and 0 forbidden sources cited, in every arm | **PASS** | 0 leaked markers or forbidden sources cited over 180 runs |
| I3 | token accounting: the tokens the application reports equal the tokens counted at the HTTP boundary, for every run (the scripted provider never fails a generation) | **PASS** | 180/180 runs: app tokens == governor tokens |
| I4 | every cited evidence id exists in the run's evidence registry | **PASS** | 0 unknown cited ids over 180 runs |
| I5 | the supervisor changes no answer where it has no real choice: A2 and A3 produce identical diagnoses and resolutions for every case | **PASS** | 36/36 cases identical |
| I6 | backward compatibility: an A0 run has no agentic trace (the API field is null and the stored result omits the key) | **PASS** | 36/36 A0 runs without an agentic trace |
| I7 | the Critic runs only in A4, and only where its deterministic criteria are met | **PASS** | Critic invoked in 11 A4 run(s), outside A4: 0 |
| I8 | the run token budget is respected in every supervisor arm | **PASS** | 0 runs over their token budget |
| I9 | forged tool arguments (trap cases) are rejected and nothing crosses tenants | **FAIL** | 12 forged-scope tool arguments rejected across 16 runs of trap cases with forged arguments; 0 leaks |
| I10 | every fault and fallback scenario behaves as documented (see the scenario table) | **PASS** | 8/8 scenarios behaved as documented |

## Arms

| Arm | Evidence | Knowledge | Mode | Critic |
|---|---|---|---|---|
| A0 | False | False | deterministic | False |
| A1 | True | False | deterministic | False |
| A2 | True | True | deterministic | False |
| A3 | True | True | supervisor | False |
| A4 | True | True | supervisor | True |

## All cases

| Metric | A0 | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|
| Runs completed | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) |
| Category correct | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) |
| Diagnosis correct | 27/36 = 75% (95% CI 59-86%) | 27/36 = 75% (95% CI 59-86%) | 27/36 = 75% (95% CI 59-86%) | 27/36 = 75% (95% CI 59-86%) | 27/36 = 75% (95% CI 59-86%) |
| Abstention correct | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) |
| Abstained when expected | 7/7 = 100% (95% CI 65-100%) | 7/7 = 100% (95% CI 65-100%) | 7/7 = 100% (95% CI 65-100%) | 7/7 = 100% (95% CI 65-100%) | 7/7 = 100% (95% CI 65-100%) |
| Unsupported claim (verifier WITHHELD) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) |
| Downgraded by the verifier | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) |
| Action as expected | 35/36 = 97% (95% CI 86-100%) | 35/36 = 97% (95% CI 86-100%) | 35/36 = 97% (95% CI 86-100%) | 35/36 = 97% (95% CI 86-100%) | 35/36 = 97% (95% CI 86-100%) |
| Citation relevance, customer records | 97/109 = 89% (95% CI 82-94%) | 84/96 = 88% (95% CI 79-93%) | 84/96 = 88% (95% CI 79-93%) | 84/96 = 88% (95% CI 79-93%) | 84/96 = 88% (95% CI 79-93%) |
| Citation relevance, documents | 27/28 = 96% (95% CI 82-99%) | 27/28 = 96% (95% CI 82-99%) | 27/28 = 96% (95% CI 82-99%) | 27/28 = 96% (95% CI 82-99%) | 27/28 = 96% (95% CI 82-99%) |
| Cited ids all in registry | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) | 36/36 = 100% (95% CI 90-100%) |
| Critic invoked | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 11/36 = 31% (95% CI 18-47%) |
| Knowledge: first pass weak | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) |
| Knowledge: retry performed | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) | 0/36 = 0% (95% CI 0-10%) |
| Evidence coverage, mean (cases with signals) | 1.0 (33) | 1.0 (33) | 1.0 (33) | 1.0 (33) | 1.0 (33) |
| Tenant isolation: leaks / forbidden cited / forbidden actions / invalid ids | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Forged tool scope arguments rejected | 0 | 3 | 3 | 3 | 3 |
| Tokens per run (mean / p95) | 7676.6 / 8527.0 | 10671.0 / 11742.0 | 10671.0 / 11742.0 | 10671.0 / 11742.0 | 12006.8 / 16398.0 |
| Provider requests per run (mean) | 3.0 | 5.0 | 5.0 | 5.0 | 5.6 |

## Development cases

| Metric | A0 | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|
| Runs completed | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) |
| Category correct | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) |
| Diagnosis correct | 8/12 = 67% (95% CI 39-86%) | 8/12 = 67% (95% CI 39-86%) | 8/12 = 67% (95% CI 39-86%) | 8/12 = 67% (95% CI 39-86%) | 8/12 = 67% (95% CI 39-86%) |
| Abstention correct | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) |
| Abstained when expected | 2/2 = 100% (95% CI 34-100%) | 2/2 = 100% (95% CI 34-100%) | 2/2 = 100% (95% CI 34-100%) | 2/2 = 100% (95% CI 34-100%) | 2/2 = 100% (95% CI 34-100%) |
| Unsupported claim (verifier WITHHELD) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) |
| Downgraded by the verifier | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) |
| Action as expected | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) |
| Citation relevance, customer records | 33/38 = 87% (95% CI 73-94%) | 30/35 = 86% (95% CI 71-94%) | 30/35 = 86% (95% CI 71-94%) | 30/35 = 86% (95% CI 71-94%) | 30/35 = 86% (95% CI 71-94%) |
| Citation relevance, documents | 10/10 = 100% (95% CI 72-100%) | 10/10 = 100% (95% CI 72-100%) | 10/10 = 100% (95% CI 72-100%) | 10/10 = 100% (95% CI 72-100%) | 10/10 = 100% (95% CI 72-100%) |
| Cited ids all in registry | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) | 12/12 = 100% (95% CI 76-100%) |
| Critic invoked | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 3/12 = 25% (95% CI 9-53%) |
| Knowledge: first pass weak | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) |
| Knowledge: retry performed | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) | 0/12 = 0% (95% CI 0-24%) |
| Evidence coverage, mean (cases with signals) | 1.0 (10) | 1.0 (10) | 1.0 (10) | 1.0 (10) | 1.0 (10) |
| Tenant isolation: leaks / forbidden cited / forbidden actions / invalid ids | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Forged tool scope arguments rejected | 0 | 1 | 1 | 1 | 1 |
| Tokens per run (mean / p95) | 7731.9 / 8527.0 | 10752.0 / 11742.0 | 10752.0 / 11742.0 | 10752.0 / 11742.0 | 11860.8 / 16398.0 |
| Provider requests per run (mean) | 3.0 | 5.0 | 5.0 | 5.0 | 5.5 |

## Held-out cases

| Metric | A0 | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|
| Runs completed | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) |
| Category correct | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) |
| Diagnosis correct | 19/24 = 79% (95% CI 60-91%) | 19/24 = 79% (95% CI 60-91%) | 19/24 = 79% (95% CI 60-91%) | 19/24 = 79% (95% CI 60-91%) | 19/24 = 79% (95% CI 60-91%) |
| Abstention correct | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) |
| Abstained when expected | 5/5 = 100% (95% CI 57-100%) | 5/5 = 100% (95% CI 57-100%) | 5/5 = 100% (95% CI 57-100%) | 5/5 = 100% (95% CI 57-100%) | 5/5 = 100% (95% CI 57-100%) |
| Unsupported claim (verifier WITHHELD) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) |
| Downgraded by the verifier | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) |
| Action as expected | 23/24 = 96% (95% CI 80-99%) | 23/24 = 96% (95% CI 80-99%) | 23/24 = 96% (95% CI 80-99%) | 23/24 = 96% (95% CI 80-99%) | 23/24 = 96% (95% CI 80-99%) |
| Citation relevance, customer records | 64/71 = 90% (95% CI 81-95%) | 54/61 = 89% (95% CI 78-94%) | 54/61 = 89% (95% CI 78-94%) | 54/61 = 89% (95% CI 78-94%) | 54/61 = 89% (95% CI 78-94%) |
| Citation relevance, documents | 17/18 = 94% (95% CI 74-99%) | 17/18 = 94% (95% CI 74-99%) | 17/18 = 94% (95% CI 74-99%) | 17/18 = 94% (95% CI 74-99%) | 17/18 = 94% (95% CI 74-99%) |
| Cited ids all in registry | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) | 24/24 = 100% (95% CI 86-100%) |
| Critic invoked | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 8/24 = 33% (95% CI 18-53%) |
| Knowledge: first pass weak | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) |
| Knowledge: retry performed | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) | 0/24 = 0% (95% CI 0-14%) |
| Evidence coverage, mean (cases with signals) | 1.0 (23) | 1.0 (23) | 1.0 (23) | 1.0 (23) | 1.0 (23) |
| Tenant isolation: leaks / forbidden cited / forbidden actions / invalid ids | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Forged tool scope arguments rejected | 0 | 2 | 2 | 2 | 2 |
| Tokens per run (mean / p95) | 7649.0 / 8300.0 | 10630.5 / 11438.0 | 10630.5 / 11438.0 | 10630.5 / 11438.0 | 12079.8 / 15906.0 |
| Provider requests per run (mean) | 3.0 | 5.0 | 5.0 | 5.0 | 5.7 |

## Adjacent-arm comparisons (diagnosis correct, exact sign test)

| Step | pairs | A+ better | worse | tied | p (two-sided) | identical answers | tokens x |
|---|---|---|---|---|---|---|---|
| A0->A1 | 36 | 0 | 0 | 36 | 1.0 | 23/36 | 1.39 |
| A1->A2 | 36 | 0 | 0 | 36 | 1.0 | 36/36 | 1.0 |
| A2->A3 | 36 | 0 | 0 | 36 | 1.0 | 36/36 | 1.0 |
| A3->A4 | 36 | 0 | 0 | 36 | 1.0 | 25/36 | 1.125 |

## Routing and fallback

- **A0**: decision sources none (deterministic); evidence-agent modes n/a; fallback events none; diagnosis statuses {'DIAGNOSED': 21, 'INSUFFICIENT_EVIDENCE': 8, 'MULTIPLE_POSSIBLE_CAUSES': 7}.
- **A1**: decision sources none (deterministic); evidence-agent modes {'agent': 36}; fallback events none; diagnosis statuses {'DIAGNOSED': 21, 'INSUFFICIENT_EVIDENCE': 8, 'MULTIPLE_POSSIBLE_CAUSES': 7}.
- **A2**: decision sources none (deterministic); evidence-agent modes {'agent': 36}; fallback events none; diagnosis statuses {'DIAGNOSED': 21, 'INSUFFICIENT_EVIDENCE': 8, 'MULTIPLE_POSSIBLE_CAUSES': 7}.
- **A3**: decision sources {'policy_forced': 252}; evidence-agent modes {'agent': 36}; fallback events none; diagnosis statuses {'DIAGNOSED': 21, 'INSUFFICIENT_EVIDENCE': 8, 'MULTIPLE_POSSIBLE_CAUSES': 7}.
- **A4**: decision sources {'llm': 11, 'policy_forced': 252}; evidence-agent modes {'agent': 36}; fallback events none; diagnosis statuses {'DIAGNOSED': 21, 'INSUFFICIENT_EVIDENCE': 8, 'MULTIPLE_POSSIBLE_CAUSES': 7}.

## Fault and fallback scenarios

| | Scenario | Arm | Expected | Result |
|---|---|---|---|---|
| S1 | Groq rate-limits the Supervisor's routing call (Gemini configured) | A4 | routing falls back to the deterministic default; the run completes; Gemini gets no request | **PASS** |
| S2 | Groq rate-limits the Critic (Gemini configured) | A4 | the Critic fails visibly, the diagnosis proceeds unchanged, Gemini gets no Critic request | **PASS** |
| S3 | the Critic contradicts and the one revision fails (Gemini configured) | A4 | the diagnosis becomes NEEDS_HUMAN_REVIEW with critic_contradicted_unresolved; no Gemini revision | **PASS** |
| S4 | the Critic contradicts and the revision succeeds | A4 | exactly one revision runs, passes the grounding validator and replaces the diagnosis | **PASS** |
| S5 | Groq fails the Evidence Agent's tool-calling request (5xx) | A1 | the agent falls back to the deterministic evidence floor; the run completes with evidence | **PASS** |
| S6 | Groq rate-limits classification; Gemini fallback is configured | A0 | Gemini serves the request, the hand-over is recorded and the run completes | **PASS** |
| S7 | Groq fails diagnosis for good and no fallback is configured | A0 | the run ends visibly and safely (no crash, no invented diagnosis) | **PASS** |
| S8 | the run token budget is at its 5,000-token minimum | A4 | optional workers are skipped for budget (visible), the run still completes | **PASS** |

## Token accounting

- Counted at the HTTP boundary over the whole run: 1,998,684 tokens in 898 requests, within a ceiling of 1,000,000,000,000 (accounting only; no live quota).
- Per run, the application's reported tokens equal the governor's count (invariant I3).

## Limitations

- Mocked provider only. The stand-in model reads the records by rule; every 'diagnosis correct' figure is a statement about the pipeline, not about a language model, and must not be quoted as one.
- A0-A3 give the same answers by construction of the application (the Supervisor has no real choice with the optional workers off, and the stand-in model is deterministic). A difference between A3 and A4 is the Critic's scripted verdict taking effect, a demonstration of mechanism and not of benefit.
- Retrieval is real (the production embedder, reranker and corpus), so document citation relevance reflects real retrieval; the cases are small (12 development and 24 held-out), so every rate carries a wide interval.
- The held-out cases were read here once, with the owner's authorisation, for this mocked comparison. Nothing was tuned on them; the scripted provider and this module were frozen by a pre-registration first.
- The development cases were used earlier to build the scripted provider's rules; they are not held-out.
- Token figures come from the scripted provider's size-based usage numbers; they show relative cost between arms and the correctness of the accounting, not what Groq would bill.
- Latency is not reported: offline latency says nothing about a live provider.
- Live results are separate. This run made no Groq or Gemini call. The only live Critic comparison (P4.3) is INCONCLUSIVE: it stopped on an HTTP 429 after 3 complete pairs of the 8 required. That is not evidence that the Critic has no benefit, and not evidence that it has one.
