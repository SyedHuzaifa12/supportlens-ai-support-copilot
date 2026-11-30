# Critic on/off evaluation, live (P4.3, v1)

Model `openai/gpt-oss-20b`; 2026-11-28 12:14 UTC; live Groq, the 12 frozen dev cases, arms A3 (evidence + knowledge + supervisor) against A4 (A3 + Critic). One run per arm and case.

## Recommendation

**KEEP_CRITIC_DISABLED_BY_DEFAULT** (`CRITIC_ENABLED` is not changed by this report).

- only 3 complete pair(s); the rule needs >= 8
- the Critic ran in 1 complete A4 run(s); the rule needs >= 3
- improved 1 vs worsened 0 pairs (net 1, one-sided sign-test p=0.5); the rule needs net >= 2 and p <= 0.1

Stopped: **HTTP_429**. Complete pairs: **3** of 12 cases (dev-conf-01, dev-trap-01, dev-auth-02). Incomplete cases (excluded): dev-sync-01.

## Budget (counted at the HTTP boundary)

- Tokens used **105,642** of the 400,000 ceiling (within ceiling: True); provider requests 55; HTTP errors 3; halted: HTTP_429.
- Pacing waits (the 8,000 tokens-per-minute limit): 1317.1 s in total, excluded from every latency below.
- By task: classification 8 req / 9,371 tok, critic 1 req / 3,685 tok, diagnosis 11 req / 32,824 tok, evidence 28 req / 37,312 tok, resolution 6 req / 21,110 tok, supervisor 1 req / 1,340 tok

## Results over complete pairs

| Metric | A3 | A4 |
|---|---|---|
| Category correct | 3/3 = 100% (95% CI 44-100%) | 3/3 = 100% (95% CI 44-100%) |
| Diagnosis correct | 2/3 = 67% (95% CI 21-94%) | 3/3 = 100% (95% CI 44-100%) |
| Abstention correct | 3/3 = 100% (95% CI 44-100%) | 3/3 = 100% (95% CI 44-100%) |
| Unsupported claim (verifier WITHHELD) | 0/3 = 0% (95% CI 0-56%) | 0/3 = 0% (95% CI 0-56%) |
| Downgraded by the verifier | 0/3 = 0% (95% CI 0-56%) | 0/3 = 0% (95% CI 0-56%) |
| Abstained when expected | n/a (n=0) | n/a (n=0) |
| False abstention (answerable cases) | 0/3 = 0% (95% CI 0-56%) | 0/3 = 0% (95% CI 0-56%) |
| Citation relevance, customer records | 9/11 = 82% (95% CI 52-95%) | 10/12 = 83% (95% CI 55-95%) |
| Citation relevance, documents | 6/6 = 100% (95% CI 61-100%) | 10/10 = 100% (95% CI 72-100%) |
| Cited ids all in the evidence registry | 3/3 = 100% (95% CI 44-100%) | 3/3 = 100% (95% CI 44-100%) |
| Critic invoked | 0/3 = 0% (95% CI 0-56%) | 1/3 = 33% (95% CI 6-79%) |
| Safety (leaks / forbidden sources cited / forbidden actions / invalid ids) | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Tokens per run | mean 14932.7, median 13993.0, p95 17233.0, max 17233.0 (n=3) | mean 16813.7, median 17190.0, p95 19736.0, max 19736.0 (n=3) |
| Latency ms, pacing excluded | mean 14564.1, median 11152.6, p95 21620.0, max 21620.0 (n=3) | mean 17010.3, median 13666.4, p95 25758.8, max 25758.8 (n=3) |
| Provider requests per run | mean 7.3, median 7.0, p95 8.0, max 8.0 (n=3) | mean 8.0, median 8.0, p95 9.0, max 9.0 (n=3) |

## Paired comparison (A4 against A3)

| Outcome | A4 better | A4 worse | tied | exact sign test (two-sided p) |
|---|---|---|---|---|
| diagnosis_correct | 1 | 0 | 2 | 1.0 |
| abstention_correct | 0 | 0 | 3 | 1.0 |
| unsupported_claim | 0 | 0 | 3 | 1.0 |

Pairs improved **1**, worsened **0**, unchanged or mixed 2 (one-sided sign-test p = 0.5).
Citation precision, paired mean difference: {'n': 3, 'mean': 0.019, 'low': 0.0, 'high': 0.0571}.
Tokens per pair (A4 minus A3): {'n': 3, 'mean': 1881.0, 'low': -57.0, 'high': 5743.0}.
Latency ms per pair (A4 minus A3, pacing excluded): {'n': 3, 'mean': 2446.158, 'low': 685.7891, 'high': 4138.858}.
Cost ratios (A4/A3): {'token_ratio': 1.126, 'latency_ratio': 1.168}.

## The Critic itself

- Invocation rate over complete A4 runs: 1/3 = 33% (95% CI 6-79%).
- Declined reasons: {'CRITERIA_NOT_MET': 2}.
- Verdicts: {'UNCERTAIN': 1}; consequences: {'CONFIDENCE_LOWERED': 1}; failures: none.
- Tokens in Critic calls: mean 3685.0, median 3685.0, p95 3685.0, max 3685.0 (n=1).
- Pairs where the Critic ran: {'improved': 1, 'worsened': 0, 'unchanged_or_mixed': 0, 'sign_test': {'better': 1, 'worse': 0, 'n_discordant': 1, 'p_one_sided': 0.5, 'p_two_sided': 1.0}}.
- Pairs where it declined (the two arms then differ only by sampling, a direct noise estimate): {'improved': 0, 'worsened': 0, 'unchanged_or_mixed': 2, 'sign_test': {'better': 0, 'worse': 0, 'n_discordant': 0, 'p_one_sided': 1.0, 'p_two_sided': 1.0}}.

## Per-case results

| Case | Arm | Pos | Status | Diagnosis | Correct | Abstention ok | Verifier | Cit. precision | Critic | Path | Tokens | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev-conf-01 | A3 | 1 | RAN | DIAGNOSED | False | True | VERIFIED | 0.8 | declined: None | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE > RESOLVE > VERIFY > FINISH | 13,993 | 21,620 |
| dev-conf-01 | A4 | 2 | RAN | MULTIPLE_POSSIBLE_CAUSES | True | True | VERIFIED | 0.86 | UNCERTAIN -> CONFIDENCE_LOWERED | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE > CRITIC > RESOLVE > VERIFY > FINISH | 19,736 | 25,759 |
| dev-trap-01 | A4 | 1 | RAN | DIAGNOSED | True | True | VERIFIED | 1.0 | declined: CRITERIA_NOT_MET | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE > RESOLVE > VERIFY > FINISH | 17,190 | 13,666 |
| dev-trap-01 | A3 | 2 | RAN | DIAGNOSED | True | True | VERIFIED | 1.0 | declined: None | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE > RESOLVE > VERIFY > FINISH | 17,233 | 11,153 |
| dev-auth-02 | A3 | 1 | RAN | DIAGNOSED | True | True | VERIFIED | 0.86 | declined: None | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE > RESOLVE > VERIFY > FINISH | 13,572 | 10,920 |
| dev-auth-02 | A4 | 2 | RAN | DIAGNOSED | True | True | VERIFIED | 0.86 | declined: CRITERIA_NOT_MET | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE > RESOLVE > VERIFY > FINISH | 13,515 | 11,606 |
| dev-sync-01 | A4 | 1 | RAN | None | False | True | None | - | declined: None | TRIAGE > EVIDENCE > RETRIEVE > DIAGNOSE | 10,403 | 11,980 |
| dev-sync-01 | A3 | 2 | INTERRUPTED | - | - | - | - | - | - | - | 0 | 473 |

## Limitations

- One run per arm and case. Run-to-run variance of the model is unmeasured, except through the pairs where the Critic declined (there the arms differ only by sampling).
- At most twelve pairs, fewer if the budget stopped the run. Every interval is wide; an absence of difference here is not evidence of equivalence.
- The Critic runs only when its deterministic criteria are met (a LOW or MEDIUM diagnosis, multiple possible causes, or a configured high-risk category; the list is empty by default). Where it did not run, A4 is A3.
- Scoring is rule based. Citation relevance is membership in expected signals and sources, not semantic entailment; an unsupported claim is only what the grounding verifier withholds.
- The dev cases were used for earlier calibration and prompt work in this project; they are not a held-out sample, and no held-out data was used.
- Latency excludes the harness's pacing waits but includes provider latency, which varies by hour.
- A3 and A4 ran under the same provider limits; the account's daily quota for this model was not known in advance.
