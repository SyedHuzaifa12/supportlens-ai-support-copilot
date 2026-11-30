# Evaluation governor audit after P4.3 (P5.2): TPM undercount and no-usage charging

Date: 2026-11-28. Mocked evidence only; no live call. Code: `app/evaluation/agentic/governor.py`.
Tests: `tests/unit/test_governor.py`, `test_governor_http.py`, `test_governor_tpm.py`.

## What happened in P4.3

The live Critic comparison stopped on an HTTP 429 on a **per-minute** limit ("Limit 8000, Used 7265,
Requested 1589") although the governor believed the request fitted. The run had used 105,642 of its
400,000-token ceiling, so the ceiling was never at risk; the per-minute pacing was.

## Defects found (by reading the code against the P4.3 evidence)

| | Defect | Effect |
|---|---|---|
| D1 | A response with **no usage block** was charged **0 tokens** to both the ceiling and the pacing window. This covers an HTTP 400 `json_validate_failed` (Groq generated and billed output but returns no usage), any 5xx, a 200 without usage, and a timeout (that one was charged the prompt only). P4.3 had two 400 `json_validate_failed` responses. | Real spend and the provider's minute were both **under-counted** by what those calls generated. |
| D2 | The pacing window held the **usage a finished request reported**, but a provider admits a request on its prompt **plus `max_completion_tokens`**. The admission test had **no safety margin** and could admit up to exactly 8,000. | The governor could send a request the provider would refuse. |
| D3 | Window entries expired exactly 60 s after settling, with no allowance for clock skew or time in flight. | Entries could be forgotten slightly before the provider forgot them. |

A correction to an earlier statement: after P4.3 I noted that the governor's token count equalled the
application's own count for every run, as a cross-check. That equality was real but weaker than I
presented it: **both counts were blind to failed generations**, so they could agree while both missed
the same tokens. It is not independent confirmation for runs that had a 400.

## What changed

1. **Charging.** A response without usage is charged its **worst case** (prompt at 2.4 characters/token
   plus the request's whole output cap), never zero. A request refused before generation (401, 403,
   404, 429) is not charged and does not fill the window.
2. **Reservation.** The pacing reservation of a request is `(prompt estimate + max_completion_tokens)`
   plus a 10% margin plus 150 tokens. The window keeps `max(reported usage, reservation)` per request.
3. **Window.** Entries stay a minute **plus 2 s**; the pre-run drain waits the same.
4. Unchanged: the 400,000-token ceiling logic, the halt on the first 429, the halt on 401/403/404.

## Proof (mocked)

- A model of a provider limiter (a sliding minute of *billed* tokens, admission on real prompt plus
  `max_tokens`, 12% of generations failing with hidden billing and no usage block, varying
  characters-per-token) is driven through the governor over 40 seeded request mixes of 54 requests:
  **0 provider refusals in 40 of 40 seeds**.
- The governor's token count is never below what that provider billed, and not more than 1.8 times it.
- **Negative control:** with the margin, the window margin and the no-usage charge removed (the
  P4.3 behaviour) the same model does refuse requests.
- Six single-rule mutants of the new logic are each caught by the new tests.

## Residual risk (stated, not hidden)

The limiter model encodes what Groq is **observed** to do in the P4.3 error text; it cannot be
checked against the real service offline. If Groq's accounting differs (for example it reserves more
for reasoning models) a live run could still be refused. The margin is a mitigation, not a proof.
A live re-run would need a fresh pre-registration (the governor's hash is part of the P4.3 one and has
changed), a `_v2` report name, and the same stop-on-first-429 rule.
