---
source_id: KB-RUNBOOK-RATELIMIT-002
title: CRM Contact Sync - Rate Limits and Backoff (version 4.2)
document_type: runbook
visibility: global
integration_key: crm_sync
product_version: "4.2"
effective_from: "2026-11-10T00:00:00Z"
effective_to: null
status: active
---
# CRM Contact Sync - Rate Limits and Backoff (version 4.2)

## Symptoms
- Connector status is `rate_limited`.
- Sync events show HTTP 429 (`http_429`) with a `Retry-After` value.
- Logs show repeated retries in quick succession, and contacts arrive late or are delayed.

## Request budgets (4.2)
| Plan | Requests per minute |
|---|---|
| Starter | 30 |
| Growth | 100 |
| Enterprise | 600 |

## Correct behaviour on HTTP 429
1. Honour the `Retry-After` header: do not send another request before it elapses.
2. If no `Retry-After` is present, use bounded exponential backoff: wait 60s, 120s, 240s, 480s, 900s (cap), with random jitter of up to 20 percent.
3. Make at most 5 retries per sync window, then stop and wait for the next scheduled sync.
4. Never retry in a tight loop; repeated rapid retries extend the rate-limit penalty.

## Resolution
- Wait until the cooldown (`Retry-After`) has passed. The connector resumes at the next scheduled sync.
- Reduce the batch size (default 200) or the sync frequency if the account regularly exceeds its request budget.
- A support-triggered sync retry is allowed only after the cooldown has elapsed and with approval; see KB-POLICY-ACTIONS-001.
- If retries ignore `Retry-After`, check KB-KNOWN-ISSUE-0042 first.
