---
source_id: KB-RUNBOOK-RATELIMIT-001
title: CRM Contact Sync - Rate Limits and Backoff (version 4.1)
document_type: runbook
visibility: global
integration_key: crm_sync
product_version: "4.1"
effective_from: "2026-04-01T00:00:00Z"
effective_to: "2026-11-10T00:00:00Z"
status: superseded
---
# CRM Contact Sync - Rate Limits and Backoff (version 4.1)

This revision applies to connector version 4.1 and was superseded by KB-RUNBOOK-RATELIMIT-002 on 2026-11-10.

## Request budgets (4.1)
| Plan | Requests per minute |
|---|---|
| Starter | 20 |
| Growth | 60 |
| Enterprise | 300 |

## Behaviour on HTTP 429
The 4.1 connector retries immediately up to 10 times and does not wait for the `Retry-After` header. If all retries fail, the sync is marked failed and runs again at the next interval.

## Guidance (4.1)
Ask the customer to reduce the batch size to 250 contacts or fewer. Do not apply this guidance to version 4.2 or later; the retry behaviour and budgets changed.
