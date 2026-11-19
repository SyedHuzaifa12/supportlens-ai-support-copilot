---
source_id: KB-POLICY-ACTIONS-001
title: Retry and Remediation Approval Policy
document_type: policy
visibility: global
integration_key: crm_sync
product_version: null
effective_from: "2026-01-01T00:00:00Z"
effective_to: null
status: active
---
# Retry and Remediation Approval Policy

## Approval
Any action that changes customer-visible state requires explicit approval by a support engineer before it runs. An action proposed by tooling is only a proposal until approved.

## Sync retries
A support-triggered sync retry may be scheduled only when all of the following hold:
1. The connector status is **not** `auth_expired`. A retry cannot repair an expired or revoked credential; the connector must be reauthorised first (see KB-RUNBOOK-AUTH-001).
2. For `rate_limited` connectors, the `Retry-After` cooldown has fully elapsed.
3. No other retry is already scheduled for the same connector.

## Escalations
Creating an escalation record requires a stated reason and the related ticket reference.

## Audit
Every approval, rejection and execution is recorded in the audit log with the actor, time and idempotency key. Repeating an approved request must not run the action twice.
