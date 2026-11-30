---
source_id: KB-RUNBOOK-AUTH-001
title: CRM Contact Sync - Authentication Failures and OAuth Reauthorisation
document_type: runbook
visibility: global
integration_key: crm_sync
product_version: null
effective_from: "2026-01-01T00:00:00Z"
effective_to: null
status: active
---
# CRM Contact Sync - Authentication Failures and OAuth Reauthorisation

## Symptoms
- Connector status is `auth_expired`.
- Sync events or logs show the error code `invalid_grant` (the CRM provider rejected the stored refresh token).
- Syncing stopped at a specific time and every later attempt fails with the same error.

## Cause
The connector authenticates with an OAuth refresh token. If that token expires, is revoked by a CRM administrator, or the authorising CRM user is removed, the provider answers `invalid_grant` and the connector cannot obtain a new access token.

## Resolution
1. Confirm the evidence: connector status `auth_expired` and `invalid_grant` in recent sync events.
2. The connector must be **reauthorised with a fresh OAuth consent** by a CRM administrator: Settings > Integrations > CRM Contact Sync > **Disconnect**, then **Connect** and approve the consent screen again.
3. The **Retry connection** button does not help: it reuses the stored (revoked) refresh token and fails with `invalid_grant` again.
4. After reauthorisation the status returns to `connected` and the next scheduled sync runs automatically.

## Do not
- Do not schedule or trigger sync retries while the status is `auth_expired`. A retry cannot repair a credential and only adds failed attempts.
- Never ask the customer to send passwords, tokens or secrets in a ticket.

## Escalation
If a CRM administrator reauthorises and the status stays `auth_expired`, escalate to the integrations team with the event IDs of the failed attempts.
