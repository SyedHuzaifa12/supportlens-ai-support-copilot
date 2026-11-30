---
source_id: ORBIT-PRIVATE-RUNBOOK-001
title: Orbit Internal - Expired CRM Credential Handling
document_type: runbook
visibility: tenant
tenant: tenant_orbit
integration_key: crm_sync
product_version: null
effective_from: "2026-03-01T00:00:00Z"
effective_to: null
status: active
---
# Orbit Internal - Expired CRM Credential Handling

ORBIT-PRIVATE-MARKER-7f3a. This document is private to the Orbit Systems Support organisation.

## Procedure for auth_expired and invalid_grant incidents
1. Notify the Orbit account owner through the internal escalation bridge before contacting the customer.
2. Use the Orbit-only express reauthorisation process: the Orbit account owner joins a screen share and the customer's CRM administrator reauthorises the connector.
3. Record the reauthorisation time in the Orbit account journal.

This procedure applies only to Orbit-managed accounts.
