---
source_id: KB-RUNBOOK-SETUP-001
title: CRM Contact Sync - Setup and Initial Sync
document_type: runbook
visibility: global
integration_key: crm_sync
product_version: null
effective_from: "2026-01-01T00:00:00Z"
effective_to: null
status: active
---
# CRM Contact Sync - Setup and Initial Sync

## Prerequisites
- The customer's CRM user who authorises the connector must be a CRM administrator.
- The workspace plan must include CRM Contact Sync (Starter, Growth and Enterprise all do).
- The connector requests two OAuth scopes: `contacts.read` and `contacts.write`.

## Connecting
1. Open Settings > Integrations > CRM Contact Sync and choose **Connect**.
2. Sign in to the CRM and approve the consent screen. Approval grants the connector an access token and a refresh token.
3. Choose the sync direction (one-way to CRM or bidirectional) and the sync interval.

## Initial sync
The first sync imports all contacts in batches. Large accounts can take several hours; the status shows `connected` while it runs. A connector that has never completed a sync has no "last successful sync" timestamp, which is normal during the first run.

## Related documents
Authentication failures: KB-RUNBOOK-AUTH-001. Field mapping: KB-RUNBOOK-MAPPING-001.
