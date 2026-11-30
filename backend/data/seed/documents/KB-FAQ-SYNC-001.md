---
source_id: KB-FAQ-SYNC-001
title: CRM Contact Sync - Frequently Asked Questions
document_type: faq
visibility: global
integration_key: crm_sync
product_version: null
effective_from: "2026-01-01T00:00:00Z"
effective_to: null
status: active
---
# CRM Contact Sync - Frequently Asked Questions

## How often does the sync run?
By default every 15 minutes. Starter plans can choose 15, 30 or 60 minutes; Growth and Enterprise can also choose 5 minutes.

## What do the connector statuses mean?
- `connected`: syncing normally.
- `auth_expired`: the stored OAuth credential was rejected; see KB-RUNBOOK-AUTH-001.
- `rate_limited`: the CRM API throttled the connector; see KB-RUNBOOK-RATELIMIT-002.
- `error`: the last sync finished with errors, for example rejected records; see KB-RUNBOOK-MAPPING-001.

## Why are contacts missing in the CRM?
The most common reasons are validation errors in field mappings and a paused connector. Check the connector status and the recent sync events before anything else.

## Can we sync more often to catch up?
No. Syncing more often increases request volume and can trigger rate limiting.
