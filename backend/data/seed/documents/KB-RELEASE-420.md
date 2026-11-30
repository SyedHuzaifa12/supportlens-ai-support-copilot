---
source_id: KB-RELEASE-420
title: CRM Contact Sync 4.2.0 Release Notes
document_type: release_note
visibility: global
integration_key: crm_sync
product_version: "4.2"
effective_from: "2026-11-10T00:00:00Z"
effective_to: null
status: active
---
# CRM Contact Sync 4.2.0 Release Notes

Released 2026-11-10.

## Changes
- Default batch size lowered from 500 to 200 contacts.
- API request budgets raised: Growth 100 requests per minute, Enterprise 600 requests per minute, Starter 30 requests per minute.
- The retry scheduler was rewritten to use exponential backoff after an HTTP 429.
- Refresh tokens of connections that have been inactive now expire after 14 days (previously 30).

## Known issues
See KB-KNOWN-ISSUE-0042 (retry scheduler and `Retry-After`).
