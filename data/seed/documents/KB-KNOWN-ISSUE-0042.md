---
source_id: KB-KNOWN-ISSUE-0042
title: Known Issue 0042 - Retry scheduler can ignore Retry-After in 4.2.0
document_type: known_issue
visibility: global
integration_key: crm_sync
product_version: "4.2"
effective_from: "2026-11-12T00:00:00Z"
effective_to: null
status: active
---
# Known Issue 0042 - Retry scheduler can ignore Retry-After in 4.2.0

## Affected
CRM Contact Sync version 4.2.0, accounts that receive HTTP 429 responses.

## Description
After an HTTP 429, the 4.2.0 retry scheduler can schedule retries about 60 to 90 seconds apart even when the response carried a longer `Retry-After` (for example 900 seconds). The early retries are rejected with 429 again, which extends the rate-limit penalty and delays the next successful sync.

## How to recognise it
Sync events show several `http_429` failures minutes apart, each noting that the `Retry-After` interval was not honoured, and logs from the `retry_scheduler` component show retries scheduled before the interval elapsed.

## Workaround
Wait for the full `Retry-After` interval to pass without manual retries, and reduce the batch size to 100 contacts to lower request volume. A support-triggered retry after the cooldown is acceptable with approval.

## Status
Fix planned for 4.2.1. Not yet released.
