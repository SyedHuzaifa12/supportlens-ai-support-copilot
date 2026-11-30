---
source_id: KB-RUNBOOK-MAPPING-001
title: CRM Contact Sync - Field Mapping and Supported Field Types
document_type: runbook
visibility: global
integration_key: crm_sync
product_version: null
effective_from: "2026-01-01T00:00:00Z"
effective_to: null
status: active
---
# CRM Contact Sync - Field Mapping and Supported Field Types

## How mapping works
Each source field is mapped to a CRM property. The connector validates every record against the CRM property type before writing it. A record that fails validation is skipped and counted as rejected; the rest of the batch still syncs. The connector status shows `error` while rejected records remain.

## Supported type conversions
| Source type | CRM type | Requirement |
|---|---|---|
| string | string | none |
| number | number | numeric value, no currency symbols |
| boolean | boolean | true or false |
| string | date | **ISO-8601 only** (`YYYY-MM-DD`); formats such as `31/12/2026` are rejected |
| string | enum | value must match an allowed CRM option exactly |

Locale-specific date formats are never converted automatically.

## Symptoms of a mapping mismatch
- Error code `field_validation_failed` on sync events.
- Logs name the property and the offending value, for example property `renewal_date` with value `31/12/2026`.
- A small share of contacts is missing in the CRM while most sync normally.

## Resolution
1. Identify the affected property from the validation error in the sync event or log.
2. Either change the source data to the required format (for dates, ISO-8601) or change the mapping so the types are compatible.
3. After correcting the mapping or data, the rejected records sync at the next scheduled run.
4. If the format cannot be changed on the customer side, escalate with the property name, the sample values and the rejected record count.
