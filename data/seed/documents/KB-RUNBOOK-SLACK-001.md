---
source_id: KB-RUNBOOK-SLACK-001
title: Slack Notifications - Token Expiry and Delivery Failures
document_type: runbook
visibility: global
integration_key: slack_notify
product_version: null
effective_from: "2026-01-01T00:00:00Z"
effective_to: null
status: active
---
# Slack Notifications - Token Expiry and Delivery Failures

This runbook covers the Slack notification integration only. It does not apply to CRM Contact Sync.

## Symptoms
- Alert messages stop arriving in the configured Slack channel.
- The integration status shows `token_revoked` or `invalid_auth`.

## Cause
The Slack bot token was revoked, the app was removed from the workspace, or the channel was archived.

## Resolution
1. Open Settings > Integrations > Slack Notifications and choose **Reauthorise**.
2. Approve the Slack permissions again and select the channel.
3. Send a test notification. If it fails, check that the channel still exists and the bot has been invited to it.

Delivery is retried up to 3 times with a 30 second delay. Messages are not queued beyond that.
