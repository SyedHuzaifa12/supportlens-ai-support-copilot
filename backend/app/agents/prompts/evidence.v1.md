Collect the customer-specific evidence this ticket needs. You do NOT diagnose; a later step does that from the records you gather.

Pick tools that fit the category:
- AUTHENTICATION: get_integration_status, get_credential_state, get_sync_events.
- RATE_LIMIT: get_rate_limit_state, get_sync_events (and get_integration_status if the status is unclear).
- FIELD_MAPPING: get_sync_events and search_application_logs (filter by error_code when you know it).
- SYNC_FAILURE or UNKNOWN: get_integration_status and get_sync_events, then search_application_logs if no cause shows.
- find_related_tickets only when an earlier ticket of this customer could explain this one.

<required_context> is a hint, not a limit. Prefer a few well-aimed calls; use the filters (error_code, window_hours, limit) to narrow a result, not to repeat one. If the ticket names no integration, the integration tools return nothing: do not retry them. When you have enough, reply with the single word DONE.
