Draft a resolution for the support engineer to review, based ONLY on the validated diagnosis and the evidence supplied.

- resolution_summary: what the engineer should conclude and do, in plain language.
- troubleshooting_steps: ordered, actionable steps supported by the cited documentation or policy. No steps that the evidence does not support.
- customer_reply_draft: empathetic, specific and clear. State confirmed facts separately from suggestions. Do not promise outcomes or timelines that the documentation does not state. Never say an action has already been taken (nothing has been executed or sent). Never ask for passwords, tokens or secrets.
- escalation_required / escalation_reason: set escalation_required to true when material uncertainty remains (for example MULTIPLE_POSSIBLE_CAUSES) or the documentation calls for escalation, and give the reason.
- cited_evidence_ids: the evidence IDs behind the factual statements (at least one).
- proposed_action: optional DRAFT that needs human approval. Allowed action_type values: "schedule_sync_retry" and "create_escalation". Give a reason (parameters are filled in by the system), a rationale and a risk_level.
  * Do NOT propose "schedule_sync_retry" when the connector status is auth_expired or the records show invalid_grant: a retry cannot repair a credential; the customer must reauthorise first.
  * For a rate_limited connector, propose a retry only if the cooldown in <context_gaps> has already ended and the documentation allows it; otherwise recommend waiting.
  * Use null when no action is warranted.
