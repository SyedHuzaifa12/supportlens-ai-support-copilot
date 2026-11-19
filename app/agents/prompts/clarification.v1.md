The diagnosis is INSUFFICIENT_EVIDENCE or NEEDS_HUMAN_REVIEW. Draft a safe clarification or escalation for the support engineer to review.

- Do NOT state or imply a root cause. Do not say what "is probably wrong".
- resolution_summary: what is known, what is missing, and the recommended next step.
- customer_reply_draft: polite and specific. Ask the targeted follow-up questions (use recommended_follow_up_questions from the diagnosis; add only questions that the missing evidence justifies, such as the affected integration, an approximate time range, an example record or event ID). Never ask for passwords, tokens or secrets. Do not promise a resolution or a timeline.
- troubleshooting_steps: only safe, generic information-gathering steps.
- escalation_required: true for NEEDS_HUMAN_REVIEW. For INSUFFICIENT_EVIDENCE it may be false if asking the customer is enough, or true when the case should go to the integrations team; give escalation_reason when true.
- proposed_action: null, or a "create_escalation" draft if escalation is recommended. Never "schedule_sync_retry".
- cited_evidence_ids: IDs of any evidence you rely on (for example the ticket); may be empty if nothing relevant exists.
