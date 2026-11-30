/**
 * TEST-ONLY fixtures shaped exactly like responses observed from the local backend (see docs/14). They are
 * never imported by application code and never shown as live data.
 */
import type {
  AgenticTrace,
  AnalysisRunResponse,
  AnalysisRunSummary,
  ProposedActionView,
  TicketDetail,
  TicketSummary,
} from '../types/api';

export const T1 = '11111111-1111-4111-8111-111111111111';
export const T2 = '22222222-2222-4222-8222-222222222222';
export const T3 = '33333333-3333-4333-8333-333333333333';
export const RUN_OK = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
export const RUN_FAILED = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
export const RUN_NEW = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc';
export const ACTION_ID = 'dddddddd-dddd-4ddd-8ddd-dddddddddddd';

export const ticketSummaries: TicketSummary[] = [
  {
    id: T1,
    ticket_ref: 'NS-1001',
    subject: 'CRM contact sync stopped',
    customer_name: 'Acme Logistics',
    customer_ref: 'CUST-1001',
    integration_key: 'crm_sync',
    priority: 'urgent',
    status: 'open',
    created_at: '2026-11-17T11:30:00Z',
  },
  {
    id: T2,
    ticket_ref: 'NS-1004',
    subject: 'Contact data looks off',
    customer_name: 'Delta Freight Co',
    customer_ref: 'CUST-1004',
    integration_key: null,
    priority: 'normal',
    status: 'open',
    created_at: '2026-11-17T12:05:00Z',
  },
  {
    id: T3,
    ticket_ref: 'NS-0911',
    subject: 'OAuth consent screen asks for admin approval',
    customer_name: 'Acme Logistics',
    customer_ref: 'CUST-1001',
    integration_key: 'crm_sync',
    priority: 'low',
    status: 'resolved',
    created_at: '2026-09-02T09:30:00Z',
  },
];

export function ticketDetail(id = T1): TicketDetail {
  const s = ticketSummaries.find((t) => t.id === id) ?? ticketSummaries[0]!;
  return {
    id: s.id,
    ticket_ref: s.ticket_ref,
    subject: s.subject,
    message: 'Our CRM contact sync stopped yesterday.',
    integration_key: s.integration_key,
    priority: s.priority,
    status: s.status,
    created_at: s.created_at,
    customer: {
      id: '99999999-9999-4999-8999-999999999999',
      external_ref: s.customer_ref,
      name: s.customer_name,
      plan: 'Growth',
      product_version: '4.2',
      status: 'active',
    },
    connectors: [
      {
        integration_key: 'crm_sync',
        display_name: 'CRM Contact Sync',
        status: 'auth_expired',
        last_success_at: '2026-11-16T08:20:00Z',
        last_attempt_at: '2026-11-17T10:05:00Z',
      },
    ],
    recent_sync_events: [],
  };
}

export const runSummaries: AnalysisRunSummary[] = [
  {
    run_id: RUN_OK,
    ticket_id: T1,
    status: 'COMPLETED_AWAITING_REVIEW',
    issue_category: 'AUTHENTICATION',
    created_at: '2026-11-19T06:38:55Z',
    started_at: '2026-11-19T06:38:55Z',
    completed_at: '2026-11-19T06:40:38Z',
    error: null,
  },
  {
    run_id: RUN_FAILED,
    ticket_id: T1,
    status: 'FAILED_RETRYABLE',
    issue_category: 'UNKNOWN',
    created_at: '2026-11-19T06:20:47Z',
    started_at: '2026-11-19T06:20:47Z',
    completed_at: '2026-11-19T06:20:55Z',
    error: {
      code: 'LLM_PROVIDER_ERROR',
      message: 'The language model provider could not complete the request.',
      retryable: true,
    },
  },
];

export function pendingAction(overrides: Partial<ProposedActionView> = {}): ProposedActionView {
  return {
    action_id: ACTION_ID,
    run_id: RUN_OK,
    action_type: 'create_escalation',
    parameters: {
      ticket_id: T1,
      analysis_run_id: RUN_OK,
      reason: 'Customer needs a CRM admin to reauthorise.',
    },
    rationale: 'Re-consent requires the customer admin; escalate to Tier 2.',
    risk_level: 'low',
    approval_status: 'pending',
    requires_human_approval: true,
    verification: { disposition: 'VERIFIED' },
    created_at: '2026-11-19T06:40:38Z',
    decision: null,
    decided_by: null,
    decided_at: null,
    decision_reason: null,
    executed_at: null,
    execution_result: null,
    ...overrides,
  };
}

/** A completed deterministic run (no agentic trace), as the current backend returns it. */
export function completedRun(overrides: Partial<AnalysisRunResponse> = {}): AnalysisRunResponse {
  return {
    run_id: RUN_OK,
    ticket_id: T1,
    ticket_ref: 'NS-1001',
    status: 'COMPLETED_AWAITING_REVIEW',
    issue_category: 'AUTHENTICATION',
    created_at: '2026-11-19T06:38:55Z',
    started_at: '2026-11-19T06:38:55Z',
    completed_at: '2026-11-19T06:40:38Z',
    error: null,
    classification: {
      issue_category: 'AUTHENTICATION',
      integration_key: 'crm_sync',
      search_queries: ['auth_expired', 'invalid_grant'],
      required_context: ['connector_status'],
      ambiguity_flags: [],
    },
    context_summary: {
      customer_ref: 'CUST-1001',
      plan: 'Growth',
      product_version: '4.2',
      integration_key: 'crm_sync',
      connector_status: 'auth_expired',
      sync_events_found: 6,
      application_logs_found: 4,
      related_tickets_found: 1,
      release_events_found: 3,
      missing_data: [],
      cooldown_ends_at: null,
    },
    diagnosis: {
      status: 'DIAGNOSED',
      summary: 'The OAuth refresh token expired, so the connector is `auth_expired`.',
      hypotheses: [
        {
          title: 'OAuth refresh token expiry',
          explanation: 'The provider rejected the stored refresh token with invalid_grant.',
          confidence: 'HIGH',
          evidence_ids: ['connector:c1', 'kb:k1'],
          contrary_evidence_ids: [],
          assumptions: ['A CRM admin is available.'],
        },
      ],
      confirmed_facts: [
        { statement: 'The connector status is auth_expired.', evidence_ids: ['connector:c1'] },
      ],
      missing_evidence: [],
      recommended_follow_up_questions: [],
      overall_confidence: 'HIGH',
      confidence_rationale: 'Records and the runbook agree.',
    },
    customer_evidence: [
      {
        evidence_id: 'ticket:t1',
        evidence_type: 'TICKET',
        source_label: 'Support ticket NS-1001',
        excerpt: 'Our CRM contact sync stopped yesterday.',
        occurred_at: '2026-11-17T11:30:00Z',
        relevance_note: 'The customer’s own report.',
      },
      {
        evidence_id: 'connector:c1',
        evidence_type: 'CUSTOMER_RECORD',
        source_label: 'CRM Contact Sync connector (crm_sync)',
        excerpt: 'connector_status=auth_expired',
        occurred_at: '2026-11-17T10:05:00Z',
        relevance_note: 'Connector state.',
      },
    ],
    knowledge_citations: [
      {
        evidence_id: 'kb:k1',
        chunk_id: 'eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee',
        document_id: 'ffffffff-ffff-4fff-8fff-ffffffffffff',
        source_id: 'KB-RUNBOOK-AUTH-001',
        document_title: 'CRM Contact Sync - Authentication Failures',
        section_path: 'Symptoms',
        document_type: 'runbook',
        integration_key: 'crm_sync',
        product_version: null,
        final_rank: 1,
        score: 6.96,
        score_kind: 'cross_encoder',
        rerank_score: 6.96,
        rrf_score: 0.0328,
        dense_rank: 1,
        bm25_rank: 1,
        matched_queries: 4,
        excerpt: 'Connector status is auth_expired.',
      },
    ],
    resolution: {
      resolution_summary: 'A CRM administrator must disconnect and reconnect to re-consent.',
      troubleshooting_steps: ['Confirm the connector status.', 'Disconnect, then Connect.'],
      customer_reply_draft: 'Hello, a CRM administrator needs to reconnect the integration. Thanks.',
      escalation_required: false,
      escalation_reason: null,
      cited_evidence_ids: ['connector:c1', 'kb:k1'],
      proposed_action: null,
    },
    escalation: { required: false, reason: null },
    verification: {
      passed: true,
      checked_evidence_ids: 3,
      issues: [],
      disposition: 'VERIFIED',
      passed_checks: ['evidence_ids_in_registry'],
      warnings: [],
      checked_records: 1,
      checked_citations: 1,
      checks_version: 'v2',
      policy_adjustments: [],
    },
    retrieval: {
      queries_run: 5,
      retrieval_modes: ['hybrid'],
      reranker_modes: ['cross_encoder'],
      embedding_model: 'BAAI/bge-small-en-v1.5',
      embedding_revision: 'rev',
      reranker_model: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
      reranker_revision: 'rev',
      candidate_chunks: 70,
      final_chunks: 5,
      degraded: [],
      latency_ms: 879.4,
      filters: { as_of: '2026-11-17T14:00:00+00:00', integration_key: 'crm_sync', product_version: '4.2' },
    },
    diagnostics: {
      prompt_versions: { diagnosis: 'diagnosis.v2' },
      model_provider: 'groq',
      model_name: 'test-model',
      structured_output_mode: 'json_schema',
      fallback_provider: null,
      fallback_model: null,
      nodes: [
        { node: 'validate_and_classify', status: 'ok', duration_ms: 4605 },
        { node: 'fetch_customer_context', status: 'ok', duration_ms: 145 },
        { node: 'retrieve_knowledge', status: 'ok', duration_ms: 879 },
        { node: 'diagnose_issue', status: 'ok', duration_ms: 6544 },
        { node: 'draft_resolution', status: 'ok', duration_ms: 4086 },
        { node: 'verify_evidence_references', status: 'ok', duration_ms: 56 },
      ],
      llm: {
        calls: 3,
        input_tokens: 9350,
        output_tokens: 1145,
        total_latency_ms: 8031,
        repairs: 0,
        retries: 0,
        fallback_calls: 0,
        fallback_reasons: [],
        providers_used: ['groq'],
      },
      total_duration_ms: 16315,
    },
    errors: [],
    proposed_actions: [],
    tool_calls: [],
    fallback_used: false,
    ...overrides,
  };
}

export function failedRun(): AnalysisRunResponse {
  return {
    ...completedRun(),
    run_id: RUN_FAILED,
    status: 'FAILED_RETRYABLE',
    issue_category: 'UNKNOWN',
    error: {
      code: 'LLM_PROVIDER_ERROR',
      message: 'The language model provider could not complete the request.',
      retryable: true,
    },
    diagnosis: null,
    resolution: null,
    verification: null,
    customer_evidence: [],
    knowledge_citations: [],
    diagnostics: null,
    errors: [
      {
        code: 'LLM_PROVIDER_ERROR',
        node: 'validate_and_classify',
        message: 'provider error',
        retryable: true,
      },
    ],
  };
}

export const evidenceAgentTrace: AgenticTrace = {
  orchestration_mode: 'deterministic',
  orchestration_key: 'evidence-agent',
  tool_calls: [
    {
      call_id: 'call-0001',
      tool_name: 'get_integration_status',
      round_index: 1,
      status: 'SUCCEEDED',
      reason_code: null,
      duration_ms: 12,
      arguments_summary: { integration_key: 'crm_sync' },
      rejected_argument_names: [],
      clamped: false,
      result_count: 1,
      evidence_ids: ['connector:c1'],
      execution_mode: 'model_selected',
      round_input_tokens: 900,
      round_output_tokens: 40,
    },
    {
      call_id: 'call-0002',
      tool_name: 'get_sync_events',
      round_index: 1,
      status: 'BLOCKED',
      reason_code: 'FORBIDDEN_ARGUMENT',
      duration_ms: 0,
      arguments_summary: {},
      rejected_argument_names: ['tenant_id'],
      clamped: false,
      result_count: null,
      evidence_ids: [],
      execution_mode: 'model_selected',
    },
  ],
  evidence_agent: {
    mode_used: 'agent',
    tool_calling_mode: 'native_groq_function_calling',
    requests_used: 2,
    tool_calls_total: 2,
    model_selected_calls: 2,
    blocked_total: 1,
    skipped_total: 0,
    failed_total: 0,
    scope_override_attempts: 1,
    input_tokens: 1800,
    output_tokens: 80,
    latency_ms: 900,
    stop_reason: 'MODEL_DONE',
    domains: {},
    floor_backfilled: [],
    sufficiency: 'SUFFICIENT',
  },
  fallback_used: false,
  fallback_events: [],
  steps_taken: 0,
  run_tokens_used: 11000,
  run_token_budget: 0,
};
