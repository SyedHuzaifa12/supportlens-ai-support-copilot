/**
 * API types mirrored from the FastAPI/Pydantic schemas (backend/app/schemas/*.py). See
 * docs/14_FRONTEND_INTEGRATION_CONTRACT.md. Field names and enums match the backend exactly; fields the
 * running backend may omit (older images, optional traces) are typed optional.
 */

export type Uuid = string;
export type IsoDateTime = string;

// ---------------------------------------------------------------- errors (schemas/common.py)
export interface ErrorBody {
  code: string;
  message: string;
  request_id?: string | null;
  details?: { loc: (string | number)[]; msg: string }[] | null;
}
export interface ErrorResponse {
  error: ErrorBody;
}

// ---------------------------------------------------------------- health (schemas/health.py)
export interface HealthResponse {
  status: 'ok';
  service: string;
}
export interface ReadinessCheck {
  name: string;
  status: 'ok' | 'failed' | 'skipped';
  detail?: string | null;
}
export interface ReadinessResponse {
  status: 'ready' | 'not_ready';
  service: string;
  checks: ReadinessCheck[];
}

// ---------------------------------------------------------------- tickets (schemas/tickets.py, core/enums.py)
export const TICKET_STATUSES = ['open', 'in_progress', 'resolved', 'escalated'] as const;
export type TicketStatus = (typeof TICKET_STATUSES)[number];
export const TICKET_PRIORITIES = ['urgent', 'high', 'normal', 'low'] as const;
export type TicketPriority = (typeof TICKET_PRIORITIES)[number];
export type CustomerStatus = 'active' | 'trial' | 'suspended' | 'churned';
export type IntegrationStatus = 'connected' | 'auth_expired' | 'rate_limited' | 'error';
export type SyncOutcome = 'success' | 'failure' | 'pending';

export interface TicketSummary {
  id: Uuid;
  ticket_ref: string;
  subject: string;
  customer_name: string;
  customer_ref: string;
  integration_key: string | null;
  priority: TicketPriority;
  status: TicketStatus;
  created_at: IsoDateTime;
}
export interface TicketList {
  items: TicketSummary[];
  limit: number;
  offset: number;
}
export interface CustomerSummary {
  id: Uuid;
  external_ref: string;
  name: string;
  plan: string;
  product_version: string | null;
  status: CustomerStatus;
}
export interface ConnectorSummary {
  integration_key: string;
  display_name: string;
  status: IntegrationStatus;
  last_success_at: IsoDateTime | null;
  last_attempt_at: IsoDateTime | null;
}
export interface SyncEventSummary {
  id: Uuid;
  event_type: string;
  outcome: SyncOutcome;
  error_code: string | null;
  message: string | null;
  occurred_at: IsoDateTime;
}
export interface TicketDetail {
  id: Uuid;
  ticket_ref: string;
  subject: string;
  message: string;
  integration_key: string | null;
  priority: TicketPriority;
  status: TicketStatus;
  created_at: IsoDateTime;
  customer: CustomerSummary;
  connectors: ConnectorSummary[];
  recent_sync_events: SyncEventSummary[];
  /** seed | manual | csv | zendesk (Phase 5; absent on older backends). */
  source?: string;
}

// ---------------------------------------------------------------- runs (schemas/analysis.py)
export const RUN_STATUSES = [
  'QUEUED',
  'RUNNING',
  'COMPLETED_AWAITING_REVIEW',
  'COMPLETED_NEEDS_ESCALATION',
  'FAILED_RETRYABLE',
  'FAILED_FINAL',
] as const;
/** Kept as `string` on the wire (the backend types it `str`); known values are in RUN_STATUSES. */
export type RunStatus = string;

export type IssueCategory = 'AUTHENTICATION' | 'RATE_LIMIT' | 'FIELD_MAPPING' | 'SYNC_FAILURE' | 'UNKNOWN';
export type Confidence = 'LOW' | 'MEDIUM' | 'HIGH';
export type DiagnosisStatus =
  | 'DIAGNOSED'
  | 'MULTIPLE_POSSIBLE_CAUSES'
  | 'INSUFFICIENT_EVIDENCE'
  | 'NEEDS_HUMAN_REVIEW';
export type EvidenceType =
  | 'CUSTOMER_RECORD'
  | 'SYNC_EVENT'
  | 'APP_LOG'
  | 'TICKET'
  | 'KNOWLEDGE_CHUNK'
  | 'RELEASE_EVENT';

export interface RunError {
  code: string;
  message: string;
  retryable: boolean;
}
export interface AnalyseRequest {
  force_refresh?: boolean;
}
export interface AnalyseResponse {
  run_id: Uuid;
  ticket_id: Uuid;
  status: RunStatus;
  reused: boolean;
  error: RunError | null;
  /** Customer workspaces: the run was queued for the worker (HTTP 202). */
  job_id?: Uuid | null;
  queued?: boolean;
}
export interface AnalysisRunSummary {
  run_id: Uuid;
  ticket_id: Uuid;
  status: RunStatus;
  issue_category: string | null;
  created_at: IsoDateTime;
  started_at: IsoDateTime | null;
  completed_at: IsoDateTime | null;
  error: RunError | null;
}
export interface TicketRunsResponse {
  ticket_id: Uuid;
  limit: number;
  runs: AnalysisRunSummary[];
}

export interface TicketClassification {
  issue_category: IssueCategory;
  integration_key?: string | null;
  search_queries: string[];
  required_context: string[];
  ambiguity_flags: string[];
}
export interface EvidenceReference {
  evidence_id: string;
  evidence_type: EvidenceType;
  source_label: string;
  excerpt: string;
  occurred_at?: IsoDateTime | null;
  relevance_note: string;
}
export interface RootCauseHypothesis {
  title: string;
  explanation: string;
  confidence: Confidence;
  evidence_ids: string[];
  contrary_evidence_ids: string[];
  assumptions: string[];
}
export interface ConfirmedFact {
  statement: string;
  evidence_ids: string[];
}
export interface DiagnosisResult {
  status: DiagnosisStatus;
  summary: string;
  hypotheses: RootCauseHypothesis[];
  confirmed_facts: ConfirmedFact[];
  missing_evidence: string[];
  recommended_follow_up_questions: string[];
  overall_confidence: Confidence;
  confidence_rationale: string;
}
export interface ProposedActionDraft {
  action_type: 'schedule_sync_retry' | 'create_escalation';
  parameters: Record<string, unknown>;
  rationale: string;
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH';
  requires_human_approval: true;
}
export interface ResolutionDraft {
  resolution_summary: string;
  troubleshooting_steps: string[];
  customer_reply_draft: string;
  escalation_required: boolean;
  escalation_reason?: string | null;
  cited_evidence_ids: string[];
  proposed_action?: ProposedActionDraft | null;
}
export interface KnowledgeCitation {
  evidence_id: string;
  chunk_id: Uuid;
  document_id: Uuid;
  source_id: string;
  document_title: string;
  section_path?: string | null;
  document_type: string;
  integration_key?: string | null;
  product_version?: string | null;
  final_rank: number;
  score: number;
  score_kind: 'cross_encoder' | 'rrf';
  rerank_score?: number | null;
  rrf_score?: number | null;
  dense_rank?: number | null;
  bm25_rank?: number | null;
  matched_queries: number;
  excerpt: string;
}
export interface VerificationIssue {
  code: string;
  message: string;
  evidence_id?: string | null;
}
export type VerificationDisposition = 'VERIFIED' | 'DOWNGRADED' | 'WITHHELD';
export interface VerificationResult {
  passed: boolean;
  checked_evidence_ids: number;
  issues: VerificationIssue[];
  disposition?: VerificationDisposition | null;
  passed_checks: string[];
  warnings: string[];
  checked_records: number;
  checked_citations: number;
  checks_version?: string | null;
  policy_adjustments: string[];
}
export interface EscalationStatus {
  required: boolean;
  reason?: string | null;
}
export interface WorkflowError {
  code: string;
  node: string;
  message: string;
  retryable: boolean;
}
export interface NodeTiming {
  node: string;
  status: 'ok' | 'degraded' | 'failed' | 'skipped';
  duration_ms: number;
}
export interface LLMUsage {
  calls: number;
  input_tokens: number;
  output_tokens: number;
  total_latency_ms: number;
  repairs: number;
  retries: number;
  fallback_calls?: number;
  fallback_reasons?: string[];
  providers_used?: string[];
}
export interface RunDiagnostics {
  prompt_versions: Record<string, string>;
  model_provider: string;
  model_name?: string | null;
  structured_output_mode?: string | null;
  fallback_provider?: string | null;
  fallback_model?: string | null;
  nodes: NodeTiming[];
  llm: LLMUsage;
  total_duration_ms: number;
}
export interface RetrievalSummary {
  queries_run: number;
  retrieval_modes: string[];
  reranker_modes: string[];
  embedding_model?: string | null;
  embedding_revision?: string | null;
  reranker_model?: string | null;
  reranker_revision?: string | null;
  candidate_chunks: number;
  final_chunks: number;
  degraded: string[];
  latency_ms: number;
  filters: Record<string, string | null>;
}
export interface ContextSummary {
  customer_ref?: string | null;
  plan?: string | null;
  product_version?: string | null;
  integration_key?: string | null;
  connector_status?: string | null;
  sync_events_found: number;
  application_logs_found: number;
  related_tickets_found: number;
  release_events_found: number;
  missing_data: string[];
  cooldown_ends_at?: IsoDateTime | null;
}

// ---------------------------------------------------------------- agentic trace (schemas/agentic.py)
export type ToolStatus = 'SUCCEEDED' | 'BLOCKED' | 'FAILED' | 'SKIPPED';
export interface ToolCallTrace {
  call_id: string;
  tool_name: string;
  round_index: number;
  status: ToolStatus;
  reason_code?: string | null;
  duration_ms: number;
  arguments_summary: Record<string, string | number | boolean | null>;
  rejected_argument_names: string[];
  clamped: boolean;
  result_count?: number | null;
  evidence_ids: string[];
  execution_mode: 'model_selected' | 'deterministic_floor' | 'deterministic_fallback';
  round_input_tokens?: number | null;
  round_output_tokens?: number | null;
}
export interface EvidenceAgentSummary {
  mode_used: 'agent' | 'fallback' | 'disabled';
  tool_calling_mode: string;
  requests_used: number;
  tool_calls_total: number;
  model_selected_calls: number;
  blocked_total: number;
  skipped_total: number;
  failed_total: number;
  scope_override_attempts: number;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  stop_reason: string;
  domains: Record<string, string>;
  floor_backfilled: string[];
  sufficiency: 'SUFFICIENT' | 'THIN' | 'NONE';
  prompt_version?: string | null;
}
export interface RetrievalAttempt {
  attempt: 1 | 2;
  queries: string[];
  rewrite_strategy?: string | null;
  retry_performed: boolean;
  retry_reason_codes: string[];
  selected_source_ids: string[];
  final_chunks: number;
  reranker_modes: string[];
  latency_ms: number;
  llm_input_tokens?: number | null;
  llm_output_tokens?: number | null;
}
export interface KnowledgeAgentSummary {
  weak: boolean;
  criteria: string[];
  retry_performed: boolean;
  final_chunks: number;
  retry_added_source_ids: string[];
  attempts: RetrievalAttempt[];
  prompt_version?: string | null;
}
export interface SupervisorDecisionTrace {
  step: number;
  eligible: string[];
  proposed?: string | null;
  accepted: string;
  decision_source: 'llm' | 'policy_forced' | 'policy_default';
  reason_code?: string | null;
  rejection_code?: string | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  duration_ms: number;
}
export interface CriticSummary {
  invoked: boolean;
  skipped_reason?: string | null;
  failure?: string | null;
  verdict?: 'SUPPORTED' | 'CONTRADICTED' | 'UNCERTAIN' | null;
  challenged_claims: { claim_ref: string; issue: string; evidence_ids: string[] }[];
  missing_evidence: string[];
  cited_evidence_ids: string[];
  rationale?: string | null;
  confidence_before?: Confidence | null;
  confidence_after?: Confidence | null;
  consequence?: string | null;
  revision?: { attempted: boolean; outcome?: string | null; reason?: string | null };
  input_tokens?: number | null;
  output_tokens?: number | null;
  latency_ms: number;
  prompt_version?: string | null;
}
export interface FallbackEvent {
  component: 'evidence' | 'knowledge' | 'supervisor' | 'critic';
  reason_code: string;
}
export interface AgenticTrace {
  orchestration_mode: 'deterministic' | 'supervisor';
  orchestration_key: string;
  tool_calls: ToolCallTrace[];
  evidence_agent?: EvidenceAgentSummary | null;
  fallback_used: boolean;
  fallback_events: FallbackEvent[];
  steps_taken: number;
  run_tokens_used: number;
  run_token_budget: number;
  knowledge?: KnowledgeAgentSummary | null;
  supervisor_decisions?: SupervisorDecisionTrace[];
  critic?: CriticSummary | null;
}

// ---------------------------------------------------------------- actions & audit (schemas/actions.py)
export type ApprovalStatus = 'pending' | 'approved' | 'rejected' | 'executed' | 'failed';
export interface ProposedActionView {
  action_id: Uuid;
  run_id: Uuid;
  action_type: string;
  parameters: Record<string, unknown>;
  rationale: string;
  risk_level: string;
  approval_status: ApprovalStatus | string;
  requires_human_approval: true;
  verification?: Record<string, unknown> | null;
  created_at: IsoDateTime;
  decision?: string | null;
  decided_by?: Uuid | null;
  decided_at?: IsoDateTime | null;
  decision_reason?: string | null;
  executed_at?: IsoDateTime | null;
  execution_result?: Record<string, unknown> | null;
}
export interface ProposedActionsResponse {
  run_id: Uuid;
  actions: ProposedActionView[];
}
export interface ActionDecisionRequest {
  decision: 'approve' | 'reject';
  reason: string;
  idempotency_key?: string;
}
export interface ActionDecisionResponse {
  action: ProposedActionView;
  idempotent_replay: boolean;
}
export interface AuditEventView {
  event_id: Uuid;
  event_type: string;
  actor_user_id?: Uuid | null;
  run_id?: Uuid | null;
  action_id?: Uuid | null;
  created_at: IsoDateTime;
  payload: Record<string, unknown>;
}
export interface AuditTrailResponse {
  run_id: Uuid;
  events: AuditEventView[];
}

// ---------------------------------------------------------------- run detail
export interface AnalysisRunResponse {
  run_id: Uuid;
  ticket_id: Uuid;
  ticket_ref?: string | null;
  status: RunStatus;
  issue_category?: string | null;
  created_at: IsoDateTime;
  started_at?: IsoDateTime | null;
  completed_at?: IsoDateTime | null;
  error?: RunError | null;
  classification?: TicketClassification | null;
  context_summary?: ContextSummary | null;
  diagnosis?: DiagnosisResult | null;
  customer_evidence: EvidenceReference[];
  knowledge_citations: KnowledgeCitation[];
  resolution?: ResolutionDraft | null;
  escalation?: EscalationStatus | null;
  verification?: VerificationResult | null;
  retrieval?: RetrievalSummary | null;
  diagnostics?: RunDiagnostics | null;
  errors: WorkflowError[];
  proposed_actions: ProposedActionView[];
  /** Absent on runs produced with every optional agent off, and on pre-upgrade backends. */
  agentic?: AgenticTrace | null;
  tool_calls?: ToolCallTrace[];
  fallback_used?: boolean;
}

// ---------------------------------------------------------------- identity (GET /api/v1/me)
export interface Capabilities {
  start_analysis: boolean;
  decide_actions: boolean;
  /** Phase 5 (absent on older backends = false). */
  manage_tickets?: boolean;
  manage_knowledge?: boolean;
  manage_members?: boolean;
  manage_integrations?: boolean;
  delete_organization?: boolean;
}
export interface IdentityResponse {
  auth_mode: 'demo_header' | 'supabase';
  principal: 'demo_user' | 'public_demo_visitor' | 'saas_member';
  /** anonymous_demo | permanent_demo | saas_member | demo_user */
  principal_kind?: string;
  permanent_account?: boolean;
  organization_id?: string | null;
  organization_kind?: 'demo' | 'customer';
  org_role?: 'owner' | 'admin' | 'agent' | 'viewer' | null;
  permissions?: string[];
  is_anonymous: boolean;
  read_only: boolean;
  tenant_slug: string;
  role: 'support_agent' | 'support_admin';
  email?: string | null;
  capabilities: Capabilities;
  notice?: string | null;
}
