/**
 * Human labels for backend enums. Every mapping is keyed by the backend's own value; unknown values fall
 * back to the raw value rather than a guess.
 */
import type { IconName } from '../components/Icon';
import type { TicketPriority, TicketStatus } from '../types/api';

export type Tone =
  | 'b-ok'
  | 'b-run'
  | 'b-warn'
  | 'b-bad'
  | 'b-info'
  | 'b-teal'
  | 'b-violet'
  | 'b-steel'
  | 'b-outline'
  | 'b-dashed';

export interface BadgeSpec {
  label: string;
  tone: Tone;
  icon: IconName;
}

export const TICKET_STATUS: Record<TicketStatus, BadgeSpec> = {
  open: { label: 'Open', tone: 'b-warn', icon: 'eye' },
  in_progress: { label: 'In progress', tone: 'b-run', icon: 'scan' },
  escalated: { label: 'Escalated', tone: 'b-info', icon: 'flag' },
  resolved: { label: 'Resolved', tone: 'b-ok', icon: 'checkCircle' },
};

/** Priority → prototype bar style (p1 = most urgent). The backend has four levels. */
export const PRIORITY: Record<
  TicketPriority,
  { label: string; cls: 'p1' | 'p2' | 'p3' | 'p4'; rank: number }
> = {
  urgent: { label: 'Urgent', cls: 'p1', rank: 0 },
  high: { label: 'High', cls: 'p2', rank: 1 },
  normal: { label: 'Normal', cls: 'p3', rank: 2 },
  low: { label: 'Low', cls: 'p4', rank: 3 },
};

export function runStatusBadge(status: string): BadgeSpec {
  switch (status) {
    case 'QUEUED':
    case 'RUNNING':
      return { label: status === 'QUEUED' ? 'Queued' : 'Running', tone: 'b-run', icon: 'loader' };
    case 'COMPLETED_AWAITING_REVIEW':
      return { label: 'Completed · awaiting review', tone: 'b-ok', icon: 'checkCircle' };
    case 'COMPLETED_NEEDS_ESCALATION':
      return { label: 'Completed · needs escalation', tone: 'b-info', icon: 'flag' };
    case 'FAILED_RETRYABLE':
      return { label: 'Failed · retryable', tone: 'b-bad', icon: 'xCircle' };
    case 'FAILED_FINAL':
      return { label: 'Failed', tone: 'b-bad', icon: 'xCircle' };
    default:
      return { label: status, tone: 'b-outline', icon: 'dashed' };
  }
}

export const isTerminalRun = (status: string) =>
  status.startsWith('COMPLETED') || status.startsWith('FAILED');
export const isActiveRun = (status: string) => status === 'RUNNING' || status === 'QUEUED';
export const isFailedRun = (status: string) => status.startsWith('FAILED');

export const ISSUE_CATEGORY: Record<string, string> = {
  AUTHENTICATION: 'Authentication / credential',
  RATE_LIMIT: 'API rate limit',
  FIELD_MAPPING: 'Field mapping',
  SYNC_FAILURE: 'Sync failure',
  UNKNOWN: 'Unclassified',
};
export const issueLabel = (c: string | null | undefined) => (c ? (ISSUE_CATEGORY[c] ?? c) : 'Not classified');

export const DIAGNOSIS_STATUS: Record<string, BadgeSpec> = {
  DIAGNOSED: { label: 'Diagnosed', tone: 'b-ok', icon: 'target' },
  MULTIPLE_POSSIBLE_CAUSES: { label: 'Multiple possible causes', tone: 'b-warn', icon: 'git' },
  INSUFFICIENT_EVIDENCE: { label: 'Insufficient evidence', tone: 'b-warn', icon: 'alert' },
  NEEDS_HUMAN_REVIEW: { label: 'Needs human review', tone: 'b-warn', icon: 'eye' },
};

export const ACTION_LABEL: Record<string, string> = {
  schedule_sync_retry: 'Schedule sync retry',
  create_escalation: 'Create escalation',
};
export const actionLabel = (t: string) => ACTION_LABEL[t] ?? t;

export function approvalBadge(status: string): BadgeSpec {
  switch (status) {
    case 'pending':
      return { label: 'Awaiting approval', tone: 'b-warn', icon: 'clock' };
    case 'approved':
      return { label: 'Approved', tone: 'b-ok', icon: 'check' };
    case 'executed':
      return { label: 'Executed · simulated', tone: 'b-ok', icon: 'checkCircle' };
    case 'rejected':
      return { label: 'Rejected', tone: 'b-bad', icon: 'x' };
    case 'failed':
      return { label: 'Simulated execution failed', tone: 'b-bad', icon: 'xCircle' };
    default:
      return { label: status, tone: 'b-outline', icon: 'dashed' };
  }
}

/** Role the server requires for a risk level (backend/app/safety/actions.py APPROVAL_ROLE_BY_RISK). */
export function requiredRole(risk: string): string {
  const r = risk.toLowerCase();
  return r === 'low' || r === 'medium' ? 'support_agent or support_admin' : 'support_admin';
}

export const CONNECTOR_STATUS: Record<string, BadgeSpec> = {
  connected: { label: 'Connected', tone: 'b-ok', icon: 'checkCircle' },
  auth_expired: { label: 'Auth expired', tone: 'b-bad', icon: 'xCircle' },
  rate_limited: { label: 'Rate limited', tone: 'b-warn', icon: 'alert' },
  error: { label: 'Error', tone: 'b-bad', icon: 'xCircle' },
};
export const connectorBadge = (s: string): BadgeSpec =>
  CONNECTOR_STATUS[s] ?? { label: s, tone: 'b-outline', icon: 'dashed' };

/** Audit event vocabulary (backend/app/services/audit_service.py AuditEventType). */
export const AUDIT_LABEL: Record<string, string> = {
  'analysis.verification_completed': 'Verification completed',
  'analysis.verification_failed': 'Verification failed',
  'analysis.tool_call_blocked': 'Tool call blocked',
  'action.proposed': 'Action proposed',
  'action.approval_requested': 'Approval requested',
  'action.approved': 'Action approved',
  'action.rejected': 'Action rejected',
  'action.execution_started': 'Simulated execution started',
  'action.execution_succeeded': 'Simulated execution succeeded',
  'action.execution_failed': 'Simulated execution failed',
  'action.approval_blocked': 'Approval blocked',
  'action.duplicate_request': 'Duplicate request (no new effect)',
  'action.decision_conflict': 'Decision conflict',
};
export const auditLabel = (t: string) => AUDIT_LABEL[t] ?? t;

export function auditTone(t: string): { icon: IconName; color: string } {
  if (t.endsWith('_failed') || t === 'action.approval_blocked' || t === 'analysis.tool_call_blocked')
    return { icon: 'ban', color: 'var(--danger)' };
  if (t === 'action.rejected' || t === 'action.decision_conflict')
    return { icon: 'x', color: 'var(--danger)' };
  if (t === 'action.duplicate_request') return { icon: 'minus', color: 'var(--steel)' };
  if (t.startsWith('action.execution') || t === 'action.approved')
    return { icon: 'checkCircle', color: 'var(--success)' };
  if (t.startsWith('action.')) return { icon: 'zap', color: 'var(--accent)' };
  return { icon: 'shieldCheck', color: 'var(--steel)' };
}

export const HUMAN_AUDIT_TYPES = new Set([
  'action.approved',
  'action.rejected',
  'action.duplicate_request',
  'action.decision_conflict',
  'action.approval_blocked',
]);

/** Deterministic graph node names (backend/app/agents/nodes/*.py NODE constants). */
export const NODE_LABEL: Record<string, { name: string; kind: 'llm' | 'det' | 'opt'; mono: string }> = {
  validate_and_classify: { name: 'Triage (classification)', kind: 'llm', mono: 'TR' },
  fetch_customer_context: { name: 'Customer evidence', kind: 'det', mono: 'CE' },
  retrieve_knowledge: { name: 'Hybrid retrieval', kind: 'det', mono: 'KR' },
  refine_retrieval: { name: 'Knowledge Agent (refine)', kind: 'opt', mono: 'KA' },
  diagnose_issue: { name: 'Diagnosis', kind: 'llm', mono: 'DX' },
  critique_diagnosis: { name: 'Critic', kind: 'opt', mono: 'CR' },
  revise_diagnosis: { name: 'Diagnosis revision', kind: 'opt', mono: 'RV' },
  draft_resolution: { name: 'Resolution', kind: 'llm', mono: 'RS' },
  draft_clarification: { name: 'Clarification', kind: 'llm', mono: 'CL' },
  verify_evidence_references: { name: 'Grounding verifier', kind: 'det', mono: 'GV' },
  finalize_analysis: { name: 'Finalizer', kind: 'det', mono: 'FN' },
  supervise: { name: 'Supervisor', kind: 'opt', mono: 'SV' },
};
export const nodeInfo = (node: string) =>
  NODE_LABEL[node] ?? { name: node, kind: 'det' as const, mono: node.slice(0, 2).toUpperCase() };

export const EVIDENCE_TYPE_LABEL: Record<string, string> = {
  CUSTOMER_RECORD: 'Customer record',
  SYNC_EVENT: 'Sync event',
  APP_LOG: 'Application log',
  TICKET: 'Ticket (customer claim)',
  KNOWLEDGE_CHUNK: 'Knowledge chunk',
  RELEASE_EVENT: 'Release event',
};
