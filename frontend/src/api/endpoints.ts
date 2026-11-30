/**
 * One function per backend route (docs/14_FRONTEND_INTEGRATION_CONTRACT.md section 1). Nothing else in the
 * app builds URLs. No function accepts tenant, role or permission values: the server derives them.
 */
import type {
  ActionDecisionResponse,
  AnalyseResponse,
  AnalysisRunResponse,
  AuditTrailResponse,
  HealthResponse,
  IdentityResponse,
  ProposedActionsResponse,
  ReadinessResponse,
  TicketDetail,
  TicketList,
  TicketRunsResponse,
  TicketStatus,
} from '../types/api';
import { apiRequest } from './client';
import {
  parseActions,
  parseAnalyse,
  parseAuditTrail,
  parseDecision,
  parseHealth,
  parseIdentity,
  parseReadiness,
  parseRun,
  parseTicketDetail,
  parseTicketList,
  parseTicketRuns,
} from './guards';

const seg = (id: string) => encodeURIComponent(id);

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiRequest('/health', parseHealth, { signal, timeoutMs: 8_000 });
}

/** /ready answers 503 with a valid readiness document when a dependency is down. */
export function getReadiness(signal?: AbortSignal): Promise<ReadinessResponse> {
  return apiRequest('/ready', parseReadiness, { signal, timeoutMs: 8_000, acceptStatuses: [503] });
}

/** The caller's server-resolved identity and the capabilities the server will actually allow. */
export function getMe(signal?: AbortSignal): Promise<IdentityResponse> {
  return apiRequest('/api/v1/me', parseIdentity, { signal });
}

export interface ListTicketsParams {
  status?: TicketStatus;
  limit?: number;
  offset?: number;
}
export function listTickets(params: ListTicketsParams = {}, signal?: AbortSignal): Promise<TicketList> {
  return apiRequest('/api/v1/tickets', parseTicketList, {
    signal,
    query: { status: params.status, limit: params.limit, offset: params.offset },
  });
}

export function getTicket(ticketId: string, signal?: AbortSignal): Promise<TicketDetail> {
  return apiRequest(`/api/v1/tickets/${seg(ticketId)}`, parseTicketDetail, { signal });
}

export function listTicketRuns(
  ticketId: string,
  limit = 20,
  signal?: AbortSignal,
): Promise<TicketRunsResponse> {
  return apiRequest(`/api/v1/tickets/${seg(ticketId)}/runs`, parseTicketRuns, { signal, query: { limit } });
}

/**
 * Synchronous on the server: resolves when the run is terminal (tens of seconds with a live model). No
 * client timeout, and never retried automatically: the request has no idempotency key.
 */
export function analyseTicket(
  ticketId: string,
  forceRefresh: boolean,
  signal?: AbortSignal,
): Promise<AnalyseResponse> {
  return apiRequest(`/api/v1/tickets/${seg(ticketId)}/analyse`, parseAnalyse, {
    method: 'POST',
    body: { force_refresh: forceRefresh },
    signal,
    timeoutMs: 0,
  });
}

export function getRun(runId: string, signal?: AbortSignal): Promise<AnalysisRunResponse> {
  return apiRequest(`/api/v1/runs/${seg(runId)}`, parseRun, { signal });
}

export function listRunActions(runId: string, signal?: AbortSignal): Promise<ProposedActionsResponse> {
  return apiRequest(`/api/v1/runs/${seg(runId)}/actions`, parseActions, { signal });
}

export interface DecisionInput {
  decision: 'approve' | 'reject';
  reason: string;
  /** Generated once per decision attempt and reused verbatim on retry of the same request. */
  idempotencyKey: string;
}
export function decideAction(
  runId: string,
  actionId: string,
  input: DecisionInput,
  signal?: AbortSignal,
): Promise<ActionDecisionResponse> {
  return apiRequest(`/api/v1/runs/${seg(runId)}/actions/${seg(actionId)}/decision`, parseDecision, {
    method: 'POST',
    body: { decision: input.decision, reason: input.reason, idempotency_key: input.idempotencyKey },
    headers: { 'Idempotency-Key': input.idempotencyKey },
    signal,
    timeoutMs: 30_000,
  });
}

export function getRunAudit(runId: string, signal?: AbortSignal): Promise<AuditTrailResponse> {
  return apiRequest(`/api/v1/runs/${seg(runId)}/audit`, parseAuditTrail, { signal });
}
