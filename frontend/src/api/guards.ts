/**
 * Boundary guards: narrow unknown JSON to the API types without `any`. They check what the UI relies on
 * (required identifiers, enums it branches on, array-ness) and normalise optional arrays/flags the backend
 * may omit (older images do not return `tool_calls` / `fallback_used`). A mismatch throws, and the client
 * turns it into ApiError('invalid_response').
 */
import type {
  ActionDecisionResponse,
  AnalyseResponse,
  AnalysisRunResponse,
  AnalysisRunSummary,
  AuditEventView,
  AuditTrailResponse,
  HealthResponse,
  IdentityResponse,
  ProposedActionView,
  ProposedActionsResponse,
  ReadinessResponse,
  RunDiagnostics,
  TicketDetail,
  TicketList,
  TicketRunsResponse,
  TicketSummary,
} from '../types/api';

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

class ContractError extends Error {}

function fail(path: string, expected: string): never {
  throw new ContractError(`${path} should be ${expected}`);
}

function rec(v: unknown, path: string): Record<string, unknown> {
  if (!isRecord(v)) fail(path, 'an object');
  return v;
}
function str(o: Record<string, unknown>, key: string, path: string): string {
  const v = o[key];
  if (typeof v !== 'string') fail(`${path}.${key}`, 'a string');
  return v;
}
function arr(o: Record<string, unknown>, key: string, path: string, optional = false): unknown[] {
  const v = o[key];
  if (v === undefined || v === null) {
    if (optional) return [];
    fail(`${path}.${key}`, 'an array');
  }
  if (!Array.isArray(v)) fail(`${path}.${key}`, 'an array');
  return v;
}
function oneOf<T extends string>(
  o: Record<string, unknown>,
  key: string,
  allowed: readonly T[],
  path: string,
): T {
  const v = str(o, key, path);
  if (!(allowed as readonly string[]).includes(v)) fail(`${path}.${key}`, `one of ${allowed.join(', ')}`);
  return v as T;
}

const PRIORITIES = ['urgent', 'high', 'normal', 'low'] as const;
const STATUSES = ['open', 'in_progress', 'resolved', 'escalated'] as const;

// ---------------------------------------------------------------- health
export function parseHealth(json: unknown): HealthResponse {
  const o = rec(json, 'health');
  if (o.status !== 'ok') fail('health.status', '"ok"');
  return o as unknown as HealthResponse;
}
export function parseReadiness(json: unknown): ReadinessResponse {
  const o = rec(json, 'ready');
  oneOf(o, 'status', ['ready', 'not_ready'] as const, 'ready');
  arr(o, 'checks', 'ready');
  return o as unknown as ReadinessResponse;
}

// ---------------------------------------------------------------- tickets
function parseTicketSummary(v: unknown, path: string): TicketSummary {
  const o = rec(v, path);
  str(o, 'id', path);
  str(o, 'ticket_ref', path);
  str(o, 'subject', path);
  str(o, 'customer_name', path);
  oneOf(o, 'priority', PRIORITIES, path);
  oneOf(o, 'status', STATUSES, path);
  str(o, 'created_at', path);
  return o as unknown as TicketSummary;
}
export function parseTicketList(json: unknown): TicketList {
  const o = rec(json, 'tickets');
  const items = arr(o, 'items', 'tickets').map((t, i) => parseTicketSummary(t, `tickets.items[${i}]`));
  return { items, limit: Number(o.limit), offset: Number(o.offset) };
}
export function parseTicketDetail(json: unknown): TicketDetail {
  const o = rec(json, 'ticket');
  str(o, 'id', 'ticket');
  str(o, 'ticket_ref', 'ticket');
  str(o, 'message', 'ticket');
  oneOf(o, 'priority', PRIORITIES, 'ticket');
  oneOf(o, 'status', STATUSES, 'ticket');
  const customer = rec(o.customer, 'ticket.customer');
  str(customer, 'name', 'ticket.customer');
  return {
    ...(o as unknown as TicketDetail),
    connectors: arr(o, 'connectors', 'ticket', true) as TicketDetail['connectors'],
    recent_sync_events: arr(o, 'recent_sync_events', 'ticket', true) as TicketDetail['recent_sync_events'],
  };
}

// ---------------------------------------------------------------- runs
function parseRunSummary(v: unknown, path: string): AnalysisRunSummary {
  const o = rec(v, path);
  str(o, 'run_id', path);
  str(o, 'status', path);
  str(o, 'created_at', path);
  return o as unknown as AnalysisRunSummary;
}
export function parseTicketRuns(json: unknown): TicketRunsResponse {
  const o = rec(json, 'runs');
  str(o, 'ticket_id', 'runs');
  return {
    ticket_id: o.ticket_id as string,
    limit: Number(o.limit),
    runs: arr(o, 'runs', 'runs').map((r, i) => parseRunSummary(r, `runs.runs[${i}]`)),
  };
}
export function parseAnalyse(json: unknown): AnalyseResponse {
  const o = rec(json, 'analyse');
  str(o, 'run_id', 'analyse');
  str(o, 'status', 'analyse');
  return {
    ...(o as unknown as AnalyseResponse),
    reused: o.reused === true,
    error: (o.error ?? null) as AnalyseResponse['error'],
  };
}

function parseAction(v: unknown, path: string): ProposedActionView {
  const o = rec(v, path);
  str(o, 'action_id', path);
  str(o, 'run_id', path);
  str(o, 'action_type', path);
  str(o, 'approval_status', path);
  str(o, 'risk_level', path);
  rec(o.parameters, `${path}.parameters`);
  return o as unknown as ProposedActionView;
}

function normaliseDiagnostics(v: unknown): RunDiagnostics | null {
  if (!isRecord(v)) return null;
  const llm = isRecord(v.llm) ? v.llm : {};
  return {
    ...(v as unknown as RunDiagnostics),
    nodes: Array.isArray(v.nodes) ? (v.nodes as RunDiagnostics['nodes']) : [],
    prompt_versions: isRecord(v.prompt_versions) ? (v.prompt_versions as Record<string, string>) : {},
    llm: {
      calls: Number(llm.calls ?? 0),
      input_tokens: Number(llm.input_tokens ?? 0),
      output_tokens: Number(llm.output_tokens ?? 0),
      total_latency_ms: Number(llm.total_latency_ms ?? 0),
      repairs: Number(llm.repairs ?? 0),
      retries: Number(llm.retries ?? 0),
      fallback_calls: Number(llm.fallback_calls ?? 0),
      fallback_reasons: Array.isArray(llm.fallback_reasons) ? (llm.fallback_reasons as string[]) : [],
      providers_used: Array.isArray(llm.providers_used) ? (llm.providers_used as string[]) : [],
    },
  };
}

export function parseRun(json: unknown): AnalysisRunResponse {
  const o = rec(json, 'run');
  str(o, 'run_id', 'run');
  str(o, 'ticket_id', 'run');
  str(o, 'status', 'run');
  str(o, 'created_at', 'run');
  if (o.diagnosis !== undefined && o.diagnosis !== null) {
    const d = rec(o.diagnosis, 'run.diagnosis');
    str(d, 'status', 'run.diagnosis');
    str(d, 'summary', 'run.diagnosis');
  }
  return {
    ...(o as unknown as AnalysisRunResponse),
    customer_evidence: arr(o, 'customer_evidence', 'run', true) as AnalysisRunResponse['customer_evidence'],
    knowledge_citations: arr(
      o,
      'knowledge_citations',
      'run',
      true,
    ) as AnalysisRunResponse['knowledge_citations'],
    errors: arr(o, 'errors', 'run', true) as AnalysisRunResponse['errors'],
    proposed_actions: arr(o, 'proposed_actions', 'run', true).map((a, i) =>
      parseAction(a, `run.proposed_actions[${i}]`),
    ),
    tool_calls: arr(o, 'tool_calls', 'run', true) as AnalysisRunResponse['tool_calls'],
    fallback_used: o.fallback_used === true,
    agentic: isRecord(o.agentic) ? (o.agentic as unknown as AnalysisRunResponse['agentic']) : null,
    diagnostics: normaliseDiagnostics(o.diagnostics),
  };
}

// ---------------------------------------------------------------- actions & audit
export function parseActions(json: unknown): ProposedActionsResponse {
  const o = rec(json, 'actions');
  str(o, 'run_id', 'actions');
  return {
    run_id: o.run_id as string,
    actions: arr(o, 'actions', 'actions').map((a, i) => parseAction(a, `actions.actions[${i}]`)),
  };
}
export function parseDecision(json: unknown): ActionDecisionResponse {
  const o = rec(json, 'decision');
  return {
    action: parseAction(o.action, 'decision.action'),
    idempotent_replay: o.idempotent_replay === true,
  };
}
function parseAuditEvent(v: unknown, path: string): AuditEventView {
  const o = rec(v, path);
  str(o, 'event_id', path);
  str(o, 'event_type', path);
  str(o, 'created_at', path);
  return { ...(o as unknown as AuditEventView), payload: isRecord(o.payload) ? o.payload : {} };
}
export function parseAuditTrail(json: unknown): AuditTrailResponse {
  const o = rec(json, 'audit');
  str(o, 'run_id', 'audit');
  return {
    run_id: o.run_id as string,
    events: arr(o, 'events', 'audit').map((e, i) => parseAuditEvent(e, `audit.events[${i}]`)),
  };
}

// ---------------------------------------------------------------- identity
export function parseIdentity(json: unknown): IdentityResponse {
  const o = rec(json, 'me');
  oneOf(o, 'auth_mode', ['demo_header', 'supabase'] as const, 'me');
  oneOf(o, 'principal', ['demo_user', 'public_demo_visitor', 'saas_member'] as const, 'me');
  str(o, 'tenant_slug', 'me');
  if (typeof o.read_only !== 'boolean') fail('me.read_only', 'a boolean');
  if (typeof o.is_anonymous !== 'boolean') fail('me.is_anonymous', 'a boolean');
  const c = rec(o.capabilities, 'me.capabilities');
  if (typeof c.start_analysis !== 'boolean') fail('me.capabilities.start_analysis', 'a boolean');
  if (typeof c.decide_actions !== 'boolean') fail('me.capabilities.decide_actions', 'a boolean');
  return o as unknown as IdentityResponse;
}
