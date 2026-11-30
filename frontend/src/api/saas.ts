/**
 * Phase 5 workspace endpoints. Same rules as endpoints.ts: one function per route, no tenant/role/permission
 * arguments, every response narrowed at the boundary.
 */
import type {
  AccountDeletionReport,
  ConnectionView,
  DeletionReport,
  DocumentList,
  DocumentView,
  ImportResult,
  IntegrationsResponse,
  InvitationCreated,
  InvitationView,
  JobView,
  MemberView,
  OrganizationDetail,
  OrganizationListResponse,
  OrganizationSummary,
  OrgRole,
  RunEvent,
  TicketCreated,
  UsageResponse,
} from '../types/saas';
import { apiRequest } from './client';
import { isRecord } from './guards';

const seg = (id: string) => encodeURIComponent(id);

class ContractError extends Error {}
function obj(v: unknown, path: string, keys: string[]): Record<string, unknown> {
  if (!isRecord(v)) throw new ContractError(`${path} should be an object`);
  for (const k of keys) if (!(k in v)) throw new ContractError(`${path}.${k} is missing`);
  return v;
}
function list<T>(v: unknown, path: string, key: string, itemKeys: string[]): T {
  const o = obj(v, path, [key]);
  const items = o[key];
  if (!Array.isArray(items)) throw new ContractError(`${path}.${key} should be an array`);
  items.forEach((it, i) => obj(it, `${path}.${key}[${i}]`, itemKeys));
  return o as T;
}
const as =
  <T>(keys: string[], path: string) =>
  (v: unknown) =>
    obj(v, path, keys) as T;
const none = () => undefined;

const ORG_KEYS = ['organization_id', 'name', 'role'];

// ---------------------------------------------------------------- account level
export const listOrganizations = (signal?: AbortSignal) =>
  apiRequest<OrganizationListResponse>(
    '/api/v1/organizations',
    (v) => list(v, 'organizations', 'organizations', ORG_KEYS),
    { signal },
  );
export const createOrganization = (name: string) =>
  apiRequest<OrganizationSummary>('/api/v1/organizations', as(ORG_KEYS, 'organization'), {
    method: 'POST',
    body: { name },
  });
export const acceptInvitation = (token: string) =>
  apiRequest<{ organization: OrganizationSummary }>(
    '/api/v1/invitations/accept',
    as(['organization'], 'accept'),
    {
      method: 'POST',
      body: { token },
    },
  );
export const deleteAccount = () =>
  apiRequest<AccountDeletionReport>('/api/v1/account', as(['deleted'], 'account'), {
    method: 'DELETE',
    body: { confirm: 'DELETE MY ACCOUNT' },
  });

// ---------------------------------------------------------------- organization
export const getOrganization = (signal?: AbortSignal) =>
  apiRequest<OrganizationDetail>('/api/v1/organization', as([...ORG_KEYS, 'plan'], 'organization'), {
    signal,
  });
export const updateOrganization = (patch: { name?: string; data_retention_days?: number | null }) =>
  apiRequest<OrganizationDetail>('/api/v1/organization', as(ORG_KEYS, 'organization'), {
    method: 'PATCH',
    body: patch,
  });
export const exportOrganization = () =>
  apiRequest<Record<string, unknown>>('/api/v1/organization/export', as(['tables'], 'export'), {
    timeoutMs: 60_000,
  });
export const deleteOrganization = (confirmName: string) =>
  apiRequest<DeletionReport>('/api/v1/organization', as(['deleted', 'row_counts'], 'deletion'), {
    method: 'DELETE',
    body: { confirm_name: confirmName },
    timeoutMs: 60_000,
  });
export const listMembers = (signal?: AbortSignal) =>
  apiRequest<{ members: MemberView[] }>(
    '/api/v1/organization/members',
    (v) => list(v, 'members', 'members', ['membership_id', 'role', 'status']),
    { signal },
  );
export const updateMember = (id: string, patch: { role?: OrgRole; status?: 'active' | 'disabled' }) =>
  apiRequest<MemberView>(`/api/v1/organization/members/${seg(id)}`, as(['membership_id'], 'member'), {
    method: 'PATCH',
    body: patch,
  });
export const removeMember = (id: string) =>
  apiRequest<void>(`/api/v1/organization/members/${seg(id)}`, none, { method: 'DELETE', allowEmpty: true });
export const listInvitations = (signal?: AbortSignal) =>
  apiRequest<{ invitations: InvitationView[] }>(
    '/api/v1/organization/invitations',
    (v) => list(v, 'invitations', 'invitations', ['invitation_id', 'email', 'role']),
    { signal },
  );
export const createInvitation = (email: string, role: OrgRole) =>
  apiRequest<InvitationCreated>(
    '/api/v1/organization/invitations',
    as(['token', 'invitation'], 'invitation'),
    {
      method: 'POST',
      body: { email, role },
    },
  );
export const revokeInvitation = (id: string) =>
  apiRequest<void>(`/api/v1/organization/invitations/${seg(id)}`, none, {
    method: 'DELETE',
    allowEmpty: true,
  });
export const getUsage = (signal?: AbortSignal) =>
  apiRequest<UsageResponse>('/api/v1/organization/usage', as(['plan', 'limits', 'used'], 'usage'), {
    signal,
  });

// ---------------------------------------------------------------- tickets
export interface NewTicket {
  customer_external_ref: string;
  customer_name?: string;
  ticket_ref?: string;
  subject: string;
  message: string;
  priority: 'low' | 'normal' | 'high' | 'urgent';
}
export const createTicket = (t: NewTicket) =>
  apiRequest<TicketCreated>('/api/v1/tickets', as(['id', 'ticket_ref'], 'ticket'), {
    method: 'POST',
    body: t,
  });
export const importTickets = (csv: Blob | string) =>
  apiRequest<ImportResult>('/api/v1/tickets/import', as(['imported', 'errors'], 'import'), {
    method: 'POST',
    rawBody: csv,
    contentType: 'text/csv',
    timeoutMs: 60_000,
  });

// ---------------------------------------------------------------- documents
export const listDocuments = (signal?: AbortSignal) =>
  apiRequest<DocumentList>(
    '/api/v1/documents',
    (v) => list(v, 'documents', 'items', ['document_id', 'title', 'state']),
    { signal },
  );
export const uploadDocument = (file: File, title: string, documentType: string) =>
  apiRequest<DocumentView>('/api/v1/documents', as(['document_id', 'state'], 'document'), {
    method: 'POST',
    rawBody: file,
    contentType: file.type || 'application/octet-stream',
    query: { filename: file.name, title, document_type: documentType },
    timeoutMs: 60_000,
  });
export const deleteDocument = (id: string) =>
  apiRequest<void>(`/api/v1/documents/${seg(id)}`, none, { method: 'DELETE', allowEmpty: true });

// ---------------------------------------------------------------- jobs / progress
export const getJob = (id: string, signal?: AbortSignal) =>
  apiRequest<JobView>(`/api/v1/jobs/${seg(id)}`, as(['job_id', 'status'], 'job'), { signal });
export const cancelJob = (id: string) =>
  apiRequest<JobView>(`/api/v1/jobs/${seg(id)}/cancel`, as(['job_id', 'status'], 'job'), { method: 'POST' });
export const listJobs = (kind?: string, signal?: AbortSignal) =>
  apiRequest<{ items: JobView[] }>('/api/v1/jobs', (v) => list(v, 'jobs', 'items', ['job_id', 'status']), {
    signal,
    query: { kind, limit: 50 },
  });
export const getRunEvents = (runId: string, signal?: AbortSignal) =>
  apiRequest<{ run_id: string; events: RunEvent[] }>(
    `/api/v1/runs/${seg(runId)}/events`,
    (v) => list(v, 'events', 'events', ['node', 'status']),
    { signal },
  );

// ---------------------------------------------------------------- integrations
export const listIntegrations = (signal?: AbortSignal) =>
  apiRequest<IntegrationsResponse>(
    '/api/v1/integrations',
    (v) => list(v, 'integrations', 'connections', ['connection_id', 'status']),
    { signal },
  );
export const startZendesk = (subdomain: string) =>
  apiRequest<{ authorize_url: string; expires_at: string }>(
    '/api/v1/integrations/zendesk/connect',
    as(['authorize_url'], 'connect'),
    { method: 'POST', body: { subdomain } },
  );
export const completeZendesk = (code: string, state: string) =>
  apiRequest<ConnectionView>(
    '/api/v1/integrations/zendesk/callback',
    as(['connection_id', 'status'], 'callback'),
    {
      method: 'POST',
      body: { code, state },
      timeoutMs: 30_000,
    },
  );
const connectionAction = (id: string, action: 'test' | 'disconnect') =>
  apiRequest<ConnectionView>(`/api/v1/integrations/${seg(id)}/${action}`, as(['connection_id'], action), {
    method: 'POST',
    timeoutMs: 30_000,
  });
export const testConnection = (id: string) => connectionAction(id, 'test');
export const disconnectConnection = (id: string) => connectionAction(id, 'disconnect');
export const syncConnection = (id: string) =>
  apiRequest<{ job: JobView; already_queued: boolean }>(
    `/api/v1/integrations/${seg(id)}/sync`,
    as(['job'], 'sync'),
    {
      method: 'POST',
    },
  );
export const setWebhookSecret = (id: string, secret: string) =>
  apiRequest<ConnectionView>(
    `/api/v1/integrations/${seg(id)}/webhook-secret`,
    as(['connection_id'], 'secret'),
    {
      method: 'POST',
      body: { secret },
    },
  );
export const postZendeskNote = (runId: string, idempotencyKey: string) =>
  apiRequest<{ write_id: string; status: string; idempotent_replay: boolean }>(
    `/api/v1/runs/${seg(runId)}/zendesk-note`,
    as(['write_id', 'status'], 'note'),
    { method: 'POST', body: { idempotency_key: idempotencyKey, confirm: true }, timeoutMs: 30_000 },
  );
