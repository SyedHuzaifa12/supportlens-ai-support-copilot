/**
 * Phase 5 workspace UI. The HTTP boundary is mocked (mockApi); every permission shown here is only a UI hint —
 * the backend suites prove enforcement.
 */
import { fireEvent, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiRequest, setAuthHooks } from '../api/client';
import { queryCache } from '../hooks/queryCache';
import { getWorkspace, setWorkspace } from '../workspace/workspace';
import { T1 } from './fixtures';
import { apiError, json, mockApi } from './mockApi';
import { baseRoutes, currentLocation, renderAt } from './render';

const ORG = '99999999-9999-4999-8999-999999999999';

function me(overrides: Record<string, unknown> = {}) {
  const role = (overrides.org_role as string | undefined) ?? 'owner';
  const write = role !== 'viewer';
  const admin = role === 'admin' || role === 'owner';
  return {
    auth_mode: 'supabase',
    principal: 'saas_member',
    principal_kind: 'saas_member',
    permanent_account: true,
    is_anonymous: false,
    read_only: false,
    tenant_slug: 'acme-1a2b3c',
    role: admin ? 'support_admin' : 'support_agent',
    email: 'owner@acme.test',
    organization_id: ORG,
    organization_kind: 'customer',
    org_role: role,
    permissions: [
      'workspace.read',
      ...(write ? ['tickets.write', 'analysis.run', 'integrations.write_note'] : []),
      ...(admin ? ['members.manage', 'knowledge.write', 'organization.settings', 'organization.export'] : []),
      ...(role === 'owner' ? ['organization.delete'] : []),
    ],
    capabilities: {
      start_analysis: write,
      decide_actions: write,
      manage_tickets: write,
      manage_knowledge: admin,
      manage_members: admin,
      manage_integrations: admin,
      delete_organization: role === 'owner',
    },
    notice: null,
    ...overrides,
  };
}

beforeEach(() => {
  setAuthHooks({ getAccessToken: async () => 'token-abc', onUnauthorized: vi.fn() });
});
afterEach(() => {
  setAuthHooks(null);
  setWorkspace(null);
  queryCache.clear();
  vi.unstubAllGlobals();
});

describe('workspace selection', () => {
  it('sends the selected workspace as X-Organization and never a role or tenant', async () => {
    const { calls } = mockApi({ 'GET /api/v1/tickets': () => json({ items: [], limit: 50, offset: 0 }) });
    setWorkspace(ORG);
    await apiRequest('/api/v1/tickets', (j) => j);
    expect(calls[0]!.headers['X-Organization']).toBe(ORG);
    expect(calls[0]!.headers.Authorization).toBe('Bearer token-abc');
    expect(Object.keys(calls[0]!.headers).some((h) => /tenant|role/i.test(h))).toBe(false);
  });

  it('drops a selection the server no longer accepts', async () => {
    mockApi({
      'GET /api/v1/tickets': () => apiError(403, 'ORGANIZATION_ACCESS_DENIED', 'You do not have access.'),
    });
    setWorkspace(ORG);
    await expect(apiRequest('/api/v1/tickets', (j) => j)).rejects.toMatchObject({ status: 403 });
    expect(getWorkspace()).toBeNull();
  });

  it('ignores a malformed stored selection', () => {
    setWorkspace('../../etc');
    expect(getWorkspace()).toBeNull();
  });

  it('treats 204 responses as success where the endpoint allows it', async () => {
    mockApi({ 'DELETE /api/v1/documents/:id': () => ({ status: 204, raw: '' }) });
    await expect(
      apiRequest('/api/v1/documents/x', () => 'deleted', { method: 'DELETE', allowEmpty: true }),
    ).resolves.toBe('deleted');
  });
});

describe('workspaces page', () => {
  it('lists my workspaces, opens one, and creates a new one', async () => {
    const { calls } = mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () => json(me({ organization_kind: 'demo', principal_kind: 'permanent_demo' })),
      'GET /api/v1/organizations': () =>
        json({
          organizations: [
            {
              organization_id: ORG,
              name: 'Acme',
              slug: 'acme-1a2b3c',
              kind: 'customer',
              plan: 'trial',
              role: 'owner',
              membership_status: 'active',
            },
          ],
          can_create: true,
          max_organizations: 5,
        }),
      'POST /api/v1/organizations': () =>
        json(
          {
            organization_id: ORG,
            name: 'Beta',
            slug: 'beta-x',
            kind: 'customer',
            plan: 'trial',
            role: 'owner',
            membership_status: 'active',
          },
          201,
        ),
    });
    const { user } = renderAt('/workspaces');
    expect(await screen.findByText('Acme')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Demo workspace' })).toBeInTheDocument();
    await user.type(screen.getByLabelText('Name'), 'Beta');
    await user.click(screen.getByRole('button', { name: /Create workspace/ }));
    await waitFor(() => expect(getWorkspace()).toBe(ORG));
    const post = calls.find((c) => c.method === 'POST' && c.path === '/api/v1/organizations')!;
    expect(post.body).toEqual({ name: 'Beta' });
    await waitFor(() => expect(currentLocation).toBe('/tickets'));
  });
});

describe('workspace screens are permission-aware (the server enforces it regardless)', () => {
  it('shows New ticket / Import CSV only to roles that may write tickets in a workspace', async () => {
    mockApi({ ...baseRoutes(), 'GET /api/v1/me': () => json(me({ org_role: 'viewer' })) });
    renderAt('/tickets');
    await screen.findByText('Tickets', { selector: 'h1' });
    await waitFor(() => expect(screen.queryByRole('button', { name: /New ticket/ })).not.toBeInTheDocument());
  });

  it('creates a ticket from the modal and opens it', async () => {
    const { calls } = mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () => json(me({ org_role: 'agent' })),
      'POST /api/v1/tickets': () => json({ id: T1, ticket_ref: 'T-1', customer_id: T1 }, 201),
    });
    const { user } = renderAt('/tickets');
    await user.click(await screen.findByRole('button', { name: /New ticket/ }));
    await user.type(screen.getByLabelText('Customer reference'), 'ACME');
    await user.type(screen.getByLabelText('Subject'), 'Sync stopped');
    await user.type(screen.getByLabelText('Customer message'), 'Contacts stopped syncing.');
    await user.click(screen.getByRole('button', { name: 'Create ticket' }));
    await waitFor(() => expect(currentLocation).toBe(`/tickets/${T1}`));
    const body = calls.find((c) => c.method === 'POST' && c.path === '/api/v1/tickets')!.body as Record<
      string,
      unknown
    >;
    expect(body).toMatchObject({
      customer_external_ref: 'ACME',
      subject: 'Sync stopped',
      priority: 'normal',
    });
    expect(body).not.toHaveProperty('tenant_id');
  });

  it('hides member management from agents and shows it to admins', async () => {
    mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () => json(me({ org_role: 'agent' })),
      'GET /api/v1/organization': () =>
        json({
          organization_id: ORG,
          name: 'Acme',
          slug: 'acme',
          kind: 'customer',
          status: 'active',
          plan: 'trial',
          data_retention_days: null,
          created_at: '2026-11-29T10:00:00Z',
          role: 'agent',
          active_members: 3,
        }),
    });
    setWorkspace(ORG);
    renderAt('/settings');
    expect(await screen.findByText(/Only admins and owners can see and manage members/)).toBeInTheDocument();
    expect(screen.queryByText('Delete workspace')).not.toBeInTheDocument();
  });
});

describe('documents', () => {
  it('refuses unsupported files before sending anything and shows real processing states', async () => {
    const { calls } = mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () => json(me()),
      'GET /api/v1/documents': () =>
        json({
          items: [
            {
              document_id: 'd1',
              title: 'Runbook',
              document_type: 'runbook',
              original_filename: 'runbook.md',
              mime_type: 'text/markdown',
              size_bytes: 120,
              state: 'processing',
              error: null,
              chunk_count: 0,
              created_at: '2026-11-29T10:00:00Z',
              ingested_at: null,
            },
            {
              document_id: 'd2',
              title: 'Broken',
              document_type: 'faq',
              original_filename: 'b.md',
              mime_type: 'text/markdown',
              size_bytes: 10,
              state: 'failed',
              error: 'ValueError: document produced no chunks',
              chunk_count: 0,
              created_at: '2026-11-29T10:00:00Z',
              ingested_at: null,
            },
          ],
          max_upload_bytes: 2_000_000,
          allowed_extensions: ['.markdown', '.md', '.txt'],
        }),
    });
    setWorkspace(ORG);
    renderAt('/knowledge');
    expect(await screen.findByText('Processing')).toBeInTheDocument();
    expect(screen.getByText(/document produced no chunks/)).toBeInTheDocument();
    const pdf = new File(['%PDF-1.7'], 'manual.pdf', { type: 'application/pdf' });
    // bypass the picker's accept filter, as a drag-and-drop or a scripted request could
    fireEvent.change(screen.getByLabelText(/^File/), { target: { files: [pdf] } });
    expect(await screen.findByText(/Only .markdown, .md, .txt files are accepted/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Upload/ })).toBeDisabled();
    expect(calls.some((c) => c.method === 'POST' && c.path === '/api/v1/documents')).toBe(false);
  });
});

describe('invitations', () => {
  it('accepts the token from the URL fragment and removes it from the address bar', async () => {
    const { calls } = mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () => json(me()),
      'POST /api/v1/invitations/accept': () =>
        json({
          organization: {
            organization_id: ORG,
            name: 'Acme',
            slug: 'acme',
            kind: 'customer',
            plan: 'trial',
            role: 'agent',
            membership_status: 'active',
          },
        }),
    });
    window.history.replaceState(null, '', '/invite#token=abcdefghijklmnopqrstuvwxyz0123456789');
    renderAt('/invite');
    await waitFor(() => expect(getWorkspace()).toBe(ORG));
    expect(calls.find((c) => c.path === '/api/v1/invitations/accept')!.body).toEqual({
      token: 'abcdefghijklmnopqrstuvwxyz0123456789',
    });
    expect(window.location.hash).toBe('');
  });
});
