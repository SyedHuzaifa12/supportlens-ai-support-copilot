import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiRequest, setAuthHooks } from '../api/client';
import { getHealth, listTickets } from '../api/endpoints';
import { parseIdentity } from '../api/guards';
import { AuthGate } from '../app/App';
import { AuthContext, type AuthState } from '../auth/authContext';
import { looksLikeSecretKey, resolveAuthConfig } from '../auth/config';
import { ACTION_ID, RUN_OK, T1, completedRun, pendingAction } from './fixtures';
import { apiError, json, mockApi } from './mockApi';
import { baseRoutes, renderAt } from './render';

const b64 = (o: unknown) => btoa(JSON.stringify(o)).replace(/=+$/, '');
const fakeJwt = (payload: unknown) => `${b64({ alg: 'HS256', typ: 'JWT' })}.${b64(payload)}.sig`;

const READ_ONLY_ME = {
  auth_mode: 'supabase',
  principal: 'public_demo_visitor',
  is_anonymous: true,
  read_only: true,
  tenant_slug: 'tenant_northstar',
  role: 'support_agent',
  email: null,
  capabilities: { start_analysis: false, decide_actions: false },
  notice:
    'The public demo is read-only: starting analyses and approving or rejecting actions are disabled for demo visitors.',
};

afterEach(() => setAuthHooks(null));

describe('public auth configuration', () => {
  it('recognises secret keys that must never reach the browser', () => {
    expect(looksLikeSecretKey('sb_secret_abc123')).toBe(true);
    expect(looksLikeSecretKey(fakeJwt({ role: 'service_role', iss: 'supabase' }))).toBe(true);
    expect(looksLikeSecretKey('sb_publishable_abc123')).toBe(false);
    expect(looksLikeSecretKey(fakeJwt({ role: 'anon', iss: 'supabase' }))).toBe(false);
  });

  it('refuses unsafe or incomplete configuration', () => {
    expect(resolveAuthConfig('', '')).toMatchObject({ enabled: false, problem: null });
    expect(resolveAuthConfig('https://abc.supabase.co', '').problem).toMatch(/half-configured/);
    expect(resolveAuthConfig('https://abc.supabase.co', 'sb_secret_x').problem).toMatch(/secret/);
    expect(resolveAuthConfig('https://abc.supabase.co/auth/v1', 'sb_publishable_x').problem).toMatch(
      /origin/,
    );
    expect(resolveAuthConfig('https://abc.supabase.co', 'sb_publishable_x')).toMatchObject({
      enabled: true,
      problem: null,
    });
  });
});

describe('API client with a signed-in session', () => {
  it('sends the bearer token on API calls and never the demo selector', async () => {
    const { calls } = mockApi(baseRoutes());
    setAuthHooks({ getAccessToken: async () => 'access-token-1', onUnauthorized: vi.fn() });
    await listTickets();
    expect(calls[0]!.headers.Authorization).toBe('Bearer access-token-1');
    expect(calls[0]!.headers['X-Demo-User']).toBeUndefined();
  });

  it('does not attach the token to the public health probe', async () => {
    const { calls } = mockApi(baseRoutes());
    setAuthHooks({ getAccessToken: async () => 'access-token-1', onUnauthorized: vi.fn() });
    await getHealth();
    expect(calls[0]!.headers.Authorization).toBeUndefined();
  });

  it('signals an expired session on 401 so the app returns to sign-in', async () => {
    mockApi({ 'GET /api/v1/tickets': () => apiError(401, 'UNAUTHENTICATED', 'Your session has expired.') });
    const onUnauthorized = vi.fn();
    setAuthHooks({ getAccessToken: async () => 'stale', onUnauthorized });
    await expect(listTickets()).rejects.toMatchObject({ status: 401 });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it('still sends the request (and lets the server refuse it) when no token is available', async () => {
    const { calls } = mockApi({
      'GET /api/v1/tickets': () => apiError(401, 'UNAUTHENTICATED', 'Sign in to the demo to continue.'),
    });
    setAuthHooks({
      getAccessToken: async () => {
        throw new Error('storage unavailable');
      },
      onUnauthorized: vi.fn(),
    });
    await expect(apiRequest('/api/v1/tickets', (j) => j)).rejects.toMatchObject({ status: 401 });
    expect(calls[0]!.headers.Authorization).toBeUndefined();
  });

  it('validates the identity document', () => {
    expect(parseIdentity(READ_ONLY_ME).read_only).toBe(true);
    expect(() => parseIdentity({ ...READ_ONLY_ME, capabilities: {} })).toThrow();
    expect(() => parseIdentity({ ...READ_ONLY_ME, principal: 'admin' })).toThrow();
  });
});

function gateWith(state: Partial<AuthState>) {
  const value: AuthState = {
    status: 'signed_out',
    error: null,
    busy: false,
    isAnonymous: false,
    email: null,
    signInDemo: vi.fn(async () => undefined),
    signOut: vi.fn(async () => undefined),
    sendEmailCode: vi.fn(async () => true),
    verifyEmailCode: vi.fn(async () => true),
    signInWithGoogle: vi.fn(async () => undefined),
    convertAnonymous: vi.fn(async () => true),
    confirmConversion: vi.fn(async () => true),
    ...state,
  };
  render(
    <MemoryRouter>
      <AuthContext.Provider value={value}>
        <AuthGate>
          <div>workspace content</div>
        </AuthGate>
      </AuthContext.Provider>
    </MemoryRouter>,
  );
  return value;
}

describe('sign-in gate', () => {
  it('shows the landing page and launches an anonymous demo session', async () => {
    const value = gateWith({ status: 'signed_out' });
    expect(screen.queryByText('workspace content')).not.toBeInTheDocument();
    expect(screen.getByText(/Synthetic data only/)).toBeInTheDocument();
    expect(screen.getByText(/Read-only public demo/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Launch demo/ }));
    expect(value.signInDemo).toHaveBeenCalledTimes(1);
  });

  it('renders the workspace once signed in, or when sign-in is not configured', () => {
    gateWith({ status: 'signed_in' });
    expect(screen.getByText('workspace content')).toBeInTheDocument();
  });

  it('refuses to start with an unsafe configuration', () => {
    gateWith({ status: 'misconfigured', error: 'Refusing to start: secret key.' });
    expect(screen.getByRole('button', { name: /Launch demo/ })).toBeDisabled();
    expect(screen.getByRole('alert')).toHaveTextContent('Refusing to start');
  });

  it('shows sign-in errors honestly', () => {
    gateWith({ status: 'signed_out', error: 'Demo sign-in is not enabled for this deployment yet.' });
    expect(screen.getByRole('alert')).toHaveTextContent('not enabled');
  });
});

describe('read-only public demo visitor', () => {
  it('disables analysis and decisions with the server’s reason, and never posts', async () => {
    const { calls } = mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () => json(READ_ONLY_ME),
      'GET /api/v1/runs/:id': () => json(completedRun({ proposed_actions: [pendingAction()] })),
      [`POST /api/v1/runs/${RUN_OK}/actions/${ACTION_ID}/decision`]: () =>
        apiError(403, 'DEMO_READ_ONLY', 'read-only'),
    });
    const { user } = renderAt(`/tickets/${T1}`);
    const approve = await screen.findByRole('button', { name: /Approve…/ });
    // the identity query may answer after the run: wait for the server's capability to apply
    await vi.waitFor(() => expect(approve).toBeDisabled());
    expect(screen.getByRole('button', { name: /Reject…/ })).toBeDisabled();
    const card = approve.closest('.action-card') as HTMLElement;
    expect(within(card).getByRole('note')).toHaveTextContent(/read-only/);
    const rerun = screen.getByRole('button', { name: /Re-run analysis/ });
    expect(rerun).toBeDisabled();
    await user.click(approve);
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(calls.filter((c) => c.method === 'POST')).toHaveLength(0);
  });

  it('keeps controls enabled for a development identity the server allows to write', async () => {
    mockApi({
      ...baseRoutes(),
      'GET /api/v1/me': () =>
        json({
          ...READ_ONLY_ME,
          auth_mode: 'demo_header',
          principal: 'demo_user',
          is_anonymous: false,
          read_only: false,
          email: 'ava.agent@northstar.example',
          capabilities: { start_analysis: true, decide_actions: true },
          notice: null,
        }),
      'GET /api/v1/runs/:id': () => json(completedRun({ proposed_actions: [pendingAction()] })),
    });
    renderAt(`/tickets/${T1}`);
    expect(await screen.findByRole('button', { name: /Approve…/ })).toBeEnabled();
    expect(screen.getByRole('button', { name: /Re-run analysis/ })).toBeEnabled();
  });
});
