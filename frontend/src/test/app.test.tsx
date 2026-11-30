import { act, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import {
  ACTION_ID,
  RUN_NEW,
  RUN_OK,
  T1,
  T2,
  completedRun,
  evidenceAgentTrace,
  pendingAction,
  runSummaries,
  ticketSummaries,
} from './fixtures';
import { apiError, deferred, json, mockApi, type MockResponse } from './mockApi';
import { baseRoutes, currentLocation, renderAt } from './render';

describe('routing and shell', () => {
  it('redirects / to Overview and navigates with the sidebar', async () => {
    mockApi(baseRoutes());
    const { user } = renderAt('/');
    expect(await screen.findByRole('heading', { name: 'Overview', level: 1 })).toBeInTheDocument();
    await user.click(screen.getAllByRole('link', { name: /Tickets/ })[0]!);
    expect(await screen.findByRole('heading', { name: 'Tickets', level: 1 })).toBeInTheDocument();
    expect(currentLocation).toBe('/tickets');
  });

  it('shows a not-found page for unknown routes', async () => {
    mockApi(baseRoutes());
    renderAt('/does-not-exist');
    expect(await screen.findByText('Page not found')).toBeInTheDocument();
  });

  it('shows a real connection status from /health and /ready', async () => {
    mockApi(baseRoutes());
    renderAt('/overview');
    expect(await screen.findByRole('button', { name: /API ready/ })).toBeInTheDocument();
  });

  it('distinguishes an unreachable backend from "no tickets"', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))),
    );
    renderAt('/tickets');
    expect(await screen.findByText('Backend unreachable')).toBeInTheDocument();
    expect(await screen.findByRole('button', { name: /API unreachable/ })).toBeInTheDocument();
  });

  it('shows an empty state when the API returns no tickets', async () => {
    mockApi({ ...baseRoutes(), 'GET /api/v1/tickets': () => json({ items: [], limit: 50, offset: 0 }) });
    renderAt('/tickets');
    expect(await screen.findByText('No tickets yet')).toBeInTheDocument();
  });

  it('opens the responsive navigation drawer', async () => {
    mockApi(baseRoutes());
    const { user } = renderAt('/tickets');
    await user.click(screen.getByRole('button', { name: 'Open navigation' }));
    const drawer = await screen.findByRole('dialog', { name: 'Navigation' });
    expect(within(drawer).getByRole('link', { name: /Audit/ })).toBeInTheDocument();
    await user.click(within(drawer).getByRole('link', { name: /Audit/ }));
    expect(currentLocation).toBe('/audit');
  });
});

describe('tickets', () => {
  it('filters by status on the server and searches the loaded page on the client', async () => {
    const { calls } = mockApi(baseRoutes());
    const { user } = renderAt('/tickets');
    expect(await screen.findByText('CRM contact sync stopped')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /^Resolved/ }));
    await waitFor(() =>
      expect(calls.some((c) => c.path === '/api/v1/tickets' && c.query.get('status') === 'resolved')).toBe(
        true,
      ),
    );
    await user.click(screen.getByRole('button', { name: /^All/ }));
    await user.type(screen.getByLabelText('Search tickets on this page'), 'delta');
    expect(await screen.findByText('Contact data looks off')).toBeInTheDocument();
    expect(screen.queryByText('CRM contact sync stopped')).not.toBeInTheDocument();
    expect(currentLocation).toContain('q=delta');
  });

  it('opens a ticket in the investigation route with its real id', async () => {
    mockApi(baseRoutes());
    const { user } = renderAt('/tickets');
    await user.click(await screen.findByRole('link', { name: 'NS-1001' }));
    expect(currentLocation).toBe(`/tickets/${T1}`);
    expect(
      await screen.findByRole('heading', { name: 'CRM contact sync stopped', level: 1 }),
    ).toBeInTheDocument();
  });
});

describe('investigation', () => {
  it('renders the persisted run: diagnosis, evidence ledger and verification', async () => {
    mockApi(baseRoutes());
    const { user } = renderAt(`/tickets/${T1}`);
    expect(await screen.findByText(/OAuth refresh token expired/)).toBeInTheDocument();
    expect(screen.getByText(/Grounding check passed/)).toBeInTheDocument();
    // evidence ledger: E1/E2 customer data, K1 knowledge
    const side = screen.getByRole('complementary', { name: 'Evidence' });
    expect(within(side).getByRole('button', { name: /Inspect E1/ })).toBeInTheDocument();
    expect(within(side).getByRole('button', { name: /Inspect K1/ })).toBeInTheDocument();
    // a citation opens the source inspector with returned fields only
    await user.click(screen.getAllByRole('button', { name: /Evidence K1/ })[0]!);
    const drawer = await screen.findByRole('dialog', { name: 'Source K1' });
    expect(within(drawer).getByText('KB-RUNBOOK-AUTH-001')).toBeInTheDocument();
    expect(within(drawer).getByText('Connector status is auth_expired.')).toBeInTheDocument();
  });

  it('shows optional agents as not run when the run has no agentic trace', async () => {
    mockApi(baseRoutes());
    const { user } = renderAt(`/tickets/${T1}`);
    await screen.findByText(/OAuth refresh token expired/);
    await user.click(screen.getByRole('button', { name: /Technical details Workflow steps/ }));
    expect(screen.getByText(/No agentic trace on this run/)).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: 'Customer evidence' }));
    expect(screen.getByText(/Evidence Agent: did not run/)).toBeInTheDocument();
    expect(screen.queryByText('get_integration_status')).not.toBeInTheDocument();
  });

  it('shows only the tool calls the server returned when the Evidence Agent ran', async () => {
    mockApi({
      ...baseRoutes(),
      'GET /api/v1/runs/:id': () =>
        json(completedRun({ agentic: evidenceAgentTrace, tool_calls: evidenceAgentTrace.tool_calls })),
    });
    const { user } = renderAt(`/tickets/${T1}`);
    await screen.findByText(/OAuth refresh token expired/);
    await user.click(screen.getByRole('button', { name: /Technical details Workflow steps/ }));
    await user.click(screen.getByRole('tab', { name: 'Customer evidence' }));
    expect(screen.getByText('get_integration_status')).toBeInTheDocument();
    expect(screen.getByText('get_sync_events')).toBeInTheDocument();
    expect(screen.getByText(/rejected arguments: tenant_id/)).toBeInTheDocument();
  });

  it('shows a failed run distinctly with the server’s safe message', async () => {
    mockApi(baseRoutes());
    renderAt(`/tickets/${T1}?run=${runSummaries[1]!.run_id}`);
    expect(await screen.findByText(/This run stopped before a diagnosis was saved/)).toBeInTheDocument();
    expect(screen.getByText(/You’re viewing an earlier run/)).toBeInTheDocument();
    expect(screen.getAllByText(/LLM_PROVIDER_ERROR/).length).toBeGreaterThan(0);
    expect(screen.getByText('No resolution')).toBeInTheDocument();
  });

  it('presents an insufficient-evidence run as a clarification, without a fix', async () => {
    const base = completedRun();
    mockApi({
      ...baseRoutes(),
      'GET /api/v1/runs/:id': () =>
        json(
          completedRun({
            diagnosis: {
              ...base.diagnosis!,
              status: 'INSUFFICIENT_EVIDENCE',
              hypotheses: [],
              overall_confidence: 'LOW',
              missing_evidence: ['connector_status'],
              recommended_follow_up_questions: ['Which integration are you using?'],
            },
          }),
        ),
    });
    renderAt(`/tickets/${T1}`);
    expect(await screen.findByRole('heading', { name: 'Information to request' })).toBeInTheDocument();
    expect(screen.getByText(/No fix is proposed/)).toBeInTheDocument();
    expect(screen.getByText('Which integration are you using?')).toBeInTheDocument();
  });

  it('shows a not-found state for a ticket the API does not return (cross-tenant looks the same)', async () => {
    mockApi({
      ...baseRoutes(),
      'GET /api/v1/tickets/:id': () => apiError(404, 'TICKET_NOT_FOUND', 'Ticket not found.'),
    });
    renderAt(`/tickets/${T2}`);
    expect(await screen.findByText('Not found')).toBeInTheDocument();
    expect(screen.getByText(/belongs to another tenant/)).toBeInTheDocument();
  });

  it('keeps draft edits local and labels them as not saved', async () => {
    mockApi(baseRoutes());
    const { user } = renderAt(`/tickets/${T1}`);
    await screen.findByText(/OAuth refresh token expired/);
    await user.click(screen.getByRole('button', { name: /Edit locally/ }));
    await user.type(screen.getByLabelText(/Edit response draft/), ' Extra line.');
    expect(screen.getByText(/Local draft — not saved to the backend/)).toBeInTheDocument();
  });
});

describe('analysis run lifecycle', () => {
  it('starts one synchronous analysis, blocks duplicates, then shows the server’s run', async () => {
    const pending = deferred<MockResponse>();
    let runs: typeof runSummaries = [];
    const routes = baseRoutes();
    const { calls } = mockApi({
      ...routes,
      'GET /api/v1/tickets/:id/runs': (r) => json({ ticket_id: r.path.split('/')[4], limit: 20, runs }),
      'POST /api/v1/tickets/:id/analyse': () => pending.promise,
      'GET /api/v1/runs/:id': () => json(completedRun({ run_id: RUN_NEW })),
    });
    const { user } = renderAt(`/tickets/${T2}`);
    expect(await screen.findByText('Not analysed yet')).toBeInTheDocument();
    await user.click(screen.getAllByRole('button', { name: /Run analysis/ })[0]!);
    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByText(/synchronously/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole('button', { name: /Start analysis/ }));
    // in flight: header button disabled, no step-by-step progress invented
    const busy = await screen.findByRole('button', { name: /Analysing…/ });
    expect(busy).toBeDisabled();
    expect(screen.getByText('Analysis in progress')).toBeInTheDocument();
    const posts = calls.filter((c) => c.method === 'POST');
    expect(posts).toHaveLength(1);
    expect(posts[0]!.body).toEqual({ force_refresh: false });
    // the server answers
    runs = [{ ...runSummaries[0]!, run_id: RUN_NEW, ticket_id: T2 }];
    await act(async () => {
      pending.resolve(
        json({
          run_id: RUN_NEW,
          ticket_id: T2,
          status: 'COMPLETED_AWAITING_REVIEW',
          reused: false,
          error: null,
        }),
      );
    });
    expect(await screen.findByText('Analysis complete')).toBeInTheDocument();
    await waitFor(() => expect(currentLocation).toBe(`/tickets/${T2}?run=${RUN_NEW}`));
    expect(await screen.findByText(/OAuth refresh token expired/)).toBeInTheDocument();
    expect(calls.filter((c) => c.method === 'POST')).toHaveLength(1);
  });

  it('reports a 503 LLM_NOT_CONFIGURED without creating anything', async () => {
    mockApi({
      ...baseRoutes(),
      'POST /api/v1/tickets/:id/analyse': () =>
        apiError(503, 'LLM_NOT_CONFIGURED', 'Live analysis is unavailable: no key.'),
    });
    const { user } = renderAt(`/tickets/${T1}`);
    await screen.findByText(/OAuth refresh token expired/);
    await user.click(screen.getByRole('button', { name: /Re-run analysis/ }));
    await user.click(
      within(await screen.findByRole('dialog')).getByRole('button', { name: /Start analysis/ }),
    );
    expect(await screen.findByText('Analysis not started')).toBeInTheDocument();
    expect(screen.getByText(/LLM_NOT_CONFIGURED/)).toBeInTheDocument();
  });

  it('warns on an ambiguous network failure instead of retrying the POST', async () => {
    const { calls } = mockApi({
      ...baseRoutes(),
      'POST /api/v1/tickets/:id/analyse': () => {
        throw new TypeError('Failed to fetch');
      },
    });
    const { user } = renderAt(`/tickets/${T1}`);
    await screen.findByText(/OAuth refresh token expired/);
    await user.click(screen.getByRole('button', { name: /Re-run analysis/ }));
    await user.click(
      within(await screen.findByRole('dialog')).getByRole('button', { name: /Start analysis/ }),
    );
    expect(await screen.findByText('Connection lost during analysis')).toBeInTheDocument();
    expect(calls.filter((c) => c.method === 'POST')).toHaveLength(1);
  });
});

describe('human review of simulated actions', () => {
  function withPending(
    decide: (body: unknown, headers: Record<string, string>) => MockResponse | Promise<MockResponse>,
  ) {
    let state = pendingAction();
    const api = mockApi({
      ...baseRoutes(),
      'GET /api/v1/runs/:id': () => json(completedRun({ proposed_actions: [state] })),
      [`POST /api/v1/runs/${RUN_OK}/actions/${ACTION_ID}/decision`]: async (r) => {
        const res = await decide(r.body, r.headers);
        if ((res.status ?? 200) < 300) state = (res.body as { action: typeof state }).action;
        return res;
      },
    });
    return api;
  }

  it('requires an explicit confirmation with a reason, then shows the server’s outcome', async () => {
    const { calls } = withPending((body) =>
      json({
        action: pendingAction({
          approval_status: 'executed',
          decision: 'approve',
          decision_reason: (body as { reason: string }).reason,
        }),
        idempotent_replay: false,
      }),
    );
    const { user } = renderAt(`/tickets/${T1}`);
    expect(
      await screen.findByText('Simulated action — no external system is changed.', { exact: false }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /Approve…/ }));
    const dialog = await screen.findByRole('dialog');
    const submit = within(dialog).getByRole('button', { name: /Approve and run simulation/ });
    expect(submit).toBeDisabled();
    await user.type(within(dialog).getByLabelText(/Reason/), 'ok');
    expect(submit).toBeDisabled();
    await user.type(within(dialog).getByLabelText(/Reason/), ' — escalate');
    await user.click(submit);
    expect(await screen.findByText(/executed \(simulated\)/)).toBeInTheDocument();
    const post = calls.find((c) => c.method === 'POST')!;
    expect(post.body).toMatchObject({ decision: 'approve', reason: 'ok — escalate' });
    expect((post.body as { idempotency_key: string }).idempotency_key).toBe(post.headers['Idempotency-Key']);
    expect(Object.keys(post.body as object).sort()).toEqual(['decision', 'idempotency_key', 'reason']);
    // refetched authoritative state
    expect(await screen.findByText('Executed · simulated')).toBeInTheDocument();
  });

  it('shows a 403 from the server without changing anything', async () => {
    withPending(() => apiError(403, 'FORBIDDEN', 'Your role does not permit this operation.'));
    const { user } = renderAt(`/tickets/${T1}`);
    await user.click(await screen.findByRole('button', { name: /Approve…/ }));
    const dialog = await screen.findByRole('dialog');
    await user.type(within(dialog).getByLabelText(/Reason/), 'approve it');
    await user.click(within(dialog).getByRole('button', { name: /Approve and run simulation/ }));
    expect(await within(dialog).findByText(/Your role does not permit this operation/)).toBeInTheDocument();
    expect(within(dialog).getByText('FORBIDDEN')).toBeInTheDocument();
    expect(screen.getByText('Awaiting approval')).toBeInTheDocument();
  });

  it('shows a 409 conflict and reloads the state', async () => {
    const { calls } = withPending(() =>
      apiError(409, 'ACTION_ALREADY_PROCESSED', 'This action was already executed.'),
    );
    const { user } = renderAt(`/tickets/${T1}`);
    await user.click(await screen.findByRole('button', { name: /Approve…/ }));
    const dialog = await screen.findByRole('dialog');
    await user.type(within(dialog).getByLabelText(/Reason/), 'approve it');
    await user.click(within(dialog).getByRole('button', { name: /Approve and run simulation/ }));
    expect(await within(dialog).findByText(/already executed/)).toBeInTheDocument();
    await waitFor(() =>
      expect(
        calls.filter((c) => c.method === 'GET' && c.path === `/api/v1/runs/${RUN_OK}`).length,
      ).toBeGreaterThan(1),
    );
  });

  it('retries an ambiguous failure with the same idempotency key', async () => {
    let n = 0;
    const { calls } = withPending(() => {
      n += 1;
      if (n === 1) throw new TypeError('Failed to fetch');
      return json({ action: pendingAction({ approval_status: 'executed' }), idempotent_replay: true });
    });
    const { user } = renderAt(`/tickets/${T1}`);
    await user.click(await screen.findByRole('button', { name: /Approve…/ }));
    const dialog = await screen.findByRole('dialog');
    await user.type(within(dialog).getByLabelText(/Reason/), 'approve it');
    await user.click(within(dialog).getByRole('button', { name: /Approve and run simulation/ }));
    expect(await within(dialog).findByText(/The outcome is unknown/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole('button', { name: /Retry with the same key/ }));
    expect(await screen.findByText('Already recorded')).toBeInTheDocument();
    const keys = calls
      .filter((c) => c.method === 'POST')
      .map((c) => (c.body as { idempotency_key: string }).idempotency_key);
    expect(keys).toHaveLength(2);
    expect(keys[0]).toBe(keys[1]);
  });

  it('rejects with a reason and never executes', async () => {
    const { calls } = withPending(() =>
      json({
        action: pendingAction({
          approval_status: 'rejected',
          decision: 'reject',
          decision_reason: 'Wait for the customer.',
        }),
        idempotent_replay: false,
      }),
    );
    const { user } = renderAt(`/tickets/${T1}`);
    await user.click(await screen.findByRole('button', { name: /Reject…/ }));
    const dialog = await screen.findByRole('dialog');
    await user.type(within(dialog).getByLabelText(/Reason/), 'Wait for the customer.');
    await user.click(within(dialog).getByRole('button', { name: /Reject action/ }));
    expect(await screen.findByText(/rejected/, { selector: '.t-title' })).toBeInTheDocument();
    expect((calls.find((c) => c.method === 'POST')!.body as { decision: string }).decision).toBe('reject');
    // both the server-confirmed toast and the refetched action card say so
    expect((await screen.findAllByText(/Nothing was executed/)).length).toBe(2);
    expect(await screen.findByText('Rejected', { selector: '.badge' })).toBeInTheDocument();
  });
});

describe('overview', () => {
  it('derives counts and the review queue from fetched data and labels the scope', async () => {
    mockApi({
      ...baseRoutes(),
      'GET /api/v1/runs/:id': () => json(completedRun({ proposed_actions: [pendingAction()] })),
    });
    renderAt('/overview');
    expect(await screen.findByText('Decide: create escalation (simulated)')).toBeInTheDocument();
    expect(screen.getAllByText(`of ${ticketSummaries.length} tickets in this workspace`).length).toBe(4);
    expect(screen.getByText('Not analysed yet')).toBeInTheDocument();
  });
});
