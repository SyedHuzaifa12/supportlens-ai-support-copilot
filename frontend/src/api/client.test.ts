import { describe, expect, it, vi } from 'vitest';
import { apiError, json, mockApi } from '../test/mockApi';
import { completedRun, ticketSummaries } from '../test/fixtures';
import { ApiError, apiConfig, apiRequest } from './client';
import { decideAction, getReadiness, getRun, listTickets } from './endpoints';

async function caught(p: Promise<unknown>): Promise<ApiError> {
  try {
    await p;
  } catch (e) {
    expect(e).toBeInstanceOf(ApiError);
    return e as ApiError;
  }
  throw new Error('expected a rejection');
}

describe('apiRequest error handling', () => {
  it.each([
    [401, 'UNAUTHENTICATED', 'Unknown or inactive demo user.'],
    [403, 'FORBIDDEN', 'Your role does not permit this operation.'],
    [404, 'RUN_NOT_FOUND', 'Analysis run not found.'],
    [409, 'ACTION_ALREADY_PROCESSED', 'This action was already executed.'],
    [422, 'VALIDATION_ERROR', 'Request validation failed.'],
    [429, 'RATE_LIMITED', 'Slow down.'],
    [500, 'INTERNAL_ERROR', 'An internal error occurred.'],
    [503, 'LLM_NOT_CONFIGURED', 'Live analysis is unavailable.'],
  ])('parses the backend error envelope for HTTP %i', async (status, code, message) => {
    mockApi({ 'GET /api/v1/runs/x': () => apiError(status, code, message) });
    const e = await caught(getRun('x'));
    expect(e.kind).toBe('http');
    expect(e.status).toBe(status);
    expect(e.code).toBe(code);
    expect(e.message).toBe(message);
    expect(e.requestId).toBe('req-test-123');
    expect(e.isUnreachable).toBe(false);
  });

  it('keeps validation details (field locations, never values)', async () => {
    mockApi({
      'GET /api/v1/tickets': () =>
        apiError(422, 'VALIDATION_ERROR', 'Request validation failed.', [
          { loc: ['query', 'limit'], msg: 'too big' },
        ]),
    });
    const e = await caught(listTickets({ limit: 999 }));
    expect(e.details).toEqual([{ loc: ['query', 'limit'], msg: 'too big' }]);
  });

  it('treats a 5xx without the backend envelope as an unreachable backend (proxy/gateway)', async () => {
    mockApi({ 'GET /api/v1/tickets': () => ({ status: 502, raw: '' }) });
    const e = await caught(listTickets());
    expect(e.status).toBe(502);
    expect(e.code).toBeNull();
    expect(e.isUnreachable).toBe(true);
  });

  it('reports a network failure distinctly from an empty answer', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))),
    );
    const e = await caught(listTickets());
    expect(e.kind).toBe('network');
    expect(e.isUnreachable).toBe(true);
  });

  it('times out with kind "timeout"', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_u: unknown, init?: RequestInit) =>
          new Promise((_res, rej) =>
            init?.signal?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError'))),
          ),
      ),
    );
    const p = caught(apiRequest('/health', (x) => x, { timeoutMs: 1000 }));
    await vi.advanceTimersByTimeAsync(1001);
    const e = await p;
    vi.useRealTimers();
    expect(e.kind).toBe('timeout');
  });

  it('reports caller cancellation as "aborted"', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_u: unknown, init?: RequestInit) =>
          new Promise((_res, rej) =>
            init?.signal?.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError'))),
          ),
      ),
    );
    const c = new AbortController();
    const p = caught(listTickets({}, c.signal));
    c.abort();
    expect((await p).kind).toBe('aborted');
  });

  it('rejects unreadable JSON and contract mismatches as invalid_response', async () => {
    mockApi({ 'GET /api/v1/runs/a': () => ({ status: 200, raw: '<html>oops' }) });
    expect((await caught(getRun('a'))).kind).toBe('invalid_response');
    mockApi({ 'GET /api/v1/tickets': () => json({ items: [{ id: 1 }], limit: 50, offset: 0 }) });
    const e = await caught(listTickets());
    expect(e.kind).toBe('invalid_response');
    expect(e.message).toContain('tickets.items[0]');
  });

  it('accepts the 503 readiness document as data', async () => {
    mockApi({
      'GET /ready': () =>
        json(
          { status: 'not_ready', service: 'supportlens', checks: [{ name: 'database', status: 'failed' }] },
          503,
        ),
    });
    const r = await getReadiness();
    expect(r.status).toBe('not_ready');
  });
});

describe('request shape', () => {
  it('never sends tenant or role values and sends no demo header by default', async () => {
    const { calls } = mockApi({
      'GET /api/v1/tickets': () => json({ items: ticketSummaries, limit: 50, offset: 0 }),
    });
    await listTickets({ status: 'open', limit: 50 });
    const req = calls[0]!;
    expect(req.query.get('status')).toBe('open');
    expect([...req.query.keys()].sort()).toEqual(['limit', 'status']);
    expect(req.headers['X-Demo-User']).toBeUndefined();
  });

  it('sends X-Demo-User only when VITE_DEMO_USER is configured', async () => {
    const before = apiConfig.demoUser;
    apiConfig.demoUser = 'noah.admin@northstar.example';
    try {
      const { calls } = mockApi({ 'GET /api/v1/runs/r': () => json(completedRun()) });
      await getRun('r');
      expect(calls[0]!.headers['X-Demo-User']).toBe('noah.admin@northstar.example');
    } finally {
      apiConfig.demoUser = before;
    }
  });

  it('sends exactly decision, reason and the idempotency key (body and header match)', async () => {
    const { calls } = mockApi({
      'POST /api/v1/runs/r/actions/a/decision': () =>
        json({
          action: {
            action_id: 'a',
            run_id: 'r',
            action_type: 'create_escalation',
            approval_status: 'executed',
            risk_level: 'low',
            parameters: {},
          },
          idempotent_replay: false,
        }),
    });
    await decideAction('r', 'a', {
      decision: 'approve',
      reason: 'Looks right.',
      idempotencyKey: 'ui:approve:abc12345',
    });
    expect(calls[0]!.body).toEqual({
      decision: 'approve',
      reason: 'Looks right.',
      idempotency_key: 'ui:approve:abc12345',
    });
    expect(calls[0]!.headers['Idempotency-Key']).toBe('ui:approve:abc12345');
  });
});
