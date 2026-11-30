/**
 * TEST-ONLY mocked HTTP boundary: replaces global fetch with a small router. Each handler receives the method,
 * path, query and parsed body, and returns { status, body, headers } or throws to simulate a network failure.
 */
import { vi } from 'vitest';

export interface MockRequest {
  method: string;
  path: string;
  query: URLSearchParams;
  body: unknown;
  headers: Record<string, string>;
}
export interface MockResponse {
  status?: number;
  body?: unknown;
  raw?: string;
  headers?: Record<string, string>;
}
export type Handler = (req: MockRequest) => MockResponse | Promise<MockResponse>;

export function json(body: unknown, status = 200): MockResponse {
  return { status, body };
}
export function apiError(status: number, code: string, message: string, details?: unknown): MockResponse {
  return {
    status,
    body: { error: { code, message, request_id: 'req-test-123', ...(details ? { details } : {}) } },
  };
}

export function mockApi(routes: Record<string, Handler>) {
  const calls: MockRequest[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://localhost');
    const method = (init?.method ?? 'GET').toUpperCase();
    const headers = Object.fromEntries(Object.entries((init?.headers as Record<string, string>) ?? {}));
    const req: MockRequest = {
      method,
      path: url.pathname,
      query: url.searchParams,
      body: parseBody(init?.body),
      headers,
    };
    calls.push(req);
    const key = `${method} ${url.pathname}`;
    const handler = routes[key] ?? Object.entries(routes).find(([k]) => matchPattern(k, key))?.[1];
    if (init?.signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    if (!handler)
      return new Response(JSON.stringify({ error: { code: 'NOT_FOUND', message: `No mock for ${key}` } }), {
        status: 404,
      });
    const res = await handler(req);
    const text = res.raw ?? (res.body === undefined ? '' : JSON.stringify(res.body));
    // a 204/205/304 Response must not have a body
    return new Response([204, 205, 304].includes(res.status ?? 200) ? null : text, {
      status: res.status ?? 200,
      headers: { 'Content-Type': 'application/json', 'X-Request-ID': 'req-test-123', ...(res.headers ?? {}) },
    });
  });
  vi.stubGlobal('fetch', fetchMock);
  return { calls, fetchMock };
}

function parseBody(body: BodyInit | null | undefined): unknown {
  if (body === undefined || body === null) return undefined;
  if (typeof body !== 'string') return body; // raw upload (Blob/File)
  try {
    return JSON.parse(body);
  } catch {
    return body; // raw text (e.g. CSV)
  }
}

/** "GET /api/v1/runs/:id" style patterns. */
function matchPattern(pattern: string, actual: string): boolean {
  const p = pattern.split('/');
  const a = actual.split('/');
  if (p.length !== a.length) return false;
  return p.every((seg, i) => seg.startsWith(':') || seg === a[i]);
}

/** A promise you resolve later (to hold a request "in flight"). */
export function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}
