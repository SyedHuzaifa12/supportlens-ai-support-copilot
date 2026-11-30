/**
 * The single HTTP client for the FastAPI backend.
 *
 * - Base URL from VITE_API_BASE_URL (empty = same origin, proxied by Vite in development).
 * - With Supabase sign-in configured, every /api request carries `Authorization: Bearer <access token>`
 *   from the registered token provider and X-Demo-User is never sent. Without it (local development
 *   only), X-Demo-User is sent when VITE_DEMO_USER is set (a selector, not authentication). Never sends
 *   tenant, role or permission values: the server derives them.
 * - Every failure becomes an ApiError with a kind the UI can branch on; the backend error envelope
 *   {"error": {code, message, request_id, details}} is parsed when present.
 * - Responses are parsed by a caller-supplied guard so unknown JSON is narrowed at the boundary.
 */
import { authConfig } from '../auth/config';
import { getWorkspace, setWorkspace } from '../workspace/workspace';
import type { ErrorBody } from '../types/api';
import { isRecord } from './guards';

export type ApiErrorKind = 'http' | 'network' | 'timeout' | 'aborted' | 'invalid_response';

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly code: string | null;
  readonly requestId: string | null;
  readonly details: ErrorBody['details'];

  constructor(
    kind: ApiErrorKind,
    message: string,
    opts: {
      status?: number | null;
      code?: string | null;
      requestId?: string | null;
      details?: ErrorBody['details'];
    } = {},
  ) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind;
    this.status = opts.status ?? null;
    this.code = opts.code ?? null;
    this.requestId = opts.requestId ?? null;
    this.details = opts.details ?? null;
  }

  /**
   * Backend unreachable (as opposed to a valid empty answer or a backend error). A 5xx without the
   * backend's error envelope comes from a proxy or gateway in front of it, not from FastAPI.
   */
  get isUnreachable(): boolean {
    return (
      this.kind === 'network' ||
      this.kind === 'timeout' ||
      (this.kind === 'http' && this.status !== null && this.status >= 500 && this.code === null)
    );
  }
}

export function isApiError(e: unknown): e is ApiError {
  return e instanceof ApiError;
}

function readEnv(name: 'VITE_API_BASE_URL' | 'VITE_DEMO_USER'): string {
  const value = import.meta.env[name];
  return typeof value === 'string' ? value.trim() : '';
}

function stripTrailingSlashes(url: string): string {
  let end = url.length;
  while (end > 0 && url[end - 1] === '/') end -= 1;
  return url.slice(0, end);
}

export const apiConfig = {
  baseUrl: stripTrailingSlashes(readEnv('VITE_API_BASE_URL')),
  /** Development selector only; always empty when Supabase sign-in is configured. */
  demoUser: authConfig.enabled ? '' : readEnv('VITE_DEMO_USER'),
};

export interface AuthHooks {
  /** The current access token (refreshed by the auth client as needed), or null when signed out. */
  getAccessToken: () => Promise<string | null>;
  /** Called when a protected API call answers 401 (expired or revoked session). */
  onUnauthorized: () => void;
}
let authHooks: AuthHooks | null = null;

/** Registered by the AuthProvider; null in local-development mode. */
export function setAuthHooks(hooks: AuthHooks | null): void {
  authHooks = hooks;
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PATCH' | 'DELETE';
  query?: Record<string, string | number | boolean | undefined | null>;
  body?: unknown;
  /** A raw request body (file upload / CSV) sent as-is with `contentType`; excludes `body`. */
  rawBody?: Blob | string;
  contentType?: string;
  /** 204 / empty bodies are valid for this endpoint (the parser then receives null). */
  allowEmpty?: boolean;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  /** Milliseconds; 0 disables the client-side timeout (used for the synchronous analysis call). */
  timeoutMs?: number;
  /** Non-2xx statuses whose body is still a valid document for this endpoint (e.g. 503 on /ready). */
  acceptStatuses?: number[];
}

export const DEFAULT_TIMEOUT_MS = 20_000;

export function buildUrl(path: string, query?: RequestOptions['query']): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(query ?? {})) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  }
  const suffix = qs.toString();
  return `${apiConfig.baseUrl}${path}${suffix ? `?${suffix}` : ''}`;
}

function parseErrorBody(json: unknown): ErrorBody | null {
  if (!isRecord(json) || !isRecord(json.error)) return null;
  const e = json.error;
  if (typeof e.code !== 'string' || typeof e.message !== 'string') return null;
  return {
    code: e.code,
    message: e.message,
    request_id: typeof e.request_id === 'string' ? e.request_id : null,
    details: Array.isArray(e.details) ? (e.details as ErrorBody['details']) : null,
  };
}

function fallbackMessage(status: number): string {
  if (status === 401)
    return authConfig.enabled
      ? 'Your demo session is not valid any more. Sign in again.'
      : 'The backend did not accept the demo identity.';
  if (status === 403) return 'You are not allowed to do this in this workspace.';
  if (status === 413) return 'The file or request is too large.';
  if (status === 404) return 'Not found.';
  if (status === 409) return 'The request conflicts with the current state.';
  if (status === 422) return 'The request was rejected as invalid.';
  if (status === 429) return 'Too many requests. Retry shortly.';
  if (status >= 500) return 'The backend could not complete the request.';
  return `Unexpected response (HTTP ${status}).`;
}

export async function apiRequest<T>(
  path: string,
  parse: (json: unknown) => T,
  opts: RequestOptions = {},
): Promise<T> {
  const method = opts.method ?? 'GET';
  const headers: Record<string, string> = { Accept: 'application/json', ...opts.headers };
  if (opts.body !== undefined) headers['Content-Type'] = 'application/json';
  if (opts.rawBody !== undefined) headers['Content-Type'] = opts.contentType ?? 'application/octet-stream';
  if (authHooks && path.startsWith('/api/')) {
    // workspace selector (never a grant: the server checks the caller's membership)
    const workspace = getWorkspace();
    if (workspace) headers['X-Organization'] = workspace;
    let token: string | null = null;
    try {
      token = await authHooks.getAccessToken();
    } catch {
      token = null; // the server answers 401 and the UI returns to sign-in
    }
    if (token) headers.Authorization = `Bearer ${token}`;
  } else if (apiConfig.demoUser) {
    headers['X-Demo-User'] = apiConfig.demoUser;
  }

  const controller = new AbortController();
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  let timedOut = false;
  const timer =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs)
      : null;
  const onAbort = () => controller.abort();
  if (opts.signal) {
    if (opts.signal.aborted) controller.abort();
    else opts.signal.addEventListener('abort', onAbort, { once: true });
  }

  let response: Response;
  try {
    response = await fetch(buildUrl(path, opts.query), {
      method,
      headers,
      body: opts.rawBody ?? (opts.body === undefined ? undefined : JSON.stringify(opts.body)),
      signal: controller.signal,
    });
  } catch (e) {
    if (timedOut) throw new ApiError('timeout', 'The backend did not respond in time.');
    if (controller.signal.aborted) throw new ApiError('aborted', 'The request was cancelled.');
    throw new ApiError('network', 'Cannot reach the SupportLens backend.', {
      details: e instanceof Error ? [{ loc: ['network'], msg: e.message }] : null,
    });
  } finally {
    if (timer) clearTimeout(timer);
    opts.signal?.removeEventListener('abort', onAbort);
  }

  const requestId = response.headers.get('X-Request-ID');
  const text = await response.text().catch(() => '');
  let json: unknown = null;
  if (text) {
    try {
      json = JSON.parse(text);
    } catch {
      json = undefined;
    }
  }

  if (!response.ok && !(opts.acceptStatuses ?? []).includes(response.status)) {
    const body = parseErrorBody(json);
    if (response.status === 401 && authHooks && path.startsWith('/api/')) authHooks.onUnauthorized();
    // membership removed/disabled, or a stale selection: fall back to the demo workspace
    if (response.status === 403 && body?.code === 'ORGANIZATION_ACCESS_DENIED' && getWorkspace())
      setWorkspace(null);
    throw new ApiError('http', body?.message ?? fallbackMessage(response.status), {
      status: response.status,
      code: body?.code ?? null,
      requestId: body?.request_id ?? requestId,
      details: body?.details ?? null,
    });
  }
  if ((json === undefined || json === null) && opts.allowEmpty && response.ok) return parse(null);
  if (json === undefined || json === null) {
    throw new ApiError('invalid_response', 'The backend returned an unreadable response.', {
      status: response.status,
      requestId,
    });
  }
  try {
    return parse(json);
  } catch (e) {
    throw new ApiError(
      'invalid_response',
      `The backend response did not match the expected contract${e instanceof Error ? `: ${e.message}` : ''}.`,
      { status: response.status, requestId },
    );
  }
}

/** A user-facing sentence for any thrown value (never a stack trace). */
export function describeError(e: unknown): string {
  if (isApiError(e)) return e.message;
  return 'Something went wrong.';
}
