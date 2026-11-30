/**
 * A deliberately small query cache (no extra dependency): keyed GET results, request de-duplication,
 * cancellation when nobody is listening, stale-while-revalidate, and prefix invalidation after mutations
 * (e.g. an approval invalidates `run:<id>` and `audit:<id>`). Only server responses are stored here.
 */
import { ApiError } from '../api/client';

export type QueryStatus = 'loading' | 'success' | 'error';

export interface QueryState<T> {
  status: QueryStatus;
  data: T | undefined;
  error: ApiError | undefined;
  /** A request for this key is in flight (also true while revalidating cached data). */
  fetching: boolean;
  updatedAt: number;
}

export type Fetcher<T> = (signal: AbortSignal) => Promise<T>;

interface Entry {
  state: QueryState<unknown>;
  fetcher?: Fetcher<unknown>;
  controller?: AbortController;
  stale: boolean;
  listeners: Set<() => void>;
}

const INITIAL: QueryState<unknown> = Object.freeze({
  status: 'loading',
  data: undefined,
  error: undefined,
  fetching: false,
  updatedAt: 0,
});

function toApiError(e: unknown): ApiError {
  if (e instanceof ApiError) return e;
  return new ApiError('invalid_response', e instanceof Error ? e.message : 'Unexpected error.');
}

export class QueryCache {
  private entries = new Map<string, Entry>();

  private entry(key: string): Entry {
    let e = this.entries.get(key);
    if (!e) {
      e = { state: INITIAL, stale: true, listeners: new Set() };
      this.entries.set(key, e);
    }
    return e;
  }

  private set(key: string, patch: Partial<QueryState<unknown>>): void {
    const e = this.entry(key);
    e.state = { ...e.state, ...patch };
    e.listeners.forEach((l) => l());
  }

  getState<T>(key: string): QueryState<T> {
    return (this.entries.get(key)?.state ?? INITIAL) as QueryState<T>;
  }

  subscribe(key: string, listener: () => void): () => void {
    const e = this.entry(key);
    e.listeners.add(listener);
    return () => {
      e.listeners.delete(listener);
      if (e.listeners.size === 0 && e.controller) {
        // Nobody is waiting for this answer any more.
        e.controller.abort();
        e.controller = undefined;
        e.stale = true;
        if (e.state.fetching) this.set(key, { fetching: false });
      }
    };
  }

  /** Fetch if there is no fresh value and no request in flight. */
  ensure<T>(key: string, fetcher: Fetcher<T>): void {
    const e = this.entry(key);
    e.fetcher = fetcher as Fetcher<unknown>;
    if (e.controller || !e.stale) return;
    void this.fetch(key);
  }

  async fetch(key: string): Promise<void> {
    const e = this.entry(key);
    if (!e.fetcher) return;
    e.controller?.abort();
    const controller = new AbortController();
    e.controller = controller;
    e.stale = false;
    this.set(key, { fetching: true, status: e.state.data === undefined ? 'loading' : e.state.status });
    try {
      const data = await e.fetcher(controller.signal);
      if (e.controller !== controller) return; // superseded
      e.controller = undefined;
      this.set(key, { status: 'success', data, error: undefined, fetching: false, updatedAt: Date.now() });
    } catch (err) {
      if (e.controller !== controller) return;
      e.controller = undefined;
      const error = toApiError(err);
      if (error.kind === 'aborted') {
        e.stale = true;
        this.set(key, { fetching: false });
        return;
      }
      // keep previously loaded data visible; surface the error alongside it
      this.set(key, {
        status: e.state.data === undefined ? 'error' : e.state.status,
        error,
        fetching: false,
      });
    }
  }

  /** Mark matching keys stale and refetch those that are on screen. */
  invalidate(prefix: string): void {
    for (const [key, e] of this.entries) {
      if (!key.startsWith(prefix)) continue;
      e.stale = true;
      if (e.listeners.size > 0 && e.fetcher) void this.fetch(key);
    }
  }

  /** Seed a value from a mutation response (e.g. the action returned by a decision). */
  setData<T>(key: string, data: T): void {
    const e = this.entry(key);
    e.stale = false;
    this.set(key, { status: 'success', data, error: undefined, updatedAt: Date.now() });
  }

  clear(): void {
    this.entries.forEach((e) => e.controller?.abort());
    this.entries.clear();
  }
}

export const queryCache = new QueryCache();
