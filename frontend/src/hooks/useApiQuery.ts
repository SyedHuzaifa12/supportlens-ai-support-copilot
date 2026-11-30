import { useCallback, useEffect, useRef, useSyncExternalStore } from 'react';
import { queryCache, type Fetcher, type QueryState } from './queryCache';

export interface ApiQuery<T> extends QueryState<T> {
  refetch: () => void;
}

const DISABLED_KEY = '__disabled__';

/**
 * Subscribe to a cached GET. `key = null` disables the query (dependent queries). The fetcher must be the
 * request for exactly that key; the latest fetcher is used for refetches and invalidations.
 */
export function useApiQuery<T>(key: string | null, fetcher: Fetcher<T>): ApiQuery<T> {
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const k = key ?? DISABLED_KEY;

  const subscribe = useCallback((cb: () => void) => queryCache.subscribe(k, cb), [k]);
  const getSnapshot = useCallback(() => queryCache.getState<T>(k), [k]);
  const state = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  useEffect(() => {
    if (key === null) return;
    queryCache.ensure<T>(key, (signal) => fetcherRef.current(signal));
  }, [key]);

  const refetch = useCallback(() => {
    if (key !== null) void queryCache.fetch(key);
  }, [key]);

  if (key === null) {
    return { status: 'success', data: undefined, error: undefined, fetching: false, updatedAt: 0, refetch };
  }
  return { ...state, refetch };
}

/** Cache keys in one place so invalidation prefixes stay consistent. */
export const qk = {
  health: 'health',
  ready: 'ready',
  me: 'me',
  tickets: (status: string, limit: number, offset: number) => `tickets:list:${status}:${limit}:${offset}`,
  ticketsAll: 'tickets:list:',
  ticket: (id: string) => `tickets:detail:${id}`,
  ticketRuns: (id: string) => `runs:ticket:${id}`,
  run: (id: string) => `run:${id}`,
  actions: (runId: string) => `actions:${runId}`,
  audit: (runId: string) => `audit:${runId}`,
  // Phase 5 (the whole cache is cleared whenever the selected workspace changes)
  organizations: 'organizations',
  organization: 'organization',
  members: 'organization:members',
  invitations: 'organization:invitations',
  usage: 'organization:usage',
  documents: 'documents',
  integrations: 'integrations',
  runEvents: (runId: string) => `run-events:${runId}`,
};
