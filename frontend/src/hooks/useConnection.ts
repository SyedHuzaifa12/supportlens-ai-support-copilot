import { useEffect } from 'react';
import { getHealth, getReadiness } from '../api/endpoints';
import { queryCache } from './queryCache';
import { qk, useApiQuery } from './useApiQuery';

export type ConnectionState = 'checking' | 'ready' | 'not_ready' | 'unreachable';

const POLL_MS = 30_000;

/**
 * Real connection status from the backend's liveness (/health) and readiness (/ready) probes, re-checked
 * every 30 s. "unreachable" (no answer) is kept distinct from "not_ready" (answered, a dependency is down).
 */
export function useConnection() {
  const health = useApiQuery(qk.health, (signal) => getHealth(signal));
  const ready = useApiQuery(health.status === 'success' ? qk.ready : null, (signal) => getReadiness(signal));

  useEffect(() => {
    const t = window.setInterval(() => {
      queryCache.invalidate(qk.health);
      queryCache.invalidate(qk.ready);
    }, POLL_MS);
    return () => window.clearInterval(t);
  }, []);

  let state: ConnectionState = 'checking';
  if (health.status === 'error' || (health.error && health.error.isUnreachable)) state = 'unreachable';
  else if (health.status === 'success' && ready.data)
    state = ready.data.status === 'ready' ? 'ready' : 'not_ready';
  else if (health.status === 'success' && ready.status === 'error') state = 'not_ready';
  return { state, readiness: ready.data, health, recheck: () => queryCache.invalidate(qk.health) };
}
