import { getMe } from '../api/endpoints';
import { authConfig } from '../auth/config';
import { qk, useApiQuery } from './useApiQuery';

/**
 * The server's view of the caller (GET /api/v1/me) and what it will allow.
 *
 * With Supabase sign-in (public demo) write controls stay disabled until the server confirms the
 * capability, so a read-only visitor never sees an enabled button the server would refuse. In local
 * development mode (no sign-in configured) an unknown answer — e.g. an older backend without /me — keeps
 * the previous behaviour (controls enabled). The server enforces every permission either way.
 */
export function useIdentity() {
  const me = useApiQuery(qk.me, (signal) => getMe(signal));
  const data = me.data ?? null;
  const fallback = !authConfig.enabled;
  return {
    identity: data,
    status: me.status,
    canAnalyse: data ? data.capabilities.start_analysis : fallback,
    canDecide: data ? data.capabilities.decide_actions : fallback,
    readOnly: data?.read_only ?? false,
    notice: data?.notice ?? null,
  };
}
