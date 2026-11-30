import { useEffect, useMemo, useState, useSyncExternalStore, useCallback } from 'react';
import { getRun, listTicketRuns } from '../api/endpoints';
import type { AnalysisRunResponse, AnalysisRunSummary, TicketSummary } from '../types/api';
import { queryCache } from './queryCache';
import { qk } from './useApiQuery';

export interface TicketRunInfo {
  ticket: TicketSummary;
  runs: AnalysisRunSummary[] | undefined;
  latest: AnalysisRunSummary | null | undefined;
  /** Detail of the latest run (undefined while loading or when there is none). */
  detail: AnalysisRunResponse | undefined;
  error: boolean;
}

/**
 * For a bounded set of tickets, fetch each ticket's run history and its latest run's detail through the
 * shared cache (the same keys the investigation uses, so data is reused and invalidated together). This is
 * client-side aggregation over a known, small set — callers must state that scope in the UI.
 */
export function useLatestRuns(tickets: TicketSummary[], max = 12) {
  const subset = useMemo(() => tickets.slice(0, max), [tickets, max]);
  const keys = useMemo(() => subset.map((t) => qk.ticketRuns(t.id)), [subset]);

  const [version, setVersion] = useState(0);
  const subscribe = useCallback(
    (cb: () => void) => {
      const unsubs: (() => void)[] = [];
      subset.forEach((t) => {
        unsubs.push(queryCache.subscribe(qk.ticketRuns(t.id), cb));
      });
      return () => unsubs.forEach((u) => u());
    },
    [subset],
  );
  // a cheap snapshot: the concatenated updatedAt/fetching of the run lists
  const snap = useSyncExternalStore(subscribe, () =>
    keys.map((k) => `${queryCache.getState(k).updatedAt}:${queryCache.getState(k).status}`).join('|'),
  );

  useEffect(() => {
    subset.forEach((t) => queryCache.ensure(qk.ticketRuns(t.id), (s) => listTicketRuns(t.id, 20, s)));
  }, [subset]);

  // latest run details: subscribe to whichever run ids are now known
  // A string key, so the subscription effect only re-runs when the set of latest run ids really changes
  // (re-subscribing would cancel and repeat in-flight requests).
  const latestKey = useMemo(
    () =>
      subset
        .map(
          (t) =>
            queryCache.getState<{ runs: AnalysisRunSummary[] }>(qk.ticketRuns(t.id)).data?.runs[0]?.run_id,
        )
        .filter((x): x is string => Boolean(x))
        .join(','),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [subset, snap],
  );
  useEffect(() => {
    const ids = latestKey ? latestKey.split(',') : [];
    const unsubs = ids.map((id) => queryCache.subscribe(qk.run(id), () => setVersion((v) => v + 1)));
    ids.forEach((id) => queryCache.ensure(qk.run(id), (s) => getRun(id, s)));
    return () => unsubs.forEach((u) => u());
  }, [latestKey]);

  const items: TicketRunInfo[] = useMemo(
    () =>
      subset.map((ticket) => {
        const rs = queryCache.getState<{ runs: AnalysisRunSummary[] }>(qk.ticketRuns(ticket.id));
        const latest = rs.data ? (rs.data.runs[0] ?? null) : undefined;
        const ds = latest ? queryCache.getState<AnalysisRunResponse>(qk.run(latest.run_id)) : undefined;
        return {
          ticket,
          runs: rs.data?.runs,
          latest,
          detail: ds?.data,
          error: rs.status === 'error' || ds?.status === 'error',
        };
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [subset, snap, version],
  );
  const loading = items.some((i) => !i.error && (i.runs === undefined || (i.latest && !i.detail)));
  return { items, loading, truncated: tickets.length > subset.length, checked: subset.length };
}
