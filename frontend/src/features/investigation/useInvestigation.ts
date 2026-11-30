import { useEffect, useRef } from 'react';
import { getRun, getRunAudit, getTicket, listTicketRuns } from '../../api/endpoints';
import { queryCache } from '../../hooks/queryCache';
import { qk, useApiQuery } from '../../hooks/useApiQuery';
import { isActiveRun } from '../../lib/labels';

/** Ticket, its run history and the selected run's detail. `runParam` comes from `?run=`. */
export function useInvestigation(ticketId: string, runParam: string | null) {
  const ticket = useApiQuery(qk.ticket(ticketId), (s) => getTicket(ticketId, s));
  const runs = useApiQuery(ticket.status === 'success' ? qk.ticketRuns(ticketId) : null, (s) =>
    listTicketRuns(ticketId, 20, s),
  );
  const history = runs.data?.runs ?? [];
  const latestId = history[0]?.run_id ?? null;
  const selectedId = runParam ?? latestId;
  const run = useApiQuery(selectedId ? qk.run(selectedId) : null, (s) => getRun(selectedId ?? '', s));
  const audit = useApiQuery(selectedId && run.status === 'success' ? qk.audit(selectedId) : null, (s) =>
    getRunAudit(selectedId ?? '', s),
  );
  const isLatest = selectedId !== null && selectedId === latestId;
  return { ticket, runs, history, latestId, selectedId, run, audit, isLatest };
}

/**
 * Bounded polling with back-off while a run is RUNNING/QUEUED (e.g. started from another tab, or after a
 * lost connection). Stops when the run is terminal, after `maxMs`, or when the view unmounts.
 */
export function useActiveRunPolling(
  ticketId: string,
  runId: string | null,
  status: string | undefined,
  maxMs = 6 * 60_000,
) {
  const startedAt = useRef<number | null>(null);
  const active = runId !== null && status !== undefined && isActiveRun(status);
  useEffect(() => {
    if (!active || !runId) {
      startedAt.current = null;
      return;
    }
    startedAt.current ??= Date.now();
    let delay = 2_000;
    let timer: number | undefined;
    let cancelled = false;
    const tick = () => {
      if (cancelled) return;
      if (startedAt.current !== null && Date.now() - startedAt.current > maxMs) return;
      queryCache.invalidate(qk.run(runId));
      queryCache.invalidate(qk.ticketRuns(ticketId));
      delay = Math.min(15_000, Math.round(delay * 1.6));
      timer = window.setTimeout(tick, delay);
    };
    timer = window.setTimeout(tick, delay);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [active, runId, ticketId, maxMs]);
}

/**
 * After an ambiguous POST failure (network/timeout), look for the run the server may still have created:
 * refresh the ticket's run history a bounded number of times with back-off.
 */
export function useRecoveryPolling(ticketId: string, enabled: boolean, attempts = 6) {
  useEffect(() => {
    if (!enabled) return;
    let n = 0;
    let delay = 3_000;
    let timer: number | undefined;
    const tick = () => {
      n += 1;
      queryCache.invalidate(qk.ticketRuns(ticketId));
      if (n < attempts) {
        delay = Math.min(20_000, delay * 2);
        timer = window.setTimeout(tick, delay);
      }
    };
    timer = window.setTimeout(tick, delay);
    return () => window.clearTimeout(timer);
  }, [ticketId, enabled, attempts]);
}
