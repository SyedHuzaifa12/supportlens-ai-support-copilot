/**
 * In-flight analyses, kept outside React so a synchronous POST /analyse (tens of seconds with a live model)
 * survives navigation: the Overview can show "analysis running" and returning to the ticket picks the result
 * up. One request per ticket at a time; the POST is never retried automatically (it has no idempotency key).
 */
import { useSyncExternalStore } from 'react';
import { analyseTicket } from '../api/endpoints';
import { ApiError } from '../api/client';
import type { AnalyseResponse } from '../types/api';
import { queryCache } from './queryCache';
import { qk } from './useApiQuery';

export interface PendingAnalysis {
  ticketId: string;
  ticketRef: string;
  startedAt: number;
  force: boolean;
}

export interface AnalysisOutcome {
  ticketId: string;
  ticketRef: string;
  startedAt: number;
  finishedAt: number;
  response?: AnalyseResponse;
  error?: ApiError;
}

interface Snapshot {
  pending: ReadonlyMap<string, PendingAnalysis>;
  outcomes: ReadonlyMap<string, AnalysisOutcome>;
}

let snapshot: Snapshot = { pending: new Map(), outcomes: new Map() };
const listeners = new Set<() => void>();

function emit(next: Snapshot) {
  snapshot = next;
  listeners.forEach((l) => l());
}

export function subscribeAnalyses(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
export function getAnalysesSnapshot(): Snapshot {
  return snapshot;
}

export function useAnalyses(): Snapshot {
  return useSyncExternalStore(subscribeAnalyses, getAnalysesSnapshot, getAnalysesSnapshot);
}

/** Refresh everything a finished (or possibly-finished) analysis can change. */
export function invalidateTicketRuns(ticketId: string, runId?: string): void {
  queryCache.invalidate(qk.ticketRuns(ticketId));
  queryCache.invalidate(qk.ticket(ticketId));
  if (runId) {
    queryCache.invalidate(qk.run(runId));
    queryCache.invalidate(qk.actions(runId));
    queryCache.invalidate(qk.audit(runId));
  }
}

export function startAnalysis(
  ticketId: string,
  ticketRef: string,
  force: boolean,
  run: typeof analyseTicket = analyseTicket,
): Promise<AnalysisOutcome> | null {
  if (snapshot.pending.has(ticketId)) return null; // duplicate submission prevented
  const startedAt = Date.now();
  const pending = new Map(snapshot.pending);
  pending.set(ticketId, { ticketId, ticketRef, startedAt, force });
  const outcomes = new Map(snapshot.outcomes);
  outcomes.delete(ticketId);
  emit({ pending, outcomes });

  const finish = (patch: Partial<AnalysisOutcome>): AnalysisOutcome => {
    const outcome: AnalysisOutcome = { ticketId, ticketRef, startedAt, finishedAt: Date.now(), ...patch };
    const p = new Map(snapshot.pending);
    p.delete(ticketId);
    const o = new Map(snapshot.outcomes);
    o.set(ticketId, outcome);
    emit({ pending: p, outcomes: o });
    return outcome;
  };

  return run(ticketId, force).then(
    (response) => {
      invalidateTicketRuns(ticketId, response.run_id);
      return finish({ response });
    },
    (e: unknown) => {
      const error = e instanceof ApiError ? e : new ApiError('invalid_response', 'Unexpected error.');
      // Ambiguous failures (network/timeout) may still have created a run: refresh the history.
      invalidateTicketRuns(ticketId);
      return finish({ error });
    },
  );
}

export function clearOutcome(ticketId: string): void {
  if (!snapshot.outcomes.has(ticketId)) return;
  const outcomes = new Map(snapshot.outcomes);
  outcomes.delete(ticketId);
  emit({ pending: snapshot.pending, outcomes });
}

/** Test helper. */
export function resetAnalyses(): void {
  emit({ pending: new Map(), outcomes: new Map() });
}
